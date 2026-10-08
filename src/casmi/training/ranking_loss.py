"""Train-fold-only sampled candidate ranking; no pretrained model or external data.

Loss is CE over one supervised positive and distinct-identity sampled negatives,
using exactly the cosine/temperature - beta*mass_penalty score used by inference.
It is a differentiable ranking surrogate, NOT an unbiased estimator of MRR@25.
The positive is retained even when outside the observed mass window so that
poorly ranked positives still receive a gradient. Evaluation never inserts truth.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from ..retrieval.scoring import normalized_mass_penalty, combine_candidate_scores
from ..chem.adducts import parse_adduct, polarity


def _digest(values):
    return hashlib.sha256("\n".join(sorted(map(str, values))).encode("utf-8")).hexdigest()


class CandidateRankingLoss:
    """Construct negatives only from actual usable training-row target states.

    reset_epoch() owns a private RNG; no NumPy global RNG or PyTorch RNG is
    touched. Resume is deterministic at the existing completed-epoch boundary.
    Sampling order must remain unchanged within an experiment.
    """

    def __init__(self, rows, train_mask, targets, cfg, out_dir, catalog=None):
        self.cfg = dict(cfg)
        self.rows = rows.reset_index(drop=True)
        self.mask = np.asarray(train_mask, dtype=bool)
        if self.mask.shape != (len(self.rows),):
            raise ValueError("Training mask is not aligned with cache row order")
        self.bits = int(cfg.get("fp_dim", cfg.get("fingerprint_bits", 4096)))
        self.negatives = int(cfg.get("rank_negatives", 64))
        self.mass_negatives = int(cfg.get("rank_mass_negatives", 48))
        self.temperature = float(cfg.get("rank_temperature", 0.1))
        self.chunk_size = int(cfg.get("rank_loss_chunk_size", 16))
        if self.bits < 8 or self.bits % 8:
            raise ValueError("Ranking fingerprints must have a positive byte-aligned bit count")
        if not 0 <= self.mass_negatives <= self.negatives or self.negatives < 1:
            raise ValueError("Require 0 <= rank_mass_negatives <= rank_negatives")
        if self.temperature <= 0 or self.chunk_size < 1:
            raise ValueError("Ranking temperature and chunk size must be positive")
        required = {"official_key", "target_key", "row_id", "precursor_mz", "adduct"}
        if not required.issubset(self.rows):
            raise ValueError(f"Ranking cache rows lack {required - set(self.rows.columns)}")
        component_col = next((c for c in ("component_id", "leakage_component")
                              if c in self.rows), None)
        if component_col is None:
            raise ValueError("Candidate ranking requires leakage components")
        fit = self.rows.loc[self.mask].copy()
        if fit.empty:
            raise ValueError("Ranking requires usable training rows")
        if "usable_signal" in fit and not fit["usable_signal"].fillna(False).all():
            raise AssertionError("Unusable rows entered the training negative universe")
        if fit[["official_key", "target_key", component_col]].isna().any().any():
            raise ValueError("Training ranking keys/components cannot be missing")
        fold_id = cfg.get("fold_id")
        if fold_id is not None:
            if "fold" not in fit or not fit["split"].eq("cv").all() or fit["fold"].eq(int(fold_id)).any():
                raise AssertionError("Held-out/non-CV rows entered the training negative universe")
            held = self.rows.loc[self.rows["split"].eq("cv") & self.rows["fold"].eq(int(fold_id))]
        else:
            held = self.rows.loc[~self.mask]
        if set(fit["official_key"]) & set(held["official_key"].dropna()):
            raise AssertionError("Training negative universe overlaps held-out identities")
        if set(fit[component_col]) & set(held[component_col].dropna()):
            raise AssertionError("Training negative universe overlaps held-out components")
        if fit.groupby("official_key")[component_col].nunique().gt(1).any():
            raise AssertionError("One identity belongs to multiple leakage components")
        if fit.groupby("target_key")["official_key"].nunique().gt(1).any():
            raise AssertionError("One canonical state belongs to multiple official identities")
        if catalog is None:
            catalog_path = cfg.get("ranking_catalog_path")
            if not catalog_path:
                raise ValueError("ranking_catalog_path is required for train-state candidate masses")
            catalog = pd.read_parquet(catalog_path)
        catalog = catalog.copy()
        if not {"smiles", "official_key", "exact_mass"}.issubset(catalog):
            raise ValueError("Candidate catalog lacks smiles, official_key, or exact_mass")
        if catalog["smiles"].duplicated().any():
            raise ValueError("Canonical candidate states must be unique")
        lookup = catalog.set_index("smiles")
        state_rows = fit[["target_key", "official_key", component_col]].drop_duplicates("target_key")
        state_rows = state_rows.sort_values("target_key", kind="stable").reset_index(drop=True)
        state_keys = state_rows["target_key"].astype(str).tolist()
        if set(state_keys) - set(lookup.index):
            raise ValueError("A training target state is absent from the frozen candidate catalog")
        entries = lookup.loc[state_keys]
        if not np.array_equal(entries["official_key"].astype(str).to_numpy(),
                              state_rows["official_key"].astype(str).to_numpy()):
            raise AssertionError("Target-state/candidate official identity mismatch")
        self.state_masses = entries["exact_mass"].to_numpy(dtype=np.float64)
        if not np.isfinite(self.state_masses).all() or np.any(self.state_masses <= 0):
            raise ValueError("Training candidate mass is invalid")
        identity_keys = sorted(state_rows["official_key"].astype(str).unique())
        identity_to_id = {key: i for i, key in enumerate(identity_keys)}
        component_keys = sorted(state_rows[component_col].astype(str).unique())
        component_to_id = {key: i for i, key in enumerate(component_keys)}
        self.state_identity = state_rows["official_key"].astype(str).map(identity_to_id).to_numpy(np.int64)
        self.state_component = state_rows[component_col].astype(str).map(component_to_id).to_numpy(np.int64)
        self.identity_component = np.empty(len(identity_keys), dtype=np.int64)
        self.identity_states = []
        grouped_states = {}
        for state, identity in enumerate(self.state_identity):
            grouped_states.setdefault(int(identity), []).append(state)
        for identity in range(len(identity_keys)):
            states = np.asarray(grouped_states[identity], dtype=np.int64)
            self.identity_states.append(states)
            self.identity_component[identity] = self.state_component[states[0]]
        self.identity_state_counts = np.asarray([len(states) for states in self.identity_states], dtype=np.int64)
        self.identity_state_offsets = np.concatenate(([0], np.cumsum(self.identity_state_counts)))
        self.identity_state_flat = np.concatenate(self.identity_states)
        self.all_identities = np.arange(len(identity_keys), dtype=np.int64)
        self.sorted_states = np.argsort(self.state_masses, kind="stable")
        self.sorted_masses = self.state_masses[self.sorted_states]
        state_to_id = {key: i for i, key in enumerate(state_keys)}
        self.row_state = self.rows["target_key"].astype(str).map(state_to_id).fillna(-1).to_numpy(np.int64)
        self.row_identity = self.rows["official_key"].astype(str).map(identity_to_id).fillna(-1).to_numpy(np.int64)
        self.row_component = self.rows[component_col].astype(str).map(component_to_id).fillna(-1).to_numpy(np.int64)
        arrays = []
        for state in state_keys:
            value = np.asarray(targets[state])
            if value.dtype == np.uint8 and value.size == self.bits // 8:
                packed = value.reshape(-1).copy()
            else:
                if value.size != self.bits or not np.isin(value, [0, 1]).all():
                    raise ValueError("Ranking target must be a binary Morgan fingerprint")
                packed = np.packbits(value.astype(np.uint8).reshape(-1), bitorder="little")
            if not packed.any():
                raise ValueError("Empty ranking fingerprint target")
            arrays.append(packed)
        self.packed = np.stack(arrays)
        # Only the training rows' observed precursor/adduct/polarity are processed.
        # True masses are never used to construct an observed query hypothesis.
        self.row_mass = np.full(len(self.rows), np.nan, dtype=np.float64)
        parsed_adducts = {str(a): parse_adduct(a) for a in fit["adduct"].drop_duplicates()}
        for i in np.flatnonzero(self.mask):
            row = self.rows.iloc[i]
            parsed = parsed_adducts.get(str(row["adduct"]))
            try:
                precursor = float(row["precursor_mz"])
            except (ValueError, TypeError):
                continue
            if parsed is None or not np.isfinite(precursor) or precursor <= 0:
                continue
            n, z, delta = parsed
            pol = polarity(row.get("ionization_mode"))
            if pol and z * pol < 0:
                continue
            mass = (abs(z) * precursor - delta) / n
            if np.isfinite(mass) and mass > 0:
                self.row_mass[i] = mass
        self.seed = int(cfg.get("seed", 20261006))
        self.rng = None
        self.stats = {}
        train_identity_count = len(identity_keys)
        self.manifest = {
            "negative_scope": "actual_usable_training_row_canonical_states_only",
            "train_identities": train_identity_count,
            "train_states": len(state_keys), "train_rows": len(fit),
            "train_components": len(component_keys),
            "train_state_keys_sha256": _digest(state_keys),
            "train_identity_keys_sha256": _digest(identity_keys),
            "heldout_identity_overlap": 0, "heldout_component_overlap": 0,
            "exclude_positive_identity_and_entire_component": True,
            "negative_identity_deduplication": True,
            "rank_negatives": self.negatives, "rank_mass_negatives": self.mass_negatives,
            "rank_temperature": self.temperature, "packed_bitorder": "little",
            "sampling": "mass-window identities first; uniform train identities fill remaining slots",
            "mass_inputs": "observed precursor/adduct/polarity only; supervised candidate masses from catalog",
            "objective": "CE(cosine / temperature - learned_nonnegative_beta * normalized_mass_penalty)",
            "interpretation": "sampled ranking surrogate; not direct MRR and not exact full-catalog softmax",
            "no_negatives": "zero ranking loss; cosine supervision remains",
        }
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "ranking_training_manifest.json").write_text(
            json.dumps(self.manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    def reset_epoch(self, epoch):
        self.rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(epoch), 0xCA5A1]))
        self.stats = {"epoch": int(epoch), "queries": 0, "queries_no_negatives": 0,
                      "queries_unknown_mass": 0, "queries_positive_outside_mass_window": 0,
                      "sampled_negatives": 0, "sampled_mass_negatives": 0,
                      "queries_with_mass_negatives": 0}

    def _sample_negative_states(self, row_index):
        if self.rng is None:
            raise RuntimeError("Call reset_epoch before candidate ranking")
        i = int(row_index)
        if i < 0 or i >= len(self.rows) or not self.mask[i] or self.row_state[i] < 0:
            raise AssertionError("Ranking sampler received a nontraining query")
        positive_id, component = int(self.row_identity[i]), int(self.row_component[i])
        used = {positive_id}
        chosen = []
        observed_mass = self.row_mass[i]
        if np.isfinite(observed_mass):
            tolerance = max(float(self.cfg.get("mass_window_da", 0.02)),
                            observed_mass * float(self.cfg.get("mass_window_ppm", 50)) * 1e-6)
            lo = np.searchsorted(self.sorted_masses, observed_mass - tolerance, side="left")
            hi = np.searchsorted(self.sorted_masses, observed_mass + tolerance, side="right")
            pool = self.sorted_states[lo:hi]
            if abs(self.state_masses[self.row_state[i]] - observed_mass) > tolerance:
                self.stats["queries_positive_outside_mass_window"] += 1
            # Shuffle states, then keep the first admissible state of each identity.
            # This samples one candidate state, rather than labeling same-identity
            # variants as independent negatives.
            if self.mass_negatives:
                for state in self.rng.permutation(pool):
                    identity = int(self.state_identity[state])
                    if identity in used or self.state_component[state] == component:
                        continue
                    chosen.append(int(state))
                    used.add(identity)
                    if len(chosen) >= self.mass_negatives:
                        break
        else:
            self.stats["queries_unknown_mass"] += 1
        hard_count = len(chosen)
        # Vectorized uniform identity proposals avoid K Python RNG calls per
        # query; the finite fallback handles tiny or component-heavy universes.
        selected_ids = []
        remaining = self.negatives - len(chosen)
        for _ in range(3):
            if remaining <= 0:
                break
            proposal = self.rng.integers(len(self.all_identities), size=max(32, 2 * remaining))
            proposal = proposal[self.identity_component[proposal] != component]
            proposal = proposal[~np.isin(proposal, list(used))]
            # Keep random proposal order, not the sorted order returned by unique.
            _, first = np.unique(proposal, return_index=True)
            proposal = proposal[np.sort(first)][:remaining]
            selected_ids.extend(proposal.tolist())
            used.update(proposal.tolist())
            remaining -= len(proposal)
        if remaining > 0:
            admissible = self.all_identities[self.identity_component != component]
            admissible = admissible[~np.isin(admissible, list(used))]
            count = min(remaining, len(admissible))
            if count:
                selected_ids.extend(self.rng.choice(admissible, size=count, replace=False).tolist())
        if selected_ids:
            selected_ids = np.asarray(selected_ids, dtype=np.int64)
            variant = self.rng.integers(self.identity_state_counts[selected_ids])
            chosen.extend(self.identity_state_flat[self.identity_state_offsets[selected_ids] + variant].tolist())
        result = np.asarray(chosen, dtype=np.int64)
        if len(result):
            if len(np.unique(self.state_identity[result])) != len(result):
                raise AssertionError("Duplicate negative identities")
            if np.any(self.state_identity[result] == positive_id) or np.any(self.state_component[result] == component):
                raise AssertionError("A same-identity/component candidate became a negative")
        self.stats["queries"] += 1
        self.stats["sampled_negatives"] += len(result)
        self.stats["sampled_mass_negatives"] += hard_count
        self.stats["queries_with_mass_negatives"] += int(hard_count > 0)
        self.stats["queries_no_negatives"] += int(not len(result))
        return result

    def per_item(self, prediction, target, batch_indices, mass_weight):
        """Return B float losses. Caller applies rank_loss_weight and logical-B scaling."""
        indices = np.asarray(batch_indices, dtype=np.int64)
        if prediction.ndim != 2 or prediction.shape != target.shape:
            raise ValueError("Prediction and target shapes must match [B, fingerprint_bits]")
        if tuple(prediction.shape) != (len(indices), self.bits):
            raise ValueError("Ranking rows and fingerprint predictions are misaligned")
        sampled = [self._sample_negative_states(i) for i in indices]
        output = []
        # Keep float32 score/loss under the parent's mixed-precision context.
        with torch.autocast(device_type=prediction.device.type, enabled=False):
            for start in range(0, len(indices), self.chunk_size):
                stop = min(start + self.chunk_size, len(indices))
                n = stop - start
                states = np.zeros((n, self.negatives), dtype=np.int64)
                valid = np.zeros((n, self.negatives), dtype=bool)
                penalties = np.zeros((n, self.negatives + 1), dtype=np.float32)
                for owner, offset in enumerate(range(start, stop)):
                    row_idx, negatives = int(indices[offset]), sampled[offset]
                    count = len(negatives)
                    states[owner, :count] = negatives
                    valid[owner, :count] = True
                    masses = np.concatenate(([self.state_masses[self.row_state[row_idx]]],
                                             self.state_masses[negatives]))
                    observed = self.row_mass[row_idx]
                    query_masses = [observed] if np.isfinite(observed) else []
                    penalties[owner, :count + 1] = normalized_mass_penalty(masses, query_masses, self.cfg)
                negative_bits = np.unpackbits(self.packed[states], axis=-1, bitorder="little")
                negative_fp = torch.from_numpy(negative_bits).to(prediction.device, dtype=torch.float32)
                pred = F.normalize(prediction[start:stop].float(), p=2, dim=-1, eps=1e-8)
                truth = F.normalize(target[start:stop].float(), p=2, dim=-1, eps=1e-8)
                negative_fp = F.normalize(negative_fp, p=2, dim=-1, eps=1e-8)
                positive_scores = (pred * truth).sum(-1, keepdim=True)
                negative_scores = torch.bmm(negative_fp, pred.unsqueeze(-1)).squeeze(-1)
                cosine = torch.cat((positive_scores, negative_scores), dim=1)
                penalty = torch.from_numpy(penalties).to(prediction.device)
                logits = combine_candidate_scores(cosine, penalty, self.temperature, mass_weight)
                valid_tensor = torch.from_numpy(valid).to(prediction.device)
                mask = torch.cat((torch.ones((n, 1), dtype=torch.bool, device=prediction.device),
                                  valid_tensor), dim=1)
                logits = logits.masked_fill(~mask, -torch.inf)
                labels = torch.zeros(n, dtype=torch.long, device=prediction.device)
                losses = F.cross_entropy(logits, labels, reduction="none")
                if not torch.isfinite(losses).all():
                    raise FloatingPointError("Nonfinite sampled candidate ranking loss")
                output.append(losses)
        return torch.cat(output) if output else prediction.sum(dim=1) * 0

    def epoch_stats(self):
        result = dict(self.stats)
        queries = max(int(result.get("queries", 0)), 1)
        result["mean_sampled_negatives"] = result.get("sampled_negatives", 0) / queries
        result["mean_sampled_mass_negatives"] = result.get("sampled_mass_negatives", 0) / queries
        result["fraction_no_negatives"] = result.get("queries_no_negatives", 0) / queries
        return result


def run_ranking_smoke(cfg=None):
    """Synthetic only; invoked in Kaggle, never during local notebook construction."""
    import tempfile

    # Exact monoisotopic proton value consistent with parse_adduct.
    proton = parse_adduct("[M+H]+")[2]
    rows = pd.DataFrame({
        "row_id": [0, 1, 2, 3, 4],
        "official_key": ["A", "B", "C", "D", "V"],
        "target_key": ["stateA", "stateB", "stateC", "stateD", "stateV"],
        "component_id": ["componentAB", "componentAB", "componentC", "componentD", "componentV"],
        "split": ["cv"] * 5, "fold": [1, 1, 2, 3, 0], "usable_signal": [True] * 5,
        "precursor_mz": [100 + proton] * 5, "adduct": ["[M+H]+"] * 5,
        "ionization_mode": ["positive"] * 5,
    })
    catalog = pd.DataFrame({"smiles": rows["target_key"], "official_key": rows["official_key"],
                            "exact_mass": [100.0, 100.0, 100.008, 200.0, 100.0]})
    # A second canonical state of C must never create two negative identities.
    variant = rows.iloc[[2]].copy()
    variant["row_id"], variant["target_key"] = 5, "stateC2"
    rows = pd.concat([rows, variant], ignore_index=True)
    catalog = pd.concat([catalog, pd.DataFrame({"smiles": ["stateC2"],
                         "official_key": ["C"], "exact_mass": [100.009]})], ignore_index=True)
    # Deliberately omit the held-out fingerprint: the constructor cannot read it.
    targets = {key: np.packbits(np.eye(8, dtype=np.uint8)[i], bitorder="little")
               for i, key in enumerate(rows["target_key"]) if key != "stateV"}
    tiny = {"fp_dim": 8, "rank_negatives": 4, "rank_mass_negatives": 2,
            "rank_temperature": 0.1, "rank_loss_chunk_size": 1, "fold_id": 0,
            "mass_window_da": 0.02, "mass_window_ppm": 50, "mass_penalty_cap": 3.0,
            "seed": 17}
    with tempfile.TemporaryDirectory(prefix="casmi_rank_smoke_") as scratch:
        ranker = CandidateRankingLoss(rows, rows["fold"].ne(0), targets, tiny, scratch, catalog)
        ranker.reset_epoch(6)
        selected = ranker._sample_negative_states(0)
        negative_keys = set(ranker.state_identity[selected].tolist())
        if ranker.row_identity[0] in negative_keys or ranker.row_identity[1] in negative_keys:
            raise AssertionError("Synthetic same-component negatives were not excluded")
        if (len(selected) != 2 or ranker.manifest["train_identities"] != 4
                or ranker.manifest["train_states"] != 5 or ranker.row_state[4] != -1):
            raise AssertionError("Synthetic training-only negative universe is wrong")
        # Reset private sampler and verify deterministic epoch replay.
        ranker.reset_epoch(6)
        selected_again = ranker._sample_negative_states(0)
        np.testing.assert_array_equal(selected, selected_again)
        pred = torch.full((1, 8), 0.2, requires_grad=True)
        target = torch.tensor([[1., 0, 0, 0, 0, 0, 0, 0]])
        beta = torch.tensor(1.0, requires_grad=True)
        ranker.reset_epoch(6)
        loss = ranker.per_item(pred, target, [0], mass_weight=beta)
        loss.sum().backward()
        if pred.grad is None or not torch.isfinite(pred.grad).all():
            raise AssertionError("Ranking gradient is not finite")
        if beta.grad is None or not torch.isfinite(beta.grad):
            raise AssertionError("Mass-weight gradient is not finite")
        cosine = torch.tensor([[0.2, 0.3]], requires_grad=True)
        penalty = torch.tensor([[0.0, 0.4]])
        logits = combine_candidate_scores(cosine, penalty, 0.1, torch.tensor(1.0))
        rank_ce = F.cross_entropy(logits, torch.zeros(1, dtype=torch.long))
        rank_ce.backward()
        if not cosine.grad[0, 0] < 0 or not cosine.grad[0, 1] > 0:
            raise AssertionError("Candidate CE must promote the positive over its competitor")
        # Exercise the production inference branch with the same shared score.
        from ..retrieval.candidates import CandidateIndex, observations_only, rank_queries
        inference_catalog = catalog.loc[catalog.smiles.isin(targets)].copy().reset_index(drop=True)
        inference_catalog["formal_charge"] = 0
        inference_packed = np.stack([targets[key] for key in inference_catalog.smiles])
        inference_cfg = {**tiny, "fingerprint_bits": 8,
                         "candidate_score_mode": "fingerprint_mass",
                         "candidate_mass_weight": float(beta.detach()),
                         "candidate_report_k": 25, "candidate_block_size": 2}
        inference_index = CandidateIndex(inference_catalog, inference_packed, inference_cfg)
        inference_rows = rows.iloc[[0]].copy().assign(molecule_id="synthetic:A")
        observations = observations_only(inference_rows)
        query_fp = np.asarray([[0.7, 0.3, 0.4, 0.8, 0.0, 0.5, 0.0, 0.0]], dtype=np.float32)
        ranked = rank_queries(observations, query_fp.copy(), inference_index,
                              inference_cfg, method="fingerprint")
        ids, _, _, masses = inference_index.pool(observations)
        all_fp = np.unpackbits(inference_packed[ids], axis=1, bitorder="little").astype(np.float32)
        norm_query = query_fp[0] / np.linalg.norm(query_fp[0])
        cosines = (all_fp @ norm_query) / np.sqrt(all_fp.sum(axis=1))
        mass_penalties = normalized_mass_penalty(inference_index.mass[ids], masses, inference_cfg)
        expected_scores = combine_candidate_scores(cosines, mass_penalties, tiny["rank_temperature"],
                                                    float(beta.detach()))
        order = np.lexsort((ids, -expected_scores))
        expected_keys, expected_ranked_scores = [], []
        for position in order:
            key = str(inference_index.keys[ids[position]])
            if key not in expected_keys:
                expected_keys.append(key)
                expected_ranked_scores.append(float(expected_scores[position]))
        if ranked.iloc[0]["ranked_keys"] != expected_keys:
            raise AssertionError("Inference identity order disagrees with the shared training score")
        np.testing.assert_allclose(ranked.iloc[0]["ranked_scores"], expected_ranked_scores,
                                   rtol=1e-6, atol=1e-6)
        # Independent torch cosine path mirrors the loss; inference uses NumPy.
        torch_cosines = F.cosine_similarity(
            torch.from_numpy(query_fp).expand(len(ids), -1), torch.from_numpy(all_fp), dim=1)
        torch_scores = combine_candidate_scores(
            torch_cosines, torch.from_numpy(mass_penalties), tiny["rank_temperature"], beta)
        np.testing.assert_allclose(torch_scores.detach().numpy(), expected_scores, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(
            normalized_mass_penalty([100.0, 200.0], [], tiny), np.zeros(2, dtype=np.float32))
        np.testing.assert_array_equal(
            normalized_mass_penalty([100.0, 200.0], [np.nan, -1.0], tiny), np.zeros(2, dtype=np.float32))
        np.testing.assert_allclose(
            normalized_mass_penalty([100.0, 200.0, 500.0], [100.0, 200.0], tiny),
            [0.0, 0.0, tiny["mass_penalty_cap"]], rtol=0, atol=1e-6)
        # No admissible negatives: same-component A/B only, held-out V separate.
        small_rows = rows.iloc[[0, 1, 4]].reset_index(drop=True)
        empty = CandidateRankingLoss(small_rows, small_rows["fold"].ne(0), targets,
                                     tiny, Path(scratch) / "empty", catalog)
        empty.reset_epoch(6)
        no_neg_loss = empty.per_item(pred.detach(), target, [0], torch.tensor(1.0))
        if not torch.isfinite(no_neg_loss).all() or no_neg_loss.item() != 0:
            raise AssertionError("A query with no admissible negative must have zero rank loss")
    result = {"status": "passed", "synthetic_only": True, "training_only_candidates": True,
              "component_exclusion": True, "distinct_negative_identities": True,
              "epoch_replay": True, "finite_prediction_and_mass_gradients": True,
              "positive_promotion": True, "no_negative_loss_zero": True,
              "inference_identity_order_and_scores": True, "torch_numpy_score_agreement": True,
              "unknown_mass_zero_penalty": True, "multiple_mass_hypotheses_and_cap": True}
    print("Ranking smoke:", result, flush=True)
    return result
