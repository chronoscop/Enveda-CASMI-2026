#!/usr/bin/env python
"""A2' premise (docs/experiments.md 2026-10-18 07:05 UTC, registered before the run): an off-the-shelf fingerprint-to-SMILES
decoder (MolForge, Ucak et al. 2023, J Cheminform 15:26; trained on 5.05M ChEMBL + PubChem structures, structures only)
fed with M2's predicted ECFP4 bits of the 500 truly new class-3 answers of runs/probes/product_search/queries.parquet.

The model is rebuilt here under MolForge's parameter names (pre-LN transformer, 6 + 6 layers, d 512, 8 heads, its own
positional encoding) and the checkpoint is loaded with weights_only; tokens follow its SentencePiece vocabularies (word
model: one piece per bit index or SMILES token), read from the .vocab files; the source is the sorted on-bits + </s>, as
in its training (MolForge/utils.py process_src). Beam search is ours: batched, pure log-probability, beam B; finished
beams carry over unchanged.

Sets: authors (the first N pairs of MolForge's own ECFP4 test file, true bits: checks the inference), true (the 500
answers' true bits, the canonical tautomer's ECFP4 that M2 learns), pred (M2's out-of-fold logits of the PubChem run,
sigmoid > threshold; the audit's density-matched threshold, 0.170 for our M2, by default).
mix<a> (follow-up, 2026-10-18 07:50 UTC): the path from M2's bits P to the true bits T with M2's own errors scaled
down: T & P always, each missing true bit (T - P) with probability a, each false bit (P - T) with probability 1 - a (seed 0);
a = 0 is pred, a = 1 is true. Reads how accurate the encoder must be before the decoder recovers answers.

Per query: the rank of the first candidate with the answer's official identity (RemoveStereochemistry, tautomer
canonicalization, InChIKey14; computed only for valid candidates with the answer's formula), the number of valid
candidates and of candidates within 10 ppm of the answer's mass, the best ECFP4 Tanimoto to the answer.

    python scripts/probes/decoder_premise.py --sets authors,true,pred

Writes runs/probes/decoder_premise/<set>.parquet and runs/probes/decoder_premise.md.
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from casmi import paths
from casmi.metric import official as official_metric
from casmi.models.fingerprint import unpack_fingerprints

PAD, SOS, EOS = 0, 1, 2
D, HEADS, LAYERS, FF = 512, 8, 6, 2048
SRC_LEN, TRG_LEN = 104, 130


def positional_encoding(length):
    """MolForge's matrix as written there: sin for even i, cos for odd i, both with exponent 2i / d."""
    pos = torch.arange(length, dtype=torch.float64)[:, None]
    i = torch.arange(D, dtype=torch.float64)[None, :]
    angle = pos / (10000 ** (2 * i / D))
    return torch.where(i.long() % 2 == 0, torch.sin(angle), torch.cos(angle)).float()[None]


class LayerNormalization(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.LayerNorm([D], eps=1e-6)

    def forward(self, x):
        return self.layer(x)


class MultiheadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_q, self.w_k, self.w_v, self.w_0 = nn.Linear(D, D), nn.Linear(D, D), nn.Linear(D, D), nn.Linear(D, D)

    def forward(self, q, k, v, mask):
        b = q.shape[0]
        q = self.w_q(q).view(b, -1, HEADS, D // HEADS).transpose(1, 2)
        k = self.w_k(k).view(b, -1, HEADS, D // HEADS).transpose(1, 2)
        v = self.w_v(v).view(b, -1, HEADS, D // HEADS).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1) / math.sqrt(D // HEADS)).masked_fill(mask.unsqueeze(1) == 0, -1e9)
        return self.w_0((torch.softmax(scores, dim=-1) @ v).transpose(1, 2).contiguous().view(b, -1, D))


class FeedFowardLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_1, self.linear_2 = nn.Linear(D, FF), nn.Linear(FF, D)

    def forward(self, x):
        return self.linear_2(torch.relu(self.linear_1(x)))


class EncoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_norm_1, self.multihead_attention = LayerNormalization(), MultiheadAttention()
        self.layer_norm_2, self.feed_forward = LayerNormalization(), FeedFowardLayer()

    def forward(self, x, mask):
        h = self.layer_norm_1(x)
        x = x + self.multihead_attention(h, h, h, mask)
        return x + self.feed_forward(self.layer_norm_2(x))


class DecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_norm_1, self.masked_multihead_attention = LayerNormalization(), MultiheadAttention()
        self.layer_norm_2, self.multihead_attention = LayerNormalization(), MultiheadAttention()
        self.layer_norm_3, self.feed_forward = LayerNormalization(), FeedFowardLayer()

    def forward(self, x, memory, e_mask, d_mask):
        h = self.layer_norm_1(x)
        x = x + self.masked_multihead_attention(h, h, h, d_mask)
        x = x + self.multihead_attention(self.layer_norm_2(x), memory, memory, e_mask)
        return x + self.feed_forward(self.layer_norm_3(x))


class Stack(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layers = nn.ModuleList([layer() for _ in range(LAYERS)])
        self.layer_norm = LayerNormalization()


class MolForge(nn.Module):
    def __init__(self, src_vocab, trg_vocab):
        super().__init__()
        self.src_embedding, self.trg_embedding = nn.Embedding(src_vocab, D), nn.Embedding(trg_vocab, D)
        self.encoder, self.decoder = Stack(EncoderLayer), Stack(DecoderLayer)
        self.output_linear = nn.Linear(D, trg_vocab)
        self.register_buffer("pe_src", positional_encoding(SRC_LEN), persistent=False)
        self.register_buffer("pe_trg", positional_encoding(TRG_LEN), persistent=False)

    def encode(self, src):
        mask = (src != PAD).unsqueeze(1)
        x = self.src_embedding(src) * math.sqrt(D) + self.pe_src[:, :src.shape[1]]
        for layer in self.encoder.layers:
            x = layer(x, mask)
        return self.encoder.layer_norm(x), mask

    def next_logp(self, trg, memory, e_mask):
        """Log-probabilities of the token after each prefix (prefixes hold no padding before their end)."""
        t = trg.shape[1]
        d_mask = torch.tril(torch.ones(1, t, t, dtype=torch.bool, device=trg.device))
        x = self.trg_embedding(trg) * math.sqrt(D) + self.pe_trg[:, :t]
        for layer in self.decoder.layers:
            x = layer(x, memory, e_mask, d_mask)
        return torch.log_softmax(self.output_linear(self.decoder.layer_norm(x[:, -1])), dim=-1)


@torch.no_grad()
def beam_search(model, src, beam):
    q, device = src.shape[0], src.device
    memory, e_mask = model.encode(src)
    memory, e_mask = memory.repeat_interleave(beam, dim=0), e_mask.repeat_interleave(beam, dim=0)
    seqs = torch.full((q * beam, 1), SOS, dtype=torch.long, device=device)
    scores = torch.full((q, beam), -math.inf, device=device)
    scores[:, 0] = 0.0
    done = torch.zeros(q * beam, dtype=torch.bool, device=device)
    for _ in range(TRG_LEN - 1):
        logp = model.next_logp(seqs, memory, e_mask)
        carry = torch.full_like(logp, -math.inf)
        carry[:, PAD] = 0.0
        logp = torch.where(done[:, None], carry, logp)
        v = logp.shape[1]
        top, idx = (scores.reshape(-1, 1) + logp).view(q, beam * v).topk(beam, dim=1)
        rows = (torch.arange(q, device=device)[:, None] * beam + idx // v).view(-1)
        token = (idx % v).view(-1, 1)
        seqs = torch.cat([seqs[rows], token], dim=1)
        done = done[rows] | (token.view(-1) == EOS) | (token.view(-1) == PAD)
        scores = top
        if bool(done.all()):
            break
    return seqs.view(q, beam, -1).cpu().numpy(), scores.cpu().numpy()


def read_vocab(path):
    return [line.split("\t")[0] for line in Path(path).read_text(encoding="utf-8").splitlines()]


def ecfp4_bits(mol):
    from rdkit.Chem import rdFingerprintGenerator
    return set(rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(mol).GetOnBits())


def evaluate(smiles_lists, answers, ppm=10.0):
    """Per query: first rank with the answer's official identity, valid / mass-matching counts, best Tanimoto."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.Descriptors import ExactMolWt
    RDLogger.DisableLog("rdApp.*")
    rows = []
    for cands, ans in zip(smiles_lists, answers):
        amol = Chem.MolFromSmiles(ans["smiles"])
        aformula, amass, abits = rdMolDescriptors.CalcMolFormula(amol), ExactMolWt(amol), ecfp4_bits(amol)
        hit, n_valid, n_mass, best_t, seen = 0, 0, 0, 0.0, set()
        for rank, smi in enumerate(cands, 1):
            mol = Chem.MolFromSmiles(smi) if smi else None
            if mol is None:
                continue
            n_valid += 1
            n_mass += abs(ExactMolWt(mol) - amass) / amass * 1e6 <= ppm
            bits = ecfp4_bits(mol)
            best_t = max(best_t, len(bits & abits) / max(len(bits | abits), 1))
            if not hit and rdMolDescriptors.CalcMolFormula(mol) == aformula and smi not in seen:
                seen.add(smi)
                if official_metric.canonicalize_smiles_to_ik14(smi) == ans["key"]:
                    hit = rank
        rows.append({"hit_rank": hit, "n_valid": n_valid, "n_mass": n_mass, "best_tanimoto": best_t})
    return pd.DataFrame(rows)


def load_sets(args, names):
    sets = {}
    if "authors" in names:
        lines = (Path(args.molforge) / "data" / "fingerprints" / "ECFP4.smiles.test").read_text().splitlines()[:args.n_authors]
        smiles = ["".join(t.split()) for t in (line.split("\t")[0] for line in lines)]
        bits = [[int(b) for b in line.split("\t")[1].split()] for line in lines]
        keys = [official_metric.canonicalize_smiles_to_ik14(s) for s in smiles]
        sets["authors"] = (bits, [{"smiles": s, "key": k} for s, k in zip(smiles, keys)], pd.DataFrame({"qidx": np.arange(len(lines)), "w_B_all": 1.0}))
    mixes = [float(n[3:]) for n in names if n.startswith("mix")]
    if {"true", "pred"} & set(names) or mixes:
        run = Path(args.pubchem_run)
        queries = pd.read_parquet(run / "queries.parquet", columns=["qidx", "answer_pool_id"])
        queries["row"] = np.arange(len(queries))
        sample = pd.read_parquet(args.sample, columns=["qidx", "w_B_all"]).merge(queries, on="qidx")
        pool = pd.read_parquet(Path(args.pool) / "pool.parquet", columns=["official_key", "output_smiles"])
        ids = sample.answer_pool_id.to_numpy(np.int64)
        answers = [{"smiles": s, "key": k} for s, k in zip(pool.output_smiles.to_numpy()[ids], pool.official_key.to_numpy()[ids])]
        if "true" in names:
            truth = unpack_fingerprints(np.load(Path(args.pool) / "ecfp4_2048.npy", mmap_mode="r")[ids],
                                        np.load(Path(args.pool) / "maccs167.npy", mmap_mode="r")[ids])[:, :2048]
            sets["true"] = ([np.flatnonzero(r).tolist() for r in truth], answers, sample)
        if "pred" in names or mixes:
            logits = np.load(run / "logits.npy", mmap_mode="r")
            prob = 1.0 / (1.0 + np.exp(-np.asarray(logits[sample.row.to_numpy()], np.float64)[:, :2048]))
            if "pred" in names:
                sets["pred"] = ([np.flatnonzero(r > args.threshold).tolist() for r in prob], answers, sample)
            if mixes:
                true = unpack_fingerprints(np.load(Path(args.pool) / "ecfp4_2048.npy", mmap_mode="r")[ids],
                                           np.load(Path(args.pool) / "maccs167.npy", mmap_mode="r")[ids])[:, :2048].astype(bool)
                pred = prob > args.threshold
                for a in mixes:
                    u = np.random.default_rng(0).random(true.shape)
                    bits = (true & pred) | (true & ~pred & (u < a)) | (pred & ~true & (u >= a))
                    sets[f"mix{a:g}"] = ([np.flatnonzero(r).tolist() for r in bits], answers, sample.assign(
                        tanimoto=(bits & true).sum(1) / np.maximum((bits | true).sum(1), 1)))
    return sets


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sets", default="authors,true,pred")
    parser.add_argument("--molforge", default="/root/ext/molforge_src")
    parser.add_argument("--checkpoint", default="/root/ext/molforge_ckpt/ECFP4_smiles_checkpoint.pth")
    parser.add_argument("--pubchem-run", default="runs/pcx_20261011T154602Z")
    parser.add_argument("--pool", default="artifacts/pool/5af2c82e445b5e69")
    parser.add_argument("--sample", default="runs/probes/product_search/queries.parquet")
    parser.add_argument("--threshold", type=float, default=0.170)
    parser.add_argument("--beam", type=int, default=100)
    parser.add_argument("--authors-beam", type=int, default=10)
    parser.add_argument("--n-authors", type=int, default=300)
    parser.add_argument("--batch", type=int, default=8, help="queries per beam-search batch")
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.35, help="cap on this process's share of GPU memory "
                        "(it shares the GPU with other jobs)")
    args = parser.parse_args()
    official_metric.install_dependencies()
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    src_vocab = read_vocab(Path(args.molforge) / "data" / "sp" / "ECFP4_vocab_sp.vocab")
    trg_vocab = read_vocab(Path(args.molforge) / "data" / "sp" / "smiles_vocab_sp.vocab")
    src_id = {piece: i for i, piece in enumerate(src_vocab)}
    model = MolForge(len(src_vocab), len(trg_vocab))
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model_state_dict"]
    missing, unexpected = model.load_state_dict({k.replace("module.", ""): v for k, v in state.items()}, strict=False)
    if missing or unexpected:
        raise SystemExit(f"checkpoint mismatch: missing {missing[:5]}, unexpected {unexpected[:5]}")
    model.eval().to(device)

    def source(bits):
        ids = [src_id.get(f"▁{b}", 3) for b in sorted(bits)][:SRC_LEN - 1] + [EOS]
        return ids + [PAD] * (SRC_LEN - len(ids))

    def detok(seq):
        out = []
        for tok in seq[1:]:
            if tok in (EOS, PAD):
                break
            out.append(trg_vocab[tok].replace("▁", ""))
        return "".join(out)

    out_dir = paths.repo_root() / "runs" / "probes" / "decoder_premise"
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [s for s in args.sets.split(",") if s]
    lines = ["# A2' premise: MolForge (off the shelf) decoding fingerprints of the truly new class-3 answers", "",
             f"Checkpoint `{args.checkpoint}`; beam {args.beam} (authors' set: {args.authors_beam}); M2 threshold {args.threshold}.", "",
             "| set | n | mean on-bits | top 1 | top 10 | top 100 (beam) | top 1 dm | top 10 dm | top beam dm | valid per query | within 10 ppm per query | best Tanimoto (mean) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, (bits, answers, frame) in load_sets(args, names).items():
        beam = args.authors_beam if name == "authors" else args.beam
        start, smiles_lists = time.time(), []
        for i in range(0, len(bits), args.batch):
            src = torch.tensor([source(b) for b in bits[i:i + args.batch]], dtype=torch.long, device=device)
            seqs, _ = beam_search(model, src, beam)
            smiles_lists += [[detok(s) for s in q] for q in seqs]
        res = evaluate(smiles_lists, answers)
        res.insert(0, "qidx", frame.qidx.to_numpy())
        res["w"] = frame.w_B_all.to_numpy(np.float64)
        res["n_bits"] = [len(b) for b in bits]
        if "tanimoto" in frame:
            res["input_tanimoto"] = frame.tanimoto.to_numpy()
        res["candidates"] = smiles_lists
        res.to_parquet(out_dir / f"{name}.parquet", index=False)
        w = res.w.to_numpy()
        cells = []
        for k in (1, 10, beam):
            x = ((res.hit_rank > 0) & (res.hit_rank <= k)).to_numpy(float)
            cells.append((x.mean(), (w * x).sum() / w.sum()))
        lines.append(f"| {name} | {len(res)} | {res.n_bits.mean():.1f} | " + " | ".join(f"{c[0]:.3f}" for c in cells) + " | "
                     + " | ".join(f"{c[1]:.3f}" for c in cells) + f" | {res.n_valid.mean():.1f} | {res.n_mass.mean():.1f} | {res.best_tanimoto.mean():.3f} |")
        if "input_tanimoto" in res:
            lines[-1] += f" input Tanimoto {res.input_tanimoto.mean():.3f}"
        print(lines[-1], f"({time.time() - start:.0f} s)", flush=True)
    lines += ["", "Hits: the answer's official identity among the beam's candidates (rank = beam order). dm = density-weighted (w_B_all); "
              "the authors' set has unit weights. Registered gate: pred, top 100 >= 3% (raw)."]
    (paths.repo_root() / "runs" / "probes" / "decoder_premise.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
