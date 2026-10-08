"""Independent fold workers, one process per visible GPU (one A40 -> sequential folds).

The parent schedules processes, never data-parallel replicas. CUDA visibility is set
before each child imports torch; shared peak/candidate caches are opened read-only.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback


def _json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _gpu_slots(cfg):
    import torch
    count = torch.cuda.device_count()
    requested = int(cfg.get("parallel_folds", 2))
    if requested < 1:
        raise ValueError("parallel_folds must be positive")
    if count == 0:
        if cfg.get("require_gpu", True):
            raise RuntimeError("No CUDA device visible; set require_gpu=False for CPU debugging")
        return [None]
    # Preserve an upstream restriction including numeric, GPU-UUID and MIG tokens.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    tokens = [item.strip() for item in visible.split(",")] if visible is not None else [str(i) for i in range(count)]
    if len(tokens) < count or any(not item for item in tokens[:count]):
        raise ValueError("CUDA visibility and torch device count disagree")
    return tokens[:min(requested, count, 2)]


def _tail(worker):
    path = Path(worker["log_path"])
    if not path.is_file():
        return
    with path.open("rb") as handle:
        handle.seek(worker.get("log_offset", 0))
        data = handle.read(65536)
        worker["log_offset"] = handle.tell()
    if data:
        print(data.decode("utf-8", errors="replace"), end="", flush=True)


def run_training_jobs(jobs, cfg, out, deadline_monotonic):
    """Run at most two independent folds and return one status per requested job.

    deadline_monotonic already excludes the parent's evaluation/package reserve.
    A healthy child is never killed at this soft deadline: train_model pauses at
    a completed epoch. Failed workers are recorded for root-level partial output
    packaging; this function does not silently retry failures on another device.
    """
    out = Path(out)
    work = out / "training_jobs"
    work.mkdir(parents=True, exist_ok=True)
    jobs = [dict(job) for job in jobs]
    fold_ids = [int(job["fold_id"]) for job in jobs]
    if len(fold_ids) != len(set(fold_ids)) or not set(fold_ids) <= set(range(5)):
        raise ValueError("Training jobs need distinct five-fold IDs")
    if not jobs:
        _json(work / "summary.json", {"jobs": [], "workers": 0})
        return []
    slots = _gpu_slots(cfg)
    threads = int(cfg.get("worker_cpu_threads", 2))
    if threads < 1:
        raise ValueError("worker_cpu_threads must be positive")
    package_parent = str(Path(__file__).resolve().parents[2])
    queue, active, finished = list(jobs), {}, {}
    log_handles = []
    deadline_warned = False
    print(f"Fold workers: {len(slots)}; CUDA slots={slots}; CPU threads/worker={threads}", flush=True)
    try:
        while queue or active:
            remaining = float(deadline_monotonic) - time.monotonic()
            if remaining <= 0 and active and not deadline_warned:
                print("Training soft deadline reached; waiting for safe epoch-boundary checkpoints.", flush=True)
                deadline_warned = True
            for slot in slots:
                if slot in active or not queue:
                    continue
                remaining = float(deadline_monotonic) - time.monotonic()
                if remaining < float(cfg.get("minimum_new_job_minutes", 15)) * 60:
                    for job in queue:
                        fold_id = int(job["fold_id"])
                        status = {"fold_id": fold_id, "status": "not_started_budget", "completed": False}
                        finished[fold_id] = status
                    queue.clear()
                    break
                job = queue.pop(0)
                fold_id = int(job["fold_id"])
                folder = Path(job["folder"])
                folder.mkdir(parents=True, exist_ok=True)
                job_cfg = dict(job["cfg"])
                max_hours = min(float(cfg.get("max_fold_train_hours", 4.0)), remaining / 3600)
                job_cfg.update(fold_id=fold_id, max_train_hours=max_hours,
                               training_time_budget_seconds=max_hours * 3600)
                if (folder / "last_model.pt").is_file():
                    job_cfg["resume_checkpoint"] = str(folder / "last_model.pt")
                job.update(cfg=job_cfg, worker_cpu_threads=threads, visible_cuda_device=slot)
                job_path = work / f"fold_{fold_id}.json"
                _json(job_path, job)
                status_path = folder / "worker_status.json"
                _json(status_path, {"fold_id": fold_id, "status": "starting", "completed": False,
                                    "experiment_signature": job_cfg.get("experiment_signature")})
                log_path = folder / "worker.log"
                log_file = log_path.open("ab", buffering=0)
                log_handles.append(log_file)
                environment = os.environ.copy()
                environment.update(CUDA_VISIBLE_DEVICES="" if slot is None else str(slot),
                                   OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
                                   OPENBLAS_NUM_THREADS=str(threads), NUMEXPR_NUM_THREADS=str(threads),
                                   PYTHONUNBUFFERED="1")
                environment["PYTHONPATH"] = package_parent + (os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else "")
                command = [sys.executable, "-m", __name__, "--job", str(job_path)]
                offset = log_path.stat().st_size
                process = subprocess.Popen(command, env=environment, stdout=log_file, stderr=subprocess.STDOUT)
                active[slot] = {"process": process, "fold_id": fold_id, "status_path": status_path,
                                "log_path": log_path, "log_offset": offset,
                                "signature": job_cfg.get("experiment_signature")}
                print(f"Launch fold {fold_id} on CUDA slot {slot}; log={log_path}", flush=True)
            for slot, worker in list(active.items()):
                _tail(worker)
                returncode = worker["process"].poll()
                if returncode is None:
                    continue
                _tail(worker)
                status = _read_json(worker["status_path"])
                if status.get("experiment_signature") != worker["signature"] or int(status.get("fold_id", -1)) != worker["fold_id"]:
                    status = {"fold_id": worker["fold_id"], "status": "failed", "completed": False,
                              "error": "Worker status lineage mismatch"}
                if returncode != 0 or status.get("status") not in {"completed", "partial"}:
                    status.update(status="failed", completed=False, returncode=returncode)
                status["log_path"] = str(worker["log_path"])
                finished[worker["fold_id"]] = status
                print(f"Fold {worker['fold_id']} worker: {status['status']}", flush=True)
                del active[slot]
            _json(work / "summary.json", {"workers": len(slots), "completed_jobs": list(finished.values()),
                                          "running_folds": [v["fold_id"] for v in active.values()],
                                          "queued_folds": [int(j["fold_id"]) for j in queue]})
            if active:
                time.sleep(min(5.0, max(0.2, float(cfg.get("worker_poll_seconds", 2.0)))))
        result = [finished[fold_id] for fold_id in fold_ids]
        _json(work / "summary.json", {"workers": len(slots), "jobs": result})
        return result
    except BaseException:
        # Explicit notebook interruption or a parent failure must not leave GPU
        # workers competing with a subsequent run. This is distinct from the soft
        # deadline, which always lets healthy workers reach an epoch boundary.
        for worker in active.values():
            process = worker["process"]
            if process.poll() is None:
                process.terminate()
        for worker in active.values():
            process = worker["process"]
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
            try:
                _json(worker["status_path"], {"fold_id": worker["fold_id"],
                      "experiment_signature": worker["signature"],
                      "status": "interrupted", "completed": False,
                      "note": "Parent stopped worker; last atomic completed-epoch checkpoint is retained. Replay unfinished epoch on resume."})
            except Exception:
                pass
        raise
    finally:
        for handle in log_handles:
            handle.close()


def _monitor_callback(cache_dir, assets_dir, folder, cfg, rows, catalog, packed):
    import pandas as pd
    from ..retrieval.candidates import CandidateIndex, observations_only, rank_queries
    from ..evaluation.metrics import evaluate_predictions
    from ..models.inference import predict_fingerprints

    count = int(cfg.get("monitor_molecules", 1024))
    if count <= 0:
        return None
    held = rows.loc[rows["split"].eq("cv") & rows["fold"].eq(int(cfg["fold_id"]))]
    identities = held[["molecule_id", "official_key"]].drop_duplicates()
    if identities.molecule_id.duplicated().any() or identities.official_key.duplicated().any():
        raise AssertionError("Monitor sample must contain one query per identity")
    seed = int(cfg.get("monitor_seed", 20261006))
    identities = identities.assign(sample_order=identities.official_key.astype(str).map(
        lambda key: hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()))
    identities = identities.sort_values(["sample_order", "molecule_id"]).head(count)
    if identities.empty:
        raise ValueError("Held-out monitor sample is empty")
    selected = identities.molecule_id.astype(str).tolist()
    monitor_dir = Path(folder) / "monitor"
    monitor_dir.mkdir(parents=True, exist_ok=True)
    identities.to_csv(monitor_dir / "query_manifest.csv", index=False)
    monitor_cfg = dict(cfg)
    monitor_cfg.update(prediction_dir=str(monitor_dir / "_scratch"), prediction_name="current_monitor")
    index = CandidateIndex(catalog, packed, monitor_cfg)
    history_path = monitor_dir / "curve.csv"
    records = pd.read_csv(history_path).to_dict("records") if history_path.is_file() else []
    mass_metric = None

    def callback(model, epoch):
        nonlocal records, mass_metric
        if monitor_cfg.get("candidate_score_mode") == "fingerprint_mass":
            monitor_cfg["candidate_mass_weight"] = float(model.mass_weight().detach().cpu())
        selected_rows, predictions = predict_fingerprints(
            model, cache_dir, monitor_cfg, fold_id=int(cfg["fold_id"]), molecule_ids=selected)
        observations = observations_only(selected_rows)
        ranking = rank_queries(observations, predictions, index, monitor_cfg, method="fingerprint")
        summary, _ = evaluate_predictions(ranking, selected_rows, index, run_official=False)
        if mass_metric is None:
            mass_ranking = rank_queries(observations, None, index, monitor_cfg, method="mass")
            mass_metric, _ = evaluate_predictions(mass_ranking, selected_rows, index, run_official=False)
            _json(monitor_dir / "mass_metrics.json", mass_metric)
        record = {"epoch": int(epoch), "fold_id": int(cfg["fold_id"]), **summary,
                  "mass_mrr_at_25": mass_metric["mrr_at_25"],
                  "delta_vs_mass": summary["mrr_at_25"] - mass_metric["mrr_at_25"],
                  "checkpoint_selection": False, "scope": "fixed_heldout_monitor_subset_not_full_OOF"}
        records = [r for r in records if int(r["epoch"]) != int(epoch)] + [record]
        records.sort(key=lambda r: int(r["epoch"]))
        pd.DataFrame(records).to_csv(history_path, index=False)
        _json(monitor_dir / f"epoch_{int(epoch):03d}.json", record)
        print(f"Fold {cfg['fold_id']} monitor epoch {epoch}: n={len(selected)} MRR@25={summary['mrr_at_25']:.6f}; "
              f"mass={mass_metric['mrr_at_25']:.6f}; monitoring only", flush=True)
        del predictions, selected_rows, ranking
        return {"monitor_n": len(selected), "monitor_mrr_at_25": summary["mrr_at_25"],
                "monitor_mass_mrr_at_25": mass_metric["mrr_at_25"],
                "monitor_candidate_pool_recall": summary["candidate_pool_recall"],
                **{"monitor_"+key: summary[key] for key in ["recall_at_1", "recall_at_5", "recall_at_10", "recall_at_25"]}}
    return callback


def _worker(job_path):
    job = _read_json(job_path)
    folder, cfg = Path(job["folder"]), dict(job["cfg"])
    status_path = folder / "worker_status.json"
    common = {"fold_id": int(job["fold_id"]), "experiment_signature": cfg.get("experiment_signature"),
              "visible_cuda_device": job.get("visible_cuda_device")}
    started = time.monotonic()
    try:
        import numpy as np
        import pandas as pd
        import torch
        from .trainer import train_model

        torch.set_num_threads(int(job.get("worker_cpu_threads", 2)))
        torch.set_num_interop_threads(1)
        if cfg.get("require_gpu", True) and torch.cuda.device_count() != 1:
            raise RuntimeError("A fold worker must see exactly one CUDA device")
        assets = Path(job["assets_dir"])
        catalog = pd.read_parquet(assets / "candidate_catalog.parquet")
        manifest = _read_json(assets / "candidate_manifest.json")
        packed = np.load(assets / "candidate_cache" / manifest["cache_key"] / "fingerprints_packed.npy", mmap_mode="r")
        targets = {str(row.smiles): np.asarray(packed[int(row.Index)]) for row in catalog.itertuples()}
        rows = pd.read_parquet(Path(job["cache_dir"]) / "rows.parquet")
        callback = _monitor_callback(job["cache_dir"], assets, folder, cfg, rows, catalog, packed)
        _json(status_path, {**common, "status": "running", "completed": False})
        train_model(job["cache_dir"], targets, cfg, folder, epoch_eval_callback=callback)
        training = _read_json(folder / "training_summary.json")
        completed = bool(training.get("completed"))
        if completed and (int(training.get("completed_epochs", -1)) != int(cfg["epochs"]) or
                          not (folder / "final_model.pt").is_file()):
            raise AssertionError("Worker completion lacks a full fixed-epoch checkpoint")
        result = {**common, "status": "completed" if completed else "partial", "completed": completed,
                  "completed_epochs": int(training.get("completed_epochs", 0)),
                  "requested_epochs": int(cfg["epochs"]), "seconds": time.monotonic() - started}
        _json(status_path, result)
        return 0
    except Exception as exc:
        traceback.print_exc()
        _json(status_path, {**common, "status": "failed", "completed": False,
                           "error": f"{type(exc).__name__}: {exc}", "seconds": time.monotonic() - started})
        return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    arguments = parser.parse_args()
    raise SystemExit(_worker(arguments.job))
