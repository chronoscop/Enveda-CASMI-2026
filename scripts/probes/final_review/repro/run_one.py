"""FINAL-REVIEW repro check: one v3.run on a molecule subset with the candidate dump, using whatever casmi is first on PYTHONPATH."""
import json
import sys
import time
from pathlib import Path


def main():
    import casmi
    from casmi.submission import v3
    bundle, data_dir, mol_file, threads, out = sys.argv[1:6]
    out = Path(out)
    if (out / "candidate_dump" / "candidates.parquet").is_file():
        print("done already", out)
        return
    mols = [ln.strip() for ln in Path(mol_file).read_text().splitlines() if ln.strip()]
    t0 = time.time()
    v3.run(bundle_dir=bundle, data_dir=data_dir, out_dir=str(out), work_dir=str(out) + "_work", top_k=25, threads=int(threads),
           molecules=mols, dump_candidates=True)
    (out / "run.json").write_text(json.dumps({"casmi": casmi.__file__, "threads": int(threads), "molecules": len(mols),
                                              "minutes": (time.time() - t0) / 60}))
    print("finished", out, round((time.time() - t0) / 60, 1), "min", flush=True)


if __name__ == "__main__":
    main()
