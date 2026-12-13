"""Rechecker: run p2n_ext_pair.run(dry=True) (ebb86b53...) unchanged, with only its module global OUT redirected to the rechecker's
directory (dry writes <OUT>/dry/pair.json; the formal path - marker, registration - is never reached). Run from /root/Enveda-CASMI-2026."""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P2N_CODE = HERE.parent
sys.path.insert(0, str(P2N_CODE))
WANT = "ebb86b53ad9a7cb0e1a8bf0bc1f1192fe48f5ac45217f8bf48867145eb00f7c6"
got = hashlib.sha256((P2N_CODE / "p2n_ext_pair.py").read_bytes()).hexdigest()
if got != WANT:
    raise SystemExit(f"p2n_ext_pair.py is {got}, not {WANT}")
import p2n_ext_pair as EP  # noqa: E402

EP.OUT = Path("/root/Enveda-CASMI-2026/runs/probes/xenc/p2n/recheck_rerun/ext_pair")
rc = EP.run(True)
print("rc", rc)
sys.exit(rc)
