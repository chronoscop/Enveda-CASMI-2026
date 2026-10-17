#!/usr/bin/env python
"""Score SMILES with an open LLM for scripts/probes/llm_prior.py: logit(yes) - logit(no) of the first answer token after a
short question, prefill only (no generation, thinking off). Runs in the LLM venv (/root/ext/llm_venv: torch, transformers),
not in the project venv.

    /root/ext/llm_venv/bin/python scripts/probes/llm_prior_score.py --model /root/ext/llm/Qwen3-8B [--batch 64]

Reads runs/probes/llm_prior/smiles.parquet; writes scores.parquet (smiles, score, yes_no_mass) and scores.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT = ("Here is a molecule given as a SMILES string: {smiles}\n"
          "Is this a known natural product, that is, a compound that has been isolated from a plant, fungus, bacterium or "
          "marine organism? Answer with yes or no.")


def token_ids(tok, words):
    ids = set()
    for w in words:
        enc = tok.encode(w, add_special_tokens=False)
        if len(enc) == 1:
            ids.add(enc[0])
    return sorted(ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--dir", default=str(Path(__file__).resolve().parents[2] / "runs" / "probes" / "llm_prior"))
    args = parser.parse_args()
    d = Path(args.dir)
    smiles = pd.read_parquet(d / "smiles.parquet").smiles.tolist()
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda").eval()
    yes = token_ids(tok, ["yes", "Yes", "YES", " yes", " Yes"])
    no = token_ids(tok, ["no", "No", "NO", " no", " No"])
    texts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(smiles=s)}], tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False) for s in smiles]
    order = np.argsort([len(t) for t in texts])          # similar lengths per batch: less padding
    scores, mass = np.zeros(len(texts)), np.zeros(len(texts))
    start = time.time()
    with torch.inference_mode():
        for k in range(0, len(order), args.batch):
            idx = order[k:k + args.batch]
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
            logits = model(**enc, logits_to_keep=1).logits[:, -1, :].float()   # last position only: the full logits would take ~3 GB per batch
            lp = torch.log_softmax(logits, dim=-1)
            ly, ln = torch.logsumexp(lp[:, yes], dim=1), torch.logsumexp(lp[:, no], dim=1)
            scores[idx] = (ly - ln).cpu().numpy()
            mass[idx] = (torch.exp(ly) + torch.exp(ln)).cpu().numpy()
            if (k // args.batch) % 50 == 0:
                print(f"{k + len(idx):,}/{len(texts):,} SMILES; {time.time() - start:.0f} s", flush=True)
    pd.DataFrame({"smiles": smiles, "score": scores, "yes_no_mass": mass}).to_parquet(d / "scores.parquet", index=False)
    (d / "scores.json").write_text(json.dumps({"model": args.model, "prompt": PROMPT.replace("\n", " "), "yes_tokens": yes, "no_tokens": no,
                                               "yes_no_mass": float(mass.mean()), "seconds": time.time() - start}, indent=1))
    print(f"done: {len(texts):,} SMILES in {time.time() - start:.0f} s; mean yes/no mass {mass.mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
