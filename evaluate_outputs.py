"""Per-sentence MeaningBERT v2, NLI entailment and CoLA scores of every output file (GPU recommended).

  python evaluate_outputs.py                                  # outputs/**/*.txt and the classic systems -> scores/
  python evaluate_outputs.py --dataset medeasi --outputs medeasi_outputs --scores medeasi_scores
Writes scores/<system>.csv with one row per test source. SARI, length and edit operations are computed by analyze.py,
LENS and LENS-SALSA by evaluate_lens.py. Existing files are skipped.
"""
import argparse
import os

import numpy as np
import pandas as pd

from ssrl.data import detokenize, load_test, systems_to_score
from ssrl.metrics import cola_acceptability, nli_entailment
from ssrl.rewards import MeaningBERT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="asset", choices=["asset", "medeasi"])
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--scores", default="scores")
    args = ap.parse_args()
    os.makedirs(args.scores, exist_ok=True)

    sources, refs = load_test(args.dataset)
    ref_sets = {"mb": refs} if args.dataset == "medeasi" else {"mb_asset": refs, "mb_turk": load_test("turkcorpus")[1]}
    mb = MeaningBERT(batch_size=128)
    for name, (preds, is_classic) in systems_to_score(args.outputs, args.dataset, sources).items():
        path = os.path.join(args.scores, f"{name}.csv")
        if os.path.exists(path):
            continue
        assert len(preds) == len(sources), (name, len(preds))
        cols = {k: mb.max_over_references(preds, [list(r) for r in zip(*rs)]) for k, rs in ref_sets.items()}
        # the classic outputs are tokenised and lower-cased: detokenised (not recased) for NLI and CoLA
        text = [detokenize(p) for p in preds] if is_classic else preds
        cols["nli"] = nli_entailment(sources, text)
        cols["cola"] = cola_acceptability(text)
        pd.DataFrame(cols).to_csv(path, index=False)
        print(f"{name:40s} " + " ".join(f"{k}={np.nanmean(v):.3f}" for k, v in cols.items()), flush=True)


if __name__ == "__main__":
    main()
