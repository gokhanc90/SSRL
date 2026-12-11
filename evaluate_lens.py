"""Per-sentence LENS (against the references, rescaled to 0-100) and reference-free LENS-SALSA of every output file.
Runs in its own environment (requirements-lens.txt) on a CUDA GPU.

  python evaluate_lens.py                             # outputs/**/*.txt and the classic systems -> scores/
  python evaluate_lens.py --dataset medeasi --outputs medeasi_outputs --scores medeasi_scores
Writes scores/<system>.lens.csv. Existing files are skipped.
"""
import argparse
import os

import pandas as pd

from ssrl.data import detokenize, load_test, systems_to_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="asset", choices=["asset", "medeasi"])
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--scores", default="scores")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    os.makedirs(args.scores, exist_ok=True)
    from lens import LENS, LENS_SALSA, download_model

    sources, refs = load_test(args.dataset)
    refs_per_source = [list(r) for r in zip(*refs)]
    lens = LENS(download_model("davidheineman/lens"), rescale=True)
    salsa = LENS_SALSA(download_model("davidheineman/lens-salsa"))
    for name, (preds, is_classic) in systems_to_score(args.outputs, args.dataset, sources).items():
        path = os.path.join(args.scores, f"{name}.lens.csv")
        if os.path.exists(path):
            continue
        assert len(preds) == len(sources), (name, len(preds))
        text = [detokenize(p) for p in preds] if is_classic else preds
        scores = lens.score(sources, text, refs_per_source, batch_size=args.batch_size, devices=[0])
        salsa_scores, _ = salsa.score(sources, text, batch_size=args.batch_size, devices=[0])
        df = pd.DataFrame({"lens": scores, "salsa": salsa_scores})
        df.to_csv(path, index=False)
        print(f"{name:40s} LENS={df.lens.mean():.2f} SALSA={df.salsa.mean():.2f}", flush=True)


if __name__ == "__main__":
    main()
