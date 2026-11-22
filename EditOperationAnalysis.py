# -*- coding: utf-8 -*-
"""Edit-operation analysis of the system outputs (Section 5.3 of the paper).

Every output on the 359 test sources shared by ASSET and TurkCorpus is compared with its source sentence at the
word level (lower-cased words, punctuation ignored) and assigned to one edit type:
  copy           the words are identical to the words of the source,
  deletion-only  shorter than the source, and all of its words appear in the source in the same order,
  light-edit     at least 80% of its words are copied from the source in the same order,
  rewrite        all other outputs.
The script also reports
  * the share of outputs whose length is 60-90% of the source length, the window that receives the length bonus
    of the composite MeaningBERT reward,
  * the mean sentence-level SARI and MeaningBERT of each edit type,
  * a paired comparison of the deletion-only outputs with a length-matched truncation of the same source
    (the first words of the source up to the length of the output),
  * two controls built from the source alone: Identity (the source itself) and Truncate-80 (its first 80% of words),
  * MeaningBERT: the mean score of exact copies, the share of outputs at the 94.5 ceiling, and a check that a score
    of 100 occurs only for outputs that are identical to a reference.

Prerequisite: run Eval.py first. It writes results/<dataset>_metrics.csv and the per-sentence
results/<dataset>-<method>-meaningbert.csv files that are read here.

Usage:
    python EditOperationAnalysis.py              # -> results/EditAnalysis_Output/
Optional environment variables: RESULTS_DIR (input folder, default results/) and
EDIT_OUTPUT_DIR (output folder, default results/EditAnalysis_Output/).
"""
import difflib
import glob
import math
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
import sacrebleu
import easse
from easse.cli import get_orig_and_refs_sents, get_sys_sents
from easse.sari import corpus_sari
from easse.utils.preprocessing import normalize

ROOT = os.path.dirname(os.path.abspath(__file__))
SYSOUT_DIR = os.path.join(ROOT, "System_Output")
RESULTS_DIR = os.environ.get("RESULTS_DIR", os.path.join(ROOT, "results"))
OUT_DIR = os.environ.get("EDIT_OUTPUT_DIR", os.path.join(RESULTS_DIR, "EditAnalysis_Output"))
BASELINE_DIR = os.path.join(os.path.dirname(easse.__file__), "resources", "data", "system_outputs", "turkcorpus", "test")
BASELINES = ["Hybrid", "Dress", "Dress-Ls", "ACCESS"]
DATASETS = ["asset", "turkcorpus"]
PTB = {"-lrb-": "(", "-rrb-": ")", "-lsb-": "[", "-rsb-": "]", "-lcb-": "{", "-rcb-": "}", "``": '"', "''": '"'}
CATS = ["copy", "deletion-only", "light-edit", "rewrite", "empty"]
MB_CEILING = (94.50, 94.55)        # MeaningBERT v1 value for non-identical pairs (94.52-94.53 observed)


# ---------------------------------------------------------------- helpers
def toks(s):
    """Lower-cased word tokens that ignore tokenisation differences (PTB escapes, split contractions, punctuation)."""
    s = s.lower()
    for k, v in PTB.items():
        s = s.replace(k, v)
    s = re.sub(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", s)
    return re.findall(r"[a-z0-9]+", s)


def is_subseq(a, b):
    it = iter(b)
    return all(x in it for x in a)


def lcs(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def category(ts, to):
    if not to:
        return "empty"
    if to == ts:
        return "copy"
    if len(to) < len(ts) and is_subseq(to, ts):
        return "deletion-only"
    return "light-edit" if lcs(to, ts) / len(to) >= 0.8 else "rewrite"


def features(src_raw, out_raw):
    ts, to = toks(src_raw), toks(out_raw)
    return {"n_src": len(ts), "n_out": len(to), "cat": category(ts, to),
            "no_new_word": bool(to) and not (Counter(to) - Counter(ts)),
            "tok_ratio": len(to) / len(ts) if ts else np.nan,
            # the reward's own quantities (raw strings, whitespace words); meaningful only for raw (untokenised) text
            "char_sim": difflib.SequenceMatcher(None, out_raw, src_raw).ratio(),
            "word_ratio": len(out_raw.split()) / max(1, len(src_raw.split()))}


def lentrunc(src_raw, n_tok):
    """Shortest prefix (in whitespace words) of the raw source whose normalised token count reaches n_tok."""
    words = src_raw.split()
    for j in range(1, len(words) + 1):
        prefix = " ".join(words[:j])
        if len(toks(prefix)) >= max(1, n_tok):
            return prefix
    return " ".join(words)


def sent_sari(src, out, refs_i):
    return corpus_sari([src], [out], [[r] for r in refs_i])


def in_window(x):
    return (x >= 0.6) & (x <= 0.9)


def norm_words(s):
    return " ".join(toks(s))


# ---------------------------------------------------------------- self-tests (known answers)
assert toks("Doesn't it -LRB- yes -RRB- ``x''") == toks("does n't it ( yes ) \"x\"") == ["doesn", "t", "it", "yes", "x"]
assert is_subseq(["a", "c"], ["a", "b", "c"]) and not is_subseq(["c", "a"], ["a", "b", "c"])
assert lcs(list("abcd"), list("acd")) == 3 and lcs(list("bdcaba"), list("abcbdab")) == 4
_S = "The cat sat on the mat."
assert features(_S, "the cat sat on the mat")["cat"] == "copy"
assert features(_S, "The cat on the mat.")["cat"] == "deletion-only"
assert features(_S, "The dog sat on the mat.")["cat"] == "light-edit"
assert features(_S, "A feline rested.")["cat"] == "rewrite"
assert features("x y", "x y z")["cat"] not in ("deletion-only", "copy")
assert lentrunc(_S, 3) == "The cat sat" and lentrunc(_S, 0) == "The" and lentrunc(_S, 99) == _S
assert lentrunc("He didn't go (8:10) home.", 3) == "He didn't"
assert in_window(np.array([0.59, 0.6, 0.9, 0.91])).tolist() == [False, True, True, False]

# ---------------------------------------------------------------- data
MODELS = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(SYSOUT_DIR, "*.txt")))
assert MODELS, "no system outputs found in " + SYSOUT_DIR
SYSTEMS = MODELS + BASELINES
data = {ds: get_orig_and_refs_sents(f"{ds}_test", orig_sents_path=None, refs_sents_paths=None) for ds in DATASETS}
src = data["asset"][0]
assert len(src) == 359 and len(data["asset"][1]) == 10 and len(data["turkcorpus"][1]) == 8
outs = {m: get_sys_sents("asset_test", sys_sents_path=os.path.join(SYSOUT_DIR, f"{m}.txt")) for m in MODELS}
outs.update({b: get_sys_sents("asset_test", sys_sents_path=os.path.join(BASELINE_DIR, b)) for b in BASELINES})
controls = {"Identity": {ds: data[ds][0] for ds in DATASETS},
            "Truncate-80": {ds: [" ".join(s.split()[:max(1, math.ceil(0.8 * len(s.split())))]) for s in src]
                            for ds in DATASETS}}
assert all(len(v) == 359 for v in outs.values())


def per_sentence_mb(ds, name):
    p = os.path.join(RESULTS_DIR, f"{ds}-{name}-meaningbert.csv")
    if not os.path.exists(p):
        return np.full(359, np.nan)
    v = pd.read_csv(p, header=None)[0].to_numpy()
    assert len(v) == 359, p
    return v


# ---------------------------------------------------------------- per-output table
rows = []
for name in SYSTEMS:
    mb = {ds: per_sentence_mb(ds, name) for ds in DATASETS}
    for i, out in enumerate(outs[name]):
        r = {"system": name, "i": i, **features(src[i], out)}
        if name in BASELINES:                          # tokenised text: raw-string quantities are not meaningful
            r["char_sim"] = r["word_ratio"] = np.nan
        for ds in DATASETS:
            refs_i = [ref[i] for ref in data[ds][1]]
            r[f"sari_{ds}"] = sent_sari(data[ds][0][i], out, refs_i)
            r[f"mb_{ds}"] = mb[ds][i]
            r[f"ref_identical_{ds}"] = any(norm_words(out) == norm_words(x) for x in refs_i)
        if r["cat"] == "deletion-only" and name in MODELS:
            trunc = lentrunc(src[i], r["n_out"])
            for ds in DATASETS:
                r[f"sari_trunc_{ds}"] = sent_sari(data[ds][0][i], trunc, [ref[i] for ref in data[ds][1]])
        rows.append(r)
df = pd.DataFrame(rows)
ref_rows = []
for ds in DATASETS:
    for k, ref in enumerate(data[ds][1]):
        for i, out in enumerate(ref):
            ref_rows.append({"system": f"{ds}-references", "ref": k, "i": i, **features(src[i], out)})
rdf = pd.DataFrame(ref_rows)
have_mb = df[[f"mb_{ds}" for ds in DATASETS]].notna().all().all()
if not have_mb:
    print("WARNING: per-sentence MeaningBERT files not found in %s; run Eval.py first. "
          "MeaningBERT columns are left empty." % RESULTS_DIR)

# ---------------------------------------------------------------- checks
for name in SYSTEMS:                                   # every 13a-identical pair is also a copy here
    ex = np.mean([normalize(s, True, "13a") == normalize(o, True, "13a") for s, o in zip(src, outs[name])])
    assert (df[df.system == name].cat == "copy").mean() >= ex - 1e-12, name
for name in SYSTEMS:                                   # independent recount of deletion-only outputs (difflib)
    n2 = sum(bool(b) and len(b) < len(a) and
             {t for t, *_ in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()} <= {"equal", "delete"}
             for a, b in zip(map(toks, src), map(toks, outs[name])))
    n1 = int((df[df.system == name].cat == "deletion-only").sum())
    assert n2 <= n1 and n1 - n2 <= 2, (name, n1, n2)   # difflib aligns greedily and may miss a valid alignment
checked = 0
for ds in DATASETS:
    p = os.path.join(RESULTS_DIR, f"{ds}_metrics.csv")
    if not os.path.exists(p):
        continue
    pub = pd.read_csv(p).set_index("Method")
    for name in SYSTEMS:
        if name not in pub.index:
            continue
        assert abs(corpus_sari(data[ds][0], outs[name], data[ds][1]) - pub.loc[name, "SARI"]) < 0.006, (ds, name)
        assert abs(sacrebleu.corpus_bleu(outs[name], data[ds][1]).score - pub.loc[name, "BLEU"]) < 0.006, (ds, name)
        if have_mb:
            assert abs(df.loc[df.system == name, f"mb_{ds}"].mean() - pub.loc[name, "MeaningBERT"]) < 1e-3, (ds, name)
        checked += 1
print("checks passed (self-tests, copy and deletion-only recounts, %d rows against the metric tables)" % checked)

# ---------------------------------------------------------------- tables
os.makedirs(OUT_DIR, exist_ok=True)
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)


def edit_shares(g):
    return {**{f"{c}%": 100 * (g.cat == c).mean() for c in CATS},
            "no-new-word%": 100 * g.no_new_word.mean(),
            "window%": 100 * in_window(g.tok_ratio).mean(),
            "n": len(g)}


A = pd.DataFrame([{"system": s, **edit_shares(df[df.system == s])} for s in SYSTEMS] +
                 [{"system": s, **edit_shares(rdf[rdf.system == s])} for s in rdf.system.unique()]).set_index("system")
A.to_csv(os.path.join(OUT_DIR, "edit_types.csv"))
print("\n=== A. Edit types on the ASSET sources (% of outputs); window = length 60-90% of the source ===")
print(A.round(1).to_string())

B = []
for m in MODELS:
    d = df[(df.system == m) & (df.cat == "deletion-only")]
    B.append({"system": m, "n": len(d), "in_window_words%": 100 * in_window(d.word_ratio).mean(),
              "median_word_ratio": d.word_ratio.median(), "median_char_sim": d.char_sim.median()})
B = pd.DataFrame(B).set_index("system")
B.to_csv(os.path.join(OUT_DIR, "deletion_only_reward_quantities.csv"))
print("\n=== B. Deletion-only outputs and the quantities of the reward (length bonus window, copy threshold 0.95) ===")
print(B.round(3).to_string())

C = df.groupby(["system", "cat"]).agg(n=("i", "size"), sari_asset=("sari_asset", "mean"),
                                      sari_turkcorpus=("sari_turkcorpus", "mean"), mb_asset=("mb_asset", "mean"),
                                      mb_turkcorpus=("mb_turkcorpus", "mean"))
C.to_csv(os.path.join(OUT_DIR, "scores_by_edit_type.csv"))
print("\n=== C. Mean sentence-level SARI and MeaningBERT by edit type ===")
print(C.round(2).to_string())

D = []
for m in MODELS:
    d = df[(df.system == m) & (df.cat == "deletion-only")]
    for ds in DATASETS:
        diff = d[f"sari_{ds}"] - d[f"sari_trunc_{ds}"]
        D.append({"system": m, "dataset": ds, "n": len(d), "model_sari": d[f"sari_{ds}"].mean(),
                  "truncation_sari": d[f"sari_trunc_{ds}"].mean(), "mean_difference": diff.mean(),
                  "model_better%": 100 * (diff > 0).mean()})
D = pd.DataFrame(D)
D.to_csv(os.path.join(OUT_DIR, "deletion_only_vs_truncation.csv"), index=False)
print("\n=== D. Deletion-only outputs vs a length-matched truncation of the same source (paired, sentence SARI) ===")
print(D.round(2).to_string(index=False))

E = []
for c, by_ds in controls.items():
    row = {"control": c}
    for ds in DATASETS:
        row[f"SARI_{ds}"] = corpus_sari(data[ds][0], by_ds[ds], data[ds][1])
        row[f"BLEU_{ds}"] = sacrebleu.corpus_bleu(by_ds[ds], data[ds][1]).score
    E.append(row)
E = pd.DataFrame(E).set_index("control")
E.to_csv(os.path.join(OUT_DIR, "source_controls.csv"))
best_bleu = {ds: max(sacrebleu.corpus_bleu(outs[s], data[ds][1]).score for s in SYSTEMS) for ds in DATASETS}
print("\n=== E. Controls built from the source alone ===")
print(E.round(2).to_string())
print("highest BLEU among the systems: " + ", ".join("%s %.2f" % (ds, v) for ds, v in best_bleu.items()))

if have_mb:
    cp = df[df.cat == "copy"]
    F = pd.DataFrame([{"system": s,
                       **{f"ceiling%_{ds}": 100 * df.loc[df.system == s, f"mb_{ds}"].between(*MB_CEILING).mean()
                          for ds in DATASETS},
                       **{f"mb100%_{ds}": 100 * (df.loc[df.system == s, f"mb_{ds}"] >= 99.995).mean()
                          for ds in DATASETS}} for s in SYSTEMS]).set_index("system")
    F.to_csv(os.path.join(OUT_DIR, "meaningbert_ceiling.csv"))
    print("\n=== F. MeaningBERT ===")
    print("exact copies of the source among all system outputs: n=%d, mean MeaningBERT %.2f (ASSET), %.2f (TurkCorpus)"
          % (len(cp), cp.mb_asset.mean(), cp.mb_turkcorpus.mean()))
    print("share of outputs at the ceiling (94.50-94.55) and at 100:")
    print(F.round(2).to_string())
    for ds in DATASETS:
        g = df[df.system.isin(MODELS)]
        is100 = g[f"mb_{ds}"] >= 99.995
        print("%s: model outputs with MeaningBERT 100: %d, of which identical to a reference: %d; "
              "non-identical outputs above 94.55: %d" % (ds, is100.sum(), (is100 & g[f"ref_identical_{ds}"]).sum(),
                                                         ((g[f"mb_{ds}"] > 94.55) & ~g[f"ref_identical_{ds}"]).sum()))

df.to_csv(os.path.join(OUT_DIR, "edit_outputs.csv"), index=False)
rdf.to_csv(os.path.join(OUT_DIR, "edit_references.csv"), index=False)
print("\nwritten to", OUT_DIR)
