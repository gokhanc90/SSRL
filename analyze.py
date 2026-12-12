"""Tables and figure of the paper, computed from the output files (SARI, length, edit operations) and the per-sentence
scores of evaluate_outputs.py and evaluate_lens.py. CPU only.

  python analyze.py                                         # ASSET and TurkCorpus: outputs/ + scores/ -> tables/
  python analyze.py --dataset medeasi --outputs medeasi_outputs --scores medeasi_scores --out tables_medeasi

Files written to --out (configurations without output files are skipped):
  runs.csv            every metric per output file
  scores.csv          every metric per configuration, mean and standard deviation over the seeds (Tables 1-5)
  bootstrap_sari.csv  paired bootstrap of corpus-SARI differences (10,000 resamples)
  welch.csv           Welch t-tests over the seeds (GRPO against RLOO and SFT)
  paired_t.csv        paired t-tests over the sentences: the seed-42 GRPO runs with different rewards, and the trained
                      models (scores averaged over the seeds) against their start models
  trisk.csv           TRisk of 3B GRPO against five baselines (alpha 0, 1, 2 and the alpha where it crosses +-2)
  trisk_curves.pdf    figure of Section 6 (also .eps)
  truncation.csv      deletion-only outputs against a length-matched truncation of the same source
  subsets.csv         MeaningBERT, NLI and LENS on the test sources outside the public data of the learned metrics
The last four are computed for ASSET/TurkCorpus only.
"""
import argparse
import glob
import json
import math
import os

import numpy as np
import pandas as pd
from scipy import stats

from ssrl.data import classic_output, load_test, read_lines
from ssrl.metrics import EDIT_CATEGORIES, edit_category, length_ratio, sari_from_statistics, sari_statistics, words
from ssrl.stats import bootstrap_weights, corpus_sari_mean, paired_bootstrap, trisk, welch

SEEDS = (42, 1, 2)
CLASSIC = {"Hybrid": "Hybrid", "DRESS": "Dress", "DRESS-Ls": "Dress-Ls", "ACCESS": "ACCESS"}
PROMPTED = {"Llama-1B start": "llama1b_start", "Llama-3B start": "llama3b_start", "Llama-3B 5-shot": "llama3b_5shot",
            "Gemma-3-4B 5-shot": "gemma3_4b_5shot", "Qwen3-4B 5-shot": "qwen3_4b_5shot",
            "Phi-4-mini 0-shot": "phi4mini_0shot", "Phi-4-mini 5-shot": "phi4mini_5shot"}
BEST_PROMPTED = ["Llama-3B 5-shot", "Gemma-3-4B 5-shot", "Qwen3-4B 5-shot", "Phi-4-mini 0-shot", "Phi-4-mini 5-shot"]
TRISK_BASELINES = ["Llama-3B start", "3B SFT", "Qwen3-4B 5-shot", "Phi-4-mini 0-shot", "Phi-4-mini 5-shot"]
ALPHAS = np.round(np.arange(0, 5.0001, 0.01), 2)


def configurations():
    """label -> output names (one per seed). GRPO uses beta 0; RLOO uses its default beta 0.05 unless marked b0."""
    conf = {label: [name] for label, name in {**CLASSIC, **PROMPTED}.items()}
    for m in ("1b", "3b"):
        size = m.upper()
        conf[f"{size} SFT"] = [f"llama{m}_sft_s{s}" for s in SEEDS]
        conf[f"{size} GRPO"] = [f"llama{m}_grpo_sari-mb_s{s}" for s in SEEDS]
        conf[f"{size} RLOO b0.05"] = [f"llama{m}_rloo_sari-mb_s{s}" for s in SEEDS]
        conf[f"{size} RLOO b0"] = [f"llama{m}_rloo_sari-mb_b0_s{s}" for s in SEEDS]
        for trainer, rewards in (("grpo", ("sari", "mb", "sari-mb")), ("rloo", ("sari", "mb"))):
            for reward in rewards:
                conf[f"{size} {trainer.upper()} {reward.upper().replace('-', '+')} s42"] = [f"llama{m}_{trainer}_{reward}_s42"]
    return conf


def comparisons():
    pairs = [(f"{s} GRPO", f"{s} {o}") for s in ("1B", "3B") for o in ("RLOO b0.05", "RLOO b0", "SFT")]
    pairs += [(f"{s} RLOO b0", f"{s} {o}") for s in ("1B", "3B") for o in ("RLOO b0.05", "SFT")]
    pairs += [(f"{s} {x}", f"Llama-{s} start") for s in ("1B", "3B") for x in ("SFT", "GRPO", "RLOO b0", "RLOO b0.05")]
    pairs += [(x, p) for x in ("3B GRPO", "3B RLOO b0") for p in BEST_PROMPTED]
    pairs += [("3B GRPO", c) for c in CLASSIC] + [("1B GRPO", "ACCESS")]
    pairs += [(f"{s} SFT", "Identity") for s in ("1B", "3B")]
    return pairs


def truncate(source, n_words):
    """Length-matched truncation: the shortest prefix of the source (whitespace words) with n_words word tokens."""
    ws = source.split()
    for j in range(1, len(ws) + 1):
        if len(words(" ".join(ws[:j]))) >= max(1, n_words):
            return " ".join(ws[:j])
    return " ".join(ws)


def crossing(values, level):
    """alpha at which a TRisk curve first falls below level (linear interpolation on the alpha grid)."""
    below = np.where(values < level)[0]
    if values[0] < level:
        return "below at 0"
    if len(below) == 0:
        return "> 5"
    i = below[0]
    return round(ALPHAS[i - 1] + (values[i - 1] - level) / (values[i - 1] - values[i]) * (ALPHAS[i] - ALPHAS[i - 1]), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="asset", choices=["asset", "medeasi"])
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--scores", default="scores")
    ap.add_argument("--out", default="tables")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    asset = args.dataset == "asset"

    # ---------------------------------------------------------------- outputs, SARI statistics, scores
    sources, refs = load_test(args.dataset)
    n = len(sources)
    ref_sets = {"A": (sources, refs), "T": load_test("turkcorpus")} if asset else {"": (sources, refs)}
    texts = {"identity": list(sources)}
    conf = {"Identity": ["identity"]}
    if asset:
        texts["truncate80"] = [" ".join(s.split()[:max(1, math.ceil(0.8 * len(s.split())))]) for s in sources]
        conf["Truncate-80"] = ["truncate80"]
        texts.update({name: classic_output(name) for name in CLASSIC.values()})
    for path in glob.glob(os.path.join(args.outputs, "**", "*.txt"), recursive=True):
        texts[os.path.splitext(os.path.basename(path))[0]] = read_lines(path)
    for label, names in configurations().items():
        if all(x in texts for x in names) and (asset or label not in CLASSIC):
            conf[label] = names
    used = sorted({x for names in conf.values() for x in names})
    assert all(len(texts[x]) == n for x in used)

    stat = {(x, tag): np.stack([sari_statistics(src[i], texts[x][i], [r[i] for r in rs]) for i in range(n)])
            for x in used for tag, (src, rs) in ref_sets.items()}
    scores = {}
    for x in used:
        parts = [pd.read_csv(p) for p in (os.path.join(args.scores, f"{x}.csv"), os.path.join(args.scores, f"{x}.lens.csv"))
                 if os.path.exists(p)]
        scores[x] = pd.concat(parts, axis=1).astype(float) if parts else pd.DataFrame(index=range(n))
        assert len(scores[x]) == n, x

    # ---------------------------------------------------------------- scores.csv
    def file_row(x):
        out = texts[x]
        row = {f"SARI_{tag}" if tag else "SARI": sari_from_statistics(stat[(x, tag)].sum(0)) for tag in ref_sets}
        row.update({c: float(np.nanmean(scores[x][c])) for c in scores[x].columns})
        if "nli" in scores[x]:
            row["not_entailed%"] = 100 * float(np.mean(scores[x]["nli"] < 0.5))
        row["length"] = float(np.mean([len(o.split()) for o in out]))
        cats = [edit_category(s, o) for s, o in zip(sources, out)]
        row.update({f"{c}%": 100 * cats.count(c) / n for c in EDIT_CATEGORIES})
        ratio = np.array([length_ratio(s, o) for s, o in zip(sources, out)])
        row["window%"] = 100 * float(np.mean((ratio >= 0.6) & (ratio <= 0.9)))
        return row

    rows = {x: file_row(x) for x in used}
    pd.DataFrame([{"output": x, **rows[x]} for x in used]).to_csv(os.path.join(args.out, "runs.csv"), index=False)
    table = []
    for label, names in conf.items():
        per = pd.DataFrame([rows[x] for x in names])
        table.append({"system": label, "seeds": len(names), **per.mean().to_dict(),
                      **{f"{c}_sd": per[c].std() for c in per.columns}})
    if asset:   # edit operations of the human references, against the ASSET sources
        for tag, label in (("A", "ASSET references"), ("T", "TurkCorpus references")):
            pairs = [(s, r[i]) for r in ref_sets[tag][1] for i, s in enumerate(sources)]
            cats = [edit_category(s, o) for s, o in pairs]
            ratio = np.array([length_ratio(s, o) for s, o in pairs])
            table.append({"system": label, **{f"{c}%": 100 * cats.count(c) / len(pairs) for c in EDIT_CATEGORIES},
                          "window%": 100 * float(np.mean((ratio >= 0.6) & (ratio <= 0.9)))})
    table = pd.DataFrame(table)
    table.to_csv(os.path.join(args.out, "scores.csv"), index=False)
    show = [c for c in table.columns if not c.endswith("_sd") and c != "seeds"]
    print(table[show].round(3).to_string(index=False))

    # ---------------------------------------------------------------- bootstrap_sari.csv
    weights = bootstrap_weights(n)
    boot = []
    for a, b in comparisons():
        if a in conf and b in conf:
            for tag in ref_sets:
                sa, sb = [stat[(x, tag)] for x in conf[a]], [stat[(x, tag)] for x in conf[b]]
                boot.append({"dataset": {"A": "asset", "T": "turkcorpus"}.get(tag, args.dataset), "system": a,
                             "baseline": b, "sari_system": corpus_sari_mean(sa), "sari_baseline": corpus_sari_mean(sb),
                             **paired_bootstrap(sa, sb, weights)})
    pd.DataFrame(boot).to_csv(os.path.join(args.out, "bootstrap_sari.csv"), index=False)

    # ---------------------------------------------------------------- welch.csv
    metric_cols = [c for c in table.columns if c.startswith("SARI") and not c.endswith("_sd")]
    metric_cols += [c for c in ("mb", "mb_asset", "mb_turk", "nli", "lens", "salsa", "cola") if c in table.columns]
    metric_cols += ["length", "deletion-only%"]
    tests = []
    for size in ("1B", "3B"):
        for other in ("RLOO b0.05", "RLOO b0", "SFT"):
            a, b = f"{size} GRPO", f"{size} {other}"
            if a in conf and b in conf:
                for c in metric_cols:
                    if all(c in rows[x] for x in conf[a] + conf[b]):
                        tests.append({"system": a, "baseline": b, "metric": c,
                                      **welch([rows[x][c] for x in conf[a]], [rows[x][c] for x in conf[b]])})
    pd.DataFrame(tests).to_csv(os.path.join(args.out, "welch.csv"), index=False)

    # ---------------------------------------------------------------- paired_t.csv
    pairs = [(f"{s} GRPO SARI+MB s42", f"{s} GRPO {r} s42") for s in ("1B", "3B") for r in ("SARI", "MB")]
    pairs += [(f"{s} {x}", f"Llama-{s} start") for s in ("1B", "3B") for x in ("GRPO", "RLOO b0", "RLOO b0.05", "SFT")]
    paired = []
    for a, b in pairs:
        if a in conf and b in conf:
            xa, xb = (sum(scores[x] for x in conf[k]) / len(conf[k]) for k in (a, b))
            for c in [c for c in ("mb", "mb_asset", "nli", "lens", "cola") if c in xa and c in xb]:
                d = (xa[c] - xb[c]).to_numpy(float)
                d = d[~np.isnan(d)]
                r = stats.ttest_1samp(d, 0)
                paired.append({"system": a, "baseline": b, "metric": c, "diff": d.mean(), "t": r.statistic, "p": r.pvalue})
    pd.DataFrame(paired).to_csv(os.path.join(args.out, "paired_t.csv"), index=False)
    if not asset:
        return

    # ---------------------------------------------------------------- trisk.csv and trisk_curves.pdf
    trisk_metrics = ["mb_asset", "mb_turk", "nli", "lens", "cola"]
    needed = ["3B GRPO"] + TRISK_BASELINES
    if all(k in conf for k in needed) and all(c in scores[x] for k in needed for x in conf[k] for c in trisk_metrics):
        def seed_mean(label):          # per-sentence scores averaged over the seeds
            return sum(scores[x][trisk_metrics] for x in conf[label]) / len(conf[label])

        system, curves, rows_t = seed_mean("3B GRPO"), {}, []
        for b in TRISK_BASELINES:
            base = seed_mean(b)
            for c in trisk_metrics:
                d = (system[c] - base[c]).to_numpy(float)
                curves[(b, c)] = np.array([trisk(d, a) for a in ALPHAS])
                v = curves[(b, c)]
                rows_t.append({"baseline": b, "metric": c, "better%": 100 * float((d[~np.isnan(d)] > 0).mean()),
                               "alpha0": v[0], "alpha1": v[100], "alpha2": v[200],
                               "crosses_+2": crossing(v, 2), "crosses_-2": crossing(v, -2)})
        pd.DataFrame(rows_t).to_csv(os.path.join(args.out, "trisk.csv"), index=False)
        plot_trisk(curves, args.out)

    # ---------------------------------------------------------------- truncation.csv
    trunc_rows = []
    for label in ["1B GRPO", "1B RLOO b0", "1B RLOO b0.05", "1B SFT", "3B GRPO", "3B RLOO b0", "3B RLOO b0.05",
                  "3B SFT", "Llama-1B start", "Llama-3B start", "3B GRPO MB s42", "ACCESS"]:
        if label not in conf:
            continue
        for tag, (src, rs) in ref_sets.items():
            model, trunc = [], []
            for x in conf[label]:
                for i, (s, o) in enumerate(zip(sources, texts[x])):
                    if edit_category(s, o) == "deletion-only":
                        model.append(sari_from_statistics(stat[(x, tag)][i]))
                        trunc.append(sari_from_statistics(sari_statistics(src[i], truncate(s, len(words(o))),
                                                                          [r[i] for r in rs])))
            d = np.array(model) - np.array(trunc)
            trunc_rows.append({"system": label, "dataset": {"A": "asset", "T": "turkcorpus"}[tag],
                               "deletion_only_outputs": len(d), "sari_model": np.mean(model),
                               "sari_truncation": np.mean(trunc), "diff": d.mean(), "better%": 100 * (d > 0).mean()})
    pd.DataFrame(trunc_rows).to_csv(os.path.join(args.out, "truncation.csv"), index=False)

    # ---------------------------------------------------------------- subsets.csv
    with open(os.path.join("data", "asset_test_metric_overlap.json")) as f:
        overlap = {k: {int(x.split("-")[1]) - 1 for x in v} for k, v in json.load(f).items()}
    outside_lens = sorted(set(range(n)) - overlap["simpeval_asset"])   # LENS: SimpEval_past
    outside_mb = sorted(set(outside_lens) - overlap["csmd"])           # MeaningBERT v2: CSMD and SimpEval
    sub = []
    for label, names in conf.items():
        if all("mb_asset" in scores[x] and "lens" in scores[x] for x in names):
            row = {"system": label}
            for c, idx in (("mb_asset", outside_mb), ("nli", outside_mb), ("lens", outside_lens)):
                row[f"{c}_outside_{len(idx)}"] = np.mean([scores[x][c].iloc[idx].mean() for x in names])
            sub.append(row)
    pd.DataFrame(sub).to_csv(os.path.join(args.out, "subsets.csv"), index=False)


def plot_trisk(curves, out):
    """2 x 3 small multiples: one panel per baseline, one line per metric (MeaningBERT, NLI, LENS)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ink, ink2, grid, axis, surface = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
    shown = [("mb_asset", "MeaningBERT v2", "#257de0", "o"), ("nli", "NLI entailment", "#f47230", "s"),
             ("lens", "LENS", "#00b894", "^")]
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7,
                         "pdf.fonttype": 42, "ps.fonttype": 3, "axes.unicode_minus": True})
    lw, ms, ring = 1.5, 5.0, 1.0
    fig, axes = plt.subplots(2, 3, figsize=(5.15, 3.55), sharex=True, sharey=True)
    values = np.concatenate([curves[(b, m)] for b in TRISK_BASELINES for m, *_ in shown])
    ymin, ymax = np.floor(values.min() / 2) * 2 - 0.5, np.ceil(values.max() / 2) * 2 + 0.5
    yticks = [t for t in range(-12, 13, 4) if ymin <= t <= ymax]
    whole = np.isclose(ALPHAS % 1, 0)
    for ax, b in zip(axes.flat, TRISK_BASELINES):
        for y in yticks:
            ax.axhline(y, color=grid, lw=0.6, zorder=0)
        ax.axhline(0, color=axis, lw=0.8, zorder=1)
        for y in (2, -2):
            ax.axhline(y, color=ink2, lw=1.0, ls=(0, (4.5, 3)), zorder=1)
        for m, _, color, marker in shown:
            v = curves[(b, m)]
            ax.plot(ALPHAS, v, color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=3)
            ax.plot(ALPHAS[whole], v[whole], ls="none", marker=marker, ms=ms, mfc=color, mec=surface, mew=ring,
                    zorder=4)
        ax.set_title(f"vs {b}", color=ink, fontsize=7.5, pad=3)
        ax.set_xlim(-0.15, 5.15)
        ax.set_ylim(ymin, ymax)
        ax.set_xticks(range(6))
        ax.set_yticks(yticks)
        ax.tick_params(colors=ink2, labelsize=7, length=2, width=0.6, color=axis)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(axis)
            ax.spines[s].set_linewidth(0.6)
    axes[0, 2].tick_params(labelbottom=True)
    for ax in (axes[1, 0], axes[1, 1], axes[0, 2]):
        ax.set_xlabel(r"risk aversion $\alpha$", color=ink2, fontsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$T_{Risk}$", color=ink2, fontsize=7.5)
    legend_ax = axes[1, 2]
    legend_ax.axis("off")
    handles = [Line2D([], [], color=c, lw=lw, marker=mk, ms=ms, mfc=c, mec=surface, mew=ring) for _, _, c, mk in shown]
    handles.append(Line2D([], [], color=ink2, lw=1.0, ls=(0, (4.5, 3))))
    labels = [label for _, label, _, _ in shown] + [r"$\pm 2$ significance threshold"]
    leg = legend_ax.legend(handles, labels, loc="center left", frameon=False, fontsize=7, handlelength=2.6,
                           labelcolor=ink, borderaxespad=0, title="3B GRPO (SARI+MB)\nminus the baseline",
                           title_fontsize=7)
    leg.get_title().set_color(ink2)
    leg._legend_box.align = "left"
    fig.subplots_adjust(left=0.085, right=0.99, top=0.94, bottom=0.11, wspace=0.12, hspace=0.42)
    for ext in ("pdf", "eps"):
        fig.savefig(os.path.join(out, f"trisk_curves.{ext}"))


if __name__ == "__main__":
    main()
