"""Evaluation metrics: NLI entailment, CoLA acceptability, edit categories, and sentence-level SARI statistics
(corpus SARI and the paired bootstrap). MeaningBERT is in ssrl.rewards; LENS runs in evaluate_lens.py."""
import re
from functools import lru_cache

import numpy as np
import torch
from easse.sari import compute_ngram_stats
from easse.utils.preprocessing import normalize

from ssrl.data import PTB

NLI_MODEL = ("MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli", "b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7")
COLA_MODEL = ("textattack/roberta-base-CoLA", "3ccf3a400f2fa75ff257eac171047603ffbe84f1")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32


# ------------------------------------------------------------------------------------------- learned classifiers
@lru_cache(maxsize=None)
def _classifier(name, revision):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(name, revision=revision, dtype=DTYPE)
    return tok, model.to(DEVICE).eval()


@torch.inference_mode()
def _probabilities(tok, model, first, second, batch_size):
    """Softmax over the classes; NaN where a text is empty."""
    keep = [i for i in range(len(first)) if first[i].strip() and (second is None or second[i].strip())]
    out = np.full((len(first), model.config.num_labels), np.nan)
    for b in range(0, len(keep), batch_size):
        idx = keep[b:b + batch_size]
        enc = tok([first[i] for i in idx], None if second is None else [second[i] for i in idx], truncation=True,
                  padding=True, max_length=512, return_tensors="pt").to(DEVICE)
        out[idx] = torch.softmax(model(**enc).logits.float().cpu(), dim=-1).numpy()
    return out


def nli_entailment(sources, outputs, batch_size=32):
    """P(entailment) with the source as premise and the output as hypothesis."""
    tok, model = _classifier(*NLI_MODEL)
    labels = {v.lower(): k for k, v in model.config.id2label.items()}
    return _probabilities(tok, model, list(sources), list(outputs), batch_size)[:, labels["entailment"]]


def cola_acceptability(outputs, batch_size=64):
    """P(acceptable) of a RoBERTa classifier trained on CoLA (label 1 = acceptable)."""
    tok, model = _classifier(*COLA_MODEL)
    return _probabilities(tok, model, list(outputs), None, batch_size)[:, 1]


# ------------------------------------------------------------------------------------------- edit categories
EDIT_CATEGORIES = ["copy", "deletion-only", "light-edit", "rewrite", "empty"]


def words(s):
    """Lower-cased word tokens without punctuation."""
    s = s.lower()
    for k, v in PTB.items():
        s = s.replace(k, v)
    s = re.sub(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", s)
    return re.findall(r"[a-z0-9]+", s)


def _is_subsequence(a, b):
    it = iter(b)
    return all(x in it for x in a)


def _lcs(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def edit_category(source, output):
    ws, wo = words(source), words(output)
    if not wo:
        return "empty"
    if wo == ws:
        return "copy"
    if len(wo) < len(ws) and _is_subsequence(wo, ws):
        return "deletion-only"
    if _lcs(wo, ws) / len(wo) >= 0.8:
        return "light-edit"
    return "rewrite"


def length_ratio(source, output):
    """Output length / source length in word tokens; the length bonus of the reward covers 0.6-0.9."""
    ws = words(source)
    return len(words(output)) / len(ws) if ws else float("nan")


# ------------------------------------------------------------------------------------------- SARI statistics
def sari_statistics(source, output, references):
    """n-gram add/keep/delete statistics of one sentence (easse normalisation); summing them over sentences and
    applying sari_from_statistics gives easse's corpus SARI."""
    st = compute_ngram_stats([normalize(source, True, "13a")], [normalize(output, True, "13a")],
                             [[normalize(r, True, "13a")] for r in references])
    return np.array(st, dtype=float)


def sari_from_statistics(T):
    """Corpus SARI (0-100) from summed statistics of shape (..., 9, 4)."""
    T = np.asarray(T, float)
    out = 0.0
    for k in range(3):
        c, s, r = T[..., 3 * k, :], T[..., 3 * k + 1, :], T[..., 3 * k + 2, :]
        p = np.divide(c, s, out=np.zeros_like(c), where=s > 0)
        rc = np.divide(c, r, out=np.zeros_like(c), where=r > 0)
        f1 = np.divide(2 * p * rc, p + rc, out=np.zeros_like(c), where=(p > 0) & (rc > 0))
        out = out + f1.mean(axis=-1)
    return 100.0 * out / 3
