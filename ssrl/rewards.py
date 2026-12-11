"""MeaningBERT v2 scorer and the two rewards of the RL runs (Algorithms 1 and 2 of the paper)."""
import difflib

import numpy as np
import torch
from easse.sari import corpus_sari

from ssrl.prompts import clean_output

MEANINGBERT_REPO, MEANINGBERT_SUBFOLDER = "davebulaval/MeaningBERT", "large"
MEANINGBERT_REVISION = "6c4bde0fcbd448b691f670f0812079f1043fbcb7"


class MeaningBERT:
    """MeaningBERT v2 (DeBERTa-v3-large) as the evaluate metric 'davebulaval/meaningbert' scores it:
    (reference, prediction) pairs, truncation at 512 tokens, 100 * logit clamped to [0, 100], and 100 for a pair
    whose prediction equals its reference. batch_size=None scores all pairs in one batch (as in the reward)."""

    def __init__(self, path=None, batch_size=None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        kw = {} if path else {"revision": MEANINGBERT_REVISION, "subfolder": MEANINGBERT_SUBFOLDER}
        path = path or MEANINGBERT_REPO
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(path, **kw)
        self.model = AutoModelForSequenceClassification.from_pretrained(path, **kw).to(self.device).eval()
        self.max_length = min(getattr(self.model.config, "max_position_embeddings", None) or 512, 512)
        self.batch_size = batch_size

    @torch.no_grad()
    def score(self, predictions, references):
        bs = self.batch_size or len(references)
        scores = []
        for b in range(0, len(references), bs):
            enc = self.tok(references[b:b + bs], predictions[b:b + bs], truncation=True, max_length=self.max_length,
                           padding=True, return_tensors="pt").to(self.device)
            scores += [row[0] for row in (self.model(**enc).logits * 100).clamp(0, 100).float().cpu().tolist()]
        return [100.0 if r == p else s for s, r, p in zip(scores, references, predictions)]

    def max_over_references(self, predictions, references):
        """references: one list of references per prediction; returns the best score of each prediction."""
        n = len(references[0])
        flat_p = [p for p in predictions for _ in range(n)]
        flat_r = [r for refs in references for r in refs]
        return np.max(np.array(self.score(flat_p, flat_r)).reshape(len(predictions), n), axis=1)


def sari_reward(completions, complex_raw, simple, **kwargs):
    """Sentence-level SARI against the 10 references, scaled to [0, 1] (computed on the raw completion)."""
    rewards = []
    for src, pred, refs in zip(complex_raw, completions, simple):
        try:
            score = corpus_sari([src], [pred], [[r] for r in refs])
        except Exception:
            score = 0.0
        rewards.append(score / 100.0)
    return rewards


def make_meaningbert_reward(scorer):
    """Composite reward: best MeaningBERT score over the references / 100, a copy penalty, and a length modifier."""

    def meaningbert_reward(completions, complex_raw, simple, **kwargs):
        preds = [clean_output(p) for p in completions]
        penalties = []
        for pred, src in zip(preds, complex_raw):
            copied = pred.lower().strip() == src.lower().strip()
            similar = difflib.SequenceMatcher(None, pred, src).ratio() > 0.95
            penalties.append(-1.0 if (copied or len(pred) == 0 or similar) else 0.0)
        try:
            meaning = scorer.max_over_references(preds, simple) / 100.0
        except Exception as e:
            print(f"MeaningBERT failed: {e}")
            meaning = np.zeros(len(completions))
        rewards = []
        for i in range(len(completions)):
            ratio = len(preds[i].split()) / max(1, len(complex_raw[i].split()))
            length = 0.1 if 0.6 <= ratio <= 0.9 else (-0.1 if ratio > 1.0 else 0.0)
            rewards.append(float(meaning[i]) + penalties[i] + length)
        return rewards

    return meaningbert_reward
