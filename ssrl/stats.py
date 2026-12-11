"""Statistics: TRisk, paired bootstrap of corpus SARI, Welch's t-test."""
import numpy as np
from scipy import stats

from ssrl.metrics import sari_from_statistics


def trisk(differences, alpha):
    """TRisk(alpha) of per-sentence differences d_i = system_i - baseline_i (NaN ignored):
    u_i = d_i - alpha * max(0, -d_i); TRisk = mean(u) / (sd(u) / sqrt(n)). alpha = 0 gives the paired t statistic."""
    d = np.asarray(differences, float)
    d = d[~np.isnan(d)]
    u = d - alpha * np.maximum(0.0, -d)
    return float(u.mean() / (u.std(ddof=1) / np.sqrt(len(u))))


def bootstrap_weights(n, resamples=10000, seed=20261211):
    """Multinomial resampling weights (resamples x n), shared by all systems so that the comparison is paired."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1 / n), size=resamples).astype(float)


def resampled_sari(statistics_per_seed, weights):
    """Corpus SARI on every resample, averaged over the seeds of a configuration.
    statistics_per_seed: list of arrays (n_sentences, 9, 4), one per seed."""
    n = weights.shape[1]
    return np.mean([sari_from_statistics((weights @ S.reshape(n, -1)).reshape(len(weights), 9, 4))
                    for S in statistics_per_seed], axis=0)


def corpus_sari_mean(statistics_per_seed):
    """Corpus SARI of every seed, averaged over the seeds."""
    return float(np.mean([sari_from_statistics(S.sum(0)) for S in statistics_per_seed]))


def paired_bootstrap(stats_a, stats_b, weights):
    """Difference of corpus SARI (a - b), its 95% percentile interval, and a two-sided bootstrap p-value."""
    d = resampled_sari(stats_a, weights) - resampled_sari(stats_b, weights)
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return {"diff": corpus_sari_mean(stats_a) - corpus_sari_mean(stats_b), "ci_low": float(np.percentile(d, 2.5)),
            "ci_high": float(np.percentile(d, 97.5)), "p": max(p, 1 / len(weights))}


def welch(a, b):
    """Welch's t-test of two groups of seed-level scores."""
    r = stats.ttest_ind(np.asarray(a, float), np.asarray(b, float), equal_var=False)
    return {"diff": float(np.mean(a) - np.mean(b)), "t": float(r.statistic), "p": float(r.pvalue)}
