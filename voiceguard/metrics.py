"""
voiceguard/metrics.py
=====================
Scores used to measure how well a detector works.

    eer()        Equal Error Rate - the standard deepfake-detection metric
    acc()        accuracy
    confusion()  counts of true/false positives/negatives

Convention used everywhere: label 1 = FAKE, label 0 = REAL.
"""
import numpy as np


def eer(scores_fake, labels):
    """Equal Error Rate.

    scores_fake : higher score = more likely fake
    labels      : 1 = fake, 0 = real

    Every possible threshold is tried. For each one we measure
      FAR = share of REAL clips wrongly flagged as fake
      FRR = share of FAKE clips wrongly let through
    The EER is the error rate at the threshold where FAR and FRR are equal.
    0.0 = perfect detector, 0.5 = coin toss.
    """
    s = np.asarray(scores_fake, float)
    y = np.asarray(labels, int)

    best = (1.0, 0.0)           # (gap between FAR and FRR, their average)
    for t in np.unique(s):
        far = np.mean(s[y == 0] >= t)      # real flagged as fake
        frr = np.mean(s[y == 1] < t)       # fake let through
        if abs(far - frr) < best[0]:
            best = (abs(far - frr), (far + frr) / 2)
    return float(best[1])


def acc(pred, y):
    """Share of predictions that match the labels."""
    return float(np.mean(np.asarray(pred) == np.asarray(y)))


def confusion(pred, y):
    """Confusion-matrix counts (positive = fake)."""
    p, y = np.asarray(pred), np.asarray(y)
    return dict(TN=int(((p == 0) & (y == 0)).sum()),
                FP=int(((p == 1) & (y == 0)).sum()),
                FN=int(((p == 0) & (y == 1)).sum()),
                TP=int(((p == 1) & (y == 1)).sum()))
