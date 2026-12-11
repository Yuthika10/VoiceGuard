"""
voiceguard/bayes.py
===================
IS-2 Unit 1 - Quantifying uncertainty with probability.

Contents
--------
    posterior_fake()     Bayes' rule: likelihood ratio + prior -> P(fake)
    GaussianNaiveBayes   Naive Bayes classifier (used on prosody features)
    FusionBayesNet       small Bayesian network that fuses several verdicts;
                         queries are answered by ENUMERATING the full joint
                         distribution

Note: class and attribute names are kept stable because trained models are
saved with pickle (results/model.pkl).
"""
import itertools

import numpy as np


# =============================================================================
# Bayes' rule
# =============================================================================
def posterior_fake(llr_bona_vs_spoof, prior_fake):
    """P(fake | evidence) from a log-likelihood ratio and a prior.

    Bayes' rule:      P(F|x) = p(x|F) P(F) / [ p(x|F) P(F) + p(x|R) P(R) ]
    In log-odds form: log-odds(F|x) = -LLR + log( P(F) / P(R) )

    llr_bona_vs_spoof : log p(x|real) - log p(x|fake)   (positive = sounds real)
    prior_fake        : how common fakes are before listening (0.5 = no idea)
    """
    log_odds = -np.asarray(llr_bona_vs_spoof) + np.log(prior_fake / (1 - prior_fake))
    return 1 / (1 + np.exp(-log_odds))


# =============================================================================
# Gaussian Naive Bayes
# =============================================================================
class GaussianNaiveBayes:
    """Naive Bayes with one Gaussian per feature and class.

        P(C | x) is proportional to  P(C) * prod_j N(x_j | mu_Cj, var_Cj)

    "Naive" = the features are assumed independent once the class is known.
    """

    def fit(self, X, y, var_smoothing=1e-6):
        """Learn class priors and per-feature means / variances."""
        self.classes = np.unique(y)
        self.prior = np.array([np.mean(y == c) for c in self.classes])
        self.mu = np.array([X[y == c].mean(0) for c in self.classes])
        eps = var_smoothing * X.var(0).max()          # avoids dividing by ~0
        self.var = np.array([X[y == c].var(0) + eps for c in self.classes])
        return self

    def joint_log(self, X):
        """log P(C) + log p(x | C) for every sample and class -> shape (N, n_classes)."""
        return np.stack([np.log(self.prior[i]) - 0.5 * np.sum(
            np.log(2 * np.pi * self.var[i]) + (X - self.mu[i]) ** 2 / self.var[i], 1)
            for i in range(len(self.classes))], 1)

    def predict_proba(self, X):
        """Class probabilities (each row sums to 1)."""
        jl = self.joint_log(X)
        jl -= jl.max(1, keepdims=True)                # for numerical stability
        p = np.exp(jl)
        return p / p.sum(1, keepdims=True)

    def predict(self, X):
        """Most probable class for each sample."""
        return self.classes[np.argmax(self.joint_log(X), 1)]


# =============================================================================
# Bayesian network fusion
# =============================================================================
class FusionBayesNet:
    """Bayesian network that combines several pieces of evidence.

    Structure (a directed acyclic graph)
    ------------------------------------

            Quality (Q)         Fake (F)
                  \\            /      \\
                   v          v        v
               Evidence A           Evidence L

      F : is the clip fake?                         {0 real, 1 fake}
      Q : recording quality, from SNR               {0 poor, 1 good}
      A : main detector's verdict (GMM)             {0 says real, 1 unsure, 2 says fake}
      L : second detector's verdict                 {0 says real, 1 unsure, 2 says fake}
          (in VoiceGuard: the Naive Bayes prosody model)

    Joint distribution:  P(F, Q, A, L) = P(F) P(Q) P(A | F, Q) P(L | F)

    The conditional probability tables (CPTs) are learned by counting, with
    Laplace (+1) smoothing so no probability is ever exactly 0.
    """
    F, Q, A, L = 2, 2, 3, 3          # number of values each variable can take

    def __init__(self, prior_fake=0.5):
        self.prior_fake = prior_fake

    def fit(self, F, Q, A, L):
        """Learn the CPTs from observed examples (one value per example per variable)."""
        F, Q, A, L = map(np.asarray, (F, Q, A, L))

        # P(Q)
        self.pQ = np.bincount(Q, minlength=2) + 1.0
        self.pQ /= self.pQ.sum()

        # P(A | F, Q)
        self.pA = np.ones((2, 2, 3))
        for f, q, a in zip(F, Q, A):
            self.pA[f, q, a] += 1
        self.pA /= self.pA.sum(-1, keepdims=True)

        # P(L | F)
        self.pL = np.ones((2, 3))
        for f, l in zip(F, L):
            self.pL[f, l] += 1
        self.pL /= self.pL.sum(-1, keepdims=True)
        return self

    def joint(self, f, q, a, l):
        """P(F=f, Q=q, A=a, L=l) using the factorisation above."""
        pF = self.prior_fake if f == 1 else 1 - self.prior_fake
        return pF * self.pQ[q] * self.pA[f, q, a] * self.pL[f, l]

    def query_fake(self, evidence):
        """P(F = 1 | evidence) by enumeration over the full joint distribution.

        evidence : dict with any of the keys "Q", "A", "L".
                   Variables that are missing are summed out.
        """
        total = {0: 0.0, 1: 0.0}
        for f, q, a, l in itertools.product(range(2), range(2), range(3), range(3)):
            # skip combinations that contradict what was observed
            if any(evidence.get(k, v) != v for k, v in (("Q", q), ("A", a), ("L", l))):
                continue
            total[f] += self.joint(f, q, a, l)
        return total[1] / (total[0] + total[1])

    def full_joint_table(self):
        """Every row of the joint distribution: (f, q, a, l, probability)."""
        rows = []
        for f, q, a, l in itertools.product(range(2), range(2), range(3), range(3)):
            rows.append((f, q, a, l, self.joint(f, q, a, l)))
        return rows
