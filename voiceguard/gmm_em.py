"""
voiceguard/gmm_em.py
====================
IS-2 Unit 1 - Gaussian Mixture Models trained with Expectation-Maximization.
Written from scratch with diagonal covariances.

The model
---------
    p(x) = sum_k  pi_k * N(x | mu_k, diag(sigma2_k))

    pi_k     weight of component k   (the weights sum to 1)
    mu_k     mean of component k
    sigma2_k variance of component k (one value per feature)

The EM algorithm
----------------
E-step : how responsible is each component for each frame?
             gamma_nk = pi_k N(x_n|k) / sum_j pi_j N(x_n|j)
M-step : re-estimate the parameters from those responsibilities
             N_k      = sum_n gamma_nk
             pi_k     = N_k / N
             mu_k     = sum_n gamma_nk x_n / N_k
             sigma2_k = sum_n gamma_nk (x_n - mu_k)^2 / N_k   (+ variance floor)
Repeat until the average log-likelihood improves by less than `tol`.

Contents
--------
    GMM          one Gaussian mixture model
    GMMDetector  two GMMs (real vs fake) -> log-likelihood ratio
    map_adapt()  optional: adapt a trained GMM to new data (not used by default)

Note: class and attribute names are kept stable because trained models are
saved with pickle (results/model.pkl).
"""
import numpy as np
from scipy.special import logsumexp


# =============================================================================
# One Gaussian mixture model
# =============================================================================
class GMM:
    """Gaussian mixture model with diagonal covariances."""

    def __init__(self, k=16, max_iter=60, tol=1e-4, var_floor=1e-3, seed=0):
        self.k = k                    # number of Gaussian components
        self.max_iter = max_iter      # maximum EM iterations
        self.tol = tol                # stop when log-likelihood gain < tol
        self.var_floor = var_floor    # smallest allowed variance
        self.rng = np.random.default_rng(seed)
        self.history = []             # average log-likelihood after each EM step

    # -------------------------------------------------------------- set-up
    def _init(self, X):
        """Choose starting means with k-means++ seeding: each new mean is picked
        far from the ones already chosen, which helps EM converge."""
        n = len(X)
        mu = [X[self.rng.integers(n)]]
        for _ in range(1, self.k):
            dist2 = np.min(((X[:, None, :] - np.array(mu)[None]) ** 2).sum(-1), 1)
            mu.append(X[self.rng.choice(n, p=dist2 / dist2.sum())])

        self.mu = np.array(mu)
        self.var = np.tile(X.var(0) + self.var_floor, (self.k, 1))
        self.pi = np.full(self.k, 1.0 / self.k)

    # ------------------------------------------------------ core formula
    def _log_joint(self, X):
        """log pi_k + log N(x_n | k) for every frame n and component k -> shape (N, K).

        (x - mu)^2 / var is expanded into matrix products so it runs fast."""
        inv_var = 1.0 / self.var
        maha = (X ** 2) @ inv_var.T - 2 * X @ (self.mu * inv_var).T + (self.mu ** 2 * inv_var).sum(1)[None]
        log_gauss = -0.5 * (np.log(2 * np.pi * self.var).sum(1)[None] + maha)
        return log_gauss + np.log(self.pi)[None]

    # ----------------------------------------------------------- training
    def fit(self, X):
        """Train the mixture on frames X (shape: n_frames x n_features) with EM."""
        # standardise every feature (stored so new data is scaled the same way)
        self.mean_, self.std_ = X.mean(0), X.std(0) + 1e-8
        X = (X - self.mean_) / self.std_

        seed_idx = self.rng.choice(len(X), min(len(X), 4000), replace=False)
        self._init(X[seed_idx])

        prev = -np.inf
        for _ in range(self.max_iter):
            # ---- E-step: responsibilities gamma (N x K)
            log_joint = self._log_joint(X)
            log_px = logsumexp(log_joint, axis=1, keepdims=True)
            gamma = np.exp(log_joint - log_px)
            avg_loglik = log_px.mean()
            self.history.append(avg_loglik)

            # ---- M-step: new weights, means and variances
            Nk = gamma.sum(0) + 1e-10
            self.pi = Nk / Nk.sum()
            self.mu = (gamma.T @ X) / Nk[:, None]
            self.var = (gamma.T @ (X ** 2)) / Nk[:, None] - self.mu ** 2
            self.var = np.maximum(self.var, self.var_floor)

            # ---- stop when the improvement is tiny
            if avg_loglik - prev < self.tol:
                break
            prev = avg_loglik
        return self

    # ------------------------------------------------------------- using it
    def frame_loglik(self, X):
        """log p(x) for every frame (in the original, unscaled feature units)."""
        X = (X - self.mean_) / self.std_
        return logsumexp(self._log_joint(X), axis=1) - np.log(self.std_).sum()

    def responsibilities(self, X):
        """Soft cluster membership of every frame (used for GMM clustering)."""
        X = (X - self.mean_) / self.std_
        log_joint = self._log_joint(X)
        return np.exp(log_joint - logsumexp(log_joint, axis=1, keepdims=True))

    def bic(self, X):
        """Bayesian Information Criterion: lower = better trade-off of fit vs size."""
        d = X.shape[1]
        n_params = self.k * (2 * d) + self.k - 1
        return -2 * self.frame_loglik(X).sum() + n_params * np.log(len(X))


# =============================================================================
# Real-vs-fake detector built from two GMMs
# =============================================================================
class GMMDetector:
    """The classic ASVspoof baseline: one GMM for real speech, one for fake.

        LLR(clip) = mean over frames of [ log p(x_t | real GMM) - log p(x_t | fake GMM) ]

    LLR > 0  -> sounds more like real speech
    LLR < 0  -> sounds more like fake speech
    """

    def __init__(self, k=16, seed=0):
        self.k, self.seed = k, seed

    def fit(self, X_bona, X_spoof):
        """X_bona: frames of real speech.  X_spoof: frames of fake speech."""
        self.g_bona = GMM(self.k, seed=self.seed).fit(X_bona)
        self.g_spoof = GMM(self.k, seed=self.seed + 1).fit(X_spoof)
        return self

    def frame_llr(self, X):
        """Log-likelihood ratio for every frame."""
        return self.g_bona.frame_loglik(X) - self.g_spoof.frame_loglik(X)

    def llr(self, X):
        """Log-likelihood ratio of a whole clip (average over its frames)."""
        return float(np.mean(self.frame_llr(X)))


# =============================================================================
# Optional extra (not used by train.py / detect.py)
# =============================================================================
def map_adapt(gmm, X, relevance=16.0, iters=2):
    """MAP adaptation of a trained GMM's means to new data
    (Reynolds et al., 2000 - the GMM-UBM method from speaker verification).

    E-step : responsibilities gamma_nk of the existing components for the new frames
    M-step : mu_k <- alpha_k * mean_k(new data) + (1 - alpha_k) * mu_k,
             alpha_k = N_k / (N_k + relevance)

    Components that see a lot of the new data move towards it; the rest keep
    what they learned from the training set.
    """
    import copy
    g = copy.deepcopy(gmm)
    Xs = (X - g.mean_) / g.std_
    for _ in range(iters):
        log_joint = g._log_joint(Xs)
        gamma = np.exp(log_joint - logsumexp(log_joint, axis=1, keepdims=True))
        Nk = gamma.sum(0)
        new_means = (gamma.T @ Xs) / (Nk[:, None] + 1e-10)
        alpha = (Nk / (Nk + relevance))[:, None]
        g.mu = alpha * new_means + (1 - alpha) * g.mu
    return g
