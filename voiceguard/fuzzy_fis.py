"""
voiceguard/fuzzy_fis.py
=======================
IS-2 Unit 2 - Fuzzy logic building blocks.

Contents
--------
    trimf(), trapmf()        triangular and trapezoidal membership functions
    f_and, f_or, f_not       standard (Zadeh) fuzzy set operations
    MamdaniFIS               a general Mamdani system for audio + lip-sync + SNR
                             (from the first IS-2 project; kept for reference)

VoiceGuard's own rule base lives in fuzzy_risk.py and uses trimf / trapmf
from this file.

Membership functions were first drawn by the INTUITION method (expert judgement
of what "low", "fair", ... mean); their breakpoints can then be fine-tuned with
Particle Swarm Optimisation (see evo.py).
"""
import numpy as np


# =============================================================================
# Membership functions
# =============================================================================
def trimf(x, a, b, c):
    """Triangle: 0 at a, rising to 1 at b, falling back to 0 at c."""
    x = np.asarray(x, float)
    return np.maximum(np.minimum((x - a) / (b - a + 1e-12), (c - x) / (c - b + 1e-12)), 0)


def trapmf(x, a, b, c, d):
    """Trapezoid: 0 at a, 1 from b to c, 0 again at d."""
    x = np.asarray(x, float)
    return np.clip(np.minimum((x - a) / (b - a + 1e-12), (d - x) / (d - c + 1e-12)), 0, 1)


# =============================================================================
# Fuzzy set operations (standard / Zadeh)
# =============================================================================
f_and = np.minimum            # intersection:  mu(A and B) = min(mu_A, mu_B)
f_or = np.maximum             # union:         mu(A or B)  = max(mu_A, mu_B)


def f_not(m):
    """Complement:  mu(not A) = 1 - mu_A"""
    return 1 - m


# =============================================================================
# Mamdani system for audio + lip-sync + SNR (reference implementation)
# =============================================================================
# default breakpoints chosen by the intuition method
DEFAULT = dict(a_lo=0.30, a_hi=0.70, s_lo=0.35, s_hi=0.65, threshold=50.0)


class MamdaniFIS:
    """Inputs (crisp)                          Linguistic terms
         audio : P(fake) from GMM + Bayes, 0..1   Low, Medium, High
         sync  : lip-sync score, 0..1             Poor, Fair, Good   (optional)
         snr   : channel quality, 0..45 dB        Poor, Fair, Good
       Output
         risk  : 0..100                           VeryLow, Low, Medium, High, VeryHigh
    """

    U = np.linspace(0, 100, 501)               # output universe of discourse
    OUT = {"VeryLow": (0, 0, 10, 25), "Low": (10, 27, 45), "Medium": (30, 50, 70),
           "High": (55, 73, 90), "VeryHigh": (75, 90, 100, 100)}

    # (audio, sync, snr) -> risk.  None = that input is not used by the rule.
    RULES = [
        (("High", None, "Good"), "VeryHigh"),
        (("High", None, "Fair"), "High"),
        (("High", None, "Poor"), "Medium"),
        (("High", "Poor", None), "VeryHigh"),
        (("Medium", None, "Good"), "Medium"),
        (("Medium", "Poor", None), "High"),
        (("Medium", "Fair", None), "Medium"),
        (("Medium", "Good", None), "Low"),
        (("Low", None, "Good"), "VeryLow"),
        (("Low", None, "Poor"), "Low"),
        (("Low", "Good", None), "VeryLow"),
        (("Low", "Fair", None), "Low"),
        (("Low", "Poor", None), "High"),      # real voice + wrong lips -> face deepfake
    ]

    def __init__(self, **params):
        self.p = {**DEFAULT, **params}

    def fuzzify(self, audio, sync, snr):
        """Crisp inputs -> membership degree in every linguistic term."""
        p = self.p
        lo, hi = p["a_lo"], p["a_hi"]
        mid = (lo + hi) / 2
        mu = {"audio": {"Low": trapmf(audio, -1, 0, lo - 0.1, mid),
                        "Medium": trimf(audio, lo - 0.1, mid, hi + 0.1),
                        "High": trapmf(audio, mid, hi + 0.1, 1, 2)},
              "snr": {"Poor": trapmf(snr, -10, 0, 10, 18),
                      "Fair": trimf(snr, 10, 20, 30),
                      "Good": trapmf(snr, 22, 30, 50, 60)}}
        if sync is not None:
            slo, shi = p["s_lo"], p["s_hi"]
            smid = (slo + shi) / 2
            mu["sync"] = {"Poor": trapmf(sync, -1, 0, slo, smid),
                          "Fair": trimf(sync, slo, smid, shi),
                          "Good": trapmf(sync, smid, shi, 1, 2)}
        return mu

    def infer(self, audio, sync=None, snr=30.0, return_detail=False):
        """Run the rules and defuzzify. Returns (centroid, mean of maxima)."""
        mu = self.fuzzify(audio, sync, snr)
        agg = np.zeros_like(self.U)
        fired = []
        for (a, s, q), out in self.RULES:
            if s is not None and "sync" not in mu:
                continue                                   # no video -> skip lip-sync rules

            strength = mu["audio"][a]                      # AND = min
            if s is not None:
                strength = f_and(strength, mu["sync"][s])
            if q is not None:
                strength = f_and(strength, mu["snr"][q])
            strength = float(strength)

            if strength > 0:
                mf = self.OUT[out]
                shape = trapmf(self.U, *mf) if len(mf) == 4 else trimf(self.U, *mf)
                agg = f_or(agg, np.minimum(strength, shape))   # clip (min), aggregate (max)
                fired.append(((a, s, q), out, strength))

        centroid = float((agg * self.U).sum() / agg.sum()) if agg.sum() > 0 else 50.0
        mom = float(self.U[agg >= agg.max() - 1e-9].mean()) if agg.max() > 0 else 50.0
        if return_detail:
            return dict(centroid=centroid, mom=mom, agg=agg, fired=fired, mu=mu)
        return centroid, mom

    def decide(self, audio, sync=None, snr=30.0, method="centroid"):
        """Risk score and 0/1 decision (1 = fake)."""
        c, m = self.infer(audio, sync, snr)
        r = c if method == "centroid" else m
        return r, int(r >= self.p["threshold"])
