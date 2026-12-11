"""
voiceguard/fuzzy_risk.py
========================
IS-2 Unit 2 - Mamdani fuzzy inference that turns VoiceGuard's evidence into
one 0-100 RISK SCORE.

Inputs (all between 0 and 1)                   Linguistic terms
    gmm  : P(fake) from the GMM detector         Low, Medium, High
    nb   : P(fake) from Naive Bayes (prosody)    Low, Medium, High
    cons : share of 0.3 s segments that sound    Few, Some, Most
           fake (how consistent the clip is)
Output
    risk : 0 .. 100                              VeryLow, Low, Medium, High, VeryHigh

The four Mamdani steps
----------------------
    1. Fuzzify    : each crisp input -> membership degree in each term
    2. Rules      : firing strength of a rule = min of its conditions (AND)
    3. Implication: clip the rule's output shape at that strength (min)
       Aggregation: combine all clipped shapes (max)
    4. Defuzzify  : centroid (centre of area) and mean of maxima
"""
import numpy as np

from .fuzzy_fis import trimf, trapmf


# Breakpoints chosen by the INTUITION method (PSO in train.py may refine them)
DEFAULT = dict(g_lo=0.3, g_hi=0.7, n_lo=0.3, n_hi=0.7, threshold=50.0)


class FuzzyRisk:

    # output universe: risk values 0, 0.2, 0.4, ... 100
    U = np.linspace(0, 100, 501)

    # output terms: 4 numbers = trapezoid, 3 numbers = triangle
    OUT = {"VeryLow": (0, 0, 10, 25),
           "Low": (10, 27, 45),
           "Medium": (30, 50, 70),
           "High": (55, 73, 90),
           "VeryHigh": (75, 90, 100, 100)}

    # IF gmm IS ... AND nb IS ... AND cons IS ...  THEN risk IS ...
    # (None = that input is not part of the rule)
    #       gmm       nb        cons        risk
    RULES = [
        (("High",   None,     "Most"),  "VeryHigh"),
        (("High",   "High",   None),    "VeryHigh"),
        (("High",   "Low",    None),    "High"),
        (("High",   None,     "Few"),   "Medium"),
        (("Medium", "High",   None),    "High"),
        (("Medium", "Medium", None),    "Medium"),
        (("Medium", "Low",    None),    "Low"),
        (("Low",    "High",   None),    "Medium"),
        (("Low",    None,     "Most"),  "Medium"),
        (("Low",    "Low",    None),    "VeryLow"),
        (("Low",    None,     "Few"),   "VeryLow"),
    ]

    def __init__(self, **p):
        self.p = {**DEFAULT, **p}

    # ------------------------------------------------------------ step 1
    @staticmethod
    def _three(x, lo, hi, names):
        """Membership of x in three overlapping terms (low / middle / high)."""
        mid = (lo + hi) / 2
        return {names[0]: float(trapmf(x, -1, 0, lo, mid)),
                names[1]: float(trimf(x, lo, mid, hi)),
                names[2]: float(trapmf(x, mid, hi, 1, 2))}

    def fuzzify(self, gmm, nb, cons):
        p = self.p
        return {"gmm": self._three(gmm, p["g_lo"], p["g_hi"], ("Low", "Medium", "High")),
                "nb": self._three(nb, p["n_lo"], p["n_hi"], ("Low", "Medium", "High")),
                "cons": self._three(cons, 0.3, 0.7, ("Few", "Some", "Most"))}

    # ------------------------------------------------------- steps 2 - 4
    def infer(self, gmm, nb, cons, detail=False):
        """Returns (centroid, mean_of_maxima); with detail=True also the fired rules."""
        mu = self.fuzzify(gmm, nb, cons)
        agg = np.zeros_like(self.U)
        fired = []

        for (g, n, c), out in self.RULES:
            # step 2: firing strength = min of the rule's conditions (AND)
            s = mu["gmm"][g]
            if n:
                s = min(s, mu["nb"][n])
            if c:
                s = min(s, mu["cons"][c])

            # step 3: clip the output shape (min) and add it to the total (max)
            if s > 0:
                mf = self.OUT[out]
                shape = trapmf(self.U, *mf) if len(mf) == 4 else trimf(self.U, *mf)
                agg = np.maximum(agg, np.minimum(s, shape))
                fired.append(((g, n, c), out, round(s, 3)))

        # step 4: defuzzify
        centroid = float((agg * self.U).sum() / agg.sum()) if agg.sum() else 50.0
        mom = float(self.U[agg >= agg.max() - 1e-9].mean()) if agg.max() else 50.0

        if detail:
            return dict(centroid=centroid, mom=mom, fired=fired, mu=mu, agg=agg)
        return centroid, mom
