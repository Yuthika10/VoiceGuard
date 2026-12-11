"""
fuzzy_graphs.py - draw the 4 fuzzy graphs for one clip
Usage:  python fuzzy_graphs.py clip.ogg
"""
import sys
import pickle
import numpy as np
import matplotlib.pyplot as plt

from detect import analyse
from voiceguard.fuzzy_risk import FuzzyRisk
from voiceguard.fuzzy_fis import trimf, trapmf

# ---------------------------------------------------------------- 1. run the detector on the clip
model = pickle.load(open("results/model.pkl", "rb"))
result = analyse(sys.argv[1], model)

inputs = {"GMM P(fake)": result["p_gmm"],                        # input 1
          "Naive Bayes P(fake)": result["p_nb"],                 # input 2
          "Share of fake segments": result["cons"]}              # input 3

# ---------------------------------------------------------------- 2. run the fuzzy system
fuzzy = FuzzyRisk(**model["fuzzy"])
out = fuzzy.infer(result["p_gmm"], result["p_nb"], result["cons"], detail=True)

# ---------------------------------------------------------------- 3. draw
x = np.linspace(0, 1, 200)
fig, axes = plt.subplots(2, 2, figsize=(12, 7))

# graphs 1-3: the input membership functions (same shape for all three inputs)
for ax, (name, value) in zip(axes.flat, inputs.items()):
    ax.plot(x, trapmf(x, -1, 0, 0.3, 0.5), label="Low")          # Low  : 1 until 0.3, 0 at 0.5
    ax.plot(x, trimf(x, 0.3, 0.5, 0.7), label="Medium")          # Medium: triangle 0.3-0.5-0.7
    ax.plot(x, trapmf(x, 0.5, 0.7, 1, 2), label="High")          # High : 0 until 0.5, 1 from 0.7
    ax.axvline(value, color="black", linestyle="--")             # where this clip's value falls
    ax.set_title(f"Input: {name} = {value:.2f}")
    ax.legend()

# graph 4: the output - the 5 output membership functions, the fired rules combined, and the centroid
ax = axes[1, 1]
for term, points in FuzzyRisk.OUT.items():                       # VeryLow, Low, Medium, High, VeryHigh
    shape = trapmf(fuzzy.U, *points) if len(points) == 4 else trimf(fuzzy.U, *points)
    ax.plot(fuzzy.U, shape, label=term)                          # outline of each output term
ax.fill_between(fuzzy.U, out["agg"], color="gray", alpha=0.4)    # combined output shape (fired rules)
ax.axvline(out["centroid"], color="red", linewidth=3)            # centroid = risk score
ax.axvline(50, color="gray", linestyle=":")                      # decision threshold
verdict = "DEEPFAKE" if out["centroid"] >= 50 else "REAL"
ax.set_title(f"Output: risk = {out['centroid']:.1f}  ->  {verdict}")
ax.set_xlabel("risk score (0-100)")
ax.set_ylim(0, 1.3)                                              # room for the legend
ax.legend(fontsize=8, ncol=5, loc="upper center")

plt.tight_layout()
plt.savefig("results/fuzzy_graphs.png")
print("Rules fired:", out["fired"])
print("Risk:", round(out["centroid"], 1), "->", verdict)
print("Saved results/fuzzy_graphs.png")