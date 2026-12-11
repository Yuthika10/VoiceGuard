"""
make_figure.py - draw the leave-one-file-out results chart
==========================================================

Reads  results/results.json   (written by train.py)
Writes results/lofo.png

One row per clip. Each row has three markers - the clip's fuzzy risk score
as recorded, with background noise added, and re-saved as MP3 - and a dashed
line at the decision threshold (left = real, right = deepfake).
"""
import json

import matplotlib
matplotlib.use("Agg")                     # draw to a file, no window needed
import matplotlib.pyplot as plt


# =============================================================================
# Style
# =============================================================================
CONDITIONS = [  # (key in results.json, colour, marker, legend label)
    ("as-is", "#2a78d6", "o", "as recorded"),
    ("noise", "#eb6834", "s", "+ background noise"),
    ("mp3",   "#1baf7a", "^", "re-saved as MP3"),
]
GREY = "#52514e"


def short_name(name):
    """Readable label from a file name: voice name, WhatsApp time, or the file's own name."""
    if "ElevenLabs" in name:
        return "ElevenLabs " + name.split("_")[4]
    if "WhatsApp" in name:
        return "WhatsApp " + name.split("_at_")[1][:8].replace(".", ":")
    return name.split("-", 1)[1][:-4]


# =============================================================================
# Main
# =============================================================================
def main():
    R = json.load(open("results/results.json"))

    # rows: real clips first, each group sorted by risk
    rows = [r for r in R["lofo"] if r["cond"] == "as-is"]
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["label"], rows[i]["risk"]))

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)

    # one set of markers per test condition
    for key, colour, marker, label in CONDITIONS:
        risk = {r["file"]: r["risk"] for r in R["lofo"] if r["cond"] == key}
        ax.scatter([risk[rows[i]["file"]] for i in order], range(len(order)),
                   color=colour, marker=marker, s=36, zorder=3, label=label)

    # threshold line and shaded real / fake halves
    thr = R["fuzzy"]["pso"]["threshold"]
    ax.axvline(thr, color=GREY, lw=1.2, ls="--")
    ax.text(thr + 1, len(order) - 0.4, "threshold", fontsize=8, color=GREY)
    ax.axvspan(0, thr, color="#2a78d6", alpha=0.05)
    ax.axvspan(thr, 100, color="#eb6834", alpha=0.05)

    # labels and layout
    ytick_labels = [("[REAL] " if rows[i]["label"] == 0 else "[FAKE] ") + short_name(rows[i]["file"]) for i in order]
    ax.set_yticks(range(len(order)), ytick_labels, fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Fuzzy risk score (each file judged by a model that never saw it)")
    ax.set_title("Leave-one-file-out test on your 11 clips", loc="left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e6e5e0", lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig("results/lofo.png")


if __name__ == "__main__":
    main()
