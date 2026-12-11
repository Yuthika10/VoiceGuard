"""
detect.py - is a voice clip real or AI-generated?
================================================

Usage
-----
    python detect.py clip.mp3                # any format: mp3, ogg/opus (WhatsApp), wav, m4a, mp4
    python detect.py clip.ogg --segments     # also show a 0.3 s timeline of the clip
    python detect.py folder_of_clips/        # check every clip in a folder
    python detect.py clip.wav --prior 0.1    # if fakes are rare where you use it (Bayes' rule)

How a verdict is reached
------------------------
  1. canonical channel     every clip is processed exactly like the training data
  2. GMM detector          log-likelihood ratio, real vs fake      (Unit 1: GMM / EM)
  3. Bayes' rule           GMM score + prior -> P(fake)            (Unit 1)
  4. Naive Bayes           second opinion from pitch / prosody     (Unit 1)
  5. Bayesian network      fuses GMM, Naive Bayes and quality      (Unit 1)
  6. fuzzy risk 0-100      final score and verdict                 (Unit 2)
  7. HMM timeline          optional, with --segments               (Unit 4)
"""
import argparse
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from voiceguard import features as F
from voiceguard.audio import load_any, canon
from voiceguard.bayes import posterior_fake
from voiceguard.data import AUDIO_EXT
from voiceguard.fuzzy_risk import FuzzyRisk
from voiceguard.markov import SegmentHMM


# =============================================================================
# Analysis of one clip
# =============================================================================
def analyse(path, M, prior=0.5):
    """Run the full pipeline on one file. M = the trained model (results/model.pkl)."""

    # 1. canonical channel (same processing as during training)
    y = canon(load_any(path))

    # 2. GMM detector: score for every frame, then for the whole clip
    feats, mask = F.frame_features(y)
    frame_llr = M["det"].frame_llr(F.stack(feats, M["blocks"]))
    llr = float(frame_llr[mask].mean())

    #    ... and for every 0.3 s segment (30 frames) that contains speech
    seg = np.array([frame_llr[i:i + 30][mask[i:i + 30]].mean()
                    for i in range(0, len(frame_llr) - 29, 30) if mask[i:i + 30].sum() >= 5])
    cons = float(np.mean(seg < 0)) if len(seg) else 0.5          # share of fake-sounding segments

    # 3. Bayes' rule with the calibration learned in train.py
    a, b = M["cal"]
    p_gmm = float(posterior_fake(a * llr + b, prior))

    # 4. Naive Bayes on the whole-clip prosody vector
    p_nb = float(M["nb"].predict_proba(F.utterance_vector(feats, mask, F.prosody(y))[None])[0, 1])

    # 5. Bayesian network: GMM verdict + Naive Bayes verdict + recording quality
    e = np.sqrt(np.mean(y[: len(y) // 80 * 80].reshape(-1, 80) ** 2, 1)) + 1e-9
    snr = float(np.clip(20 * np.log10(np.percentile(e, 95) / np.percentile(e, 10)), 0, 45))
    bn = M["bn"]
    bn.prior_fake = prior
    p_bn = bn.query_fake({"A": int(np.digitize(p_gmm, [0.3, 0.7])),
                          "L": int(np.digitize(p_nb, [0.3, 0.7])),
                          "Q": int(snr >= 20)})

    # 6. fuzzy risk score and verdict
    risk, mom = FuzzyRisk(**M["fuzzy"]).infer(p_gmm, p_nb, cons)
    threshold = M["fuzzy"]["threshold"]
    verdict = "DEEPFAKE (AI-generated)" if risk >= threshold else "REAL (human)"
    margin = abs(risk - threshold)
    conf = "high" if margin > 25 else "medium" if margin > 10 else "LOW - treat with caution"

    return dict(llr=llr, p_gmm=p_gmm, p_nb=p_nb, p_bn=p_bn, risk=risk, mom=mom,
                cons=cons, seg=seg, verdict=verdict, conf=conf)


# =============================================================================
# Printing
# =============================================================================
def report(path, r, M, prior, show_segments):
    """Print the result of analyse() for one file."""
    print(f"\n=== {os.path.basename(path)}")
    print(f"GMM log-likelihood ratio (real vs fake) : {r['llr']:+.2f}")
    print(f"P(fake) from GMM, Bayes' rule           : {r['p_gmm']:.3f}   (prior {prior})")
    print(f"P(fake) from Naive Bayes (prosody)      : {r['p_nb']:.3f}")
    print(f"P(fake) from Bayesian network fusion    : {r['p_bn']:.3f}")
    print(f"0.3 s segments that sound fake          : {r['cons'] * 100:.0f}% of {len(r['seg'])}")
    print(f"Fuzzy risk score (centroid / MoM)       : {r['risk']:.1f} / {r['mom']:.1f}   "
          f"(threshold {M['fuzzy']['threshold']:.1f})")
    print(f"VERDICT: {r['verdict']}   confidence: {r['conf']}")

    # 7. optional HMM timeline: belief that each 0.3 s moment is fake
    if show_segments and len(r["seg"]):
        belief = SegmentHMM(p_stay=0.9).forward(M["cal"][0] * r["seg"] + M["cal"][1])[:, 1]
        print("timeline (HMM belief that this moment is fake):")
        print("  " + "".join("#" if b > 0.5 else "." for b in belief) + "   (# = fake, . = real, 0.3 s each)")


# =============================================================================
# Command line
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="Check whether voice clips are real or AI-generated.")
    ap.add_argument("path", help="an audio file, or a folder of audio files")
    ap.add_argument("--prior", type=float, default=0.5, help="how common fakes are (0-1), default 0.5")
    ap.add_argument("--segments", action="store_true", help="show the 0.3 s timeline")
    ap.add_argument("--model", default="results/model.pkl", help="trained model file")
    a = ap.parse_args()

    M = pickle.load(open(a.model, "rb"))

    if os.path.isdir(a.path):
        paths = [os.path.join(a.path, f) for f in sorted(os.listdir(a.path)) if f.lower().endswith(AUDIO_EXT)]
    else:
        paths = [a.path]

    for p in paths:
        r = analyse(p, M, a.prior)
        report(p, r, M, a.prior, a.segments)


if __name__ == "__main__":
    main()
