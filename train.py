"""
train.py - train VoiceGuard and evaluate it honestly on YOUR labelled clips
=========================================================================

Run (after `python -m voiceguard.data`):

    python train.py

What happens, in order
----------------------
  1. Load the examples and compute their features (cached in cache/feats.pkl)
  2. GENETIC ALGORITHM (Unit 3) picks the feature blocks and GMM size
  3. LEAVE-ONE-FILE-OUT test: each of your files is judged by a model that
     never saw any part of it - as recorded, with noise added, and re-saved as MP3
  4. BAYES' RULE calibration (Unit 1): GMM score -> P(fake)
  5. BAYESIAN NETWORK fusion (Unit 1) of GMM, Naive Bayes and signal quality
  6. FUZZY risk score (Unit 2) with breakpoints tuned by PSO (Unit 3)
  7. Final model trained on everything -> results/model.pkl, results/results.json
"""
import json
import os
import pickle
import sys
import time

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from voiceguard import features as F
from voiceguard.audio import load_any, canon, _ffmpeg_encode, _ffmpeg_decode
from voiceguard.bayes import GaussianNaiveBayes, FusionBayesNet, posterior_fake
from voiceguard.data import user_files
from voiceguard.evo import GeneticAlgorithm, ParticleSwarm
from voiceguard.fuzzy_risk import FuzzyRisk, DEFAULT
from voiceguard.gmm_em import GMMDetector
from voiceguard.metrics import eer


# =============================================================================
# Settings
# =============================================================================
OUT = "results"                    # where the model and results are written
K_CODE = [8, 16, 32, 64]           # number of Gaussians for GA gene code 0..3
FUZZY_PARAMS = ["g_lo", "g_hi", "n_lo", "n_hi", "threshold"]   # tuned by PSO

_t0 = time.time()


def log(*a):
    """Print with the elapsed time in front."""
    print(f"[{time.time() - _t0:5.0f}s]", *a, flush=True)


# =============================================================================
# Helpers: data -> detectors
# =============================================================================
def frames(S, blocks, cls, n, seed=0):
    """Up to n random speech frames of class `cls` (0 real / 1 fake) from examples S."""
    X = [F.stack(f["feats"], blocks)[f["mask"]] for f in S if f["label"] == cls]
    if not X:
        n_values = sum(F.stack(S[0]["feats"], [b]).shape[1] for b in blocks)
        return np.zeros((0, n_values))
    X = np.vstack(X)
    r = np.random.default_rng(seed)
    return X[r.choice(len(X), min(n, len(X)), replace=False)]


def train_det(blocks, k, ext_set, usr_set, n_ext=25000, n_usr=15000):
    """Train a real-vs-fake GMM detector on frames from external + user examples."""
    X_real = np.vstack([frames(ext_set, blocks, 0, n_ext), frames(usr_set, blocks, 0, n_usr)])
    X_fake = np.vstack([frames(ext_set, blocks, 1, n_ext), frames(usr_set, blocks, 1, n_usr)])
    return GMMDetector(k).fit(X_real, X_fake)


def clip_score(det, f, blocks):
    """'Fake-ness' score of one example (higher = more likely fake)."""
    return -det.llr(F.stack(f["feats"], blocks)[f["mask"]])


def utt(S):
    """Naive Bayes input: one utterance vector per example."""
    return np.array([F.utterance_vector(f["feats"], f["mask"], f["pros"]) for f in S])


def decode(c):
    """GA chromosome -> (list of feature blocks, number of Gaussians)."""
    return [b for b, g in zip(F.BLOCKS, c[:7]) if g], K_CODE[2 * c[7] + c[8]]


# =============================================================================
# Helpers: the two "disguises" used in the leave-one-file-out test
# =============================================================================
def mp3(x):
    """Re-save the clip as a 128 kb/s MP3."""
    encoded = _ffmpeg_encode(x, ["-c:a", "libmp3lame", "-b:a", "128k"], "mp3", check=False)
    return _ffmpeg_decode(encoded, check=False).copy()


def noisy(x, snr=25):
    """Add background noise at 25 dB signal-to-noise ratio."""
    r = np.random.default_rng(5)
    p = np.mean(x ** 2)
    return (x + r.normal(0, np.sqrt(p / 10 ** (snr / 10)), len(x))).astype(np.float32)


CONDS = {"as-is": lambda x: x, "noise": noisy, "mp3": mp3}


def describe(y, det, nb, blocks):
    """All the evidence about one clip that the fusion stages need."""
    feats, mask = F.frame_features(y)
    frame_llr = det.frame_llr(F.stack(feats, blocks))

    # average score of every 0.3 s segment (30 frames) that contains speech
    seg = [frame_llr[i:i + 30][mask[i:i + 30]].mean()
           for i in range(0, len(frame_llr) - 29, 30) if mask[i:i + 30].sum() >= 5]

    u = F.utterance_vector(feats, mask, F.prosody(y))

    # signal-to-noise estimate: loud frames vs quiet frames
    e = np.sqrt(np.mean(y[: len(y) // 80 * 80].reshape(-1, 80) ** 2, 1)) + 1e-9
    snr = float(np.clip(20 * np.log10(np.percentile(e, 95) / (np.percentile(e, 10) + 1e-9)), 0, 45))

    return dict(llr=float(frame_llr[mask].mean()),
                seg=[float(s) for s in seg],
                cons=float(np.mean(np.array(seg) < 0)) if seg else 0.5,
                nb=float(nb.predict_proba(u[None])[0, 1]),
                snr=snr)


# =============================================================================
# Main
# =============================================================================
def main():
    os.makedirs(OUT, exist_ok=True)
    R = {}                                   # everything that goes into results.json

    # -------------------------------------------------------------------------
    # 1. Load examples and features
    # -------------------------------------------------------------------------
    ext = pickle.load(open("cache/external.pkl", "rb"))
    usr = pickle.load(open("cache/user.pkl", "rb"))
    if os.path.exists("cache/feats.pkl") and len(pickle.load(open("cache/feats.pkl", "rb"))[1]) == len(usr):
        fe, fu = pickle.load(open("cache/feats.pkl", "rb"))
    else:
        fe, fu = F.extract_all(ext), F.extract_all(usr)
        pickle.dump((fe, fu), open("cache/feats.pkl", "wb"))

    for f, i in zip(fe, ext):                # attach labels / groups to the features
        f.update(i)
    for f, i in zip(fu, usr):
        f.update(i)

    files = user_files()
    names = [os.path.basename(f) for f, _ in files]
    R["files"] = [dict(name=n, label="fake" if l else "real") for n, (_, l) in zip(names, files)]
    log(f"{len(files)} user files, {len(fu)} user windows, {len(fe)} external clips")

    ext_tr = [f for f in fe if f["split"] == "train"]
    ext_dev = [f for f in fe if f["split"] == "dev"]
    ext_te = [f for f in fe if f["split"] == "test"]

    # -------------------------------------------------------------------------
    # 2. Genetic algorithm: which feature blocks, how many Gaussians?
    # -------------------------------------------------------------------------
    log("Genetic algorithm: which feature blocks, how many Gaussians?")

    # split YOUR files into 2 folds, alternating within each class
    fold = {n: i % 2 for i, n in enumerate([n for n, (_, l) in zip(names, files) if l == 0])}
    fold.update({n: i % 2 for i, n in enumerate([n for n, (_, l) in zip(names, files) if l == 1])})

    def fitness(c):
        blocks, k = decode(c)

        # (a) error on held-out external voices, model trained on external data only
        d = train_det(blocks, k, ext_tr, fu, 10000, 0)
        e_dev = eer([clip_score(d, f, blocks) for f in ext_dev], [f["label"] for f in ext_dev])

        # (b) 2-fold error on YOUR files
        s, y = [], []
        for k_ in (0, 1):
            tr = [f for f in fu if fold[f["group"]] != k_]
            te = [f for f in fu if fold[f["group"]] == k_ and not f["aug"]]
            d = train_det(blocks, k, ext_tr, tr, 10000, 8000)
            s += [clip_score(d, f, blocks) for f in te]
            y += [f["label"] for f in te]
        e_usr = eer(s, y)

        fit = 1 - 0.5 * (e_dev + e_usr) - 0.01 * len(blocks)     # small penalty per block
        log(f"   {''.join(map(str, c))} {'+'.join(blocks):32s} K={k:2d} "
            f"extDevEER={e_dev:.3f} yourFilesEER={e_usr:.3f} fit={fit:.3f}")
        return fit

    ga = GeneticAlgorithm(fitness, n_genes=9, pop=12, gens=8, patience=4, seed=3)
    best, best_fit = ga.run()
    BL, K = decode(best)
    R["ga"] = dict(blocks=BL, K=K, fitness=float(best_fit), log=ga.log, evaluated=len(ga.cache))
    log("GA chose", BL, "K =", K)

    # -------------------------------------------------------------------------
    # 3. Leave-one-file-out evaluation
    # -------------------------------------------------------------------------
    log("Leave-one-file-out evaluation")
    raw = {n: load_any(f) for n, (f, _) in zip(names, files)}

    lofo = []
    for n, (f, lab) in zip(names, files):
        # train WITHOUT any window of file n
        tr_u = [x for x in fu if x["group"] != n]
        det = train_det(BL, K, ext_tr + ext_dev, tr_u)
        trS = ext_tr + ext_dev + tr_u
        nb = GaussianNaiveBayes().fit(utt(trS), np.array([x["label"] for x in trS]))

        # judge file n as recorded and in both disguises
        for c, disguise in CONDS.items():
            d = describe(canon(disguise(raw[n])), det, nb, BL)
            lofo.append(dict(file=n, label=lab, cond=c, **d))
        log(f"   {n[:40]:40s} {'FAKE' if lab else 'real'}  LLR as-is={lofo[-3]['llr']:+.2f} "
            f"noise={lofo[-2]['llr']:+.2f} mp3={lofo[-1]['llr']:+.2f}")
    R["lofo"] = [{k: v for k, v in r.items() if k != "seg"} for r in lofo]

    # -------------------------------------------------------------------------
    # 4. Bayes' rule: calibrate the GMM score into P(fake)
    # -------------------------------------------------------------------------
    L = np.array([r["llr"] for r in lofo])
    Y = np.array([r["label"] for r in lofo])

    def nll(w):
        """Logistic loss of z = w0 * LLR + w1 (calibrated log p(x|real)/p(x|fake)),
        with a small penalty that keeps w0 near 1."""
        z = w[0] * L + w[1]
        return np.sum(np.logaddexp(0, z) - (1 - Y) * z) + 0.5 * (w[0] - 1) ** 2

    cal = minimize(nll, [1.0, 0.0]).x
    for r in lofo:
        r["p_gmm"] = float(posterior_fake(cal[0] * r["llr"] + cal[1], 0.5))
    R["calibration"] = dict(a=float(cal[0]), b=float(cal[1]))

    # -------------------------------------------------------------------------
    # 5. Bayesian network fusion
    # -------------------------------------------------------------------------
    A = np.digitize([r["p_gmm"] for r in lofo], [0.3, 0.7])     # GMM says real / unsure / fake
    Lb = np.digitize([r["nb"] for r in lofo], [0.3, 0.7])       # Naive Bayes says ...
    Q = np.array([int(r["snr"] >= 20) for r in lofo])           # recording quality good?
    bn = FusionBayesNet(prior_fake=0.5).fit(Y, Q, A, Lb)
    for r, a, l, q in zip(lofo, A, Lb, Q):
        r["p_bn"] = float(bn.query_fake({"A": int(a), "L": int(l), "Q": int(q)}))

    # -------------------------------------------------------------------------
    # 6. Fuzzy risk score, breakpoints tuned by particle swarm optimisation
    # -------------------------------------------------------------------------
    def cost(x):
        """Balanced error of the fuzzy verdicts for fuzzy parameters x."""
        p = dict(zip(FUZZY_PARAMS, x))
        if p["g_hi"] - p["g_lo"] < 0.1 or p["n_hi"] - p["n_lo"] < 0.1:
            return 1.0                                           # constraint violated
        fz = FuzzyRisk(**p)
        pred = np.array([fz.infer(r["p_gmm"], r["nb"], r["cons"])[0] >= p["threshold"] for r in lofo])
        return 0.5 * (np.mean(pred[Y == 0]) + np.mean(~pred[Y == 1]))

    x0 = np.array([DEFAULT[n] for n in FUZZY_PARAMS])           # intuition values
    pso = ParticleSwarm(cost, [0.05, 0.4, 0.05, 0.4, 25], [0.5, 0.95, 0.5, 0.95, 75], n=16, iters=25, seed=4)
    bx, bc = pso.run(x0=x0)
    FZ = dict(zip(FUZZY_PARAMS, map(float, bx)))

    fz = FuzzyRisk(**FZ)
    for r in lofo:
        r["risk"], r["risk_mom"] = fz.infer(r["p_gmm"], r["nb"], r["cons"])
        r["verdict"] = "FAKE" if r["risk"] >= FZ["threshold"] else "REAL"
    R["fuzzy"] = dict(intuition=DEFAULT, pso=FZ, cost_intuition=float(cost(x0)), cost_pso=float(bc),
                      pso_log=pso.log)
    R["lofo"] = [{k: v for k, v in r.items() if k != "seg"} for r in lofo]

    summary = {}
    for c in CONDS:
        rows = [r for r in lofo if r["cond"] == c]
        summary[c] = dict(correct=int(sum((r["verdict"] == "FAKE") == (r["label"] == 1) for r in rows)),
                          total=len(rows),
                          gmm_only_correct=int(sum((r["llr"] < 0) == (r["label"] == 1) for r in rows)))
    R["summary"] = summary
    log("Leave-one-file-out summary:", summary)

    # -------------------------------------------------------------------------
    # 7. Final model on everything
    # -------------------------------------------------------------------------
    log("Final model on everything")
    det = train_det(BL, K, ext_tr + ext_dev, fu, 30000, 20000)
    trS = ext_tr + ext_dev + fu
    nb = GaussianNaiveBayes().fit(utt(trS), np.array([x["label"] for x in trS]))

    test_scores = [clip_score(det, f, BL) for f in ext_te]
    R["external_test_eer"] = float(eer(test_scores, [f["label"] for f in ext_te]))
    R["em_history"] = dict(real=det.g_bona.history, fake=det.g_spoof.history)
    log("external held-out voices EER:", round(R["external_test_eer"], 3))

    pickle.dump(dict(det=det, nb=nb, blocks=BL, cal=cal, bn=bn, fuzzy=FZ), open(f"{OUT}/model.pkl", "wb"))
    json.dump(R, open(f"{OUT}/results.json", "w"), indent=1, default=float)
    log("done")


if __name__ == "__main__":
    main()
