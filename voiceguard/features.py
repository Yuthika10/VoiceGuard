"""
voiceguard/features.py
======================
Turns audio into numbers the models can learn from.

Two kinds of features
---------------------
1. FRAME features (one row per 25 ms frame, 10 ms apart), grouped in 7 BLOCKS
   so the genetic algorithm can switch whole blocks on or off:

     MFCC    13 mel-frequency cepstral coefficients (how speech "sounds")
     dMFCC   how the MFCCs change over time (delta)
     LFCC    13 linear-frequency cepstral coefficients (keeps high-frequency detail)
     dLFCC   delta of LFCC
     ddLFCC  delta-delta (acceleration) of LFCC
     SPEC    9 spectral-shape values: energy, centroid, flatness, roll-off,
             flux and the energy share of 4 frequency bands
     PHASE   14 phase-regularity values (vocoders rebuild phase artificially)

2. UTTERANCE features (one vector per clip), used by Naive Bayes:
   averages / spreads of LFCC + SPEC, plus PROSODY (pitch, jitter, shimmer).

Contents
--------
    BLOCKS            names of the 7 feature blocks
    frame_features()  audio -> {block: frames x values}, speech mask
    stack()           join selected blocks side by side
    prosody()         pitch and voice-quality statistics of a clip
    utterance_vector  one vector per clip for Naive Bayes
    extract_all()     run the above on a whole list of clips
"""
import os

import librosa
import numpy as np
import pyworld as pw
from scipy.fft import dct


# =============================================================================
# Settings (audio arrives here already at 8 kHz, see audio.canon)
# =============================================================================
SR = 8000       # sample rate
NFFT = 256      # FFT size
WIN = 200       # 25 ms analysis window
HOP = 80        # 10 ms between frames

BLOCKS = ["MFCC", "dMFCC", "LFCC", "dLFCC", "ddLFCC", "SPEC", "PHASE"]


# =============================================================================
# Filterbanks (computed once)
# =============================================================================
def _lin_fbank(n_filt=20):
    """Linear-frequency triangular filterbank for LFCC.

    Linear spacing keeps resolution at HIGH frequencies, where vocoder
    artefacts live - which is why LFCC beats MFCC in the ASVspoof challenges.
    """
    edges = np.linspace(0, SR / 2, n_filt + 2)
    bins = np.floor((NFFT + 1) * edges / SR).astype(int)
    fb = np.zeros((n_filt, NFFT // 2 + 1))
    for m in range(1, n_filt + 1):
        left, centre, right = bins[m - 1], bins[m], bins[m + 1]
        fb[m - 1, left:centre] = (np.arange(left, centre) - left) / max(centre - left, 1)
        fb[m - 1, centre:right] = (right - np.arange(centre, right)) / max(right - centre, 1)
    return fb


_LFB = _lin_fbank()                                                # linear filterbank (LFCC)
_MFB = librosa.filters.mel(sr=SR, n_fft=NFFT, n_mels=26)           # mel filterbank (MFCC)

# frequency bands (Hz) whose share of the energy goes into the SPEC block
_BANDS = [(0, 500), (500, 1500), (1500, 2500), (2500, 4000)]


# =============================================================================
# Frame-level features
# =============================================================================
def phase_features(Z):
    """PHASE block, from the complex spectrogram Z.

    Natural speech has a characteristic short-time phase structure. Vocoders
    (WORLD, Griffin-Lim, neural vocoders) regenerate phase and leave
    statistical traces that magnitude features (MFCC / LFCC) ignore.

      * instantaneous-frequency deviation (8 values): how far the phase advance
        from one frame to the next differs from what a steady tone would give,
        weighted by loudness, in 8 frequency bands
      * group-delay roughness (6 values): how jumpy the phase is across
        neighbouring frequencies, in the 6 lowest bands
    """
    phase = np.angle(Z)
    k = np.arange(Z.shape[0])[:, None]

    expected_advance = 2 * np.pi * k * HOP / NFFT
    dev = np.diff(phase, axis=1, prepend=phase[:, :1]) - expected_advance
    dev = np.abs(np.angle(np.exp(1j * dev)))                       # wrap to [0, pi]

    mag = np.abs(Z) + 1e-9
    group_delay = np.abs(np.angle(np.exp(1j * np.diff(phase, axis=0))))

    bands = np.array_split(np.arange(Z.shape[0]), 8)
    out = [(dev[b] * mag[b]).sum(0) / mag[b].sum(0) for b in bands]
    out += [group_delay[b[b < group_delay.shape[0]]].mean(0) for b in bands[:6]]
    return np.array(out).T


def frame_features(x):
    """Compute all 7 feature blocks for one clip.

    Returns
      feats : dict  block name -> array (n_frames x n_values)
      mask  : bool array, True for frames that contain speech
              (louder than 22 dB below the clip's loud parts)
    """
    # ---- spectrum
    Z = librosa.stft(x, n_fft=NFFT, hop_length=HOP, win_length=WIN, center=True)
    P = (np.abs(Z) ** 2).T + 1e-10                                 # power, frames x freqs

    # ---- cepstral coefficients (drop coefficient 0, which is just loudness)
    mfcc = dct(np.log(P @ _MFB.T), norm="ortho", axis=1)[:, 1:14]
    lfcc = dct(np.log(P @ _LFB.T), norm="ortho", axis=1)[:, 1:14]

    def delta(a):
        return librosa.feature.delta(a.T, width=5).T

    # ---- spectral shape
    freqs = np.linspace(0, SR / 2, P.shape[1])
    total = P.sum(1)
    centroid = (P * freqs).sum(1) / total
    flatness = np.exp(np.mean(np.log(P), 1)) / np.mean(P, 1)
    cumulative = np.cumsum(P, 1) / total[:, None]
    rolloff = freqs[np.argmax(cumulative >= 0.85, axis=1)]
    P_norm = P / total[:, None]
    flux = np.r_[0, np.sqrt((np.diff(P_norm, axis=0) ** 2).sum(1))]
    band_share = [P[:, (freqs >= lo) & (freqs < hi)].sum(1) / total for lo, hi in _BANDS]

    spec = np.column_stack([np.log(total), centroid / 1000, np.log(flatness), rolloff / 1000,
                            flux, *[np.log(b + 1e-8) for b in band_share]])

    # ---- speech / silence mask
    log_energy = np.log(total)
    mask = log_energy > (np.percentile(log_energy, 95) - 5.0)     # within ~22 dB of the peak

    feats = {"MFCC": mfcc, "dMFCC": delta(mfcc),
             "LFCC": lfcc, "dLFCC": delta(lfcc), "ddLFCC": delta(delta(lfcc)),
             "SPEC": spec, "PHASE": phase_features(Z)}
    return feats, mask


def stack(feats, blocks):
    """Put the chosen blocks side by side -> one matrix (frames x values)."""
    return np.hstack([feats[b] for b in blocks])


# =============================================================================
# Utterance-level features
# =============================================================================
def prosody(x):
    """Six voice-quality statistics of a clip. AI voices are often too regular.

      0  average pitch (log F0)
      1  pitch variation
      2  jitter   - small cycle-to-cycle pitch wobble
      3  share of voiced frames
      4  shimmer  - small frame-to-frame loudness wobble
      5  smoothness of the pitch contour
    """
    x64 = x.astype(np.float64)
    f0, t = pw.dio(x64, SR, frame_period=10.0)          # fast pitch estimate
    f0 = pw.stonemask(x64, f0, t, SR)                  # refined pitch
    voiced = f0 > 0
    if voiced.sum() < 5:
        return np.array([0, 0, 0, 0, 0, 0], float)

    log_f0 = np.log(f0[voiced])
    jitter = np.mean(np.abs(np.diff(f0[voiced]))) / np.mean(f0[voiced])

    rms = librosa.feature.rms(y=x, frame_length=WIN, hop_length=HOP)[0]
    voiced_rms = rms[: len(voiced)][voiced[: len(rms)]] + 1e-8
    shimmer = np.mean(np.abs(np.diff(np.log(voiced_rms))))

    return np.array([log_f0.mean(), log_f0.std(), jitter, voiced.mean(), shimmer,
                     np.std(np.diff(log_f0))], float)


def utterance_vector(feats, mask, pros):
    """One vector per clip for Naive Bayes: mean and spread of LFCC + SPEC
    over the speech frames, followed by the 6 prosody values."""
    F = np.hstack([feats["LFCC"], feats["SPEC"]])[mask]
    return np.r_[F.mean(0), F.std(0), pros]


# =============================================================================
# Batch extraction
# =============================================================================
def _one(x):
    """All features of one clip."""
    feats, mask = frame_features(x)
    return dict(feats=feats, mask=mask, pros=prosody(x))


def extract_all(items, workers=None):
    """Features for a list of items (each a dict with an "audio" entry).
    Uses all CPU cores, except on Windows where multiprocessing is unreliable."""
    if os.name == "nt":
        return [_one(it["audio"]) for it in items]
    from multiprocessing import Pool
    with Pool(workers) as p:
        return p.map(_one, [it["audio"] for it in items], chunksize=16)
