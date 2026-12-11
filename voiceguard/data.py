"""
voiceguard/data.py
==================
Builds the training examples. Every clip goes through audio.canon() first.

Two sources of examples
-----------------------
  user      YOUR labelled clips in data/real and data/fake (any audio format).
            Each file is cut into 4 s windows (2 s apart), and each window is
            also used twice more with random augmentation, so 11 files give a
            few hundred examples.

  external  extra examples so the model learns "AI voice vs human voice" in
            general, not just these particular speakers:
              real - TIMIT (16 speakers), AudioMNIST (20 speakers), LibriSpeech (3)
              fake - Kokoro-82M neural text-to-speech (2025), 29 voices
            Already processed and shipped as data/external_canon_8k.npz, so no
            download is needed.

Run
---
    python -m voiceguard.data       ->  cache/external.pkl and cache/user.pkl
"""
import glob
import json
import os

import librosa
import numpy as np
import soundfile as sf

from .audio import load_any, canon, augment, SR


# =============================================================================
# Paths
# =============================================================================
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # project folder
EXT = os.environ.get("VG_EXT", os.path.join(os.path.dirname(ROOT), "ext"))  # raw external datasets
AUDIO_EXT = (".wav", ".mp3", ".ogg", ".opus", ".m4a", ".aac", ".flac", ".webm", ".mp4")


# =============================================================================
# Helpers
# =============================================================================
def user_files():
    """List of (path, label) for every clip in data/real (label 0) and data/fake (label 1)."""
    out = []
    for label, folder in ((0, "real"), (1, "fake")):
        for f in sorted(glob.glob(os.path.join(ROOT, "data", folder, "*"))):
            if f.lower().endswith(AUDIO_EXT):
                out.append((f, label))
    return out


def windows(x, sr, win=4.0, hop=2.0):
    """Cut audio into overlapping windows of `win` seconds, `hop` seconds apart.
    Clips shorter than one window are returned whole."""
    W, H = int(win * sr), int(hop * sr)
    if len(x) <= W:
        return [x]
    return [x[s:s + W] for s in range(0, len(x) - W + 1, H)]


# =============================================================================
# Your own clips
# =============================================================================
def build_user(n_aug=2, seed=1):
    """Examples from data/real and data/fake.

    Every item is a dict: audio, label (0 real / 1 fake), group (file name),
    source ("user") and aug (True for augmented copies).
    """
    rng = np.random.default_rng(seed)
    items = []
    for file_idx, (f, label) in enumerate(user_files()):
        x = load_any(f)
        for win_idx, w in enumerate(windows(x, 16000)):
            # the window as it is
            items.append(dict(audio=canon(w, seed=file_idx * 1000 + win_idx), label=label,
                              group=os.path.basename(f), source="user", aug=False))
            # plus n_aug randomly augmented copies
            for _ in range(n_aug):
                items.append(dict(audio=canon(augment(w, rng), seed=rng.integers(1e9)), label=label,
                                  group=os.path.basename(f), source="user", aug=True))
    return items


# =============================================================================
# External datasets (only needed if you want to rebuild them from raw files)
# =============================================================================
def build_external(seed=2):
    """Examples from the raw external datasets in ../ext.

    Every item is a dict: audio, label, group (speaker / voice), source ("ext")
    and split ("train" / "dev" / "test", split by speaker so test voices are unseen).
    """
    rng = np.random.default_rng(seed)
    items = []

    def add(x16, label, speaker, split):
        if rng.random() < 0.5:                       # half of the clips get augmented
            x16 = augment(x16, rng)
        items.append(dict(audio=canon(x16, seed=rng.integers(1e9)), label=label,
                          group=speaker, source="ext", split=split))

    # ---- real: TIMIT sentences (each sentence, plus 6 random pairs per speaker)
    timit_split = {"dr1": "train", "dr2": "train", "dr3": "train", "dr4": "train", "dr5": "train",
                   "dr6": "dev", "dr7": "test", "dr8": "test"}
    for d in sorted(glob.glob(os.path.join(EXT, "timit", "timit", "dr*-*"))):
        spk = os.path.basename(d)
        sentences = [sf.read(f, dtype="float32")[0] for f in sorted(glob.glob(d + "/*.wav"))]
        for y in sentences:
            add(y, 0, "timit_" + spk, timit_split[spk[:3]])
        for _ in range(6):
            i, j = rng.choice(len(sentences), 2, replace=False)
            pair = np.concatenate([sentences[i], np.zeros(3200, np.float32), sentences[j]])
            add(pair, 0, "timit_" + spk, timit_split[spk[:3]])

    # ---- real: AudioMNIST - strings of 4-7 spoken digits
    meta = json.load(open(os.path.join(EXT, "amnist", "data", "audioMNIST_meta.txt")))   # speaker info
    amnist_split = {"57": "dev", "58": "dev", "24": "dev", "59": "test", "60": "test", "25": "test", "41": "test"}
    for k in sorted(os.listdir(os.path.join(EXT, "amnist", "data"))):
        fs = sorted(glob.glob(os.path.join(EXT, "amnist", "data", k, "*.wav")))
        if not fs:
            continue
        digits = [librosa.effects.trim(librosa.resample(sf.read(f, dtype="float32")[0],
                                                        orig_sr=48000, target_sr=16000), top_db=35)[0]
                  for f in fs[:60]]
        for _ in range(12):
            pick = rng.choice(len(digits), rng.integers(4, 8), replace=False)
            parts = [[digits[p], np.zeros(int(rng.uniform(0.05, 0.2) * 16000), np.float32)] for p in pick]
            add(np.concatenate(sum(parts, [])), 0, "amnist_" + k, amnist_split.get(k, "train"))

    # ---- real: LibriSpeech readers, 5 s windows
    libri_split = {"198": "train", "3436": "dev", "5703": "test"}
    for f in sorted(glob.glob(os.path.join(EXT, "librosa-data", "audio", "*-*-0000.ogg"))):
        if f.endswith(".hq.ogg"):
            continue
        reader = os.path.basename(f).split("-")[0]
        for w in windows(librosa.load(f, sr=16000)[0], 16000, 5.0, 2.5):
            add(w, 0, "libri_" + reader, libri_split[reader])

    # ---- fake: Kokoro neural text-to-speech (voices already split train / dev / test)
    for split in ("train", "dev", "test"):
        for f in sorted(glob.glob(os.path.join(EXT, "kokoro_fakes", split, "*.wav"))):
            y, sr = sf.read(f, dtype="float32")
            voice = os.path.basename(f).rsplit("_", 1)[0]
            add(librosa.resample(y, orig_sr=sr, target_sr=16000), 1, "kokoro_" + voice, split)

    return items


def load_packed_external(path=os.path.join(ROOT, "data", "external_canon_8k.npz")):
    """Load the external set shipped with the project (already passed through canon())."""
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    ends = np.cumsum(z["lens"])
    starts = ends - z["lens"]
    audio = z["audio"]                                   # decompress once
    return [dict(audio=audio[a:b].astype(np.float32) / 8000, **m) for a, b, m in zip(starts, ends, meta)]


# =============================================================================
# Command line: build both sets and save them to cache/
# =============================================================================
if __name__ == "__main__":
    import collections
    import pickle

    os.makedirs(os.path.join(ROOT, "cache"), exist_ok=True)

    # external examples: rebuild from raw data if it is available, else use the shipped copy
    if os.path.exists(os.path.join(EXT, "timit")) and os.path.exists(os.path.join(EXT, "kokoro_fakes")):
        ext = build_external()
    else:
        ext = load_packed_external()
    pickle.dump(ext, open(os.path.join(ROOT, "cache", "external.pkl"), "wb"))
    print(collections.Counter((i["split"], i["label"]) for i in ext))

    # your own examples
    usr = build_user()
    pickle.dump(usr, open(os.path.join(ROOT, "cache", "user.pkl"), "wb"))
    print(collections.Counter((i["group"][:20], i["label"]) for i in usr))
