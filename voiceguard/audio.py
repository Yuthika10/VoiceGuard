"""
voiceguard/audio.py
===================
Loading audio files and the CANONICAL CHANNEL.

Why this file exists
--------------------
The ElevenLabs fakes are 44.1 kHz MP3s with perfect digital silence between
words. The genuine clips are WhatsApp Opus voice notes with room noise. A model
trained on them directly would learn "MP3 = fake, WhatsApp = real" - a
file-format detector, not a deepfake detector.

The fix
-------
EVERY clip (training or detection, real or fake, any format) is pushed through
the same chain before any feature is computed:

    any format -> mono 16 kHz -> Opus voice-note codec (24 kb/s) -> 8 kHz
               -> 80 Hz high-pass -> loudness normalised
               -> + noise floor at a fixed level (hides "digital silence")

After this, all clips share the same bandwidth, codec and noise floor, so the
model has to find differences in the VOICE itself.

Contents
--------
    FFMPEG            path of the ffmpeg program used for decoding/encoding
    load_any()        any audio/video file  -> numpy array (16 kHz, mono)
    opus_roundtrip()  encode + decode with the Opus voice-note codec
    canon()           the canonical channel described above
    augment()         random reverb / noise / MP3 used only during training
"""
import os
import subprocess

import librosa
import numpy as np
from scipy.signal import butter, sosfilt


# =============================================================================
# Settings
# =============================================================================
SR = 8000          # sample rate after the canonical channel (phone bandwidth)
LOAD_SR = 16000    # sample rate files are decoded to before the channel


# =============================================================================
# Finding ffmpeg
# =============================================================================
def _find_ffmpeg():
    """Return the path of an ffmpeg executable.

    Order of preference:
      1. the VG_FFMPEG environment variable, if set
      2. an ffmpeg installed on the system (on PATH)
      3. the copy bundled with the `imageio-ffmpeg` pip package
         (no separate install needed, works on Windows)
    """
    import shutil

    if os.environ.get("VG_FFMPEG"):
        return os.environ["VG_FFMPEG"]

    exe = shutil.which("ffmpeg")
    if exe:
        return exe

    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise SystemExit("ffmpeg not found. Run:  pip install imageio-ffmpeg")


FFMPEG = _find_ffmpeg()

# 4th-order Butterworth high-pass filter at 80 Hz (removes rumble / DC offset)
_HP = butter(4, 80 / (SR / 2), "high", output="sos")


# =============================================================================
# Small ffmpeg helpers (raw float32 samples in and out through pipes)
# =============================================================================
def _ffmpeg_encode(samples, codec_args, out_format, check=True):
    """Encode 16 kHz mono float32 samples with ffmpeg; return the encoded bytes."""
    cmd = [FFMPEG, "-v", "error", "-f", "f32le", "-ar", "16000", "-ac", "1", "-i", "-",
           *codec_args, "-f", out_format, "-"]
    return subprocess.run(cmd, input=samples.astype(np.float32).tobytes(),
                          capture_output=True, check=check).stdout


def _ffmpeg_decode(encoded, check=True):
    """Decode encoded bytes back to 16 kHz mono float32 samples."""
    cmd = [FFMPEG, "-v", "error", "-i", "-", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]
    raw = subprocess.run(cmd, input=encoded, capture_output=True, check=check).stdout
    return np.frombuffer(raw, np.float32)


def _match_length(y, n):
    """Zero-pad or trim `y` so it has exactly `n` samples (codecs add/remove a few)."""
    return np.pad(y, (0, max(0, n - len(y))))[:n]


# =============================================================================
# Public functions
# =============================================================================
def load_any(path, sr=LOAD_SR):
    """Read ANY audio or video file (mp3, ogg/opus, wav, m4a, mp4 ...).

    Returns a mono float32 numpy array at sample rate `sr`.
    """
    cmd = [FFMPEG, "-v", "error", "-i", path, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def opus_roundtrip(x16, bitrate="24k"):
    """Compress and decompress 16 kHz audio with Opus, the WhatsApp voice-note codec."""
    encoded = _ffmpeg_encode(x16, ["-c:a", "libopus", "-b:a", bitrate, "-application", "voip"], "ogg")
    decoded = _ffmpeg_decode(encoded)
    return _match_length(decoded, len(x16))


def canon(x16, seed=0, floor_db=-50.0):
    """The canonical channel (see the top of this file).

    x16      : audio at 16 kHz
    seed     : seed for the added noise floor (detection always uses 0,
               so the same file always gives the same result)
    floor_db : noise floor relative to the speech level
    Returns  : float32 audio at 8 kHz
    """
    rng = np.random.default_rng(seed)

    # 1. peak-normalise so every clip enters the codec at the same level
    x16 = x16 / (np.abs(x16).max() + 1e-9) * 0.7

    # 2. WhatsApp-style Opus compression
    y = opus_roundtrip(x16)

    # 3. down to phone bandwidth (8 kHz) and remove low rumble
    y = librosa.resample(y, orig_sr=16000, target_sr=SR)
    y = sosfilt(_HP, y)

    # 4. loudness-normalise: RMS = 0.1 (about -20 dBFS)
    y = y / (np.sqrt(np.mean(y ** 2)) + 1e-9) * 0.1

    # 5. add a fixed noise floor so "perfect digital silence" cannot be used as a clue
    noise_std = 0.1 * 10 ** (floor_db / 20) / 0.1 * 0.1     # = 0.1 x 10^(floor_db/20)
    y = y + rng.normal(0, noise_std, len(y))

    return y.astype(np.float32)


def augment(x16, rng):
    """Random extra variation, applied BEFORE canon() during training only.

    Simulates a clip being re-recorded or forwarded:
      * 30 %: small-room reverb
      * 60 %: background noise at 15-40 dB SNR
      * 30 %: an extra MP3 compression (32 / 64 / 128 kb/s)
    """
    x = x16.copy()

    # --- room reverb: convolve with a decaying random impulse response
    if rng.random() < 0.3:
        n = int(rng.uniform(0.05, 0.3) * 16000)                       # 50-300 ms long
        white = rng.normal(0, 1, n)          # (random draws kept in their original order)
        decay = np.exp(-np.arange(n) / (rng.uniform(0.02, 0.07) * 16000))
        rir = white * decay
        rir[0] = 1
        x = np.convolve(x, rir / np.abs(rir).sum() * 3)[: len(x)]

    # --- background noise
    if rng.random() < 0.6:
        snr = rng.uniform(15, 40)
        power = np.mean(x ** 2) + 1e-12
        x = x + rng.normal(0, np.sqrt(power / 10 ** (snr / 10)), len(x))

    # --- extra MP3 compression
    if rng.random() < 0.3:
        bitrate = rng.choice(["32k", "64k", "128k"])
        encoded = _ffmpeg_encode(x, ["-c:a", "libmp3lame", "-b:a", bitrate], "mp3", check=False)
        y = _ffmpeg_decode(encoded, check=False)
        if len(y) > 0:
            x = _match_length(y, len(x))

    return x.astype(np.float32)
