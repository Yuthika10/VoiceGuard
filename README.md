# VoiceGuard: real voice or AI deepfake?

VoiceGuard tells real human voice recordings (for example WhatsApp voice notes) from AI-generated
voices (for example ElevenLabs). It was built from 11 labelled clips: 6 ElevenLabs fakes and
5 real recordings. Every algorithm is from the Intelligent Systems-II syllabus, written from scratch.

## Result
Every one of the 11 clips was judged by a model trained **without any part of that clip**
(leave-one-file-out). Each clip was also tested in two disguises: with background noise added,
and re-saved as MP3.

| Test | Final verdict (fusion) | GMM alone, raw threshold 0 |
|---|---|---|
| As recorded | 11 / 11 | 10 / 11 |
| + background noise | 11 / 11 | 11 / 11 |
| Re-saved as MP3 | 11 / 11 | 10 / 11 |

See `results/lofo.png`. On 29 *other* AI voices and real speakers it never saw (external test
set), the error rate is 18.9%. VoiceGuard is tuned to your recording setup; it is not a universal detector.

## Run (Windows / Mac / Linux)
1. Install Python 3.10-3.12.
2. In this folder (ffmpeg comes bundled with `imageio-ffmpeg`; no separate install needed):
```
pip install numpy scipy scikit-learn librosa soundfile pyworld matplotlib imageio-ffmpeg "setuptools<81"
python detect.py data/fake                       # check every clip in a folder
python detect.py "data/real/some voice note.ogg" --segments
python detect.py any_new_clip.mp3
```
## Code map (suggested reading order)
| File | What it does |
|---|---|
| `detect.py` | Start here: the whole pipeline for one clip, step by step |
| `voiceguard/audio.py` | Loading files + the canonical channel that removes file-format clues |
| `voiceguard/features.py` | MFCC, LFCC, spectral, phase and prosody features |
| `voiceguard/gmm_em.py` | GMM trained with EM; real-vs-fake detector (Unit 1) |
| `voiceguard/bayes.py` | Bayes' rule, Naive Bayes, Bayesian network (Unit 1) |
| `voiceguard/fuzzy_risk.py` | The 11-rule Mamdani risk score (Unit 2); building blocks in `fuzzy_fis.py` |
| `voiceguard/evo.py` | Genetic algorithm and particle swarm (Unit 3) |
| `voiceguard/markov.py` | HMM timeline (Unit 4) |
| `voiceguard/data.py` | Builds the training examples |
| `voiceguard/metrics.py` | Equal error rate, accuracy |
| `train.py` | GA search, leave-one-file-out test, fusion tuning, final model |
| `make_figure.py` | Draws `results/lofo.png` |

Every file starts with a description of what it contains, and is divided into
clearly labelled sections.

## Add more clips and retrain (makes it better)
Put new genuine recordings in `data/real/` and new AI clips in `data/fake/` (any format), then:
```
python -m voiceguard.data      # ~2 min
python train.py                # ~25 min: GA search, leave-one-file-out test, final model
python make_figure.py
```

## How it avoids cheating
The ElevenLabs files are 44 kHz MP3s with perfect digital silence between words. The WhatsApp
files are narrow-band Opus with room noise. A naive model would just learn "MP3 = fake".
So every clip, in training and in detection, first goes through the **same channel**
(`voiceguard/audio.py`: Opus voice-note codec, 8 kHz bandwidth, loudness normalised, fixed noise
floor). The noise and MP3 disguise tests check that the verdict does not flip.

## IS-2 concepts used
| Unit | Concept | Where |
|---|---|---|
| 1 | GMM + EM | `gmm_em.py`: one 32-Gaussian model of real speech, one of AI speech, frame log-likelihood ratio |
| 1 | Bayes' rule, quantifying uncertainty | LLR -> P(fake) with a prior (`--prior`) |
| 1 | Naive Bayes | prosody classifier (pitch, jitter, shimmer) |
| 1 | Bayesian network (enumeration) | fuses GMM verdict, Naive Bayes verdict and signal quality |
| 2 | Fuzzy logic, Mamdani FIS, centroid / MoM | `fuzzy_risk.py`: 11 rules -> 0-100 risk |
| 3 | Genetic algorithm | chooses feature blocks + number of Gaussians |
| 3 | Particle swarm optimisation | tunes the fuzzy breakpoints and threshold |
| 4 | Hidden Markov model | `--segments` timeline: which 0.3 s parts sound fake |

## Honest limits
* Only 11 source clips. If the real clips are all one person's voice, a fake of a *different*
  person may be easier to catch than a clone of *that* voice. Add other people's voice notes
  and clones of your own voice to test that.
* The calibration step was fitted on the leave-one-file-out scores, so the fused 33/33 is
  slightly optimistic. "GMM alone, raw threshold 0" uses no tuning on those labels.
* A different AI voice tool, or a fake played through a phone speaker and re-recorded, may
  need retraining with examples of it.
