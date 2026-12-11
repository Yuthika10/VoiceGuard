# VoiceGuard — Deepfake Voice Detection for Phone Calls

VoiceGuard detects AI-cloned (deepfake) voices in phone-quality audio. For every clip it outputs a calibrated **probability that the voice is fake**, a **0–100 risk score**, and an optional **timeline showing which parts of the clip sound fake**.

Every model is implemented **from scratch in Python and NumPy** — no ML libraries.

## Results

| Test | Result |
|---|---|
| Real WhatsApp voice notes vs ElevenLabs-cloned clips (leave-one-file-out) | **33/33 correct**, including under added noise and MP3 compression |
| Held-out external speakers (never seen in training) | **18.9% equal error rate (EER)** |

## Architecture

```mermaid
flowchart TD
    A[Input audio clip] --> B[Canonical channel<br/>Opus round-trip · 8 kHz resample<br/>loudness and noise normalisation]
    B --> C[Spectral features<br/>feature blocks chosen by GA]
    B --> D[Prosody features<br/>pitch · jitter · shimmer]
    B --> Q[Signal quality<br/>SNR estimate]

    C --> E[GMM real speech<br/>32 Gaussians]
    C --> F[GMM AI speech<br/>32 Gaussians]
    E --> G[Frame log-likelihood ratio]
    F --> G
    G --> H[Bayes' rule with prior<br/>LLR → P fake]

    D --> I[Naive Bayes<br/>prosody classifier]

    H --> J[Bayesian network<br/>exact inference by enumeration]
    I --> J
    Q --> J
    J --> K[P fake given all evidence]

    K --> L[Mamdani fuzzy inference<br/>11 rules · PSO-tuned breakpoints]
    L --> M[Risk score 0–100]

    G --> N[Hidden Markov model<br/>over 0.3 s segments]
    N --> O[Timeline of fake segments]
```

### Pipeline stages

1. **Canonical channel.** Every clip, real or fake, is processed identically (Opus codec round-trip, 8 kHz resampling, loudness and noise normalisation). This stops the models from learning *how a clip was recorded* instead of *whether the voice is real*.
2. **Feature extraction.** Spectral features feed the GMMs; prosody features (pitch, jitter, shimmer) feed the Naive Bayes classifier; a signal-quality estimate tells later stages how much to trust the audio.
3. **GMM detector.** Two Gaussian mixture models — one of real speech, one of AI speech — score every frame. Their log-likelihood ratio (LLR) measures which model explains the clip better.
4. **Bayes' rule.** Converts the LLR into P(fake), adjusted by a prior for how common fakes are (`--prior`).
5. **Bayesian network.** Fuses the GMM verdict, the Naive Bayes verdict and signal quality into a single probability, using exact inference by enumeration.
6. **Fuzzy risk engine.** A Mamdani fuzzy system with 11 rules turns the evidence into an interpretable 0–100 risk score.
7. **Segment timeline.** A hidden Markov model smooths 0.3 s segment decisions to show which parts of a clip sound fake (`--segments`), useful when a fake phrase is spliced into real speech.

## Concepts used

| Area | Concept | Where it is used |
|---|---|---|
| Probabilistic modelling | Gaussian mixture models + Expectation–Maximization | `gmm_em.py`: one 32-Gaussian model of real speech, one of AI speech; frame log-likelihood ratio |
| Probabilistic modelling | Bayes' rule, quantifying uncertainty | LLR → P(fake) with an adjustable prior (`--prior`) |
| Probabilistic modelling | Naive Bayes | Prosody classifier (pitch, jitter, shimmer) |
| Probabilistic modelling | Bayesian network (inference by enumeration) | Fuses the GMM verdict, Naive Bayes verdict and signal quality |
| Fuzzy logic | Mamdani fuzzy inference, centroid and mean-of-maxima defuzzification | `fuzzy_risk.py`: 11 rules → 0–100 risk score |
| Evolutionary computing | Genetic algorithm | Chooses the feature blocks and the number of Gaussians |
| Evolutionary computing | Particle swarm optimisation | Tunes the fuzzy membership breakpoints and the decision threshold |
| Sequence modelling | Hidden Markov model | `--segments` timeline: which 0.3 s parts sound fake |

## The problem we hit — and fixed

The first version scored well on its own test set but flagged a real WhatsApp voice note as fake and passed an ElevenLabs clone as real. The cause was **dataset bias**: real and fake training clips had been recorded and compressed differently, so the model was learning the recording channel rather than the voice. The canonical channel (stage 1) fixed this by making every clip go through identical processing before any model sees it.

## Project structure

| File | Purpose |
|---|---|
| `audio.py` | Audio loading and the canonical channel |
| `features.py` | Spectral and prosody feature extraction |
| `gmm_em.py` | Gaussian mixture models trained with EM |
| `bayes.py` | Bayes' rule, Naive Bayes, Bayesian network |
| `fuzzy_risk.py` | Mamdani fuzzy risk engine |
| `evo.py` | Genetic algorithm and particle swarm optimisation |
| `markov.py` | Hidden Markov model |
| `data.py` | Dataset preparation |
| `train.py` | Trains the full pipeline and writes `results.json` |
| `detect.py` | Runs detection on an audio file |
| `make_figure.py` | Generates result figures |

## Getting started

```bash
git clone https://github.com/Yuthika10/VoiceGuard.git
cd VoiceGuard
pip install -r requirements.txt

python train.py                                  # train and evaluate
python detect.py path/to/clip.wav                # check a single clip
python detect.py path/to/clip.wav --segments     # show which parts sound fake
python detect.py path/to/clip.wav --prior 0.1    # assume fakes are rarer
```

> Datasets are not included in this repository. See `data.py` for the expected folder layout and sources (LibriSpeech, AudioMNIST, Kokoro TTS-generated clips).

## Limitations

- The own-voice test set is small (11 clips, each tested in 3 conditions); the held-out-speaker EER is the more general measure.
- Fake training clips come from a limited set of voice-generation tools; the same code can be retrained on larger benchmarks such as ASVspoof.
