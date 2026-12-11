"""
voiceguard/markov.py
====================
IS-2 Unit 4 - Markov models and reinforcement learning.

Contents
--------
    SegmentHMM   two-state hidden Markov model over 0.3 s segments
                 (hidden state: 0 = real, 1 = fake)
                   forward()  running belief "is this moment fake?"
                              (used by detect.py --segments)
                   viterbi()  most likely real/fake label for every segment
    CallMDP      "keep listening or decide now?" Markov Decision Process for
                 live calls, solved with the Bellman equation
                 (from the first IS-2 project; not used by VoiceGuard's scripts)
"""
import numpy as np
from scipy.stats import norm


# =============================================================================
# Hidden Markov model
# =============================================================================
class SegmentHMM:
    """Two hidden states: 0 = real, 1 = fake.

    Transition matrix A: stay in the same state with probability p_stay.

    Emission model (how likely each observation is in each state), two options:
      'llr'   (default) the observation already IS a calibrated log-likelihood
              ratio l = log p(o|real) / p(o|fake), so the emission vector is
              proportional to [e^(l/2), e^(-l/2)]  ("scaled likelihoods").
      'gauss' observation ~ Normal(mu_state, sd_state), fitted with fit_emissions().
    """

    def __init__(self, p_stay=0.95, prior_fake=0.5, mode="llr"):
        self.A = np.array([[p_stay, 1 - p_stay],
                           [1 - p_stay, p_stay]])
        self.pi = np.array([1 - prior_fake, prior_fake])     # starting probabilities
        self.mode = mode

    def fit_emissions(self, llr_bona, llr_spoof):
        """Only for mode='gauss': mean and spread of the scores in each state."""
        self.mu = np.array([np.mean(llr_bona), np.mean(llr_spoof)])
        self.sd = np.array([np.std(llr_bona), np.std(llr_spoof)]) + 1e-3
        return self

    def B(self, obs):
        """Emission probabilities, shape (number of observations, 2)."""
        if self.mode == "llr":
            l = np.clip(np.asarray(obs, float), -30, 30)
            return np.stack([1 / (1 + np.exp(-l)), 1 / (1 + np.exp(l))], 1) + 1e-300
        return np.stack([norm.pdf(obs, self.mu[s], self.sd[s]) for s in (0, 1)], 1) + 1e-300

    def forward(self, obs):
        """Forward algorithm (filtering).

        Returns alpha with alpha[t, s] = P(state_t = s | o_1 .. o_t), shape (T, 2).
        """
        B = self.B(obs)
        alpha = self.pi * B[0]
        alpha /= alpha.sum()
        out = [alpha]
        for t in range(1, len(obs)):
            alpha = (alpha @ self.A) * B[t]          # predict, then update with o_t
            alpha /= alpha.sum()
            out.append(alpha)
        return np.array(out)

    def viterbi(self, obs):
        """Viterbi algorithm: the single most likely sequence of hidden states."""
        log_B = np.log(self.B(obs))
        log_A = np.log(self.A)
        T = len(obs)

        delta = np.log(self.pi) + log_B[0]
        backptr = np.zeros((T, 2), int)
        for t in range(1, T):
            scores = delta[:, None] + log_A
            backptr[t] = np.argmax(scores, 0)
            delta = scores.max(0) + log_B[t]

        # trace back the best path
        path = [int(np.argmax(delta))]
        for t in range(T - 1, 0, -1):
            path.append(backptr[t, path[-1]])
        return np.array(path[::-1])


# =============================================================================
# Markov decision process (reference implementation)
# =============================================================================
class CallMDP:
    """Should a live-call screener keep listening or decide now?

    State    s = (t, b)    t = segments heard so far (0..T)
                           b = belief P(fake), put into one of n_bins bins
    Actions  0 LISTEN to one more segment, 1 DECLARE REAL, 2 DECLARE FAKE
    Rewards  LISTEN       = -c                   (cost of waiting)
             DECLARE REAL = -C_miss * b          (expected cost of letting a fake through)
             DECLARE FAKE = -C_fa * (1 - b)      (expected cost of a false alarm)
    Transitions P(b' | b) when listening are counted from example belief paths.

    Bellman optimality equation (finite horizon, no discounting):
        V_T(b) = max{ -C_miss b,  -C_fa (1-b) }
        V_t(b) = max{ -C_miss b,  -C_fa (1-b),  -c + sum_b' P(b'|b) V_{t+1}(b') }
    """

    def __init__(self, T=8, n_bins=21, c=1.0, C_miss=100.0, C_fa=30.0):
        self.T, self.nb, self.c, self.Cm, self.Cf = T, n_bins, c, C_miss, C_fa
        self.centers = (np.arange(n_bins) + 0.5) / n_bins       # belief value of each bin

    def bin(self, b):
        """Belief value(s) -> bin index."""
        return np.minimum((np.asarray(b) * self.nb).astype(int), self.nb - 1)

    def fit_transitions(self, belief_trajs):
        """Count how the belief moves from one segment to the next."""
        P = np.ones((self.nb, self.nb)) * 1e-3
        for tr in belief_trajs:
            bins = self.bin(tr)
            for i, j in zip(bins[:-1], bins[1:]):
                P[i, j] += 1
        self.P = P / P.sum(1, keepdims=True)
        return self

    def solve(self):
        """Value iteration backwards in time -> value function V and policy."""
        b = self.centers
        R_real, R_fake = -self.Cm * b, -self.Cf * (1 - b)
        V = np.zeros((self.T + 1, self.nb))
        pol = np.zeros((self.T + 1, self.nb), int)

        # last step: must decide
        V[self.T] = np.maximum(R_real, R_fake)
        pol[self.T] = np.where(R_fake > R_real, 2, 1)

        # earlier steps: listen, declare real or declare fake - whichever is worth most
        for t in range(self.T - 1, -1, -1):
            Q = np.stack([-self.c + self.P @ V[t + 1], R_real, R_fake], 1)
            V[t], pol[t] = Q.max(1), Q.argmax(1)

        self.V, self.policy = V, pol
        return self

    def act(self, t, belief, can_listen=True):
        """Best action at time t for this belief (forced to decide if the audio ran out)."""
        a = self.policy[min(t, self.T), self.bin(belief)]
        if a == 0 and not can_listen:
            b = self.centers[self.bin(belief)]
            a = 2 if -self.Cf * (1 - b) > -self.Cm * b else 1
        return int(a)
