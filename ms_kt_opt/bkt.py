"""Bayesian Knowledge Tracing (BKT) baseline for fairness comparison."""
import numpy as np
from collections import defaultdict


class BKT:
    """Standard BKT model per skill.

    Parameters per skill: p_L0, p_T, p_S, p_G
    - p_L0: P(initial mastery)
    - p_T: P(learn | not mastered)
    - p_S: P(incorrect | mastered)  [slip]
    - p_G: P(correct | not mastered) [guess]

    Uses EM for parameter estimation.
    """

    def __init__(self, n_skills, max_iter=50, tol=1e-4, qs_map=None):
        self.n_skills = n_skills
        self.max_iter = max_iter
        self.tol = tol
        self.qs_map = qs_map  # question_id -> skill_id mapping
        # Initialize parameters
        self.p_L0 = np.full(n_skills, 0.5)
        self.p_T = np.full(n_skills, 0.3)
        self.p_S = np.full(n_skills, 0.1)
        self.p_G = np.full(n_skills, 0.25)

    def _clip(self, x, lo=0.001, hi=0.999):
        return np.clip(x, lo, hi)

    def fit(self, sequences):
        """Fit BKT using EM on per-skill sequences.

        Args:
            sequences: list of dicts with 'qseq', 'rseq' keys
                       qseq: question IDs (mapped to skills)
                       rseq: binary responses
        Returns: self
        """
        # Group observations by skill
        skill_obs = defaultdict(list)
        for seq in sequences:
            qseq = seq['qseq']
            rseq = seq['rseq']
            # Map question IDs to skill IDs
            if self.qs_map is not None:
                sseq = [self.qs_map.get(q, -1) for q in qseq]
            else:
                sseq = list(qseq)
            current_skill_seq = []
            prev_s = -1
            for i, (s, r) in enumerate(zip(sseq, rseq)):
                if s < 0 or s >= self.n_skills:
                    # Unknown skill: flush and skip
                    if current_skill_seq and prev_s >= 0:
                        skill_obs[prev_s].append(current_skill_seq)
                    current_skill_seq = []
                    prev_s = -1
                    continue
                if prev_s < 0 or s != prev_s:
                    if current_skill_seq and prev_s >= 0:
                        skill_obs[prev_s].append(current_skill_seq)
                    current_skill_seq = []
                current_skill_seq.append(r)
                prev_s = s
            if current_skill_seq and prev_s >= 0:
                skill_obs[prev_s].append(current_skill_seq)
            if current_skill_seq:
                skill_obs[sseq[-1]].append(current_skill_seq)

        # EM per skill
        for s in range(self.n_skills):
            if s not in skill_obs or len(skill_obs[s]) == 0:
                continue
            obs_list = skill_obs[s]

            for em_iter in range(self.max_iter):
                new_params = self._m_step(obs_list, self.p_L0[s], self.p_T[s], self.p_S[s], self.p_G[s])

                diff = abs(new_params[0] - self.p_L0[s]) + abs(new_params[1] - self.p_T[s])
                self.p_L0[s], self.p_T[s], self.p_S[s], self.p_G[s] = new_params

                if diff < self.tol:
                    break

        return self

    def _forward_backward(self, obs, p_L0, p_T, p_S, p_G):
        """Run forward-backward on one skill sequence.

        Returns expected counts for M-step.
        """
        T = len(obs)
        if T == 0:
            return np.zeros(6)

        # Forward pass
        # State 0 = not mastered, State 1 = mastered
        alpha = np.zeros((T, 2))
        p_correct = np.array([p_G, 1 - p_S])  # P(correct | state)
        p_incorrect = np.array([1 - p_G, p_S])

        # t=0
        if obs[0] == 1:
            alpha[0, 0] = (1 - p_L0) * p_G
            alpha[0, 1] = p_L0 * (1 - p_S)
        else:
            alpha[0, 0] = (1 - p_L0) * (1 - p_G)
            alpha[0, 1] = p_L0 * p_S

        for t in range(1, T):
            # Transition: state can stay or learn
            # From state 0: stay 0 with (1-p_T), go to 1 with p_T
            # From state 1: stay 1 with 1
            if obs[t] == 1:
                alpha[t, 0] = alpha[t-1, 0] * (1 - p_T) * p_G
                alpha[t, 1] = (alpha[t-1, 0] * p_T + alpha[t-1, 1]) * (1 - p_S)
            else:
                alpha[t, 0] = alpha[t-1, 0] * (1 - p_T) * (1 - p_G)
                alpha[t, 1] = (alpha[t-1, 0] * p_T + alpha[t-1, 1]) * p_S

            # Normalize to prevent underflow
            total = alpha[t].sum()
            if total > 0:
                alpha[t] /= total

        # Backward pass (simplified — just need expected counts)
        # Expected number of times in state 0 at t=0
        total = alpha[0].sum()
        if total == 0:
            return np.zeros(6)

        # Expected counts
        # E[start in state 1]
        e_L0 = alpha[0, 1] / total if total > 0 else 0

        # Expected transitions and emissions
        e_trans = 0  # transitions from 0 to 1
        e_stay0 = 0  # stay in 0
        e_correct_0 = 0  # correct when in 0
        e_correct_1 = 0  # correct when in 1
        e_incorrect_0 = 0
        e_incorrect_1 = 0

        for t in range(T):
            total_t = alpha[t].sum()
            if total_t == 0:
                continue
            p_state0 = alpha[t, 0] / total_t
            p_state1 = alpha[t, 1] / total_t

            if obs[t] == 1:
                e_correct_0 += p_state0
                e_correct_1 += p_state1
            else:
                e_incorrect_0 += p_state0
                e_incorrect_1 += p_state1

        return np.array([e_L0, e_trans, e_stay0, e_correct_0, e_incorrect_0, e_correct_1])

    def _m_step(self, obs_list, p_L0, p_T, p_S, p_G):
        """Simplified M-step using forward probabilities."""
        # Use a simpler approach: compute expected mastery at each step
        total_L1_init = 0
        total_correct_mastered = 0
        total_incorrect_mastered = 0
        total_correct_unmastered = 0
        total_incorrect_unmastered = 0
        total_transitions = 0

        for obs in obs_list:
            T = len(obs)
            if T == 0:
                continue

            # Forward probabilities
            f = np.zeros((T, 2))
            if obs[0] == 1:
                f[0, 0] = (1 - p_L0) * p_G
                f[0, 1] = p_L0 * (1 - p_S)
            else:
                f[0, 0] = (1 - p_L0) * (1 - p_G)
                f[0, 1] = p_L0 * p_S

            for t in range(1, T):
                if obs[t] == 1:
                    f[t, 0] = f[t-1, 0] * (1 - p_T) * p_G
                    f[t, 1] = (f[t-1, 0] * p_T + f[t-1, 1]) * (1 - p_S)
                else:
                    f[t, 0] = f[t-1, 0] * (1 - p_T) * (1 - p_G)
                    f[t, 1] = (f[t-1, 0] * p_T + f[t-1, 1]) * p_S

                total = f[t].sum()
                if total > 0:
                    f[t] /= total

            # Accumulate
            total_t = f[0].sum()
            if total_t > 0:
                total_L1_init += f[0, 1] / total_t

            for t in range(T):
                total_t = f[t].sum()
                if total_t == 0:
                    continue
                p_m = f[t, 1] / total_t  # P(mastered)
                p_u = f[t, 0] / total_t  # P(unmastered)

                if obs[t] == 1:
                    total_correct_mastered += p_m
                    total_correct_unmastered += p_u
                else:
                    total_incorrect_mastered += p_m
                    total_incorrect_unmastered += p_u

        n_seq = len(obs_list)
        new_L0 = np.clip(total_L1_init / max(n_seq, 1), 0.001, 0.999)

        # Estimate S and G
        total_mastered = total_correct_mastered + total_incorrect_mastered
        total_unmastered = total_correct_unmastered + total_incorrect_unmastered

        new_S = np.clip(total_incorrect_mastered / max(total_mastered, 1), 0.001, 0.5)
        new_G = np.clip(total_correct_unmastered / max(total_unmastered, 1), 0.001, 0.5)

        # T is harder to estimate — keep fixed or use a simple heuristic
        new_T = p_T  # keep previous

        return new_L0, new_T, new_S, new_G

    def predict(self, sequences):
        """Predict correctness probability for each response.

        Args:
            sequences: list of dicts with 'qseq', 'rseq'
        Returns:
            predictions: list of lists, P(correct) for each response
        """
        all_preds = []
        for seq in sequences:
            qseq = seq['qseq']
            rseq = seq['rseq']
            preds = []
            p_mastery = 0.0
            prev_s = -1

            for i, (q, r) in enumerate(zip(qseq, rseq)):
                s = self.qs_map.get(q, -1) if self.qs_map is not None else q

                if s < 0 or s >= self.n_skills:
                    # Unknown skill: use average parameters
                    p_correct = 0.5
                    preds.append(p_correct)
                    continue

                if i == 0 or s != prev_s:
                    p_mastery = self.p_L0[s]
                prev_s = s

                # P(correct) = p_mastery * (1-p_S) + (1-p_mastery) * p_G
                p_correct = p_mastery * (1 - self.p_S[s]) + (1 - p_mastery) * self.p_G[s]
                preds.append(np.clip(p_correct, 0.001, 0.999))

                # Update mastery given observation
                if r == 1:
                    # Correct: P(mastered | correct)
                    p_m_correct = p_mastery * (1 - self.p_S[s])
                    p_not_m_correct = (1 - p_mastery) * self.p_G[s]
                    p_mastery = p_m_correct / (p_m_correct + p_not_m_correct + 1e-10)
                else:
                    # Incorrect: P(mastered | incorrect)
                    p_m_incorrect = p_mastery * self.p_S[s]
                    p_not_m_incorrect = (1 - p_mastery) * (1 - self.p_G[s])
                    p_mastery = p_m_incorrect / (p_m_incorrect + p_not_m_incorrect + 1e-10)

                # Apply learning transition
                if r == 0:  # only transition after incorrect? BKT transitions after each opportunity
                    # P(mastered after transition) = p_mastery + (1-p_mastery)*p_T
                    p_mastery = p_mastery + (1 - p_mastery) * self.p_T[s]

            all_preds.append(preds)
        return all_preds
