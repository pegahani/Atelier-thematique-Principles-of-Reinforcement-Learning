#######################################################################
# Baird's Counterexample (Sutton & Barto, 2nd ed.), Chapter 11
# SOLUTION of baird_student.py
#
# Q1. All three are present: bootstrapping (the TD target uses v_hat(s')),
#     function approximation (8 weights for 7 states, shared weight w_7),
#     and off-policy training (only the upper states are updated, a
#     distribution that differs from the one of the target policy).
# Q2. The true values are all 0 (every reward is 0), and w = 0 represents
#     them exactly. But each update of an upper state also changes the
#     shared weight w_7, and the target v_hat(lower) = 2 w_7 moves twice as
#     much through it as v_hat(upper) does. The lower state is never updated
#     itself, so nothing corrects this, and the error grows at each update.
# Q3. Yes: ||w|| grows without bound (here the weights go to -infinity).
# Q4. A smaller alpha only slows the divergence down; it does not remove it.
# Q5. With a Monte Carlo target (here the return is 0) there is no
#     bootstrapping, the target does not depend on w, and w converges.
#######################################################################

import numpy as np
import matplotlib.pyplot as plt

# --- MDP setup (7 states: 6 "upper" + 1 "lower") ---
NUM_STATES = 7
UPPER_STATES = list(range(6))
LOWER_STATE = 6

# Feature dimension in the canonical construction
FEATURE_DIM = 8

# Hyperparameters
GAMMA = 0.99
ALPHA = 0.01
ITERATIONS = 20000
SEED = 0

rng = np.random.default_rng(SEED)


def phi(state: int) -> np.ndarray:
    """
    Feature vector phi(s) for Baird's counterexample.

    Canonical construction (one common version):
      - For upper states i in {0,...,5}:
          phi_i = 2, phi_7 = 1, others 0
      - For lower state:
          phi_7 = 2, others 0
    """
    x = np.zeros(FEATURE_DIM, dtype=float)

    if state in UPPER_STATES:
        x[state] = 2.0
        x[-1] = 1.0
    else:
        x[-1] = 2.0

    return x


def v_hat(w: np.ndarray, state: int) -> float:
    """
    Linear value approximation v_hat(s) = w^T phi(s).
    """
    return float(np.dot(w, phi(state)))


def sample_behavior_state() -> int:
    """
    Behavior distribution: sample only from the 6 upper states.
    This mimics the off-policy sampling that causes trouble.
    """
    return int(rng.choice(UPPER_STATES))


def next_state_from_behavior(state: int) -> int:
    """
    Transition used in the classic demo:
    from any upper state, transition to the lower state.
    (Reward is always 0 in this counterexample.)
    """
    return LOWER_STATE


def run_offpolicy_td0(alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Runs off-policy TD(0) on Baird's counterexample.
    Returns:
      norms[t] = ||w_t||
      ws[t]    = w_t (for optional deeper analysis)
    """
    # Start with a nonzero weight vector to better visualize divergence
    w = np.ones(FEATURE_DIM, dtype=float)

    norms = np.zeros(ITERATIONS, dtype=float)
    ws = np.zeros((ITERATIONS, FEATURE_DIM), dtype=float)

    for t in range(ITERATIONS):
        s = sample_behavior_state()
        s_next = next_state_from_behavior(s)
        r = 0.0

        delta = r + GAMMA * v_hat(w, s_next) - v_hat(w, s)
        w = w + alpha * delta * phi(s)

        norms[t] = np.linalg.norm(w)
        ws[t, :] = w

    return norms, ws


def main():
    norms, _ = run_offpolicy_td0(ALPHA)

    plt.figure()
    plt.plot(norms)
    plt.xlabel("Iterations")
    plt.ylabel(r"$\|w_t\|_2$")
    plt.title(f"Baird Counterexample: off-policy TD(0), alpha={ALPHA}")
    plt.tight_layout()
    plt.show()

    # Q4 experiment suggestion:
    # try ALPHA in [0.005, 0.001] and compare divergence speed.


if __name__ == "__main__":
    main()
