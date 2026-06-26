import numpy as np

from irl.finite_state_irl import policy_transition_matrix
from environments.grid_world import make_goal_reward, build_gridworld_transitions
from planning.value_iteration import value_iteration
from irl.finite_state_irl import finite_state_irl

gamma = 0.99

grid_size = 5
n_actions = 4

P = build_gridworld_transitions(grid_size)
n_states = P.shape[1]

expert_reward = make_goal_reward(grid_size)
_, expert_policy = value_iteration(P, expert_reward, gamma)

recovered_reward = finite_state_irl(
    P,
    expert_policy,
    gamma,
)

_, recovered_policy = value_iteration(P, recovered_reward, gamma)

disagreement = np.mean(
    recovered_policy != expert_policy
)

def evaluate_policy_exact(
    P: np.ndarray,
    reward: np.ndarray,
    policy: np.ndarray,
    gamma: float,
    initial_distribution: np.ndarray,
) -> float:
    P_pi = policy_transition_matrix(P, policy)

    value = np.linalg.solve(
        np.eye(len(reward)) - gamma * P_pi,
        reward,
    )

    return float(initial_distribution @ value)

initial_distribution = np.ones(n_states) / n_states

expert_performance = evaluate_policy_exact(
    P,
    expert_reward,
    expert_policy,
    gamma,
    initial_distribution,
)

recovered_performance = evaluate_policy_exact(
    P,
    recovered_reward,
    recovered_policy,
    gamma,
    initial_distribution,
)

correlation = np.corrcoef(
    expert_reward,
    recovered_reward,
)[0, 1]

print(f"Disagreement: {disagreement}")
print(f"Expert performance: {expert_performance:.4f}")
print(f"Recovered performance: {recovered_performance:.4f}")
print(f"Correlation: {correlation:.4f}")