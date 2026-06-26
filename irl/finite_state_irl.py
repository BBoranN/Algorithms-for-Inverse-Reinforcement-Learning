import cvxpy as cp
import numpy as np

def policy_transition_matrix(
    P: np.ndarray,
    policy: np.ndarray,
) -> np.ndarray:
    n_states = P.shape[1]
    return P[policy, np.arange(n_states), :]

def finite_state_irl(
    P: np.ndarray,
    expert_policy: np.ndarray,
    gamma: float,
    reward_bound: float = 1.0,
    l1_penalty: float = 1.0,
) -> np.ndarray:
    n_actions, n_states, _ = P.shape

    P_pi = policy_transition_matrix(P, expert_policy)

    fundamental = np.linalg.solve(
        np.eye(n_states) - gamma * P_pi,
        np.eye(n_states),
    )

    reward = cp.Variable(n_states)
    margins = cp.Variable(n_states)

    constraints = [
        reward <= reward_bound,
        reward >= -reward_bound,
        margins >= 0,
    ]

    for state in range(n_states):
        expert_action = expert_policy[state]
        expert_row = P[expert_action, state]

        alternative_margins = []

        for action in range(n_actions):
            if action == expert_action:
                continue

            difference = (
                expert_row - P[action, state]
            ) @ fundamental

            constraints.append(difference @ reward >= 0)
            alternative_margins.append(difference @ reward)

        for alternative_margin in alternative_margins:
            constraints.append(
                margins[state] <= alternative_margin
            )

    objective = cp.Maximize(
        cp.sum(margins)
        - l1_penalty * cp.norm1(reward)
    )

    problem = cp.Problem(objective, constraints)
    problem.solve(solver=cp.CLARABEL)

    if reward.value is None:
        raise RuntimeError(
            f"IRL optimization failed: {problem.status}"
        )

    return np.asarray(reward.value).reshape(-1)