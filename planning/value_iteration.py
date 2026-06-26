import numpy as np

def value_iteration(
    P: np.ndarray,
    reward: np.ndarray,
    gamma: float = 0.9,
    tolerance: float = 1e-10,
    max_iterations: int = 100_000,
) -> tuple[np.ndarray, np.ndarray]:
    n_actions, n_states, _ = P.shape
    value = np.zeros(n_states)

    for _ in range(max_iterations):
        q_values = reward[None, :] + gamma * np.einsum(
            "asn,n->as", P, value
        )

        new_value = q_values.max(axis=0)

        if np.max(np.abs(new_value - value)) < tolerance:
            value = new_value
            break

        value = new_value

    q_values = reward[None, :] + gamma * np.einsum(
        "asn,n->as", P, value
    )
    policy = q_values.argmax(axis=0)

    return value, policy