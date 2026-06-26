import numpy as np

ACTIONS = {
    0: (-1, 0),   # up
    1: (1, 0),  # down
    2: (0, -1),  # left
    3: (0, 1)    # right
}

def build_gridworld_transitions(
    size: int = 5,
    intended_probability: float = 0.70,) -> np.ndarray:
    n_states = size ** 2
    n_actions = len(ACTIONS)

    P = np.zeros((n_actions, n_states, n_states), dtype=np.float64)

    goal_state = n_states - 1

    def move(state: int, action: int) -> int:
        if state == goal_state:
            return goal_state
        
        row, col = divmod(state, size)

        direction_r, direction_c = ACTIONS[action]
        
        next_r = min(max(row + direction_r, 0), size-1)
        next_c = min(max(col + direction_c, 0), size-1)

        return next_r * size + next_c

    random_action_probability = ( 1.0 - intended_probability) / (n_actions)

    for state in range(n_states):
        for selected_action in range(n_actions):
            for executed_action in range(n_actions):
                
                probability = random_action_probability

                if executed_action == selected_action:
                    probability += intended_probability
                
                next_state = move(state, executed_action)

                P[selected_action, state, next_state] += probability
                
    return P


def make_goal_reward(size: int = 5) -> np.ndarray:
    reward = np.zeros(size * size)
    reward[-1] = 1.0
    return reward