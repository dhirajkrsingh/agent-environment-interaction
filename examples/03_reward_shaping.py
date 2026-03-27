"""
Example 3: Reward Shaping
============================
Compare different reward functions on the same navigation task to see
how reward design affects agent behavior.

Run: python examples/03_reward_shaping.py
"""

import random
import math
from collections import defaultdict


class NavigationEnvironment:
    """Grid world where agent must reach a goal. Used to test different rewards."""

    def __init__(self, size: int = 7):
        self.size = size
        self.start = (0, 0)
        self.goal = (size - 1, size - 1)
        self.obstacles = {(2, 2), (3, 3), (1, 4), (4, 1)}
        self.actions = ["up", "down", "left", "right"]
        self.move_map = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}

    def reset(self):
        self.pos = self.start
        self.steps = 0
        return self.pos

    def step(self, action: str):
        dr, dc = self.move_map[action]
        nr = max(0, min(self.size - 1, self.pos[0] + dr))
        nc = max(0, min(self.size - 1, self.pos[1] + dc))
        new_pos = (nr, nc)

        hit_wall = new_pos in self.obstacles
        if hit_wall:
            new_pos = self.pos

        self.pos = new_pos
        self.steps += 1
        done = self.pos == self.goal or self.steps >= 100
        return self.pos, done, hit_wall


class RewardFunction:
    """Different reward shaping strategies."""

    @staticmethod
    def sparse(pos, goal, done, hit_wall, steps, prev_pos, size):
        """Only reward for reaching goal. Hardest to learn from."""
        if pos == goal:
            return 100.0
        return 0.0

    @staticmethod
    def step_penalty(pos, goal, done, hit_wall, steps, prev_pos, size):
        """Penalize each step. Encourages shortest path."""
        if pos == goal:
            return 100.0
        return -1.0

    @staticmethod
    def distance_based(pos, goal, done, hit_wall, steps, prev_pos, size):
        """Reward getting closer to goal (potential-based shaping)."""
        if pos == goal:
            return 100.0
        prev_dist = abs(prev_pos[0] - goal[0]) + abs(prev_pos[1] - goal[1])
        curr_dist = abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])
        return (prev_dist - curr_dist) * 5.0 - 0.1

    @staticmethod
    def rich_reward(pos, goal, done, hit_wall, steps, prev_pos, size):
        """Multi-component reward: progress + efficiency + obstacle avoidance."""
        reward = 0.0
        if pos == goal:
            reward += 100.0
            reward += max(0, 50 - steps)  # Bonus for fewer steps

        # Progress reward
        prev_dist = abs(prev_pos[0] - goal[0]) + abs(prev_pos[1] - goal[1])
        curr_dist = abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])
        reward += (prev_dist - curr_dist) * 3.0

        # Wall penalty
        if hit_wall:
            reward -= 5.0

        # Step cost
        reward -= 0.1

        return reward


class QLearner:
    """Simple Q-learner to test each reward function."""

    def __init__(self, actions, lr=0.1, gamma=0.95, epsilon=0.3):
        self.actions = actions
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.q = defaultdict(lambda: {a: 0.0 for a in actions})

    def act(self, state):
        if random.random() < self.epsilon:
            return random.choice(self.actions)
        q_vals = self.q[state]
        max_q = max(q_vals.values())
        best = [a for a, v in q_vals.items() if v == max_q]
        return random.choice(best)

    def learn(self, s, a, r, s2, done):
        target = r if done else r + self.gamma * max(self.q[s2].values())
        self.q[s][a] += self.lr * (target - self.q[s][a])


def train_with_reward(reward_fn, reward_name: str, episodes: int = 500):
    """Train a Q-learning agent with a specific reward function."""
    env = NavigationEnvironment(size=7)
    agent = QLearner(env.actions)

    results = {"reached_goal": 0, "avg_steps": [], "total_rewards": []}

    for ep in range(episodes):
        state = env.reset()
        total_reward = 0

        while True:
            prev_pos = env.pos
            action = agent.act(state)
            next_state, done, hit_wall = env.step(action)

            reward = reward_fn(
                pos=next_state, goal=env.goal, done=done,
                hit_wall=hit_wall, steps=env.steps,
                prev_pos=prev_pos, size=env.size,
            )

            agent.learn(state, action, reward, next_state, done)
            total_reward += reward
            state = next_state

            if done:
                if env.pos == env.goal:
                    results["reached_goal"] += 1
                results["avg_steps"].append(env.steps)
                results["total_rewards"].append(total_reward)
                break

    return results


def evaluate(results: dict, name: str, episodes: int):
    """Print evaluation metrics."""
    last_100_success = sum(1 for i in range(-100, 0) if results["avg_steps"][i] < 100) if len(results["avg_steps"]) >= 100 else 0
    last_100_steps = results["avg_steps"][-100:] if len(results["avg_steps"]) >= 100 else results["avg_steps"]
    avg_steps = sum(last_100_steps) / len(last_100_steps)

    print(f"\n  {name}:")
    print(f"    Total goals reached:  {results['reached_goal']}/{episodes} ({100*results['reached_goal']/episodes:.0f}%)")
    print(f"    Last 100 success:     {last_100_success}%")
    print(f"    Last 100 avg steps:   {avg_steps:.1f}")


if __name__ == "__main__":
    print("=== Reward Shaping Comparison ===")
    print("  Training 4 agents with different reward functions...\n")

    reward_functions = {
        "Sparse (goal only)": RewardFunction.sparse,
        "Step Penalty (-1/step)": RewardFunction.step_penalty,
        "Distance-Based (potential)": RewardFunction.distance_based,
        "Rich (multi-component)": RewardFunction.rich_reward,
    }

    episodes = 500
    all_results = {}

    for name, fn in reward_functions.items():
        print(f"  Training with '{name}'...", end=" ", flush=True)
        results = train_with_reward(fn, name, episodes)
        all_results[name] = results
        print(f"Done (reached goal {results['reached_goal']} times)")

    print(f"\n{'='*55}")
    print("  RESULTS COMPARISON")
    print(f"{'='*55}")
    for name, results in all_results.items():
        evaluate(results, name, episodes)

    print(f"\n{'='*55}")
    print("  KEY TAKEAWAY:")
    print("  Dense, well-shaped rewards (distance-based, rich)")
    print("  help agents learn much faster than sparse rewards.")
    print("  But be careful — over-engineering rewards can cause")
    print("  agents to exploit the reward without actually solving")
    print("  the intended task (reward hacking).")
    print(f"{'='*55}")
