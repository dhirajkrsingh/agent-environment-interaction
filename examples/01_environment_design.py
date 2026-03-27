"""
Example 1: Environment Design
================================
Build a custom environment from scratch with proper observation/action
space definitions, reset/step API, and rendering.

Run: python examples/01_environment_design.py
"""

import random
from enum import Enum
from dataclasses import dataclass


class CellType(Enum):
    EMPTY = "."
    WALL = "#"
    FOOD = "F"
    POISON = "X"
    EXIT = "E"


@dataclass
class ObservationSpace:
    """Defines what the agent can observe."""
    position: tuple  # (row, col)
    nearby_cells: dict  # {direction: CellType}
    health: int
    inventory: int
    steps_remaining: int


@dataclass
class ActionSpace:
    """Available actions for the agent."""
    actions = ["move_up", "move_down", "move_left", "move_right", "pick_up", "wait"]

    @classmethod
    def sample(cls) -> str:
        return random.choice(cls.actions)


class DungeonEnvironment:
    """A dungeon exploration environment with health, food, and an exit."""

    def __init__(self, width: int = 8, height: int = 8, max_steps: int = 100):
        self.width = width
        self.height = height
        self.max_steps = max_steps
        self.move_map = {
            "move_up": (-1, 0), "move_down": (1, 0),
            "move_left": (0, -1), "move_right": (0, 1),
        }
        self.reset()

    def reset(self) -> ObservationSpace:
        """Initialize the environment and return first observation."""
        self.grid = [[CellType.EMPTY for _ in range(self.width)] for _ in range(self.height)]

        # Place walls
        for _ in range(self.width * self.height // 5):
            r, c = random.randint(0, self.height - 1), random.randint(0, self.width - 1)
            if (r, c) != (0, 0):
                self.grid[r][c] = CellType.WALL

        # Place food
        for _ in range(5):
            r, c = self._random_empty()
            self.grid[r][c] = CellType.FOOD

        # Place poison
        for _ in range(3):
            r, c = self._random_empty()
            self.grid[r][c] = CellType.POISON

        # Place exit
        r, c = self._random_empty()
        self.grid[r][c] = CellType.EXIT
        self.exit_pos = (r, c)

        # Agent starts at (0, 0)
        self.grid[0][0] = CellType.EMPTY
        self.agent_pos = (0, 0)
        self.health = 100
        self.inventory = 0
        self.steps = 0
        self.done = False

        return self._get_observation()

    def _random_empty(self) -> tuple:
        while True:
            r = random.randint(0, self.height - 1)
            c = random.randint(0, self.width - 1)
            if self.grid[r][c] == CellType.EMPTY and (r, c) != (0, 0):
                return (r, c)

    def _get_observation(self) -> ObservationSpace:
        """Build observation from agent's perspective."""
        r, c = self.agent_pos
        nearby = {}
        for name, (dr, dc) in self.move_map.items():
            nr, nc = r + dr, c + dc
            direction = name.replace("move_", "")
            if 0 <= nr < self.height and 0 <= nc < self.width:
                nearby[direction] = self.grid[nr][nc]
            else:
                nearby[direction] = CellType.WALL

        return ObservationSpace(
            position=self.agent_pos,
            nearby_cells=nearby,
            health=self.health,
            inventory=self.inventory,
            steps_remaining=self.max_steps - self.steps,
        )

    def step(self, action: str) -> tuple:
        """Execute action, return (observation, reward, done, info)."""
        if self.done:
            return self._get_observation(), 0.0, True, {"reason": "already done"}

        self.steps += 1
        reward = -0.1  # Step cost
        info = {"action": action}

        if action in self.move_map:
            dr, dc = self.move_map[action]
            nr = max(0, min(self.height - 1, self.agent_pos[0] + dr))
            nc = max(0, min(self.width - 1, self.agent_pos[1] + dc))

            if self.grid[nr][nc] != CellType.WALL:
                self.agent_pos = (nr, nc)
                cell = self.grid[nr][nc]

                if cell == CellType.FOOD:
                    self.health = min(100, self.health + 20)
                    self.inventory += 1
                    self.grid[nr][nc] = CellType.EMPTY
                    reward = 10.0
                    info["event"] = "collected food"
                elif cell == CellType.POISON:
                    self.health -= 30
                    self.grid[nr][nc] = CellType.EMPTY
                    reward = -15.0
                    info["event"] = "hit poison"
                elif cell == CellType.EXIT:
                    reward = 50.0 + self.inventory * 10
                    self.done = True
                    info["event"] = "reached exit"
            else:
                reward = -1.0
                info["event"] = "hit wall"

        elif action == "pick_up":
            reward = -0.5  # Wasted action if nothing to pick up
            info["event"] = "nothing to pick up"

        elif action == "wait":
            self.health -= 1
            reward = -0.5

        # Health depletion per step
        self.health -= 1
        if self.health <= 0:
            self.done = True
            reward = -50.0
            info["event"] = "died"

        if self.steps >= self.max_steps:
            self.done = True
            info["event"] = "timeout"

        return self._get_observation(), reward, self.done, info

    def render(self):
        """Print current state of the environment."""
        print(f"\n  Health: {self.health} | Inventory: {self.inventory} | Steps: {self.steps}/{self.max_steps}")
        for r in range(self.height):
            row = "  "
            for c in range(self.width):
                if (r, c) == self.agent_pos:
                    row += "@ "
                else:
                    row += self.grid[r][c].value + " "
            print(row)


class SmartDungeonAgent:
    """A rule-based agent that navigates the dungeon using observations."""

    def decide(self, obs: ObservationSpace) -> str:
        nearby = obs.nearby_cells

        # Priority 1: If exit is adjacent, go to it
        for direction, cell in nearby.items():
            if cell == CellType.EXIT:
                return f"move_{direction}"

        # Priority 2: If food is adjacent and health < 60, get food
        if obs.health < 60:
            for direction, cell in nearby.items():
                if cell == CellType.FOOD:
                    return f"move_{direction}"

        # Priority 3: Avoid poison
        safe_directions = [d for d, c in nearby.items() if c != CellType.WALL and c != CellType.POISON]

        # Priority 4: If food adjacent, get it
        for direction, cell in nearby.items():
            if cell == CellType.FOOD:
                return f"move_{direction}"

        # Priority 5: Move toward unexplored (randomize from safe directions)
        if safe_directions:
            return f"move_{random.choice(safe_directions)}"

        return "wait"


if __name__ == "__main__":
    print("=== Custom Dungeon Environment ===\n")

    env = DungeonEnvironment(width=8, height=8, max_steps=80)
    agent = SmartDungeonAgent()

    obs = env.reset()
    env.render()

    total_reward = 0
    while True:
        action = agent.decide(obs)
        obs, reward, done, info = env.step(action)
        total_reward += reward

        event = info.get("event", "")
        if event:
            print(f"  Step {env.steps}: {action} -> {event} (reward: {reward:+.1f})")

        if done:
            env.render()
            print(f"\n  Game Over! Reason: {info.get('event', 'unknown')}")
            print(f"  Total Reward: {total_reward:.1f}")
            print(f"  Food Collected: {env.inventory}")
            break

    # Also test with random agent for comparison
    print(f"\n--- Random Agent Comparison ---")
    env2 = DungeonEnvironment(width=8, height=8, max_steps=80)
    obs = env2.reset()
    random_reward = 0
    while True:
        action = ActionSpace.sample()
        obs, reward, done, info = env2.step(action)
        random_reward += reward
        if done:
            break
    print(f"  Random agent total reward: {random_reward:.1f}")
    print(f"  Smart agent total reward:  {total_reward:.1f}")
