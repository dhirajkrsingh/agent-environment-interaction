"""
Example 2: Partial Observability
==================================
Agent navigates a grid with fog-of-war — it can only see cells within
a limited vision radius. Must build a mental map over time.

Run: python examples/02_partial_observability.py
"""

import random


class FogWorld:
    """Grid world where the agent has limited vision range."""

    def __init__(self, size: int = 10, vision_radius: int = 2):
        self.size = size
        self.vision_radius = vision_radius
        self.reset()

    def reset(self):
        self.grid = [[0 for _ in range(self.size)] for _ in range(self.size)]

        # Place treasures
        self.treasures = set()
        for _ in range(5):
            r, c = random.randint(0, self.size - 1), random.randint(0, self.size - 1)
            if (r, c) != (0, 0):
                self.treasures.add((r, c))
                self.grid[r][c] = 1

        # Place traps
        self.traps = set()
        for _ in range(3):
            r, c = random.randint(0, self.size - 1), random.randint(0, self.size - 1)
            if (r, c) != (0, 0) and (r, c) not in self.treasures:
                self.traps.add((r, c))
                self.grid[r][c] = -1

        self.agent_pos = (0, 0)
        self.score = 0
        self.steps = 0
        return self._observe()

    def _observe(self) -> dict:
        """Return what the agent can see within its vision radius."""
        r, c = self.agent_pos
        visible_cells = {}
        for dr in range(-self.vision_radius, self.vision_radius + 1):
            for dc in range(-self.vision_radius, self.vision_radius + 1):
                if dr * dr + dc * dc <= self.vision_radius * self.vision_radius:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.size and 0 <= nc < self.size:
                        visible_cells[(nr, nc)] = self.grid[nr][nc]
        return {
            "position": self.agent_pos,
            "visible": visible_cells,
            "score": self.score,
            "vision_radius": self.vision_radius,
        }

    def step(self, action: str) -> tuple:
        moves = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
        if action not in moves:
            return self._observe(), 0, False

        dr, dc = moves[action]
        nr = max(0, min(self.size - 1, self.agent_pos[0] + dr))
        nc = max(0, min(self.size - 1, self.agent_pos[1] + dc))
        self.agent_pos = (nr, nc)
        self.steps += 1

        reward = -0.1
        if self.agent_pos in self.treasures:
            self.treasures.discard(self.agent_pos)
            self.grid[nr][nc] = 0
            reward = 20.0
            self.score += 1
        elif self.agent_pos in self.traps:
            reward = -10.0

        done = len(self.treasures) == 0 or self.steps >= 100
        return self._observe(), reward, done


class MappingAgent:
    """Agent that builds a mental map from partial observations."""

    def __init__(self, world_size: int):
        self.world_size = world_size
        # Mental map: None = unexplored, 0 = empty, 1 = treasure, -1 = trap
        self.mental_map = [[None for _ in range(world_size)] for _ in range(world_size)]
        self.visited = set()
        self.known_treasures = set()

    def update_map(self, observation: dict):
        """Integrate new observations into mental map."""
        for (r, c), value in observation["visible"].items():
            self.mental_map[r][c] = value
            if value == 1:
                self.known_treasures.add((r, c))
            elif value == 0 and (r, c) in self.known_treasures:
                self.known_treasures.discard((r, c))

        pos = observation["position"]
        self.visited.add(pos)

    def decide(self, observation: dict) -> str:
        """Choose action based on mental map and exploration strategy."""
        self.update_map(observation)
        pos = observation["position"]

        # Priority 1: Go to known treasure
        if self.known_treasures:
            target = min(self.known_treasures,
                         key=lambda t: abs(t[0] - pos[0]) + abs(t[1] - pos[1]))
            return self._move_toward(pos, target)

        # Priority 2: Explore unexplored areas (frontier-based exploration)
        frontier = self._find_frontier(pos)
        if frontier:
            return self._move_toward(pos, frontier)

        # Priority 3: Random walk
        return random.choice(["up", "down", "left", "right"])

    def _find_frontier(self, pos: tuple) -> tuple:
        """Find nearest unexplored cell adjacent to explored area."""
        best = None
        best_dist = float("inf")
        for r in range(self.world_size):
            for c in range(self.world_size):
                if self.mental_map[r][c] is None:
                    # Check if adjacent to known cell
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr, nc = r + dr, c + dc
                        if (0 <= nr < self.world_size and 0 <= nc < self.world_size
                                and self.mental_map[nr][nc] is not None):
                            dist = abs(r - pos[0]) + abs(c - pos[1])
                            if dist < best_dist:
                                best_dist = dist
                                best = (r, c)
                            break
        return best

    def _move_toward(self, pos: tuple, target: tuple) -> str:
        """Move one step toward target, avoiding known traps."""
        dr = target[0] - pos[0]
        dc = target[1] - pos[1]

        candidates = []
        if dr < 0:
            candidates.append("up")
        elif dr > 0:
            candidates.append("down")
        if dc < 0:
            candidates.append("left")
        elif dc > 0:
            candidates.append("right")

        # Filter out moves that lead to known traps
        safe = []
        moves = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
        for action in candidates:
            mdr, mdc = moves[action]
            nr = max(0, min(self.world_size - 1, pos[0] + mdr))
            nc = max(0, min(self.world_size - 1, pos[1] + mdc))
            if self.mental_map[nr][nc] != -1:
                safe.append(action)

        if safe:
            return safe[0]
        if candidates:
            return candidates[0]
        return random.choice(list(moves.keys()))

    def render_mental_map(self, agent_pos: tuple):
        """Display the agent's internal map."""
        symbols = {None: "?", 0: ".", 1: "T", -1: "X"}
        print(f"\n  Mental Map ({sum(1 for r in self.mental_map for c in r if c is not None)}/{self.world_size**2} explored):")
        for r in range(self.world_size):
            row = "  "
            for c in range(self.world_size):
                if (r, c) == agent_pos:
                    row += "@ "
                elif (r, c) in self.visited:
                    row += symbols.get(self.mental_map[r][c], "?") + " "
                else:
                    row += symbols.get(self.mental_map[r][c], "?") + " "
            print(row)


if __name__ == "__main__":
    print("=== Partial Observability: Fog of War ===\n")

    env = FogWorld(size=10, vision_radius=2)
    agent = MappingAgent(world_size=10)
    obs = env.reset()

    total_reward = 0
    print(f"  Treasures to find: {len(env.treasures)}")
    print(f"  Traps placed: {len(env.traps)}")
    print(f"  Vision radius: {env.vision_radius}")

    while True:
        action = agent.decide(obs)
        obs, reward, done = env.step(action)
        total_reward += reward

        if reward > 1:
            print(f"  Step {env.steps}: Found treasure at {env.agent_pos}! (score: {env.score})")
        elif reward < -1:
            print(f"  Step {env.steps}: Hit trap at {env.agent_pos}!")

        if done:
            break

    agent.render_mental_map(env.agent_pos)
    print(f"\n  Final Score: {env.score}/{env.score + len(env.treasures)} treasures")
    print(f"  Total Reward: {total_reward:.1f}")
    print(f"  Steps taken: {env.steps}")
    explored = sum(1 for row in agent.mental_map for c in row if c is not None)
    print(f"  Map explored: {explored}/{env.size**2} ({100*explored/env.size**2:.0f}%)")
