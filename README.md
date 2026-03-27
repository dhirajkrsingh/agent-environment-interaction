# Agent-Environment Interaction

How agents perceive, act within, and adapt to their environments — observation spaces, action spaces, reward shaping, and environment design patterns.

## Overview

The environment is everything an agent interacts with. Designing the right interface between agent and environment is critical — it determines what the agent can learn and how effectively.

```
    ┌──────────────────────────────────────────────────┐
    │                   Environment                     │
    │                                                   │
    │  ┌────────────┐   ┌──────────┐   ┌────────────┐ │
    │  │ Observation │   │  State   │   │   Reward   │ │
    │  │   Space     │   │ Dynamics │   │  Function  │ │
    │  └─────┬──────┘   └──────────┘   └─────┬──────┘ │
    │        │                                │        │
    └────────┼────────────────────────────────┼────────┘
             │ obs                    reward  │
             ▼                                ▼
    ┌──────────────────────────────────────────────────┐
    │                     Agent                         │
    │   perceive(obs) ──> reason() ──> act(action)     │
    └──────────────────────────┬───────────────────────┘
                               │ action
                               ▼
                         Environment
```

## Key Concepts

| Concept | Description |
|---------|-------------|
| **Observation Space** | What the agent can see — full state, partial view, or noisy signals |
| **Action Space** | What the agent can do — discrete choices or continuous controls |
| **Reward Shaping** | Engineering rewards to guide learning toward desired behavior |
| **Partial Observability** | Agent sees only a subset of the true environment state |
| **Multi-Agent Env** | Multiple agents sharing the same environment |
| **Stochastic Environments** | Randomness in state transitions and observations |

## Examples

| File | Description |
|------|-------------|
| `01_environment_design.py` | Building a custom environment with observation/action spaces |
| `02_partial_observability.py` | Fog-of-war: agent navigating with limited vision radius |
| `03_reward_shaping.py` | Different reward functions and their effect on agent behavior |

## Best Practices

1. **Define clear observation/action interfaces** — agents should have a standardized API
2. **Start with simple environments** and add complexity incrementally
3. **Use reward shaping carefully** — dense rewards help learning but can cause shortcuts
4. **Handle partial observability** by giving agents memory or recurrent architecture
5. **Separate environment logic from agent logic** — clean boundaries enable reuse
6. **Test with random agents first** to validate your environment works correctly

## References

- [openai/gym](https://github.com/openai/gym) — Standard environment interface for RL
- [Farama-Foundation/Gymnasium](https://github.com/Farama-Foundation/Gymnasium) — Next-gen Gym
- [Farama-Foundation/PettingZoo](https://github.com/Farama-Foundation/PettingZoo) — Multi-agent environments
- [projectmesa/mesa](https://github.com/projectmesa/mesa) — Agent-based modeling framework
- [Unity ML-Agents](https://github.com/Unity-Technologies/ml-agents) — 3D environment training

## Author

Dhiraj Singh

## Usage Notice

This repository is shared publicly for learning and reference.
It is made available for everyone through [VAIU Research Lab](https://vaiu.ai/Research_Lab).
For reuse, redistribution, adaptation, or collaboration, contact Dhiraj Singh / [VAIU Research Lab](https://vaiu.ai/Research_Lab).
