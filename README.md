# Taxi-v3: Temporal Difference Learning and SARSA from Scratch

A beginner-friendly, from-scratch implementation of **TD(0) prediction** and **SARSA control** on the Gymnasium Taxi environment, built with NumPy only. The project shows, step by step, the difference between *evaluating* a policy and *improving* one.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Gymnasium](https://img.shields.io/badge/Gymnasium-Taxi-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## Table of Contents

- [Overview](#overview)
- [Key Idea](#key-idea)
- [The Taxi Environment](#the-taxi-environment)
- [Algorithms](#algorithms)
- [Results](#results)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [Hyperparameters](#hyperparameters)
- [Experiments to Try](#experiments-to-try)
- [Roadmap](#roadmap)
- [References](#references)
- [License](#license)

---

## Overview

This repository is part of my reinforcement learning journey. It implements two core tabular methods and compares them on the same Markov Decision Process (MDP):

| Method | Type | Learns | Purpose |
|---|---|---|---|
| **TD(0)** | Prediction | V(s) | Evaluate how good a *fixed* policy is |
| **SARSA** | Control | Q(s, a) | Learn a policy that actually solves the task |

The code is written in small, self-contained steps so it can be run cell by cell in Google Colab.

## Key Idea

> **TD(0) judges a policy. SARSA judges it and improves it.**

TD(0) produces a table of state values, but nothing uses that table to choose actions, so a random driver stays random. SARSA learns action values Q(s, a) and acts on them, so the taxi learns to complete the task.

## The Taxi Environment

The agent controls a taxi on a 5x5 grid. It must pick up a passenger and drop them off at the correct location.

- **States:** 500 (taxi position x passenger location x destination)
- **Actions:** 6 (south, north, east, west, pickup, dropoff)
- **Rewards:** -1 per step, +20 for a successful dropoff, -10 for an illegal pickup or dropoff

## Algorithms

### TD(0) Prediction

Updates the value of a state after every single step, using the Bellman idea as a one-step target:

```
V(s) <- V(s) + alpha * [ R + gamma * V(s') - V(s) ]
```

### SARSA (on-policy TD control)

Uses the tuple (S, A, R, S', A') and updates the action-value function with the action it will actually take next:

```
Q(s, a) <- Q(s, a) + alpha * [ R + gamma * Q(s', a') - Q(s, a) ]
```

Actions are selected with an epsilon-greedy policy: mostly the best known action, sometimes a random one to keep exploring.

### Where these fit in RL

```
MDP (model)
 |- Bellman equation (law)
 |- Methods to solve it
      |- Dynamic Programming   (model known)
      |- Monte Carlo           (model unknown, learn after the episode)
      |- Temporal Difference   (model unknown, learn every step)
           |- SARSA            (TD control, on-policy)
```

## Results

Results from one run with the default hyperparameters (they will vary slightly with the random seed):

| Experiment | Outcome |
|---|---|
| TD(0) on a random policy | Very negative values (mean V(s) around -200): the policy is poor |
| SARSA training | Average training reward rises from strongly negative to positive |
| SARSA greedy policy (100 episodes) | Average reward of roughly +7 to +9 |
| Video demo | Trained taxi completes pickup and dropoff in about 10 to 20 steps |

The random-policy taxi almost never completes a trip, while the SARSA taxi completes it consistently. This is the practical difference between evaluation and control.

## Getting Started

### Run in Google Colab (recommended)

1. Open the notebook in Colab.
2. Run the cells in order.

### Run locally

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
pip install -r requirements.txt
jupyter notebook
```

`requirements.txt`:

```
gymnasium[toy-text]
numpy
imageio
imageio-ffmpeg
```

> Note: newer Gymnasium versions rename the environment from `Taxi-v3` to `Taxi-v4`. The code tries both automatically.

### Minimal example

```python
import numpy as np
import gymnasium as gym

env = gym.make("Taxi-v3")
n_states, n_actions = env.observation_space.n, env.action_space.n

# After training with SARSA, act greedily:
policy = lambda s: int(np.argmax(Q[s]))
```

## Project Structure

```
.
|- taxi_td_sarsa.ipynb    # Step-by-step notebook (TD(0), SARSA, video demo)
|- requirements.txt       # Dependencies
|- README.md              # Project documentation
```

The notebook walks through:

1. Environment setup and inspecting one MDP step (S, A, R, S')
2. A manual single TD(0) update
3. Full TD(0) prediction on a random policy
4. Recording and displaying episodes as video
5. SARSA training and evaluation
6. Video of the trained agent

## Hyperparameters

| Parameter | Value | Meaning |
|---|---|---|
| `alpha` | 0.1 | Learning rate |
| `gamma` | 0.99 | Discount factor |
| `epsilon` (start) | 1.0 | Initial exploration rate |
| `epsilon` (min) | 0.05 | Minimum exploration rate |
| `epsilon` decay | 0.999 | Per-episode decay |
| `episodes` | 10,000 | SARSA training episodes |

## Experiments to Try

- Change `alpha` (0.01, 0.5) and compare learning speed.
- Set epsilon to 0 from the start and observe how learning stalls without exploration.
- Lower `gamma` to 0.5 and see how the policy changes.
- Compare training reward (with exploration) against greedy test reward.

## Roadmap

- [ ] Add Q-learning (off-policy) and compare it with SARSA
- [ ] Plot learning curves for all methods
- [ ] Add Expected SARSA
- [ ] Extend to other Gymnasium environments (for example CliffWalking)

## References

- Sutton, R. S., and Barto, A. G. *Reinforcement Learning: An Introduction* (2nd ed.), MIT Press, 2018.
- [Gymnasium Taxi documentation](https://gymnasium.farama.org/environments/toy_text/taxi/)

## License

Released under the MIT License.

## Author

**Your Name**
[GitHub](https://github.com/<your-username>) | [LinkedIn](https://www.linkedin.com/in/<your-profile>)

If you found this useful, consider giving the repository a star.
