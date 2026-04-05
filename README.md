# Stomp Ball — RL Agent

A simple but deceptive game. Jump and land on top of the opponent to win.

Sounds easy? The catch is your opponent is not your ordinary CPU — it is a **Reinforcement Learning agent** that adapts to how you play over time.

---

## What is Reinforcement Learning?

Reinforcement Learning (RL) is a branch of Machine Learning where an agent learns by interacting with an environment. There are no labels, no instructions — just trial and error.

- The agent performs actions
- It gets **rewards** for good outcomes and **punishments** for bad ones
- Over time it figures out which actions lead to the best results

In this game, the enemy ball is the RL agent. It starts out completely clueless, moving randomly. But every round it plays, it updates its understanding of what works and what doesn't — until it starts hunting you down.

---

## How the Agent Works

The agent uses an algorithm called **Q-Learning**.

It maintains a **Q-Table** — essentially a cheat sheet that maps every situation it can be in to the best action it should take. Every frame of the game, it:

1. Observes the current state (where is the player relative to me, am I on the ground, how fast am I moving)
2. Picks an action — move left, move right, jump, or do nothing
3. Gets a reward based on what happened
4. Updates the Q-Table based on that reward

### Explore vs Exploit

Early on the agent has no idea what it's doing, so it explores randomly. Over time it starts trusting its Q-Table more and exploits what it has learned. This is controlled by a value called **epsilon** which starts at 1.0 (fully random) and decays toward 0.05 (mostly learned) after each round.

Watch the epsilon value on screen — as it drops, the agent gets noticeably smarter.

### Reward Structure

| Outcome | Reward |
|--------|--------|
| Kills the player | +1.0 |
| Gets killed | -1.0 |
| Moves closer to player | +0.01 |
| Moves further from player | -0.01 |

---

## Gameplay

- Land on the **gold zone** (top 90°) of the opponent to kill it
- If the opponent lands on your gold zone, you lose
- Press **R** after each round to start the next episode and let the agent keep learning

---

## Controls

| Key | Action |
|-----|--------|
| ← → | Move left / right |
| Space | Jump |
| R | Next round |

---

## Dependencies

- Python 3.x
- pygame
- numpy

Install dependencies:

```bash
pip install pygame numpy
```

---

## How to Run

```bash
python game.py
```

> Tip: Play at least 150-200 rounds to start seeing the agent adapt. The more you play, the more it learns your patterns.

---

## Project Structure

```
stomp-ball/
└── game.py       # Full game + RL agent
```

---

## What's Next

- Save and load the Q-Table so training persists between sessions
- Self-play mode where two RL agents train against each other for thousands of rounds, producing a near-perfect opponent
