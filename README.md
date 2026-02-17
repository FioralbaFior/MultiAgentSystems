# Multi-Agent Systems — Homework Projects

**Worked by:** Fioralba Frasheri

This repository contains three Python implementations for a Multi-Agent Systems homework set:

* **Simple Trust Model** (`simple_trust_model.py`)
* **Opinion Consensus on a Network** (`opinion_consensus.py`)
* **Mini Project: 2-Agent Grid World with Q-Learning** (`mini_project.py`)

The focus is on demonstrating core MAS ideas: trust/reputation, opinion dynamics in networks, and multi-agent reinforcement learning with different reward structures.

---

## Project 1 — Simple Trust Model (`simple_trust_model.py`)

### Goal

Implement a simple trust model where an agent’s trust score updates based on a history of **success/failure** interactions.

### What the code does

* Defines **success/failure** as a boolean task outcome.
* Maintains a continuous **trust score** between 0 and 1.
* Uses a **threshold (0.6)** to decide whether the agent is trusted.
* Updates trust gradually over time (recent interactions influence trust more than old ones).
* Prints a round-by-round simulation and a final report.

### Run

```bash
python simple_trust_model.py
```

### Output (what you should see)

* Initial trust score
* Per-round status (SUCCESS/FAILURE), updated trust, and TRUSTED/NOT TRUSTED label
* A final report summarizing the interaction history and trust trajectory

---

## Project 2 — Opinion Consensus on a Network (`opinion_consensus.py`)

### Goal

Simulate **opinion dynamics** in a network of agents where each agent holds an opinion of **0 or 1**, then updates based on the **majority opinion of its neighbors**.

### What the code does

* Represents the network using an **adjacency list**.
* Assigns random initial opinions (0 or 1) with a seed for reproducibility.
* Updates all agents **simultaneously** at each step.
* Handles ties by keeping the agent’s current opinion.
* Compares three network densities to observe convergence speed:

  * **Sparse** (chain topology)
  * **Medium** (moderate neighborhood size)
  * **Dense** (fully connected)

### What you should observe

* Whether consensus emerges
* How fast it converges in each topology
* Why denser networks usually converge faster (more neighbor influence per step)

### Run

```bash
python opinion_consensus.py
```

### Output (what you should see)

* A report for each network type:

  * steps run
  * whether consensus was reached
  * step of convergence (if it converged)
  * opinion counts (0s vs 1s) per step
* A final comparison summary table

---

## Project 3 — Mini Project: 2-Agent Grid World with Q-Learning (`mini_project.py`)

### Goal

Implement a **2-agent grid world** (5×5) using **Q-learning**, and compare:

* **Independent reward** vs
* **Cooperative reward**

### Environment

* Grid size: **5×5**
* Agent 1: start **(0,0)** → goal **(4,4)**
* Agent 2: start **(0,4)** → goal **(4,0)**
* Actions: **UP, DOWN, LEFT, RIGHT**
* State representation: **joint state** (both agents’ positions), so each agent is aware of the other.

### What the code does

* Trains two agents with tabular Q-learning.
* Uses epsilon-greedy exploration with **decaying epsilon** (explore early, exploit later).
* Trains and reports results for:

  * **Independent mode**: each agent is rewarded mainly for reaching its own goal.
  * **Cooperative mode**: reward structure encourages both agents to succeed together.
* Evaluates learned policies using greedy actions after training.

### Why this comparison matters

* Independent rewards typically lead to faster individual learning.
* Cooperative rewards introduce coordination difficulty (joint success is harder).
* This shows how reward design changes multi-agent behavior.

### Run

```bash
python mini_project.py
```

### Output (what you should see)

* Training runs for both modes
* Greedy evaluation result for each mode
* Summary metrics comparing independent vs cooperative performance

---

## Requirements

* Python **3.7+**
* Standard library only (your current code uses no external libraries)

> If you later re-enable NumPy, install with:

```bash
pip install numpy
```

---

## File Summary

| File                    | Topic              | What it demonstrates                                 |
| ----------------------- | ------------------ | ---------------------------------------------------- |
| `simple_trust_model.py` | Trust & Reputation | Trust score updates + threshold-based trust decision |
| `opinion_consensus.py`  | Opinion Dynamics   | Majority-rule consensus + effect of network density  |
| `mini_project.py`       | Multi-Agent RL     | Independent vs cooperative learning behavior         |

---

## Notes (important so you don’t sabotage your own submission)

* Keep **each project in its own file** exactly as named above.
* Do **not** paste all three scripts into one file.
* Run each file independently to match the assignment tasks and expected demos.

## Resources

The following resources supported the theoretical understanding and implementation of the projects:

* Michael Wooldridge — *An Introduction to Multi-Agent Systems*
* Gerhard Weiss (Ed.) — *Multiagent Systems: A Modern Approach to Distributed Artificial Intelligence*
* Official course lectures and slides

### AI Usage Disclosure

Artificial Intelligence tools were used strictly for:

* Improving code formatting and structure clarity
* Enhancing output presentation for readability
* Assisting in refining and organizing the README documentation

All core logic, algorithm design, and implementation decisions were developed and written by Fioralba Frasheri.
