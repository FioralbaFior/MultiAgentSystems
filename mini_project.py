"""
WORKED BY: FIORALBA FRASHERI

Mini Project: 2-Agent Grid World with Q-Learning
Compares: Independent vs Cooperative reward structures
Grid: 5x5
Agent 1: (0,0) → goal (4,4)
Agent 2: (0,4) → goal (4,0)
Actions: UP, DOWN, LEFT, RIGHT
Key fix: decaying epsilon (explore early, exploit late)
Joint state = (pos1, pos2) so agents are aware of each other.
"""
import random
# import numpy as np
from collections import defaultdict

# -----------------------------------------------Config-----------------------------------------------------------------------------
GRID_SIZE  = 5
ACTIONS = ['UP', 'DOWN', 'LEFT', 'RIGHT']
DELTAS  = {'UP': (-1,0), 'DOWN': (1,0), 'LEFT': (0,-1), 'RIGHT': (0,1)}
A1_START, A1_GOAL = (0, 0), (4, 4)
A2_START, A2_GOAL = (0, 4), (4, 0)
EPISODES = 10000
MAX_STEPS = 200
ALPHA = 0.3
GAMMA = 0.95
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 0.9995   

def move(pos, action):
    r, c = pos
    dr, dc = DELTAS[action]
    return (max(0, min(GRID_SIZE-1, r+dr)), max(0, min(GRID_SIZE-1, c+dc)))

def choose_action(Q, state, eps):
    if random.random() < eps:
        return random.choice(ACTIONS)
    vals = [Q[(state, a)] for a in ACTIONS]
    max_v = max(vals)
    best = [a for a, v in zip(ACTIONS, vals) if v == max_v]
    return random.choice(best)

def update_q(Q, s, a, r, s2):
    best = max(Q[(s2, a2)] for a2 in ACTIONS)
    Q[(s, a)] += ALPHA * (r + GAMMA * best - Q[(s, a)])

# -------------------------------------------Train----------------------------------------------------------------------------------------
def train(mode, seed=42):
    random.seed(seed)
    Q1 = defaultdict(float)
    Q2 = defaultdict(float)
    eps = EPS_START
    both_count = 0
    success_eps = []
    for ep in range(EPISODES):
        p1, p2 = A1_START, A2_START
        for step in range(MAX_STEPS):
            s1 = (p1, p2)
            s2 = (p2, p1)
            a1 = choose_action(Q1, s1, eps)
            a2 = choose_action(Q2, s2, eps)
            n1 = move(p1, a1)
            n2 = move(p2, a2)
            d1 = (n1 == A1_GOAL)
            d2 = (n2 == A2_GOAL)
            if mode == "independent":
                r1 = 100 if d1 else -1
                r2 = 100 if d2 else -1
            else:  # cooperative
                if d1 and d2:
                    r1 = r2 = 200
                elif d1 or d2:
                    r1 = r2 = 20
                else:
                    r1 = r2 = -1
            ns1 = (n1, n2)
            ns2 = (n2, n1)
            update_q(Q1, s1, a1, r1, ns1)
            update_q(Q2, s2, a2, r2, ns2)
            p1, p2 = n1, n2
            if d1 and d2:
                both_count += 1
                success_eps.append(ep)
                break
        eps = max(EPS_END, eps * EPS_DECAY)
    return Q1, Q2, both_count, success_eps

# ------------------------------------------------Greedy Eval--------------------------------------------------------------------------------
def evaluate(Q1, Q2, label):
    p1, p2 = A1_START, A2_START
    path1, path2 = [p1], [p2]
    visited = set()
    for _ in range(MAX_STEPS):
        state_key = (p1, p2)
        if state_key in visited:
            break  
        visited.add(state_key)
        a1 = choose_action(Q1, (p1, p2), eps=0)
        a2 = choose_action(Q2, (p2, p1), eps=0)
        p1 = move(p1, a1)
        p2 = move(p2, a2)
        path1.append(p1)
        path2.append(p2)
        if p1 == A1_GOAL and p2 == A2_GOAL:
            break
    success = (p1 == A1_GOAL and p2 == A2_GOAL)
    steps = len(path1) - 1
    print(f"\n  [{label}] Greedy Evaluation:")
    print(f"    Agent 1 ended: {path1[-1]}  (goal: {A1_GOAL})")
    print(f"    Agent 2 ended: {path2[-1]}  (goal: {A2_GOAL})")
    print(f"    Steps taken  : {steps}")
    print(f"    Result       : {'BOTH reached goal!' if success else 'Did not converge in eval'}")
    return steps, success

# ---------------------------------------------------------Run-------------------------------------------------------------------------------
print("=" * 58)
print("  2-AGENT GRID WORLD  |  Q-LEARNING")
print(f"  Grid {GRID_SIZE}x{GRID_SIZE}  |  {EPISODES} episodes  |  eps: {EPS_START} -> {EPS_END}")
print(f"  Agent 1: {A1_START} --> {A1_GOAL}")
print(f"  Agent 2: {A2_START} --> {A2_GOAL}")
print("=" * 58)
print("\nTraining INDEPENDENT agents...")
Q1i, Q2i, both_i, eps_i = train("independent")
print("Training COOPERATIVE agents...")
Q1c, Q2c, both_c, eps_c = train("cooperative")
print("\n" + "=" * 58)
print("  GREEDY POLICY EVALUATION (after training)")
print("=" * 58)
si, oki = evaluate(Q1i, Q2i, "INDEPENDENT")
sc, okc = evaluate(Q1c, Q2c, "COOPERATIVE")
first_i = eps_i[0]  if eps_i  else "never"
first_c = eps_c[0]  if eps_c  else "never"
last1000_i = sum(1 for e in eps_i if e >= EPISODES - 1000)
last1000_c = sum(1 for e in eps_c if e >= EPISODES - 1000)
print("\n" + "=" * 58)
print("  SUMMARY: Independent vs Cooperative")
print("=" * 58)
print(f"  {'Metric':<40} {'Indep':>8} {'Coop':>8}")
print(f"  {'-'*56}")
print(f"  {'Both reached goal (all eps)':<40} {both_i:>8} {both_c:>8}")
print(f"  {'First success at episode':<40} {str(first_i):>8} {str(first_c):>8}")
print(f"  {'Successes in last 1000 eps':<40} {last1000_i:>8} {last1000_c:>8}")
print(f"  {'Greedy eval success':<40} {'YES' if oki else 'NO':>8} {'YES' if okc else 'NO':>8}")
print("=" * 58)

print("""
KEY OBSERVATIONS:
  - Independent: agents learn individual goals fast,
    may ignore or block each other inadvertently.
  - Cooperative: agents learn to reach goals TOGETHER;
    harder joint condition but better coordination.
  - Cooperative agents first succeed later (harder reward)
    but maintain coordination in final policy.
  - Tabular Q-learning works here but DQN would scale
    better for larger grids or more agents.
""")