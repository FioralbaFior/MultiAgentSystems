"""
WORKED BY: FIORALBA FRASHERI

Opinion Consensus on a Network
- Network of agents using adjacency list
- Random opinions (0 or 1)
- Each step: agent adopts majority opinion of neighbors
- Observes: consensus emergence and effect of network density
"""

import random

class OpinionNetwork:
    def __init__(self, num_agents, adjacency_list, seed=42):
        """
        Args:
            num_agents: Number of agents in the network
            adjacency_list: dict {agent_id: [neighbor_ids]}
            seed: Random seed for reproducibility
        """
        random.seed(seed)
        self.num_agents = num_agents
        self.adjacency_list = adjacency_list
        self.opinions = {i: random.randint(0, 1) for i in range(num_agents)}
        self.history = [dict(self.opinions)]

    def majority_opinion(self, agent):
        """Return the majority opinion among an agent's neighbors (ties keep own opinion)."""
        neighbors = self.adjacency_list.get(agent, [])
        if not neighbors:
            return self.opinions[agent]
        votes = [self.opinions[n] for n in neighbors]
        ones = sum(votes)
        zeros = len(votes) - ones
        if ones > zeros:
            return 1
        elif zeros > ones:
            return 0
        else:
            return self.opinions[agent]  # tie=> keep own opinion

    def step(self):
        """Run one simulation step (all agents update simultaneously)."""
        new_opinions = {}
        for agent in range(self.num_agents):
            new_opinions[agent] = self.majority_opinion(agent)
        self.opinions = new_opinions
        self.history.append(dict(self.opinions))

    def run(self, steps):
        """Run simulation for a given number of steps."""
        for _ in range(steps):
            self.step()
            if self.has_consensus():
                break

    def has_consensus(self):
        """Check if all agents share the same opinion."""
        return len(set(self.opinions.values())) == 1

    def convergence_step(self):
        """Return the step at which consensus was reached, or None."""
        for i, state in enumerate(self.history):
            if len(set(state.values())) == 1:
                return i
        return None

    def report(self, label="Network"):
        print(f"\n{'='*50}")
        print(f"  {label}")
        print(f"{'='*50}")
        print(f"  Agents        : {self.num_agents}")
        print(f"  Steps run     : {len(self.history) - 1}")
        print(f"  Consensus     : {'YES' if self.has_consensus() else 'NO'}")
        conv = self.convergence_step()
        if conv is not None:
            print(f"  Converged at  : Step {conv}")
        print(f"  Final opinions: {self.opinions}")
        print(f"{'='*50}")
        print(f"  Step-by-step opinion counts (0s vs 1s):")
        for i, state in enumerate(self.history):
            zeros = sum(1 for v in state.values() if v == 0)
            ones  = sum(1 for v in state.values() if v == 1)
            marker = " ← CONSENSUS" if len(set(state.values())) == 1 else ""
            print(f"    Step {i:2d}: {zeros} zeros | {ones} ones{marker}")
        print(f"{'='*50}\n")


# -------------------------------------------------Network Definitions-----------------------------------------------------------

# SPARSE network (low density)
sparse_adj = {
    0: [1],
    1: [0, 2],
    2: [1, 3],
    3: [2, 4],
    4: [3, 5],
    5: [4, 6],
    6: [5, 7],
    7: [6, 8],
    8: [7, 9],
    9: [8],
}

# DENSE network (high density — most agents connected to most others)
dense_adj = {
    0: [1, 2, 3, 4, 5, 6, 7, 8, 9],
    1: [0, 2, 3, 4, 5, 6, 7, 8, 9],
    2: [0, 1, 3, 4, 5, 6, 7, 8, 9],
    3: [0, 1, 2, 4, 5, 6, 7, 8, 9],
    4: [0, 1, 2, 3, 5, 6, 7, 8, 9],
    5: [0, 1, 2, 3, 4, 6, 7, 8, 9],
    6: [0, 1, 2, 3, 4, 5, 7, 8, 9],
    7: [0, 1, 2, 3, 4, 5, 6, 8, 9],
    8: [0, 1, 2, 3, 4, 5, 6, 7, 9],
    9: [0, 1, 2, 3, 4, 5, 6, 7, 8],
}

# MEDIUM network
medium_adj = {
    0: [1, 2, 3],
    1: [0, 2, 4],
    2: [0, 1, 5],
    3: [0, 4, 6],
    4: [1, 3, 7],
    5: [2, 6, 8],
    6: [3, 5, 9],
    7: [4, 8, 9],
    8: [5, 7, 9],
    9: [6, 7, 8],
}

# --------------------------------------------------Run Simulations-----------------------------------------------------------

NUM_AGENTS = 10
STEPS = 20

print("=" * 50)
print("  OPINION CONSENSUS SIMULATION")
print("  Comparing Sparse, Medium, and Dense Networks")
print("=" * 50)

sparse_net = OpinionNetwork(NUM_AGENTS, sparse_adj, seed=42)
sparse_net.run(STEPS)
sparse_net.report("SPARSE Network (chain topology)")

medium_net = OpinionNetwork(NUM_AGENTS, medium_adj, seed=42)
medium_net.run(STEPS)
medium_net.report("MEDIUM Network (3 neighbors each)")

dense_net = OpinionNetwork(NUM_AGENTS, dense_adj, seed=42)
dense_net.run(STEPS)
dense_net.report("DENSE Network (fully connected)")

# Summary
print("\nSUMMARY: Network Density vs Convergence")
print(f"{'Network':<12} {'Consensus':<12} {'Steps to Converge'}")
print("-" * 40)
for label, net in [("Sparse", sparse_net), ("Medium", medium_net), ("Dense", dense_net)]:
    conv = net.convergence_step()
    consensus = "YES" if net.has_consensus() else "NO"
    steps = str(conv) if conv is not None else "Did not converge"
    print(f"{label:<12} {consensus:<12} {steps}")