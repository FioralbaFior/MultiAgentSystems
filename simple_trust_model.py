"""
WORKED BY: FIORALBA FRASHERI
Simple Trust Model for Multi-Agent Systems
- Success/Failure defined by task outcome
- Threshold at 0.6
- Trust updates using exponential moving average
"""

class TrustModel:
    def __init__(self, initial_trust=0.5, alpha=0.2, threshold=0.6):
        """
        Args:
            initial_trust: Starting trust score (0 to 1)
            alpha: Learning rate for trust updates
            threshold: Minimum trust score to delegate tasks
        """
        self.trust = initial_trust
        self.alpha = alpha
        self.threshold = threshold
        self.history = [initial_trust]
        self.interactions = []

    def update(self, success: bool):
        """
        Update trust score based on interaction outcome.
        Args:
            success: True if the interaction was successful, False if failure
        """
        outcome = 1 if success else 0
        self.trust = (1 - self.alpha) * self.trust + self.alpha * outcome
        self.history.append(round(self.trust, 4))
        self.interactions.append("SUCCESS" if success else "FAILURE")
        return self.trust

    def is_trusted(self):
        """Returns True if the agent's trust score is above the threshold."""
        return self.trust >= self.threshold

    def report(self):
        """Print a summary of the trust model state."""
        print(f"\n{'='*45}")
        print(f"  Trust Model Report")
        print(f"{'='*45}")
        print(f"  Current Trust Score : {self.trust:.4f}")
        print(f"  Threshold           : {self.threshold}")
        print(f"  Trusted?            : {' YES' if self.is_trusted() else 'NO'}")
        print(f"{'='*45}")
        print(f"  Interaction History:")
        for i, (outcome, score) in enumerate(zip(self.interactions, self.history[1:]), 1):
            status = "OK!!" if outcome == "SUCCESS" else "FAIL!!"
            print(f"    Round {i}: Status: {status} Outcome: {outcome:<10} → Trust = {score:.4f}")
        print(f"{'='*45}\n")


# ---------------------------------------------------- Simulation----------------------------------------------------------------------- 

if __name__ == "__main__":
    agent_trust = TrustModel(initial_trust=0.5, alpha=0.2, threshold=0.6)

    # Simulate a sequence of interactions
    interactions = [True, True, False, True, False, False, True, True, True, False]

    print("Running trust model simulation...")
    print(f"Initial Trust: {agent_trust.trust}")

    for i, success in enumerate(interactions, 1):
        new_trust = agent_trust.update(success)
        status = "SUCCESS" if success else "FAILURE"
        trusted = "TRUSTED" if agent_trust.is_trusted() else "NOT TRUSTED"
        print(f"Round {i:2d}: {status:<10} → Trust = {new_trust:.4f}  [{trusted}]")

    agent_trust.report()