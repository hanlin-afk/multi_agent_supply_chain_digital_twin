import numpy as np

def cost_policy(state):
    cost = state[:,2]
    score = 1/(cost+1e-6)
    return score/score.sum()

def risk_policy(state):
    risk = state[:,0]
    score = 1/(risk+0.01)
    return score/score.sum()

class EpsilonGreedy:
    def __init__(self, eps=0.2):
        self.eps = eps

    def act(self, state):
        if np.random.rand() < self.eps:
            return np.random.dirichlet(np.ones(len(state)))
        return risk_policy(state)
