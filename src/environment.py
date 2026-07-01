import numpy as np

class SupplyChainEnv:
    def __init__(self, n=15, seed=0):
        self.n = n
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.stress = self.rng.uniform(0,1,self.n)
        self.capacity = self.rng.uniform(40,100,self.n)
        self.cost = self.rng.uniform(1,10,self.n)
        return self.state()

    def step(self, action):
        disruption = (self.stress + self.rng.normal(0,0.1,self.n)) > 0.65
        fulfilled = np.minimum(action, self.capacity * (~disruption))
        reward = np.sum(fulfilled) - np.sum(action * self.cost)

        self.stress = np.clip(self.stress + self.rng.normal(0,0.05,self.n),0,1)
        return self.state(), reward

    def state(self):
        return np.stack([self.stress, self.capacity, self.cost], axis=1)
