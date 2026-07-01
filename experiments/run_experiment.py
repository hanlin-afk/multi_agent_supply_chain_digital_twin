import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.environment import SupplyChainEnv
from src.policies import cost_policy, risk_policy, EpsilonGreedy
from src.evaluation import metrics

def simulate(policy, steps=25):
    env = SupplyChainEnv()
    s = env.reset()
    rewards = []
    for _ in range(steps):
        if callable(policy):
            a = policy(s)
        else:
            a = policy.act(s)
        s, r = env.step(a)
        rewards.append(r)
    return rewards

def main():
    cost = simulate(cost_policy)
    risk = simulate(risk_policy)
    eps = simulate(EpsilonGreedy())

    print("cost:", metrics(cost))
    print("risk:", metrics(risk))
    print("epsilon:", metrics(eps))

if __name__ == "__main__":
    main()
