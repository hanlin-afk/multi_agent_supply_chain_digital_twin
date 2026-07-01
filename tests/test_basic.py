from src.environment import SupplyChainEnv

def test_env():
    env = SupplyChainEnv()
    s = env.reset()
    assert s.shape[1] == 3
