import numpy as np

def metrics(rewards):
    return {
        "mean": float(np.mean(rewards)),
        "std": float(np.std(rewards))
    }
