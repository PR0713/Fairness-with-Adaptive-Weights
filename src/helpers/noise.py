import numpy as np


def inject_noise(y, noise_ratio, s, seed=0):
    """Group-dependent noise: flip `noise_ratio` of labels independently in each sensitive group."""
    rng = np.random.default_rng(seed)
    y_noisy = y.copy()
    for group in [0, 1]:
        group_idx = np.where(s == group)[0]
        n_flip = int(len(group_idx) * noise_ratio)
        if n_flip > 0:
            flip_idx = rng.choice(group_idx, size=n_flip, replace=False)
            y_noisy[flip_idx] = 1 - y_noisy[flip_idx]
    return y_noisy
