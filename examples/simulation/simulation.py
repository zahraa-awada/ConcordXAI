"""Simulation: how often does the noise baseline call two methods different?

Each "method" returns a known importance pattern plus random noise, so the true agreement is known.
For every scenario, 300 analyses of 5 seeds per method are run, and the share of each verdict is
saved to simulation_results.csv. Run: python simulation.py (about 30 seconds).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from concordxai.core.agreement import rank_correlation
from concordxai.core.explanation import Explanation
from concordxai.core.stability import noise_baseline

N_FEATURES, N_ROWS, N_SEEDS, N_REPEATS = 10, 20, 5, 300
TRUE = np.linspace(3, 0.5, N_FEATURES)          # true importance of each feature
SWAPPED = TRUE[[4, 1, 2, 3, 0, 5, 6, 7, 8, 9]]   # features 1 and 5 swapped
REVERSED = TRUE[::-1]

# name, pattern of method B, noise of A, noise of B (method A always follows TRUE)
SCENARIOS = [
    ("Same pattern, equal noise", TRUE, 2.0, 2.0),
    ("Same pattern, A stable, B noisy", TRUE, 0.5, 3.0),
    ("Two features swapped", SWAPPED, 2.0, 2.0),
    ("Reversed ranking", REVERSED, 2.0, 2.0),
]


def runs(method: str, pattern: np.ndarray, noise: float, rng: np.random.Generator) -> list[Explanation]:
    return [Explanation(method=method, values=np.abs(pattern + rng.normal(scale=noise, size=(N_ROWS, N_FEATURES))),
                        feature_names=[f"x{i}" for i in range(N_FEATURES)], signed=False, seed=seed)
            for seed in range(N_SEEDS)]


rng = np.random.default_rng(0)
rows = []
for name, pattern_b, noise_a, noise_b in SCENARIOS:
    verdicts = pd.Series([noise_baseline(runs("a", TRUE, noise_a, rng), runs("b", pattern_b, noise_b, rng),
                                         rank_correlation).verdict for _ in range(N_REPEATS)])
    shares = verdicts.value_counts(normalize=True)
    rows.append({"scenario": name, **{v: shares.get(v, 0.0) for v in
                                     ("Within noise", "Beyond noise, small", "Beyond noise")}})
    print(f"{name}: {dict(shares.round(3))}")

pd.DataFrame(rows).round(3).to_csv(Path(__file__).with_name("simulation_results.csv"), index=False)