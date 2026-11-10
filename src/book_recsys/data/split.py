from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PilotData:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def make_pilot(ratings: pd.DataFrame, n_users: int, seed: int) -> PilotData:
    unique = ratings.groupby(["user_id", "book_id"], as_index=False, sort=True).rating.mean()
    counts = unique.groupby("user_id").size()
    eligible = counts[counts >= 20].index.to_numpy()
    if not 1 <= n_users <= len(eligible):
        raise ValueError(f"Reader count must be between 1 and {len(eligible):,}")

    readers = np.random.default_rng(seed).choice(eligible, n_users, replace=False)
    sample = unique[unique.user_id.isin(readers)].reset_index(drop=True)
    partitions = np.zeros(len(sample), dtype=np.int8)
    rng = np.random.default_rng(seed)
    for rows in sample.groupby("user_id", sort=True).indices.values():
        shuffled = rng.permutation(rows)
        holdout = len(rows) // 10
        partitions[shuffled[:holdout]] = 1
        partitions[shuffled[holdout:2 * holdout]] = 2

    return PilotData(
        train=sample[partitions == 0].reset_index(drop=True),
        validation=sample[partitions == 1].reset_index(drop=True),
        test=sample[partitions == 2].reset_index(drop=True),
    )
