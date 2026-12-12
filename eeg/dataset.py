import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from eeg.config import DATA, SPLITS_CSV, TRAIN_CSV, TRAIN_EEGS
from eeg.features import FEATURE_NAMES, FEATURE_VERSION, recording_features

VOTE_COLS = [
    "seizure_vote",
    "lpd_vote",
    "gpd_vote",
    "lrda_vote",
    "grda_vote",
    "other_vote",
]
CLASSES = [c.removesuffix("_vote") for c in VOTE_COLS]
SPLITS = ("train", "val", "test")
FEATURES_PARQUET = DATA / f"features_v{FEATURE_VERSION}.parquet"


FULL_VOTES = 20
SHARPNESS = 3.0


def vote_distribution(votes: np.ndarray) -> np.ndarray:
    return votes / votes.sum(axis=1, keepdims=True)


def confidence_weight(
    votes: np.ndarray,
    sharpness: float = SHARPNESS,
) -> np.ndarray:
    chance = 1 / len(VOTE_COLS)
    agreement = (vote_distribution(votes).max(axis=1) - chance) / (1 - chance)
    votes_seen = np.minimum(votes.sum(axis=1), FULL_VOTES) / FULL_VOTES
    weight = np.exp(sharpness * votes_seen * agreement)
    return weight / weight.mean()


def make_splits(
    train: pd.DataFrame,
    seed: int = 0,
    fractions=(0.7, 0.15, 0.15),
) -> pd.DataFrame:
    votes = train.groupby("patient_id")[VOTE_COLS].sum()
    majority = votes.to_numpy().argmax(axis=1)
    rng = np.random.default_rng(seed)
    rows = []
    for cls in np.unique(majority):
        patients = rng.permutation(votes.index[majority == cls].to_numpy())
        cuts = np.round(np.cumsum(fractions)[:-1] * len(patients)).astype(int)
        for split, group in zip(SPLITS, np.split(patients, cuts)):
            rows += [(p, split) for p in group]
    return pd.DataFrame(rows, columns=["patient_id", "split"]).sort_values(
        "patient_id", ignore_index=True
    )


def _featurize(job: tuple[int, np.ndarray]) -> np.ndarray:
    eeg_id, offsets = job
    return recording_features(
        pd.read_parquet(TRAIN_EEGS / f"{eeg_id}.parquet"), offsets
    )


def build_features(train: pd.DataFrame) -> pd.DataFrame:
    positions = train.groupby("eeg_id").indices
    offsets = train["eeg_label_offset_seconds"].to_numpy()
    features = np.empty((len(train), len(FEATURE_NAMES)), np.float32)
    start = time.monotonic()
    with ProcessPoolExecutor() as pool:
        jobs = ((eeg_id, offsets[pos]) for eeg_id, pos in positions.items())
        for n, (pos, rows) in enumerate(
            zip(positions.values(), pool.map(_featurize, jobs, chunksize=16)), 1
        ):
            features[pos] = rows
            if n % 1000 == 0 or n == len(positions):
                print(
                    f"{n}/{len(positions)} recordings, {time.monotonic() - start:.0f}s",
                    flush=True,
                )
    labels = train[["label_id", "eeg_id", "patient_id", *VOTE_COLS]]
    return labels.reset_index(drop=True).join(pd.DataFrame(features, columns=FEATURE_NAMES))


def load(split: str) -> tuple[pd.DataFrame, np.ndarray]:
    table = pd.read_parquet(FEATURES_PARQUET).merge(
        pd.read_csv(SPLITS_CSV), on="patient_id", validate="many_to_one"
    )
    table = table[table["split"] == split]
    return table[FEATURE_NAMES], table[VOTE_COLS].to_numpy(np.float64)


if __name__ == "__main__":
    train = pd.read_csv(TRAIN_CSV)
    if SPLITS_CSV.exists():
        print(f"{SPLITS_CSV.name} exists, keeping it")
    else:
        make_splits(train).to_csv(SPLITS_CSV, index=False)
        print(f"wrote {SPLITS_CSV.name}")
    if FEATURES_PARQUET.exists():
        print(f"{FEATURES_PARQUET.name} exists; delete it to rebuild")
    else:
        build_features(train).to_parquet(FEATURES_PARQUET, index=False)
        print(f"wrote {FEATURES_PARQUET.name}")
