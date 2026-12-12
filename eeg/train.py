import argparse
import os

import lightgbm as lgb
import mlflow
import numpy as np
from scipy.special import rel_entr

from eeg.config import MLFLOW_ARTIFACTS, MLFLOW_DB
from eeg.dataset import (
    CLASSES,
    FULL_VOTES,
    SHARPNESS,
    confidence_weight,
    load,
    vote_distribution,
)
from eeg.features import FEATURE_VERSION

EXPERIMENT = "eeg-band-power"
MIN_VOTES = 10
PARAMS = {
    "objective": "multiclass",
    "num_class": len(CLASSES),
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbosity": -1,
}


def kl_divergence(
    p: np.ndarray,
    q: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    per_row = rel_entr(p, np.clip(q, 1e-15, 1)).sum(axis=1)
    return float(np.average(per_row, weights=weights))


def expand(x, p: np.ndarray, weights: np.ndarray | None = None) -> lgb.Dataset:
    rows, labels = np.nonzero(p)
    w = p[rows, labels] * (1 if weights is None else weights[rows])
    return lgb.Dataset(x.iloc[rows], label=labels, weight=w, free_raw_data=False)


def _scores(prefix: str, votes: np.ndarray, q: np.ndarray) -> dict[str, float]:
    p = vote_distribution(votes)
    many = votes.sum(axis=1) >= MIN_VOTES
    return {
        f"{prefix}_kl": kl_divergence(p, q),
        f"{prefix}_kl_weighted": kl_divergence(p, q, confidence_weight(votes)),
        f"{prefix}_kl_{MIN_VOTES}plus_votes": kl_divergence(p[many], q[many]),
    }


def _mlflow_setup() -> None:
    server = os.environ.get("MLFLOW_TRACKING_URI")
    mlflow.set_tracking_uri(server or f"sqlite:///{MLFLOW_DB}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(
            EXPERIMENT, artifact_location=None if server else MLFLOW_ARTIFACTS.as_uri()
        )
    mlflow.set_experiment(EXPERIMENT)


def train(sharpness: float = SHARPNESS) -> None:
    _mlflow_setup()
    x_train, votes_train = load("train")
    x_val, votes_val = load("val")
    p_train, p_val = vote_distribution(votes_train), vote_distribution(votes_val)
    train_set = expand(x_train, p_train, confidence_weight(votes_train, sharpness))
    val_set = expand(x_val, p_val, confidence_weight(votes_val, sharpness))
    with mlflow.start_run() as run:
        booster = lgb.train(
            PARAMS,
            train_set,
            num_boost_round=5000,
            valid_sets=[val_set],
            callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)],
        )
        metrics = {
            **_scores(
                "val",
                votes_val,
                booster.predict(x_val, num_iteration=booster.best_iteration),
            ),
            "val_kl_uniform": kl_divergence(
                p_val, np.full_like(p_val, 1 / len(CLASSES))
            ),
            "val_kl_prior": kl_divergence(
                p_val, np.broadcast_to(p_train.mean(axis=0), p_val.shape)
            ),
            "best_iteration": booster.best_iteration,
        }
        mlflow.log_params(
            {
                **PARAMS,
                "feature_version": FEATURE_VERSION,
                "train_rows": len(x_train),
                "val_rows": len(x_val),
                "weight_sharpness": sharpness,
                "weight_full_votes": FULL_VOTES,
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.lightgbm.log_model(booster, name="model")
        print({k: round(v, 4) for k, v in metrics.items()}, f"run_id={run.info.run_id}")


def evaluate_test(run_id: str) -> None:
    _mlflow_setup()
    client = mlflow.MlflowClient()
    run = client.get_run(run_id)
    if "test_kl" in run.data.metrics:
        raise SystemExit(
            f"run {run_id} was already scored on test: test_kl={run.data.metrics['test_kl']:.4f}"
        )
    run_version = run.data.params.get("feature_version")
    if run_version != FEATURE_VERSION:
        raise SystemExit(
            f"run {run_id} used feature version {run_version}, current is {FEATURE_VERSION}"
        )
    booster = mlflow.lightgbm.load_model(f"runs:/{run_id}/model")
    x_test, votes_test = load("test")
    scores = _scores("test", votes_test, booster.predict(x_test))
    for name, value in scores.items():
        client.log_metric(run_id, name, value)
    print({k: round(v, 4) for k, v in scores.items()}, f"({len(x_test)} rows)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate-test", metavar="RUN_ID")
    parser.add_argument(
        "--sharpness",
        type=float,
        default=SHARPNESS,
        help="confidence weighting; 0 turns it off",
    )
    args = parser.parse_args()
    if args.evaluate_test:
        evaluate_test(args.evaluate_test)
    else:
        train(args.sharpness)
