import argparse
import os
from typing import ClassVar

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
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
from eeg.models import ClassProbabilityModel, LightGBMModel, MlpModel

EXPERIMENT = "eeg-band-power"
MIN_VOTES = 10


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


def scores(prefix: str, votes: np.ndarray, q: np.ndarray) -> dict[str, float]:
    p = vote_distribution(votes)
    many = votes.sum(axis=1) >= MIN_VOTES
    return {
        f"{prefix}_kl": kl_divergence(p, q),
        f"{prefix}_kl_weighted": kl_divergence(p, q, confidence_weight(votes)),
        f"{prefix}_kl_{MIN_VOTES}plus_votes": kl_divergence(p[many], q[many]),
    }


def mlflow_setup() -> None:
    server = os.environ.get("MLFLOW_TRACKING_URI")
    mlflow.set_tracking_uri(server or f"sqlite:///{MLFLOW_DB}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=None if server else MLFLOW_ARTIFACTS.as_uri())
    mlflow.set_experiment(EXPERIMENT)


class Trainer:
    model_type: str

    def __init__(self, sharpness: float = SHARPNESS):
        self.sharpness = sharpness

    def params(self) -> dict:
        raise NotImplementedError

    def fit(
        self,
        x_train: pd.DataFrame,
        votes_train: np.ndarray,
        x_val: pd.DataFrame,
        votes_val: np.ndarray,
    ) -> tuple[ClassProbabilityModel, dict[str, float]]:
        raise NotImplementedError

    def run(self) -> str:
        mlflow_setup()
        x_train, votes_train = load("train")
        x_val, votes_val = load("val")
        p_train, p_val = vote_distribution(votes_train), vote_distribution(votes_val)
        with mlflow.start_run() as run:
            mlflow.log_params(
                {
                    **self.params(),
                    "model_type": self.model_type,
                    "feature_version": FEATURE_VERSION,
                    "train_rows": len(x_train),
                    "val_rows": len(x_val),
                    "weight_sharpness": self.sharpness,
                    "weight_full_votes": FULL_VOTES,
                }
            )
            model, training_metrics = self.fit(x_train, votes_train, x_val, votes_val)
            metrics = {
                **scores("val", votes_val, model.probabilities(x_val)),
                "val_kl_uniform": kl_divergence(p_val, np.full_like(p_val, 1 / len(CLASSES))),
                "val_kl_prior": kl_divergence(p_val, np.broadcast_to(p_train.mean(axis=0), p_val.shape)),
                **training_metrics,
            }
            mlflow.log_metrics(metrics)
            model.log()
            print({k: round(v, 4) for k, v in metrics.items()}, f"run_id={run.info.run_id}")
            return run.info.run_id


class LightGBMTrainer(Trainer):
    model_type = LightGBMModel.model_type
    PARAMS: ClassVar[dict] = {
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

    def params(self) -> dict:
        return self.PARAMS

    def fit(self, x_train, votes_train, x_val, votes_val):
        train_set = expand(x_train, vote_distribution(votes_train), confidence_weight(votes_train, self.sharpness))
        val_set = expand(x_val, vote_distribution(votes_val), confidence_weight(votes_val, self.sharpness))
        booster = lgb.train(
            self.PARAMS,
            train_set,
            num_boost_round=5000,
            valid_sets=[val_set],
            callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)],
        )
        return LightGBMModel(booster), {"best_iteration": booster.best_iteration}


class MlpTrainer(Trainer):
    model_type = MlpModel.model_type
    PARAMS: ClassVar[dict] = {
        "hidden_units": "256,128",
        "dropout": 0.3,
        "learning_rate": 1e-3,
        "batch_size": 1024,
        "max_epochs": 300,
        "patience": 10,
    }

    def params(self) -> dict:
        return self.PARAMS

    def network(self, n_features: int):
        import keras

        layers = [keras.Input((n_features,))]
        for units in map(int, self.PARAMS["hidden_units"].split(",")):
            layers += [keras.layers.Dense(units, activation="relu"), keras.layers.Dropout(self.PARAMS["dropout"])]
        layers.append(keras.layers.Dense(len(CLASSES), activation="softmax"))
        network = keras.Sequential(layers)
        network.compile(
            optimizer=keras.optimizers.Adam(self.PARAMS["learning_rate"]),
            loss=keras.losses.KLDivergence(),
        )
        return network

    def fit(self, x_train, votes_train, x_val, votes_val):
        import keras
        import tensorflow as tf

        for gpu in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(gpu, True)
        keras.utils.set_random_seed(0)
        mean, scale = MlpModel.standardization_from(x_train)
        model = MlpModel(self.network(x_train.shape[1]), mean, scale)
        history = model.network.fit(
            model.standardize(x_train),
            vote_distribution(votes_train).astype(np.float32),
            sample_weight=confidence_weight(votes_train, self.sharpness),
            validation_data=(
                model.standardize(x_val),
                vote_distribution(votes_val).astype(np.float32),
                confidence_weight(votes_val, self.sharpness),
            ),
            batch_size=self.PARAMS["batch_size"],
            epochs=self.PARAMS["max_epochs"],
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=self.PARAMS["patience"],
                    restore_best_weights=True,
                )
            ],
            verbose=2,
        )
        best_epoch = int(np.argmin(history.history["val_loss"])) + 1
        return model, {"best_epoch": best_epoch, "epochs_run": len(history.history["val_loss"])}


TRAINERS: dict[str, type[Trainer]] = {trainer.model_type: trainer for trainer in (LightGBMTrainer, MlpTrainer)}


def evaluate_test(run_id: str) -> None:
    mlflow_setup()
    client = mlflow.MlflowClient()
    run = client.get_run(run_id)
    if "test_kl" in run.data.metrics:
        raise SystemExit(f"run {run_id} was already scored on test: test_kl={run.data.metrics['test_kl']:.4f}")
    run_version = run.data.params.get("feature_version")
    if run_version != FEATURE_VERSION:
        raise SystemExit(f"run {run_id} used feature version {run_version}, current is {FEATURE_VERSION}")
    model = mlflow.pyfunc.load_model(f"runs:/{run_id}/model")
    x_test, votes_test = load("test")
    test_scores = scores("test", votes_test, np.asarray(model.predict(x_test)))
    for name, value in test_scores.items():
        client.log_metric(run_id, name, value)
    print({k: round(v, 4) for k, v in test_scores.items()}, f"({len(x_test)} rows)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate-test", metavar="RUN_ID")
    parser.add_argument("--model", choices=sorted(TRAINERS), default=LightGBMTrainer.model_type)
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
        TRAINERS[args.model](args.sharpness).run()
