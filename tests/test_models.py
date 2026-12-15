from typing import ClassVar

import mlflow
import numpy as np
import pandas as pd
import pytest

from eeg.dataset import CLASSES, vote_distribution
from eeg.features import FEATURE_NAMES
from eeg.train import LightGBMTrainer, MlpTrainer, kl_divergence


def learnable_windows(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    features = pd.DataFrame(np.zeros((n, len(FEATURE_NAMES))), columns=FEATURE_NAMES)
    true_class = rng.integers(0, len(CLASSES), size=n)
    features.iloc[:, : len(CLASSES)] = 3 * np.eye(len(CLASSES))[true_class] + rng.normal(size=(n, len(CLASSES)))
    features.iloc[:5, 1] = np.nan
    votes = rng.integers(0, 2, size=(n, len(CLASSES))).astype(np.float64)
    votes[np.arange(n), true_class] += rng.integers(3, 10, size=n)
    return features, votes


class QuickMlpTrainer(MlpTrainer):
    PARAMS: ClassVar[dict] = {
        **MlpTrainer.PARAMS,
        "hidden_units": "32",
        "batch_size": 128,
        "max_epochs": 40,
        "patience": 5,
    }


@pytest.mark.parametrize("trainer", [LightGBMTrainer(), QuickMlpTrainer()], ids=["lightgbm", "mlp"])
def test_trainer_beats_uniform_and_round_trips_through_mlflow(trainer, tmp_path):
    x_train, votes_train = learnable_windows(1500, seed=0)
    x_val, votes_val = learnable_windows(300, seed=1)
    model, _ = trainer.fit(x_train, votes_train, x_val, votes_val)

    probabilities = model.probabilities(x_val)
    assert probabilities.shape == (len(x_val), len(CLASSES))
    assert np.allclose(probabilities.sum(axis=1), 1, atol=1e-4)
    p_val = vote_distribution(votes_val)
    assert kl_divergence(p_val, probabilities) < 0.5 * kl_divergence(p_val, np.full_like(p_val, 1 / len(CLASSES)))

    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    experiment = mlflow.create_experiment("test", artifact_location=(tmp_path / "artifacts").as_uri())
    with mlflow.start_run(experiment_id=experiment) as run:
        model.log()
    loaded = mlflow.pyfunc.load_model(f"runs:/{run.info.run_id}/model")
    shuffled_columns = x_val[list(reversed(FEATURE_NAMES))]
    assert np.allclose(np.asarray(loaded.predict(shuffled_columns)), probabilities, atol=1e-5)
