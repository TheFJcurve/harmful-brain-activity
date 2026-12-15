import tempfile
from pathlib import Path
from typing import ClassVar

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from mlflow.pyfunc import PythonModel

from eeg.features import FEATURE_NAMES


class ClassProbabilityModel(PythonModel):
    model_type: str
    pip_requirements: ClassVar[list[str]]

    def __getstate__(self) -> dict:
        return {}

    def __setstate__(self, state: dict) -> None:
        pass

    def predict(self, context, model_input, params=None):
        return self.probabilities(model_input[FEATURE_NAMES])

    def probabilities(self, features: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def save_artifacts(self, directory: Path) -> dict[str, str]:
        raise NotImplementedError

    def log(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifacts = self.save_artifacts(Path(directory))
            mlflow.pyfunc.log_model(
                name="model",
                python_model=self,
                artifacts=artifacts,
                pip_requirements=self.pip_requirements,
            )


class LightGBMModel(ClassProbabilityModel):
    model_type = "lightgbm"
    pip_requirements: ClassVar[list[str]] = ["lightgbm", "pandas", "numpy"]

    def __init__(self, booster: lgb.Booster | None = None):
        self.booster = booster

    def load_context(self, context) -> None:
        self.booster = lgb.Booster(model_file=context.artifacts["booster"])

    def probabilities(self, features: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(features)

    def save_artifacts(self, directory: Path) -> dict[str, str]:
        booster_path = directory / "booster.txt"
        self.booster.save_model(booster_path, num_iteration=self.booster.best_iteration or None)
        return {"booster": str(booster_path)}


class MlpModel(ClassProbabilityModel):
    model_type = "mlp"
    pip_requirements: ClassVar[list[str]] = ["tensorflow~=2.18.0", "keras~=3.8.0", "pandas", "numpy"]

    def __init__(self, network=None, mean: np.ndarray | None = None, scale: np.ndarray | None = None):
        self.network = network
        self.mean = mean
        self.scale = scale

    @classmethod
    def standardization_from(cls, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        values = features.to_numpy(np.float64)
        values[~np.isfinite(values)] = np.nan
        mean = np.nanmean(values, axis=0)
        scale = np.nanstd(values, axis=0)
        scale[~(scale > 0)] = 1.0
        return np.nan_to_num(mean), scale

    def standardize(self, features: pd.DataFrame) -> np.ndarray:
        values = (features.to_numpy(np.float64) - self.mean) / self.scale
        return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def load_context(self, context) -> None:
        import keras

        self.network = keras.models.load_model(context.artifacts["network"], compile=False)
        standardization = np.load(context.artifacts["standardization"])
        self.mean, self.scale = standardization["mean"], standardization["scale"]

    def probabilities(self, features: pd.DataFrame) -> np.ndarray:
        return self.network.predict(self.standardize(features), batch_size=4096, verbose=0).astype(np.float64)

    def save_artifacts(self, directory: Path) -> dict[str, str]:
        network_path = directory / "network.keras"
        standardization_path = directory / "standardization.npz"
        self.network.save(network_path)
        np.savez(standardization_path, mean=self.mean, scale=self.scale)
        return {"network": str(network_path), "standardization": str(standardization_path)}
