from types import SimpleNamespace

import pytest

from app.services.errors import Conflict, Rejected
from app.services.training import ModelCatalog, TrainingJobs
from eeg.features import FEATURE_VERSION


class FakeMlflowClient:
    def __init__(self, feature_version: str):
        self.feature_version = feature_version
        self.aliases = {}

    def get_model_version(self, name, version):
        return SimpleNamespace(version=version, run_id="run-1", creation_timestamp=1_765_000_000_000)

    def get_run(self, run_id):
        params = {"feature_version": self.feature_version, "model_type": "mlp"}
        return SimpleNamespace(data=SimpleNamespace(params=params, metrics={"val_kl": 0.9}))

    def set_registered_model_alias(self, name, alias, version):
        self.aliases[alias] = version


def catalog_with(client: FakeMlflowClient) -> ModelCatalog:
    catalog = ModelCatalog()
    catalog.client = lambda: client
    return catalog


def test_promote_refuses_a_model_trained_on_other_features():
    client = FakeMlflowClient(feature_version="0")
    with pytest.raises(Rejected, match="feature version 0"):
        catalog_with(client).promote("3")
    assert client.aliases == {}


def test_promote_sets_the_production_alias():
    client = FakeMlflowClient(feature_version=FEATURE_VERSION)
    promoted = catalog_with(client).promote("3")
    assert client.aliases == {"production": "3"}
    assert promoted["is_production"] and promoted["model_type"] == "mlp"


def test_only_one_training_job_at_a_time():
    one_active_job = SimpleNamespace(scalar=lambda query: 1)
    with pytest.raises(Conflict):
        TrainingJobs(one_active_job).create(requested_by=1, model_type="mlp")


def test_unknown_model_type_is_rejected():
    with pytest.raises(Rejected):
        TrainingJobs(SimpleNamespace(scalar=lambda query: 0)).create(requested_by=1, model_type="xgboost")
