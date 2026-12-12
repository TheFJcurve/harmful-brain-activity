from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

TRAIN_CSV = DATA / "train.csv"
TRAIN_EEGS = DATA / "train_eegs"
SPLITS_CSV = ROOT / "splits.csv"

EEG_SAMPLE_RATE = 200
EEG_SECONDS = 50
EEG_WINDOW = EEG_SAMPLE_RATE * EEG_SECONDS

MLFLOW_DB = ROOT / "mlflow.db"
MLFLOW_ARTIFACTS = ROOT / "mlruns"
