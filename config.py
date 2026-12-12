from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
LOGS = ROOT / 'logs'

TRAIN_CSV = DATA / 'train.csv'
TEST_CSV = DATA / 'test.csv'
TRAIN_EEGS = DATA / 'train_eegs'
TEST_EEGS = DATA / 'test_eegs'

EEG_SAMPLE_RATE = 200  # Hz
EEG_SECONDS = 50  # length of a labelled window
EEG_WINDOW = EEG_SAMPLE_RATE * EEG_SECONDS  # samples per window

TRAIN_ROWS = 100  # rows of train.csv to load
