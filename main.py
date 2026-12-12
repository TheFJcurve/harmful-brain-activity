import time

import keras
import numpy as np
import pandas as pd
from keras import callbacks, layers

from config import LOGS, TEST_CSV, TEST_EEGS, TRAIN_ROWS
from data_setup import VOTE_COLS, eeg_features, eeg_window, get_input_data


def train_model(x: np.ndarray, y: np.ndarray) -> keras.Model:
    model = keras.Sequential(
        [
            keras.Input(x.shape[1:]),
            layers.Flatten(),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.4),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.6),
            layers.Dense(32, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(len(VOTE_COLS), activation="softmax"),
        ]
    )
    model.compile(optimizer="rmsprop", loss="kl_divergence")
    model.fit(
        x,
        y,
        epochs=100,
        batch_size=32,
        validation_split=0.2,
        callbacks=[
            callbacks.TensorBoard(str(LOGS / time.strftime("run_%Y_%m_%d-%H_%M_%S"))),
            callbacks.EarlyStopping(patience=20, restore_best_weights=True),
            callbacks.ReduceLROnPlateau(factor=0.1, patience=10),
        ],
    )
    return model


def predict_first_test(model: keras.Model) -> None:
    eeg_id = pd.read_csv(TEST_CSV)["eeg_id"][0]
    eeg = pd.read_parquet(TEST_EEGS / f"{eeg_id}.parquet")
    probabilities = model.predict(eeg_features(eeg_window(eeg))[None])[0]
    print(
        {
            col.removesuffix("_vote"): round(float(p), 3)
            for col, p in zip(VOTE_COLS, probabilities)
        }
    )


if __name__ == "__main__":
    x_train, y_train = get_input_data(TRAIN_ROWS)
    predict_first_test(train_model(x_train, y_train))
