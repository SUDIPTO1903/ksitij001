# =========================================================
# FD001 TRAINING FILE
# =========================================================

import os, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.models import Model
from tensorflow.keras.layers import(
    Input, Conv1D, LSTM, Dense, Dropout,
    Layer, MultiHeadAttention, LayerNormalization
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.regularizers import l2
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_squared_error
import joblib

# ================= CONFIG =================

WINDOW_SIZE = 50
BATCH_SIZE = 128
EPOCHS = 50
LEARNING_RATE = 1e-3

TRAIN_PATH = "train_FD001.txt"

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "fd001_best_model.keras")
SCALER_PATH = os.path.join(MODEL_DIR, "fd001_scaler.save")

SENSOR_COLS = [
    "sensor_2","sensor_3","sensor_4",
    "sensor_7","sensor_9","sensor_11",
    "sensor_12","sensor_14","sensor_17"
]

DROP_SENSORS = [
    "sensor_1","sensor_5","sensor_10",
    "sensor_16","sensor_18","sensor_19"
]

# ================= LOAD =================

df = pd.read_csv(TRAIN_PATH, sep=r"\s+", header=None)
df.columns = (
    ["engine_id","cycle","altitude","mach_number","throttle_angle"]
    + [f"sensor_{i}" for i in range(1,22)]
)
df.drop(columns=DROP_SENSORS, inplace=True)

# ================= RUL =================

df["RUL"] = df.groupby("engine_id")["cycle"].transform("max") - df["cycle"]
df["RUL"] = df["RUL"].clip(upper=125)

# ================= SCALE =================

scaler = RobustScaler()
df[SENSOR_COLS] = scaler.fit_transform(df[SENSOR_COLS])

df = df.sort_values(["engine_id","cycle"]).reset_index(drop=True)

# ================= WINDOWING =================

def create_windows(df):
    X, y = [], []
    for _, g in df.groupby("engine_id"):
        data = g[SENSOR_COLS].values
        rul = g["RUL"].values
        for i in range(len(g) - WINDOW_SIZE + 1):
            X.append(data[i:i+WINDOW_SIZE])
            y.append(rul[i+WINDOW_SIZE-1])
    return np.array(X), np.array(y)

X_all, y_all = create_windows(df)
X_all = np.clip(X_all, -5, 5)

# ================= SPLIT =================

engine_ids = df.engine_id.unique()
train_engines = engine_ids[:80]
val_engines = engine_ids[80:]

def split_by_engine(df, X, y):
    tr, va = [], []
    idx = 0
    for eid, g in df.groupby("engine_id"):
        n = len(g) - WINDOW_SIZE + 1
        ids = list(range(idx, idx+n))
        (tr if eid in train_engines else va).extend(ids)
        idx += n
    return X[tr], X[va], y[tr], y[va]

X_train, X_val, y_train, y_val = split_by_engine(df, X_all, y_all)

# ================= ATTENTION =================

class TemporalAttention(Layer):
    def build(self, input_shape):
        self.W = self.add_weight(shape=(input_shape[-1], input_shape[-1]))
        self.b = self.add_weight(shape=(input_shape[-1],))
        self.u = self.add_weight(shape=(input_shape[-1], 1))

    def call(self, x):
        score = tf.nn.tanh(tf.tensordot(x, self.W, 1) + self.b)
        weights = tf.nn.softmax(tf.tensordot(score, self.u, 1), axis=1)
        return tf.reduce_sum(weights * x, axis=1)

# ================= MODEL =================

def build_model():
    inp = Input(shape=(WINDOW_SIZE, len(SENSOR_COLS)))
    x = Conv1D(32, 3, padding="same", activation="relu", kernel_regularizer=l2(1e-4))(inp)
    x = Conv1D(32, 3, padding="same", activation="relu", kernel_regularizer=l2(1e-4))(x)
    x = LSTM(64, return_sequences=True,
             kernel_regularizer=l2(1e-4),
             recurrent_regularizer=l2(1e-4))(x)

    attn = MultiHeadAttention(num_heads=1, key_dim=64)(x, x)
    x = LayerNormalization()(x + attn)

    x = TemporalAttention()(x)
    x = Dropout(0.25)(x)
    out = Dense(1)(x)

    model = Model(inp, out)
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE, clipnorm=1.0),
        loss=tf.keras.losses.Huber()
    )
    return model

# ================= TRAIN =================

os.makedirs(MODEL_DIR, exist_ok=True)

K.clear_session()
model = build_model()

model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[EarlyStopping(patience=8, restore_best_weights=True)],
    verbose=1
)

model.save(MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)

print("✅ FD001 MODEL & SCALER SAVED")
