import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.layers import Layer

# ================= CUSTOM LAYER (MATCH TRAINING) =================
class TemporalAttention(Layer):
    def build(self, input_shape):
        self.W = self.add_weight(
            shape=(input_shape[-1], input_shape[-1]),
            initializer="glorot_uniform"
        )
        self.b = self.add_weight(
            shape=(input_shape[-1],),
            initializer="zeros"
        )
        self.u = self.add_weight(
            shape=(input_shape[-1], 1),
            initializer="glorot_uniform"
        )

    def call(self, x):
        score = tf.nn.tanh(tf.tensordot(x, self.W, axes=1) + self.b)
        weights = tf.nn.softmax(tf.tensordot(score, self.u, axes=1), axis=1)
        return tf.reduce_sum(weights * x, axis=1)

# ================= CONFIG =================
MODEL_PATH = "models/fd001_best_model.keras"
DATA_PATH  = "test_FD001.txt"

DEFAULT_WINDOW = 50
MAX_RUL = 125

SENSOR_COLS = [
    "sensor_2","sensor_3","sensor_4",
    "sensor_7","sensor_9","sensor_11",
    "sensor_12","sensor_14","sensor_17"
]

# ================= LOAD MODEL =================
model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False,
    custom_objects={"TemporalAttention": TemporalAttention}
)

# ================= LOAD DATA =================
df = pd.read_csv(DATA_PATH, sep=r"\s+", header=None)
df.columns = (
    ["engine_id","cycle","altitude","mach","throttle"] +
    [f"sensor_{i}" for i in range(1,22)]
)

# ================= USER INPUT =================
eid = int(input("Enter Engine ID: "))
eng = df[df.engine_id == eid].sort_values("cycle")

if eng.empty:
    print("Invalid Engine ID")
    exit()

# ================= ADAPTIVE WINDOW (FIX) =================
WINDOW = min(DEFAULT_WINDOW, len(eng))

X = eng[SENSOR_COLS].values[-WINDOW:]
X = np.clip(X, -5, 5)
X = X.reshape(1, WINDOW, len(SENSOR_COLS))

# ================= PREDICTION =================
pred_rul = float(model.predict(X, verbose=0)[0][0])
pred_rul = max(0, min(MAX_RUL, pred_rul))
health = (pred_rul / MAX_RUL) * 100

# ================= OUTPUT =================
print("========== FD001 RESULT ==========")
print(f"Engine ID      : {eid}")
print(f"Predicted RUL  : {pred_rul:.2f}")
print(f"Health (%)     : {health:.2f}")
print("=================================")
