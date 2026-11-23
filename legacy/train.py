import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import random
import os
tf.config.run_functions_eagerly(True)
# =========================
# LOAD DATA
# =========================
X = np.load("X_norm.npy")
y = np.load("y_norm.npy")

print("Loaded dataset:")
print("X:", X.shape)
print("y:", y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nSplit:")
print("Train:", X_train.shape)
print("Test :", X_test.shape)

# =========================
# FIXED LTC LAYER
# =========================
class LTCLayer(layers.Layer):
    def __init__(self, units, **kwargs):
        super(LTCLayer, self).__init__(**kwargs)
        self.units = units

    def build(self, input_shape):
        self.W = self.add_weight(
            shape=(input_shape[-1], self.units),
            initializer='random_normal',
            trainable=True
        )
        self.U = self.add_weight(
            shape=(self.units, self.units),
            initializer='random_normal',
            trainable=True
        )
        self.b = self.add_weight(
            shape=(self.units,),
            initializer='zeros',
            trainable=True
        )

    def call(self, inputs):
        h = tf.zeros((tf.shape(inputs)[0], self.units))

        # TFLite-compatible loop
        for t in range(inputs.shape[1]):
            x_t = inputs[:, t, :]
            h = tf.tanh(tf.matmul(x_t, self.W) + tf.matmul(h, self.U) + self.b)

        return h

    def get_config(self):
        config = super().get_config()
        config.update({"units": self.units})
        return config


# =========================
# BUILD MODEL (UNCHANGED)
# =========================
def build_model(params):
    model = models.Sequential([
        LTCLayer(params['ltc_units']),
        layers.Dense(params['dense1'], activation='relu'),
        layers.Dense(params['dense2'], activation='relu'),
        layers.Dense(1)
    ])

    optimizer = tf.keras.optimizers.Adam(learning_rate=params['lr'])

    model.compile(
        optimizer=optimizer,
        loss='mse',
        metrics=['mae']
    )

    return model


# =========================
# FITNESS FUNCTION (UNCHANGED)
# =========================
def evaluate(params):
    model = build_model(params)

    history = model.fit(
        X_train, y_train,
        epochs=20,
        batch_size=32,
        validation_split=0.2,
        verbose=0
    )

    val_loss = min(history.history['val_loss'])
    return val_loss


# =========================
# SHMS (UNCHANGED)
# =========================
def shms_optimize(num_snails=5, iterations=5):

    def random_params():
        return {
            'ltc_units': random.choice([16, 32, 64]),
            'dense1': random.choice([8, 16, 32]),
            'dense2': random.choice([4, 8, 16]),
            'lr': random.uniform(1e-4, 5e-3)
        }

    snails = [random_params() for _ in range(num_snails)]
    fitness = [evaluate(s) for s in snails]

    best_idx = np.argmin(fitness)
    best_snail = snails[best_idx]
    best_score = fitness[best_idx]

    print("\nInitial Best:", best_snail, "Loss:", best_score)

    for it in range(iterations):
        print(f"\n--- SHMS Iteration {it+1} ---")

        for i in range(num_snails):

            new_snail = snails[i].copy()

            new_snail['ltc_units'] = random.choice([16, 32, 64])
            new_snail['dense1'] = random.choice([8, 16, 32])
            new_snail['dense2'] = random.choice([4, 8, 16])
            new_snail['lr'] = max(1e-4, min(5e-3, new_snail['lr'] + random.uniform(-0.001, 0.001)))

            new_score = evaluate(new_snail)

            if new_score < fitness[i]:
                snails[i] = new_snail
                fitness[i] = new_score

        if random.random() > 0.7:
            idx = random.randint(0, num_snails - 1)
            snails[idx] = random_params()
            fitness[idx] = evaluate(snails[idx])
            print("Random relocation triggered")

        best_idx = np.argmin(fitness)
        best_snail = snails[best_idx]
        best_score = fitness[best_idx]

        print("Best so far:", best_snail, "Loss:", best_score)

    return best_snail


# =========================
# RUN SHMS
# =========================
best_params = shms_optimize()

print("\nBest Parameters Found:", best_params)


# =========================
# FINAL TRAINING
# =========================
model = build_model(best_params)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    epochs=70,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

# =========================
# SAVE MODEL
# =========================
model.save("ltcnn_model.keras")

# FLOAT TFLITE (optional)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open("model.tflite", "wb") as f:
    f.write(tflite_model)


# =========================
# INT8 QUANTIZATION (ESP32)
# =========================
def representative_dataset():
    for i in range(min(200, len(X_train))):
        yield [X_train[i:i+1].astype(np.float32)]

converter = tf.lite.TFLiteConverter.from_keras_model(model)

converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset

converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]

converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

print("\n⚙️ Converting to INT8...")

tflite_int8 = converter.convert()

with open("model_int8.tflite", "wb") as f:
    f.write(tflite_int8)

print("✅ INT8 model saved: model_int8.tflite")


# =========================
# PLOTS
# =========================
os.makedirs("plots", exist_ok=True)

plt.figure()
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Val')
plt.legend()
plt.title("Loss Curve")
plt.savefig("plots/loss_curve.png")

y_pred = model.predict(X_test)

plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Prediction vs Actual")
plt.savefig("plots/pred_vs_actual.png")

print("📊 Plots saved")