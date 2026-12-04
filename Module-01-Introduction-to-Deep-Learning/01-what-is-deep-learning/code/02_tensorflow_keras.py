"""
02 - What is Deep Learning? The same single neuron in TensorFlow / Keras.
============================================================================

This is the SAME tiny problem as 01_from_scratch_numpy.py, but built with
Keras (the high-level API of TensorFlow):

  * PART A - one neuron with the exact weights from the hand calculation
             in the lesson, so the prediction matches (about 0.53).
  * PART B - the same neuron trained on the same tiny 4-example dataset,
             so you can compare with the NumPy training loop.

Run it with:
    python 02_tensorflow_keras.py

If TensorFlow is not installed, this script does NOT crash with a long
traceback. It prints a short message telling you how to install it.
Install it with:
    pip install tensorflow
(or: pip install -r ../../../requirements.txt from the repo root)
"""

# ---- Graceful import guard -------------------------------------------
# If TensorFlow is missing, explain and stop cleanly.
try:
    import tensorflow as tf
except ImportError:
    print("TensorFlow is not installed, so this example cannot run.")
    print()
    print("To install it, run:")
    print("    pip install tensorflow")
    print()
    print("Or install everything this course needs with:")
    print("    pip install -r ../../../requirements.txt")
    print()
    print("The NumPy version of this same example needs no TensorFlow:")
    print("    python 01_from_scratch_numpy.py")
    raise SystemExit(0)

import numpy as np

print("TensorFlow version:", tf.__version__)
print()

# ======================================================================
# PART A - One neuron, same numbers as the hand calculation
# ======================================================================
print("=" * 60)
print("PART A - One neuron, forward pass (Keras)")
print("=" * 60)

# Sequential = layers stacked one after another, in order.
# Dense(1, activation="sigmoid") = one neuron with sigmoid activation.
# input_shape=(2,) means: each example has 2 numbers.
model = tf.keras.Sequential([
    tf.keras.layers.Dense(1, activation="sigmoid", input_shape=(2,))
])

# Set the SAME weights and bias as the lesson, so the answer must match:
#   w = [0.4, -0.6], b = 0.1  ->  prediction should be about 0.53.
# Keras stores weights as a matrix of shape (inputs, neurons) = (2, 1).
model.layers[0].set_weights([
    np.array([[0.4], [-0.6]], dtype=np.float32),  # weights
    np.array([0.1], dtype=np.float32),            # bias
])

x = tf.constant([[0.5, 0.3]], dtype=tf.float32)  # the same two inputs
prediction = model(x).numpy()[0][0]
print("Prediction y_hat =", round(float(prediction), 4))  # expect 0.53
print("Classified as:", "PASS" if prediction > 0.5 else "FAIL")
print()

# ======================================================================
# PART B - Train the neuron on the tiny dataset
# ======================================================================
print("=" * 60)
print("PART B - Training the neuron (Keras)")
print("=" * 60)

# Same tiny dataset as the NumPy script:
# [hours studied, hours slept] -> 1 = passed, 0 = failed.
X_train = np.array([
    [0.9, 0.8],
    [0.8, 0.2],
    [0.2, 0.9],
    [0.1, 0.3],
], dtype=np.float32)
y_train = np.array([1, 1, 0, 0], dtype=np.float32)

# A fresh neuron with random starting weights.
model = tf.keras.Sequential([
    tf.keras.layers.Dense(1, activation="sigmoid", input_shape=(2,))
])

# compile() tells Keras HOW to train:
#   optimizer="sgd"          -> plain gradient descent (see Module 06)
#   loss="mean_squared_error"-> the same squared-error loss as the lesson
#   metrics=["accuracy"]     -> also report the fraction correct
model.compile(optimizer="sgd",
              loss="mean_squared_error",
              metrics=["accuracy"])

# fit() runs the training loop: forward pass, loss, weight updates.
# epochs=200 passes over the 4 examples; verbose=0 keeps the output quiet.
history = model.fit(X_train, y_train, epochs=200, verbose=0)

final_loss = history.history["loss"][-1]
final_acc = history.history["accuracy"][-1]
print(f"After 200 epochs - loss: {final_loss:.4f}, accuracy: {final_acc:.2%}")
print()
print("Predictions after training:")
predictions = model.predict(X_train, verbose=0).flatten()
for i in range(len(X_train)):
    print(f"  studied={X_train[i][0]}, slept={X_train[i][1]}"
          f"  -> predicted {predictions[i]:.2f} (true label: {int(y_train[i])})"
          f"  -> {'PASS' if predictions[i] > 0.5 else 'FAIL'}")

print()
print("Same result as the NumPy version, with far less code -")
print("Keras handled the gradients and the weight updates for us.")
print("That is the trade-off: from-scratch code teaches you HOW it works,")
print("a framework lets you build it FAST. This course teaches both.")
