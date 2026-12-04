"""
01 - What is Deep Learning? A single neuron, from scratch (NumPy only).
========================================================================

This script does two things:

PART A - Reproduce the hand calculation from the lesson (Section 5).
         One neuron, two inputs, sigmoid activation, squared-error loss.
         The numbers here are exactly the numbers in the README, so you
         can check the computer's answer against your own arithmetic.

PART B - Train that same single neuron on a tiny dataset.
         The neuron starts with random weights, makes mistakes, and
         corrects itself little by little using gradient descent.
         This is the simplest possible example of "learning".

Run it with:
    python 01_from_scratch_numpy.py

You only need NumPy. No TensorFlow, no other libraries.
"""

import numpy as np


def sigmoid(z):
    """Squash any number into the range 0 to 1.

    Large positive z -> close to 1, large negative z -> close to 0.
    This lets us read the output as a probability.
    """
    return 1 / (1 + np.exp(-z))


# ======================================================================
# PART A - The hand calculation, done by the computer
# ======================================================================
print("=" * 60)
print("PART A - One neuron, forward pass (same numbers as the lesson)")
print("=" * 60)

# Inputs:  x1 = hours studied (scaled), x2 = hours slept (scaled)
x = np.array([0.5, 0.3])

# Weights (one per input) and bias - these start random in real networks;
# here we use the lesson's values so you can check the maths by hand.
w = np.array([0.4, -0.6])
b = 0.1

# The true answer: 1 means "the student passed".
y_true = 1

# Step 1: weighted sum  z = w1*x1 + w2*x2 + b
# np.dot multiplies matching entries and adds them up.
z = np.dot(w, x) + b
print("Step 1 - weighted sum z =", round(float(z), 4))   # expect 0.12

# Step 2: sigmoid activation turns z into a probability.
y_pred = sigmoid(z)
print("Step 2 - prediction y_hat =", round(float(y_pred), 4))  # expect 0.53
print("         classified as:", "PASS" if y_pred > 0.5 else "FAIL")

# Step 3: squared-error loss - how wrong was the prediction?
loss = 0.5 * (y_pred - y_true) ** 2
print("Step 3 - loss =", round(float(loss), 4))          # expect about 0.11
print()
print("Check: these match the hand calculation in the README (z = 0.12,")
print("y_hat = 0.53, loss = 0.11). If they match, you understand a neuron!")


# ======================================================================
# PART B - Train the neuron on a tiny dataset
# ======================================================================
print()
print("=" * 60)
print("PART B - Training the neuron (gradient descent)")
print("=" * 60)

# Tiny dataset: each row is [hours studied, hours slept] (scaled 0-1),
# and the label is 1 = passed, 0 = failed.
# Rule hidden in the data: students who studied a lot tend to pass.
X_train = np.array([
    [0.9, 0.8],   # studied a lot, slept well   -> passed
    [0.8, 0.2],   # studied a lot, slept little -> passed
    [0.2, 0.9],   # studied little, slept well  -> failed
    [0.1, 0.3],   # studied little, slept little -> failed
])
y_train = np.array([1, 1, 0, 0])

# Start with small random weights (seeded so the result is reproducible).
np.random.seed(42)
w = np.random.randn(2) * 0.5
b = 0.0

learning_rate = 0.5   # how big a step to take on each update
epochs = 1000         # how many passes over the whole dataset

for epoch in range(epochs):
    # --- Forward pass on all 4 examples at once ---
    z = X_train @ w + b          # "@" is matrix multiplication
    y_pred = sigmoid(z)          # predictions, one per example

    # --- Loss (mean squared error over the 4 examples) ---
    loss = np.mean(0.5 * (y_pred - y_train) ** 2)

    # --- Backward pass: how should each weight change? ---
    # For squared error + sigmoid, the chain rule gives:
    #   dL/dz = (y_pred - y) * y_pred * (1 - y_pred)
    #   dL/dw = average over examples of (dL/dz * x)
    #   dL/db = average over examples of dL/dz
    # (The full derivation is in Module 03 - you do not need it yet.)
    dL_dz = (y_pred - y_train) * y_pred * (1 - y_pred)
    dL_dw = X_train.T @ dL_dz / len(X_train)
    dL_db = np.mean(dL_dz)

    # --- Update the weights: take a small step downhill ---
    w -= learning_rate * dL_dw
    b -= learning_rate * dL_db

    # Print progress every 200 epochs so we can watch the loss fall.
    if (epoch + 1) % 200 == 0:
        print(f"Epoch {epoch + 1:4d} - loss: {loss:.4f}")

print()
print("Final weights:", np.round(w, 3), " bias:", round(float(b), 3))
print()
print("Predictions after training:")
for i in range(len(X_train)):
    p = sigmoid(np.dot(X_train[i], w) + b)
    print(f"  studied={X_train[i][0]}, slept={X_train[i][1]}"
          f"  -> predicted {p:.2f} (true label: {y_train[i]})"
          f"  -> {'PASS' if p > 0.5 else 'FAIL'}")

print()
print("The neuron learned: a large positive weight on 'hours studied'")
print("means studying matters most - exactly the pattern hidden in the data.")
print("That is deep learning in miniature: start random, make mistakes,")
print("correct yourself, repeat - until the predictions are right.")
