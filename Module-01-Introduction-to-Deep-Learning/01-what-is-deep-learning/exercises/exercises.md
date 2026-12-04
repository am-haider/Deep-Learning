# Exercises — 1.1 What is Deep Learning?

Work through these after reading the lesson. Try each one yourself before looking at the solutions in [`solutions.md`](solutions.md).

---

## Exercise 1 — Easy

Explain deep learning to a 10-year-old in three sentences. No technical words allowed — no "neuron", no "gradient", no "algorithm".

## Exercise 2 — Easy

By hand, compute the output of a single neuron with:

- Inputs: $x = [1, 2]$
- Weights: $w = [0.5, -0.5]$
- Bias: $b = 0$
- Activation: sigmoid

Questions:

1. What is the weighted sum $z$?
2. What is the prediction $\hat{y}$ (to two decimal places)?
3. Would you classify this as class 0 or class 1?

## Exercise 3 — Medium

Open `code/01_from_scratch_numpy.py` and change the inputs to `x = [0.9, 0.9]` (a student who studied a lot *and* slept well).

1. Before running the script, predict: will the prediction go up or down compared with the original 0.53? Why?
2. Now run the script and check. Were you right? Explain the result using the weights.

## Exercise 4 — Medium

Name one problem from your own daily life where deep learning would help, and one where a simple rule or a small model would be better. For each one, explain *why* in two or three sentences (think about: how much data is available, how clear the rules are, and whether you need to explain the decision).

## Exercise 5 — Hard

A neuron has 3 inputs. The values are:

- Inputs: $x = [0.2, 0.8, -0.4]$
- Weights: $w = [1.0, 0.5, -1.5]$
- Bias: $b = 0.2$
- Activation: sigmoid
- True label: $y = 0$

Questions:

1. Write the weighted-sum formula for a 3-input neuron.
2. Compute $z$ step by step.
3. Compute the prediction $\hat{y}$ (to two decimal places).
4. Compute the squared-error loss $L = \frac{1}{2}(\hat{y} - y)^2$.
5. The prediction is far from the true label. In one sentence, what would training do about that?
