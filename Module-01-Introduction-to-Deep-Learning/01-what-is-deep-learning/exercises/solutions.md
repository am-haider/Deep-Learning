# Solutions — 1.1 What is Deep Learning?

Hints first, then full solutions. Try the exercises in [`exercises.md`](exercises.md) before reading past the hints.

---

## Exercise 1 — Easy

**Hint:** think of the cat example from the lesson. What does the computer get shown, and what does it figure out by itself?

**Solution (one possible answer):**

> Deep learning is a way to teach a computer by showing it lots of examples instead of giving it rules. You show it thousands of pictures of cats and dogs, and it slowly learns to tell them apart by itself. The more examples it sees, the better it gets — just like you learn from practice.

---

## Exercise 2 — Easy

**Hint:** $z = w_1 x_1 + w_2 x_2 + b$. Remember that sigmoid of a negative number is less than 0.5.

**Solution:**

1. Weighted sum:
   $$z = (0.5 \times 1) + (-0.5 \times 2) + 0 = 0.5 - 1.0 = -0.5$$
2. Sigmoid:
   $$\hat{y} = \frac{1}{1 + e^{-(-0.5)}} = \frac{1}{1 + e^{0.5}} = \frac{1}{1 + 1.6487} \approx 0.38$$
3. Since $0.38 < 0.5$, classify as **class 0**.

---

## Exercise 3 — Medium

**Hint:** look at the sign of each weight. A positive weight pushes the output up when its input grows; a negative weight pushes it down.

**Solution:**

1. Prediction: it will go **down slightly**, to about 0.48. Many people guess "up" because both inputs went up — but the weights point in opposite directions, so you have to do the arithmetic:
   $$z = (0.4 \times 0.9) + (-0.6 \times 0.9) + 0.1 = 0.36 - 0.54 + 0.10 = -0.08$$
   $$\hat{y} = \sigma(-0.08) = \frac{1}{1 + e^{0.08}} \approx \frac{1}{2.0833} \approx 0.48$$
   The negative weight on sleep (−0.6) outweighs the positive weight on studying (0.4) when both inputs rise by the same amount, because $|-0.6| > |0.4|$.

2. Run the script with `x = [0.9, 0.9]` and you should see `z = -0.08`, `y_hat = 0.48`, and the classification flips to FAIL. (In a real trained network, the sleep weight would not stay negative like this — that is what training fixes.)

---

## Exercise 4 — Medium

**Solution (examples — yours will differ):**

- **Deep learning helps:** sorting your phone photos into "family", "food", and "travel". You have thousands of photos (lots of data), the rules for "what makes a photo a food photo" are impossible to write down, and nobody needs a written explanation of each decision.
- **A simple model is better:** deciding whether you can afford a monthly subscription. The rule is simple arithmetic (income minus expenses), there is almost no data to learn from, and you want a decision you can explain and check exactly.

The key question is always: *do I have lots of data and unclear rules (deep learning), or little data and clear rules (simple model)?*

---

## Exercise 5 — Hard

**Hint:** write out every multiplication before adding anything up, and keep the signs straight on the negative input and the negative weight.

**Solution:**

1. Weighted-sum formula for 3 inputs:
   $$z = w_1 x_1 + w_2 x_2 + w_3 x_3 + b$$
2. Step by step:
   $$z = (1.0 \times 0.2) + (0.5 \times 0.8) + (-1.5 \times -0.4) + 0.2$$
   $$z = 0.20 + 0.40 + 0.60 + 0.20 = 1.40$$
   Note the third term: a negative weight times a negative input gives a *positive* contribution.
3. Prediction:
   $$\hat{y} = \frac{1}{1 + e^{-1.4}} = \frac{1}{1 + 0.2466} \approx 0.80$$
4. Loss (true label $y = 0$):
   $$L = \frac{1}{2}(0.80 - 0)^2 = \frac{1}{2} \times 0.64 = 0.32$$
5. Training would adjust the weights (especially $w_3$, which pushed the output up) a small step in the direction that makes the loss smaller, so the next prediction for this input is closer to 0.
