# 1.1 — What is Deep Learning?

## 1. Definition

Deep learning is a way of teaching computers to learn from examples. It uses artificial neural networks with lots of layers. Those layered networks are called deep neural networks.

That sounds like a mouthful, so let's break it down.

Machine learning means a computer learns a job from data, instead of following step-by-step instructions written by a programmer. An artificial neural network is a computer model loosely based on the brain. It's made of small units called neurons, joined up in layers. And "deep" just means there are many layers, one after the other. Each layer picks up a slightly trickier pattern than the one before it.

Put together: deep learning is learning from data, using multi-layered neural networks that spot patterns on their own.

### Learning like a child learns a cat

Think about how a child learns what a cat is. You don't hand them a rulebook — "pointy ears, whiskers, a tail." You just show them lots of pictures of cats and dogs. After a while, they work out the difference for themselves.

Deep learning works the same way. You show the network lots of labelled examples, and it figures out the patterns by itself. Nobody writes down the rules for it.

### AI, machine learning, and deep learning

These three get mixed up a lot. Here's how they fit together: deep learning sits inside machine learning, and machine learning sits inside artificial intelligence. Each one is a more specific idea than the one around it.

| Term | What it means | Example |
|---|---|---|
| Artificial Intelligence (AI) | Any trick that lets a computer do a job that normally needs human intelligence | A chess program, a robot, a chatbot |
| Machine Learning (ML) | AI where the computer learns from data instead of following fixed rules | Guessing house prices from past sales, a spam filter that learns from examples |
| Deep Learning (DL) | Machine learning that uses multi-layered neural networks to learn straight from raw data | Recognising faces in photos, translating languages, self-driving cars |

The big difference between old-style machine learning and deep learning is who picks out the useful clues. In old-style machine learning, a human expert usually has to decide what matters — for spam, maybe "count how many times the word 'free' shows up." In deep learning, the network works that out itself, straight from the raw data. Pixels, sounds, words — it takes them as they are.

```mermaid
flowchart TD
    A[Artificial Intelligence<br/>Any human-like task] --> B[Machine Learning<br/>Learns from data]
    B --> C[Deep Learning<br/>Multi-layer neural networks]
```

![AI, ML and DL relationship, and a simple neural network diagram](images/deep-learning-overview.png)

The picture above shows the same idea: AI holds machine learning, machine learning holds deep learning. On the right there's a simple neural network — an input layer, a hidden layer, and an output layer. Section 6 walks through both sides of this picture in detail. The image was made by [code/04_visualization.py](code/04_visualization.py).

---

## 2. Why do we need it?

Normal programming goes like this: a person writes the rules, the computer follows them.

```
IF the email contains "win money" → mark as spam
```

That works fine until the rules get too hard to write. And that happens a lot. Three problems keep showing up.

First, some jobs have no clear rules at all. How would you write a rule that spots a cat in a photo? "Pointy ears" fails on plenty of cats. You can recognise a cat in a second, but you probably can't write down exactly how you do it. Deep learning doesn't need the rule — it learns the pattern from examples.

Second, the data is too messy for hand-written rules. A photo is millions of pixels. A voice recording is thousands of sound samples every second. No one can write rules for all of that. A deep network just takes the raw pixels and sounds in directly.

Third, the rules keep changing. Spammers change their words. Languages shift. New fraud tricks appear. Fixed rules go stale fast, but a system that keeps learning from new data can keep up.

So that's when deep learning earns its keep: the rules are too tricky, too fuzzy, or too changeable to write down by hand — but you've got plenty of examples to learn from. Without those examples, it doesn't work. That's the deal.

---

## 3. How does it work?

A deep neural network does its job in four steps. They repeat, over and over, until the network gets good.

### Step 1 — Input

Raw data goes in. For a photo, that's the brightness of each pixel. For text, it's the words. For a numbers problem, it's just the numbers.

### Step 2 — Forward pass, or making a guess

The data flows through the network, layer by layer. Each neuron does four small things:

1. Takes in the numbers from the layer before it.
2. Multiplies each number by a weight — a number that says how much that input counts.
3. Adds them all up, plus a bias, a small extra number that nudges the result.
4. Runs the result through an activation function, a simple rule that decides what the neuron outputs. One common choice squashes the number into a range between 0 and 1.

The last layer gives the answer. Something like "this is a cat, 92% sure" or "the price will be 250,000."

### Step 3 — Checking how wrong it was

The network compares its guess with the right answer, called the label. The gap between them is measured by a loss function, which boils it down to one number. Small loss, good guess. Big loss, bad guess.

### Step 4 — Learning from the mistake

The network nudges its weights a tiny bit in the direction that would have made the loss smaller. The method is called gradient descent, and the trick for working out which way each weight should move is called backpropagation. You'll meet both properly in Modules 03 and 06 — for now, just know it means "adjust each weight a little, in the direction that helps."

Then it goes round again. Guess, check, adjust. Thousands or millions of times, over many examples. Slowly, the network gets better.

```
Data → Forward pass → Prediction → Compare with correct answer (loss)
                                          ↓
                              Adjust weights (gradient descent)
                                          ↓
                              ... repeat many times ...
```

Nobody programs the answer into the network. It starts with random weights, gets things wrong, and corrects itself. That loop — guess, check, fix — is deep learning in a nutshell. The maths behind steps 2 and 3 is in the next section, and Section 5 works through a full example by hand.

---
## 4. Mathematical explanation and formulas

You only need three formulas to understand a single neuron. Everything else in deep learning is these same ideas, repeated across lots of neurons and layers. Don't let the symbols put you off — each one is explained below.

### 4.1 The weighted sum

First, a neuron adds up its inputs, but not evenly. Each input gets a weight, so the important ones count for more.

$$z = w_1 x_1 + w_2 x_2 + \dots + w_n x_n + b$$

| Symbol | Meaning |
|---|---|
| $z$ | The weighted sum — the neuron's raw result, before the activation function |
| $x_1, x_2, \dots, x_n$ | The inputs to the neuron, numbers from the data or from the layer before |
| $w_1, w_2, \dots, w_n$ | The weights, one per input. A big positive weight means "this input matters a lot and pushes the result up." A negative weight pushes it down. A weight near zero means "pretty much ignore this input" |
| $b$ | The bias — a number added at the end that shifts the result up or down, so the neuron can fire even when all the inputs are zero |
| $n$ | How many inputs the neuron has |

There's a shorter way to write the same thing:

$$z = \mathbf{w} \cdot \mathbf{x} + b$$

Here $\mathbf{w} \cdot \mathbf{x}$ is the dot product. That's just a fancy name for "multiply the matching entries and add them up." Same calculation as the long version above.

### 4.2 The activation function

The weighted sum $z$ can be any number at all, very negative or very positive. The activation function turns it into the neuron's actual output. A common choice is the sigmoid function:

$$\hat{y} = \sigma(z) = \frac{1}{1 + e^{-z}}$$

| Symbol | Meaning |
|---|---|
| $\hat{y}$ | Said "y-hat". The neuron's prediction — its output. With sigmoid it's always between 0 and 1, so you can read it as a probability |
| $\sigma$ | Said "sigma". The sigmoid function |
| $e$ | Euler's number, about 2.718 — a maths constant |
| $z$ | The weighted sum from the formula above |

Why squash the result into 0 to 1? Because then it reads like a probability. 0.9 means "very likely yes." 0.1 means "very likely no." There are other activation functions too — sigmoid, ReLU, tanh, and softmax each get a full concept of their own later in the course.

### 4.3 Measuring the error (loss)

For a single yes-or-no example, one common way to measure the error is the squared error:

$$L = \frac{1}{2}(\hat{y} - y)^2$$

| Symbol | Meaning |
|---|---|
| $L$ | The loss — how wrong the prediction was. 0 means perfect |
| $\hat{y}$ | The prediction from the formula above |
| $y$ | The true label — the right answer (0 or 1 for a yes-or-no problem) |
| $\frac{1}{2}$ | Just a convenience factor that makes the calculus simpler later on. It doesn't change which prediction is best |

A whole network is just these three formulas, used again and again. Every neuron works out a weighted sum, runs it through an activation function, and passes its output to the next layer. The last layer's output is the network's prediction, and the loss says how far off it was. Training is the process of changing the weights $w$ and biases $b$ to make $L$ as small as possible. That's covered properly in Modules 03 and 06.

---

## 5. Step-by-step numerical example

Let's work through one neuron by hand, using the formulas from Section 4. No computer needed, just a bit of arithmetic. It's worth doing — once you've done it once, the formulas stop looking scary.

### The setup

A tiny neuron has to guess whether a student will pass an exam. It gets two inputs:

| Input | Meaning | Value |
|---|---|---|
| $x_1$ | Hours studied (scaled) | 0.5 |
| $x_2$ | Hours slept the night before (scaled) | 0.3 |

Its weights and bias are picked at random to start with — that's how real networks begin, and the weights get learned during training:

| Parameter | Value |
|---|---|
| $w_1$ | 0.4 |
| $w_2$ | −0.6 |
| $b$ | 0.1 |

The true label is $y = 1$. The student did pass.

### Step 1 — Weighted sum

$$z = w_1 x_1 + w_2 x_2 + b$$

$$z = (0.4 \times 0.5) + (-0.6 \times 0.3) + 0.1$$

$$z = 0.20 - 0.18 + 0.10 = 0.12$$

So $z = 0.12$.

### Step 2 — Activation (sigmoid)

$$\hat{y} = \frac{1}{1 + e^{-z}} = \frac{1}{1 + e^{-0.12}}$$

First, $e^{-0.12} \approx 0.8869$:

$$\hat{y} = \frac{1}{1 + 0.8869} = \frac{1}{1.8869} \approx 0.53$$

The prediction is $\hat{y} \approx 0.53$. In plain words, the neuron reckons there's a 53% chance the student passes. Since 0.53 is above 0.5, we call this a "pass."

### Step 3 — Loss (how wrong was it?)

$$L = \frac{1}{2}(\hat{y} - y)^2 = \frac{1}{2}(0.53 - 1)^2$$

$$L = \frac{1}{2}(-0.47)^2 = \frac{1}{2} \times 0.2209 \approx 0.11$$

The loss is about 0.11. The guess was right — pass — but not confident. The network was only 53% sure. During training, the weights would shift to push this prediction closer to 1.0 and the loss closer to 0.

### What you just did

You ran a forward pass through a one-neuron network. That's the exact calculation a computer does, just slower. The code in [code/01_from_scratch_numpy.py](code/01_from_scratch_numpy.py) repeats this same calculation and prints the same numbers: $z = 0.12$, $\hat{y} = 0.53$, loss $= 0.11$. Section 7 walks through that code.

---
## 6. Visual diagram

There are two diagrams here:

1. The Mermaid diagram in Section 1, showing AI → ML → DL.
2. The picture below, [images/deep-learning-overview.png](images/deep-learning-overview.png), made by running [code/04_visualization.py](code/04_visualization.py). It shows the AI/ML/DL nesting on the left and a simple 3-layer neural network on the right.

![AI, ML and DL relationship, and a simple neural network diagram](images/deep-learning-overview.png)

### Reading the left side: AI holds ML, ML holds DL

The left side shows three boxes, one inside the other:

| Box | What it shows |
|---|---|
| Outer box — Artificial Intelligence (AI) | The broadest idea: any trick that lets a computer do a job that normally needs human intelligence |
| Middle box — Machine Learning (ML) | A smaller idea inside AI: the computer learns from data instead of following fixed rules |
| Inner box — Deep Learning (DL) | The most specific idea: machine learning that uses multi-layer neural networks |

The nesting is the whole point. Everything that's deep learning is also machine learning, and everything that's machine learning is also AI — but not the other way round. A chess program can be AI without being machine learning, and a spam filter can be machine learning without being deep learning.

### Reading the right side: a simple neural network

The right side shows a 2-3-1 neural network:

| Layer | Neurons | What it stands for |
|---|---|---|
| Input layer (left, blue) | 2 neurons — $x_1$, $x_2$ | The raw inputs, say hours studied and hours slept |
| Hidden layer (middle, green) | 3 neurons | The middle layer, where patterns get combined. Each hidden neuron takes all the inputs, applies its own weights, and passes its output on |
| Output layer (right, orange) | 1 neuron | The final answer — the prediction, like the probability of passing |

The lines between the layers are the connections. Every neuron in one layer connects to every neuron in the next, and each connection carries a weight. Data flows left to right. That's the forward pass from Section 3.

### Making the picture yourself

This picture isn't downloaded from anywhere — a Python script draws it, using Matplotlib only. To make it yourself, run:

```bash
python code/04_visualization.py
```

It saves the result to `images/deep-learning-overview.png`. Have a look at [code/04_visualization.py](code/04_visualization.py) — you can change the colours, the labels, or the layer sizes, run it again, and see your own version.

---
## 7. Python implementation from scratch (NumPy)

This concept isn't purely theoretical — it has a worked example, so it has code. The full script is [code/01_from_scratch_numpy.py](code/01_from_scratch_numpy.py), and it does two things. Part A repeats the hand calculation from Section 5 with the exact same numbers, so you can check the computer against your own maths. Part B trains that same single neuron on a tiny 4-example dataset using gradient descent, starting from random weights. The loss goes down and the predictions come out right.

Run it with:

```bash
python code/01_from_scratch_numpy.py
```

You only need NumPy.

### Part A — the code

```python
import numpy as np

# ---- The same numbers as the hand calculation in Section 5 ----
x = np.array([0.5, 0.3])        # inputs: hours studied, hours slept
w = np.array([0.4, -0.6])       # weights, one per input
b = 0.1                         # bias
y_true = 1                      # the student did pass

# ---- Step 1: weighted sum  z = w . x + b ----
z = np.dot(w, x) + b
print("Weighted sum z =", round(z, 4))          # 0.12

# ---- Step 2: sigmoid activation ----
def sigmoid(z):
    """Squash any number into the range 0 to 1."""
    return 1 / (1 + np.exp(-z))

y_pred = sigmoid(z)
print("Prediction y_hat =", round(y_pred, 4))   # 0.53
print("Classified as:", "PASS" if y_pred > 0.5 else "FAIL")

# ---- Step 3: squared-error loss ----
loss = 0.5 * (y_pred - y_true) ** 2
print("Loss =", round(loss, 4))                 # about 0.11
```

Here's what each line is doing:

| Line | What it does |
|---|---|
| `x = np.array([0.5, 0.3])` | Puts the two inputs into a NumPy array |
| `w = np.array([0.4, -0.6])` | Puts the two weights into an array, one per input |
| `b = 0.1` | Stores the bias |
| `z = np.dot(w, x) + b` | Works out the weighted sum. `np.dot` multiplies matching entries and adds them up, then adds the bias |
| `sigmoid(z)` | Squashes `z` into the range 0 to 1 |
| `y_pred > 0.5` | Turns the probability into a class — above 0.5 means "pass" |
| `loss = 0.5 * (y_pred - y_true) ** 2` | Works out the squared-error loss from Section 4 |

### Part B — training, in brief

Part B uses the same neuron, but on four examples — `[hours studied, hours slept]`, labelled 1 for passed and 0 for failed — and trains it for 1000 epochs with a learning rate of 0.5. Each epoch it does a forward pass on all four examples, works out the loss, figures out how each weight should change (the gradient, using the chain rule), and takes a small step downhill. The full derivation of the gradient comes later in the course — you don't need it yet. What matters is the result: the loss falls, and the neuron learns that studying matters most.

### Expected output

```
============================================================
PART A - One neuron, forward pass (same numbers as the lesson)
============================================================
Step 1 - weighted sum z = 0.12
Step 2 - prediction y_hat = 0.53
         classified as: PASS
Step 3 - loss = 0.1105

Check: these match the hand calculation in the README (z = 0.12,
y_hat = 0.53, loss = 0.11). If they match, you understand a neuron!

============================================================
PART B - Training the neuron (gradient descent)
============================================================
Epoch  200 - loss: 0.0375
Epoch  400 - loss: 0.0192
Epoch  600 - loss: 0.0123
Epoch  800 - loss: 0.0089
Epoch 1000 - loss: 0.0069

Final weights: [ 5.622 -1.389]  bias: -1.972

Predictions after training:
  studied=0.9, slept=0.8  -> predicted 0.88 (true label: 1)  -> PASS
  studied=0.8, slept=0.2  -> predicted 0.90 (true label: 1)  -> PASS
  studied=0.2, slept=0.9  -> predicted 0.11 (true label: 0)  -> FAIL
  studied=0.1, slept=0.3  -> predicted 0.14 (true label: 0)  -> FAIL
```

Part A matches the hand calculation exactly. In Part B, the loss drops from 0.0375 to 0.0069, and all four predictions are right. Try changing the inputs in Part A — guess what the output will be first, then run the script and see if you were right.

---

## 8. TensorFlow/Keras implementation

Keras is the high-level API of TensorFlow. You describe the layers of your network, and the framework handles the maths for you — the gradients, the weight updates, the training loop.

The full script is [code/02_tensorflow_keras.py](code/02_tensorflow_keras.py). Like the NumPy version, it has two parts. Part A builds one neuron with the exact weights from the hand calculation, so the prediction has to match — about 0.53. Part B trains the same neuron on the same tiny 4-example dataset, so you can compare it with the NumPy training loop.

Run it with:

```bash
python code/02_tensorflow_keras.py
```

### The code

```python
import tensorflow as tf

# One neuron: 2 inputs, sigmoid activation, exactly like the hand calculation.
model = tf.keras.Sequential([
    tf.keras.layers.Dense(1, activation="sigmoid", input_shape=(2,))
])

# Set the SAME weights and bias as the hand calculation,
# so the result matches: w = [0.4, -0.6], b = 0.1
model.layers[0].set_weights([
    [[0.4], [-0.6]],   # weights, shaped (2 inputs, 1 neuron)
    [0.1],             # bias
])

x = tf.constant([[0.5, 0.3]])   # the same two inputs
print("Prediction:", model(x).numpy())  # [[0.53...]]
```

Here's what each line is doing:

| Line | What it does |
|---|---|
| `tf.keras.Sequential([...])` | Makes a model where the layers stack one after another, in order |
| `Dense(1, activation="sigmoid", input_shape=(2,))` | Adds one layer with a single neuron (`Dense(1)`) and sigmoid activation. `input_shape=(2,)` means each example has 2 numbers |
| `model.layers[0].set_weights([...])` | Sets the weights and bias by hand, to the exact values from the hand calculation — so the answer has to match. Keras stores weights as a matrix of shape (inputs, neurons), here (2, 1) |
| `model(x).numpy()` | Runs the forward pass on the input and gives back the prediction as a NumPy array |

In Part B, the script builds a fresh neuron, then calls `model.compile(optimizer="sgd", loss="mean_squared_error", metrics=["accuracy"])` to tell Keras how to train — plain gradient descent (more on that later in the course) with the same squared-error loss — and `model.fit(X_train, y_train, epochs=200, verbose=0)` to run the training loop.

### Expected output

If TensorFlow is installed, Part A prints:

```
Prediction y_hat = 0.53
Classified as: PASS
```

Part B then prints the final loss and accuracy after 200 epochs, followed by the four predictions — the same result as the NumPy version, with much less code. The exact training numbers vary a little from run to run, because Part B starts from random weights.

### If TensorFlow isn't installed

The script doesn't crash with a long traceback. It prints a clear message instead:

```
TensorFlow is not installed, so this example cannot run.

To install it, run:
    pip install tensorflow

Or install everything this course needs with:
    pip install -r ../../../requirements.txt

The NumPy version of this same example needs no TensorFlow:
    python 01_from_scratch_numpy.py
```

Install TensorFlow with `pip install tensorflow` (or `pip install -r requirements.txt` from the repo root) and run the script again. You can also just skip installing it until you reach the frameworks module — the NumPy version teaches the same idea. Writing it from scratch shows you how it works; a framework lets you build it fast. This course teaches both.

---
## 9. Real-world applications

| Area | What deep learning does | Example |
|---|---|---|
| Computer vision | Understands images and video | Face unlock on phones, medical scan analysis, self-driving cars |
| Natural language | Understands and generates text | Machine translation, chatbots, summarising documents |
| Speech | Turns sound into text and back | Voice assistants, subtitles, voice cloning |
| Recommendation | Predicts what you will like | Video, music, and shopping suggestions |
| Healthcare | Finds patterns in medical data | Detecting diseases from X-rays, predicting patient risk |
| Finance | Spots unusual patterns | Fraud detection, algorithmic trading |
| Science | Speeds up discovery | Predicting protein structures (AlphaFold), weather forecasting |
| Games & robotics | Learns to act in an environment | Game-playing agents, robot control |

### Computer vision

Deep learning looks at raw pixels and learns what's in a picture — a face, a tumour on a scan, a pedestrian in front of a car. This is where deep learning first beat every other method, because images have far too many pixels for hand-written rules.

### Natural language

Models read and write text: translating between languages, answering questions, summarising long documents, powering chatbots. They learn patterns in words the same way a vision model learns patterns in pixels.

### Speech

Voice assistants turn your speech into text, and text-to-speech systems turn text back into a natural-sounding voice. Subtitles, voice cloning, and call transcription all use the same idea.

### Recommendation

When a video, music, or shopping app suggests something you end up liking, a model has learned your taste from what you — and people like you — watched, listened to, or bought before.

### Healthcare

Models help doctors by spotting patterns in medical images and patient records — finding early signs of disease on an X-ray, say, or estimating a patient's risk. They assist doctors. They don't replace them.

### Finance

Banks use deep learning to spot things that don't look like your normal spending — a possible sign of fraud. Trading systems use it to find patterns in market data.

### Science

Deep learning speeds up discovery. AlphaFold predicts the 3D shape of proteins from their amino-acid sequence, a problem scientists worked on for decades. Weather forecasting models learn patterns from huge amounts of atmospheric data.

### Games & robotics

Agents learn to play games by playing millions of games against themselves. Robots learn to grasp objects and move around by trial and error in simulation, before trying it in the real world.

---

## 10. Advantages and disadvantages

### Advantages

- Learns the useful clues by itself — no hand-designed rules or features needed.
- Handles raw, messy data. Images, audio, and text go straight in.
- Gets better with more data, unlike many older methods that stop improving.
- Gives the best known results on vision, language, and speech.

### Disadvantages

- Needs a lot of data. With only a few hundred examples, old-style machine learning often wins.
- Needs a lot of computing power. Training big models can take days and pricey hardware (GPUs).
- Hard to explain. It's tough to say why a network made a particular decision — people call this the "black box" problem.
- Easy to overfit. A big network can memorise the training data instead of learning the real pattern.
- Needs careful tuning. The learning rate, the architecture, the training setup — they all change the result.

### When not to use deep learning

Deep learning is a tool, not a magic answer. Don't reach for it when:

- You have little data. A few hundred rows in a spreadsheet? Use logistic regression, a decision tree, or a random forest.
- The problem is simple and structured. If a few clear rules or a small model already solve it, keep it simple.
- You have to explain every decision. In some regulated areas, like credit scoring or medical decisions, you may need a model whose reasoning can be checked.
- You have no GPU and no time. Training deep networks on a weak computer is slow and frustrating.
- The data has no pattern to learn. If the inputs don't actually predict the output, no model — deep or otherwise — will help.

A good rule of thumb: try the simplest model first. Move to deep learning only when the simple model isn't good enough and you've got the data and the compute to back it up.

---

## 11. Common mistakes

1. **Mixing up "deep learning" and "AI."** They're not the same thing — deep learning is a small part of AI (see the table in Section 1). Use the right word for the right idea.
2. **Thinking more layers always help.** They don't. Extra layers without enough data just memorise the training set. Start small, and add depth only if the model is underfitting.
3. **Feeding in raw, unscaled data.** Inputs on very different scales — age 0–100 next to income 0–100,000, say — make training unstable. Normalise your inputs first, so every feature sits on a similar scale.
4. **Judging the model on the training data.** A model can score 100% on data it memorised and still fail on new data. Always keep a separate test set, and judge the model on data it has never seen.
5. **Expecting magic without data.** A network can't learn what isn't in the data. Check first that you have enough good-quality, labelled examples. Garbage in, garbage out.
6. **Copying a big architecture for a tiny problem.** A transformer is not the answer to a 200-row spreadsheet. Match the model to the problem — try the simplest model first (see Section 10).

---

## 12. Interview questions

**Q1. What is deep learning, in one sentence?**

A branch of machine learning that learns patterns from data using multi-layered neural networks.

**Q2. How is deep learning different from machine learning?**

Deep learning is a part of machine learning. In old-style machine learning, people usually design the features by hand — "count the word 'free'", for example. In deep learning, the network learns the features itself from raw data, using many stacked layers.

**Q3. What is a neuron in a neural network?**

A small computing unit that takes in several inputs, multiplies each by a weight, adds them plus a bias, and runs the result through an activation function to produce an output.

**Q4. Why is it called "deep"?**

Because the network has many hidden layers stacked between the input and the output. Each layer learns trickier patterns than the one before — edges, then shapes, then whole objects, for example.

**Q5. What's the difference between AI, ML, and DL?**

AI is the broadest idea: any machine doing a human-like intelligent job. ML is AI that learns from data instead of fixed rules. DL is ML that uses multi-layered neural networks.

**Q6. Name two things deep learning is bad at.**

Learning from very small datasets, and explaining its decisions. Deep networks are powerful, but they're hard to interpret, and they need large amounts of data and compute.

**Q7. What does a loss function do?**

It turns "how wrong was the prediction?" into a single number. Training is the process of adjusting the network's weights to make that number as small as possible.

Try this: cover the answers, say each one out loud in your own words, and only then check. If you can explain all seven without notes, you've got this concept.

---

## 13. Practice exercises

The exercises live in [exercises/exercises.md](exercises/exercises.md), with hints and full solutions in [exercises/solutions.md](exercises/solutions.md). Try them yourself before peeking.

1. **Easy** — Explain deep learning to a 10-year-old in three sentences.
2. **Easy** — By hand, work out a neuron's output for $x = [1, 2]$, $w = [0.5, -0.5]$, $b = 0$, with the sigmoid activation. Which class would you predict, 0 or 1?
3. **Medium** — Change the numbers in `code/01_from_scratch_numpy.py` and guess what the output will be *before* you run it. Then run it and check.
4. **Medium** — Name one problem from your own daily life where deep learning would help, and one where a simple rule or a small model would be better. Say why, for both.
5. **Hard** — A neuron has 3 inputs: $x = [0.2, 0.8, -0.4]$, $w = [1.0, 0.5, -1.5]$, $b = 0.2$, sigmoid activation. Work out the output, and the loss if the true label is $y = 0$.

### How to run the code

```bash
# From this folder:
python code/01_from_scratch_numpy.py   # NumPy only
python code/02_tensorflow_keras.py    # needs TensorFlow installed
python code/04_visualization.py       # regenerates images/deep-learning-overview.png
```

The TensorFlow/Keras script prints a clear install message instead of crashing if TensorFlow isn't installed.

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press. https://www.deeplearningbook.org/ — Chapter 1 gives the standard introduction to the field.
- LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep learning. *Nature*, 521, 436–444. — The classic short overview of deep learning and why it works.
- Chollet, F. (2021). *Deep Learning with Python* (2nd ed.). Manning. — A practical, beginner-friendly introduction to neural networks with Keras.

---

[← Module 01 overview](../README.md) · [Next concept: 1.2 A Brief History of Deep Learning ⏳ Planned](#)
