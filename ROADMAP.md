# Learning Roadmap

A step-by-step path through Deep Learning, from zero to advanced. Work through the modules in order — each one assumes only what the earlier modules taught.

> Module folders are added to the repo step by step, one at a time, as work reaches them. Only Module 01 exists in the repo right now — the rest of this roadmap is the plan for what comes next.

**How to read this roadmap:** each module lists its concepts, its prerequisites, and what you will be able to do when you finish it. Estimated effort is a rough guide for a learner studying a few hours a week.

---

## Module 01 — Introduction to Deep Learning

**Prerequisites:** Basic Python. No maths or machine learning background needed.
**Estimated effort:** 1 week.

| # | Concept | Status |
|---|---|---|
| 1.1 | What is Deep Learning? | ✅ Done |
| 1.2 | A Brief History of Deep Learning | ⏳ Planned |
| 1.3 | AI vs Machine Learning vs Deep Learning | ⏳ Planned |
| 1.4 | Applications of Deep Learning | ⏳ Planned |
| 1.5 | How to Learn Deep Learning (and How This Course Works) | ⏳ Planned |

**After this module you can:** explain what deep learning is in plain English, tell it apart from AI and classical machine learning, name real applications, and describe the history that led to modern neural networks.

---

## Module 02 — Mathematical Foundations

**Prerequisites:** Module 01. High-school algebra.
**Estimated effort:** 2 weeks.

| # | Concept | Status |
|---|---|---|
| 2.1 | Linear Algebra: Vectors, Matrices, Tensors | ⏳ Planned |
| 2.2 | Calculus: Derivatives and Partial Derivatives | ⏳ Planned |
| 2.3 | Probability and Statistics Essentials | ⏳ Planned |
| 2.4 | Information Theory Basics (Entropy, Cross-Entropy) | ⏳ Planned |

**After this module you can:** read any formula in this course symbol by symbol, compute a gradient by hand, and understand why loss functions are written the way they are.

---

## Module 03 — Artificial Neural Networks

**Prerequisites:** Module 02.
**Estimated effort:** 2 weeks.

| # | Concept | Status |
|---|---|---|
| 3.1 | The Perceptron | ⏳ Planned |
| 3.2 | Forward Propagation | ⏳ Planned |
| 3.3 | Backpropagation | ⏳ Planned |
| 3.4 | Multilayer Perceptrons (MLPs) | ⏳ Planned |
| 3.5 | Training a Neural Network End to End | ⏳ Planned |

**After this module you can:** build and train a small neural network from scratch in NumPy, and explain exactly how it learns.

---

## Module 04 — Activation Functions

**Prerequisites:** Module 03.
**Estimated effort:** 1 week.

| # | Concept | Status |
|---|---|---|
| 4.1 | Sigmoid | ⏳ Planned |
| 4.2 | Tanh | ⏳ Planned |
| 4.3 | ReLU and Its Variants (Leaky ReLU, ELU, GELU) | ⏳ Planned |
| 4.4 | Softmax | ⏳ Planned |
| 4.5 | Choosing an Activation Function | ⏳ Planned |

**After this module you can:** choose the right activation function for any layer, and explain what happens when you pick the wrong one.

---

## Module 05 — Loss Functions

**Prerequisites:** Module 03.
**Estimated effort:** 1 week.

| # | Concept | Status |
|---|---|---|
| 5.1 | Mean Squared Error (MSE) | ⏳ Planned |
| 5.2 | Cross-Entropy Loss | ⏳ Planned |
| 5.3 | Huber Loss and Other Regression Losses | ⏳ Planned |
| 5.4 | Choosing a Loss Function | ⏳ Planned |

**After this module you can:** pick the correct loss function for regression vs classification, and compute it by hand on a small example.

---

## Module 06 — Gradient Descent and Optimizers

**Prerequisites:** Modules 03 and 05.
**Estimated effort:** 2 weeks.

| # | Concept | Status |
|---|---|---|
| 6.1 | Gradient Descent | ⏳ Planned |
| 6.2 | Stochastic and Mini-Batch Gradient Descent | ⏳ Planned |
| 6.3 | Momentum and Nesterov | ⏳ Planned |
| 6.4 | Adaptive Optimizers: AdaGrad, RMSProp, Adam | ⏳ Planned |
| 6.5 | Learning Rate Scheduling | ⏳ Planned |

**After this module you can:** train networks faster and more reliably, tune the learning rate, and explain what Adam actually does.

---

## Module 07 — Neural Network Training Challenges

**Prerequisites:** Modules 03–06.
**Estimated effort:** 1 week.

| # | Concept | Status |
|---|---|---|
| 7.1 | Vanishing and Exploding Gradients | ⏳ Planned |
| 7.2 | Overfitting and Underfitting | ⏳ Planned |
| 7.3 | Weight Initialization | ⏳ Planned |
| 7.4 | Batch Normalization | ⏳ Planned |

**After this module you can:** diagnose why a network is not learning, and fix the most common training failures.

---

## Module 08 — Regularization Techniques

**Prerequisites:** Module 07.
**Estimated effort:** 1 week.

| # | Concept | Status |
|---|---|---|
| 8.1 | L1 and L2 Regularization | ⏳ Planned |
| 8.2 | Dropout | ⏳ Planned |
| 8.3 | Early Stopping | ⏳ Planned |
| 8.4 | Data Augmentation | ⏳ Planned |

**After this module you can:** make a model that generalizes to new data instead of memorizing the training set.

---

## Module 09 — Convolutional Neural Networks

**Prerequisites:** Modules 03–08.
**Estimated effort:** 2–3 weeks.

| # | Concept | Status |
|---|---|---|
| 9.1 | Convolutions and Filters | ⏳ Planned |
| 9.2 | Pooling Layers | ⏳ Planned |
| 9.3 | Classic Architectures: LeNet, AlexNet, VGG, ResNet | ⏳ Planned |
| 9.4 | Project: Image Classification | ⏳ Planned |

**After this module you can:** build an image classifier, explain what each layer of a CNN sees, and use a pre-trained model.

---

## Module 10 — RNN, LSTM and GRU

**Prerequisites:** Modules 03–08.
**Estimated effort:** 2 weeks.

| # | Concept | Status |
|---|---|---|
| 10.1 | Recurrent Neural Networks | ⏳ Planned |
| 10.2 | Long Short-Term Memory (LSTM) | ⏳ Planned |
| 10.3 | Gated Recurrent Units (GRU) | ⏳ Planned |
| 10.4 | Project: Sequence Modelling (Text or Time Series) | ⏳ Planned |

**After this module you can:** build models for sequences — text, time series, and other ordered data.

---

## Module 11 — Attention and Transformers

**Prerequisites:** Module 10.
**Estimated effort:** 2–3 weeks.

| # | Concept | Status |
|---|---|---|
| 11.1 | The Attention Mechanism | ⏳ Planned |
| 11.2 | Self-Attention | ⏳ Planned |
| 11.3 | The Transformer Architecture | ⏳ Planned |
| 11.4 | BERT and GPT: Concepts and Use | ⏳ Planned |

**After this module you can:** explain how modern language models work, and use a pre-trained transformer for a real task.

---

## Module 12 — TensorFlow and Keras

**Prerequisites:** Modules 03–11 (concepts), for hands-on framework practice.
**Estimated effort:** 1–2 weeks.

| # | Concept | Status |
|---|---|---|
| 12.1 | Framework Overview: TensorFlow and Keras | ⏳ Planned |
| 12.2 | Building Models in Keras | ⏳ Planned |
| 12.3 | Custom Training Loops | ⏳ Planned |
| 12.4 | Saving, Loading, and Exporting Models | ⏳ Planned |

**After this module you can:** build and train models fluently in Keras, write custom training loops, and save a trained model for later use.

---

## Module 13 — Real-World Deep Learning Projects

**Prerequisites:** All previous modules.
**Estimated effort:** 3–4 weeks.

| # | Project | Status |
|---|---|---|
| 13.1 | Image Classifier (End to End) | ⏳ Planned |
| 13.2 | Sentiment Analysis on Text | ⏳ Planned |
| 13.3 | Chatbot with a Transformer | ⏳ Planned |
| 13.4 | Object Detection | ⏳ Planned |
| 13.5 | Deploying a Model (Basics) | ⏳ Planned |

**After this module you can:** take a real problem, choose the right model, train it, evaluate it, and put it in front of users — and show the finished projects in a portfolio.

---

## Overall timeline

| Phase | Modules | Rough time |
|---|---|---|
| Foundations | 01–02 | ~3 weeks |
| Core neural networks | 03–08 | ~8 weeks |
| Architectures | 09–11 | ~6 weeks |
| Frameworks & projects | 12–13 | ~5 weeks |
| **Total** | **01–13** | **~5–6 months** at a steady pace |

The timeline is a guide, not a deadline. Understanding one concept properly beats rushing through five.
