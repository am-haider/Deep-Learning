"""
04 - Generate the diagrams for "What is Deep Learning?" (Matplotlib only).
============================================================================

Creates:
    ../images/deep-learning-overview.png

The image has two panels, side by side:

  LEFT  - AI contains Machine Learning, which contains Deep Learning.
          Three nested boxes, labelled so the subset relationship is clear.
  RIGHT - A simple neural network: 2 input neurons, 3 hidden neurons,
          1 output neuron, with lines showing how every neuron in one
          layer connects to every neuron in the next.

No external images are used - everything is drawn with Matplotlib.

Run it with:
    python 04_visualization.py

Then open ../images/deep-learning-overview.png to see the result.
"""

import os

import matplotlib
matplotlib.use("Agg")  # no display needed - save straight to a file
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

# Folder where this script lives, so the image path works from anywhere.
HERE = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(HERE, "..", "images")
os.makedirs(IMAGES_DIR, exist_ok=True)
OUTPUT_PATH = os.path.join(IMAGES_DIR, "deep-learning-overview.png")


def draw_nested_boxes(ax):
    """Left panel: AI > Machine Learning > Deep Learning."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("AI contains ML, ML contains DL", fontsize=13, pad=10)

    # Outer box: Artificial Intelligence (largest).
    ax.add_patch(FancyBboxPatch((0.5, 0.5), 9, 9,
                                boxstyle="round,pad=0.3",
                                facecolor="#dbeafe", edgecolor="#2563eb",
                                linewidth=2))
    ax.text(5, 9.0, "Artificial Intelligence (AI)", ha="center",
            fontsize=12, fontweight="bold", color="#1e3a8a")

    # Middle box: Machine Learning.
    ax.add_patch(FancyBboxPatch((1.5, 1.5), 7, 6.4,
                                boxstyle="round,pad=0.3",
                                facecolor="#bbf7d0", edgecolor="#16a34a",
                                linewidth=2))
    ax.text(5, 7.3, "Machine Learning (ML)", ha="center",
            fontsize=11, fontweight="bold", color="#14532d")

    # Inner box: Deep Learning (smallest).
    ax.add_patch(FancyBboxPatch((2.5, 2.5), 5, 3.6,
                                boxstyle="round,pad=0.3",
                                facecolor="#fde68a", edgecolor="#d97706",
                                linewidth=2))
    ax.text(5, 4.9, "Deep Learning (DL)", ha="center",
            fontsize=11, fontweight="bold", color="#78350f")
    ax.text(5, 3.9, "multi-layer neural\nnetworks", ha="center",
            fontsize=9, color="#78350f")


def draw_network(ax):
    """Right panel: a 2-3-1 neural network diagram."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("A simple neural network", fontsize=13, pad=10)

    # x positions of the three layers, and y positions of the neurons.
    layers = {
        "Input layer\n(x1, x2)": [1.5, [3.5, 6.5]],
        "Hidden layer": [5.0, [2.5, 5.0, 7.5]],
        "Output layer\n(prediction)": [8.5, [5.0]],
    }
    colors = ["#2563eb", "#16a34a", "#d97706"]

    # Store neuron centres so we can draw the connecting lines first.
    centres = []
    for (label, (x_pos, y_list)), color in zip(layers.items(), colors):
        layer_centres = []
        for y_pos in y_list:
            layer_centres.append((x_pos, y_pos))
        centres.append(layer_centres)
        ax.text(x_pos, 0.6, label, ha="center", fontsize=9, color="#333333")

    # Lines: every neuron connects to every neuron in the next layer.
    for layer_a, layer_b in zip(centres, centres[1:]):
        for (x1, y1) in layer_a:
            for (x2, y2) in layer_b:
                ax.plot([x1, x2], [y1, y2], color="#9ca3af",
                        linewidth=1, zorder=1)

    # Circles: draw the neurons on top of the lines.
    for layer_centres, color in zip(centres, colors):
        for (x_pos, y_pos) in layer_centres:
            ax.add_patch(Circle((x_pos, y_pos), 0.55,
                                facecolor=color, edgecolor="white",
                                linewidth=2, zorder=2))


def main():
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12, 5))
    draw_nested_boxes(ax_left)
    draw_network(ax_right)
    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight")
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
