import json
import os
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def plot_real_summary():
    with open(os.path.join("results", "loso_ablation_results.json"), "r") as f:
        loso_ab = json.load(f)
    with open(os.path.join("results", "personalization_ablation_results.json"), "r") as f:
        pers_ab = json.load(f)

    scenarios = [
        "ECG Only\n(LOSO)",
        "EDA Only\n(LOSO)",
        "Joint Hybrid\n(LOSO)",
        "Frozen-CNN\n(20% Calib)",
        "Full-Unfrozen\n(20% Calib)",
    ]
    accuracies = [
        loso_ab["ecg_only"]["mean_fold_acc"] * 100.0,
        loso_ab["eda_only"]["mean_fold_acc"] * 100.0,
        loso_ab["joint_fusion"]["mean_fold_acc"] * 100.0,
        pers_ab["frozen_cnn_20pct"]["mean_fold_acc"] * 100.0,
        pers_ab["full_unfrozen_20pct"]["mean_fold_acc"] * 100.0,
    ]
    colors = ["#95a5a6", "#7f8c8d", "#e67e22", "#3498db", "#2ecc71"]

    plt.figure(figsize=(10, 6))
    bars = plt.bar(scenarios, accuracies, color=colors)
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2.0, h + 1.0, f"{h:.2f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")

    plt.ylim(0, 110)
    plt.title("Real WESAD Evaluation: Generic Nested-LOSO vs Contiguous Personalization", fontsize=13)
    plt.ylabel("Mean Fold Accuracy (%)")
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join("results", "accuracy_comparison.png"), dpi=300)
    plt.close()


if __name__ == "__main__":
    sns.set_style("whitegrid")
    plot_real_summary()
