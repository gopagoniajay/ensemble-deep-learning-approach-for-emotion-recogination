import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import auc, confusion_matrix, roc_curve
from sklearn.preprocessing import label_binarize

sns.set_style("whitegrid")
plt.rcParams.update({"font.size": 11, "font.family": "sans-serif"})

OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)
CLASS_NAMES = ["Baseline", "Stress", "Amusement"]


def plot_real_wesad_samples(subject_id="S2"):
    """Figure 1: Real preprocessed 32 Hz ECG and EDA 10s windows from WESAD."""
    X = np.load("data/processed_X.npy")
    y = np.load("data/processed_y.npy")
    subjects = np.load("data/processed_subjects.npy")

    mask = subjects == subject_id
    X_sub, y_sub = X[mask], y[mask]
    t = np.arange(X.shape[1]) / 32.0

    fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True)
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_windows = X_sub[y_sub == cls_idx]
        mid_win = cls_windows[len(cls_windows) // 2]

        axes[cls_idx, 0].plot(t, mid_win[:, 0], color="#c0392b", linewidth=1.1)
        axes[cls_idx, 0].set_title(f"{subject_id} {cls_name} — Bandpass ECG (32 Hz)")
        axes[cls_idx, 0].set_ylabel("ECG (mV)")

        axes[cls_idx, 1].plot(t, mid_win[:, 2], color="#2980b9", linewidth=1.3)
        axes[cls_idx, 1].set_title(f"{subject_id} {cls_name} — Low-pass Wrist EDA (32 Hz)")
        axes[cls_idx, 1].set_ylabel("EDA (uS)")

    axes[2, 0].set_xlabel("Time (s)")
    axes[2, 1].set_xlabel("Time (s)")
    plt.suptitle(f"Real Synchronized WESAD 10-Second Windows ({subject_id})", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Figure_1_WESAD_Signals.png"), dpi=300)
    plt.close()
    print("Saved Figure_1_WESAD_Signals.png")


def plot_architecture_diagram():
    """Figure 2: Joint Hybrid Dual-Branch Architecture matching models/ensemble.py."""
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.5)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#eef5fc", ec="#2980b9"):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12", facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.5, fontweight="bold")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.6, color="#34495e"))

    box(0.3, 2.1, 2.0, 1.3, "Synchronized Window\n[B, 320, 4]\nECG, HR, EDA, Phasic", fc="#f4f6f7", ec="#34495e")
    box(3.1, 3.5, 2.5, 1.3, "Multi-Scale 1D-CNN\nParallel k={3,7,15} + Res\nBN + Avg/MaxPool -> [B, 64]", fc="#fdecea", ec="#c0392b")
    box(3.1, 0.7, 2.5, 1.3, "2-Layer LSTM\nLSTM(4->64, layers=2)\nDropout(0.25)\nSequence -> [B, 320, 64]", fc="#eafaf1", ec="#27ae60")
    box(6.2, 0.7, 1.8, 1.3, "Self-Attention\nLinear(64->32)+Tanh\nSoftmax Weights\nContext -> [B, 64]", fc="#fef9e7", ec="#d68910")
    box(6.4, 2.7, 1.5, 0.9, "Concat Fusion\n[B, 128]", fc="#f5eef8", ec="#8e44ad")
    box(8.5, 2.1, 2.1, 1.5, "MLP Classifier\nLinear(128->64)+LN+ReLU\nDropout(0.4)+Linear(64->3)\nBaseline / Stress / Amusement", fc="#ebf5fb", ec="#2471a3")

    arrow(2.4, 2.95, 3.0, 4.0)
    arrow(2.4, 2.55, 3.0, 1.45)
    arrow(5.7, 1.35, 6.1, 1.35)
    arrow(5.7, 4.0, 6.3, 3.3)
    arrow(7.1, 2.1, 7.1, 2.6)
    arrow(8.0, 3.15, 8.4, 2.95)

    plt.title("Joint Multimodal Hybrid Architecture (models/ensemble.py: variant='joint_fusion')", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Figure_2_Architecture.png"), dpi=300)
    plt.close()
    print("Saved Figure_2_Architecture.png")


def plot_training_curves():
    """Figure 3: Real mean +/- std training & validation curves across 15 Nested-LOSO folds."""
    with open(os.path.join(OUTPUT_DIR, "loso_history.json"), "r") as f:
        histories = json.load(f)

    max_len = max(len(h["train_loss"]) for h in histories)

    def pad_metric(key):
        arr = np.full((len(histories), max_len), np.nan)
        for i, h in enumerate(histories):
            vals = h[key]
            arr[i, : len(vals)] = vals
        return arr

    t_loss = pad_metric("train_loss")
    v_loss = pad_metric("val_loss")
    t_acc = pad_metric("train_acc") * 100.0
    v_acc = pad_metric("val_acc") * 100.0
    epochs = np.arange(1, max_len + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    for mat, label, color, ls in [
        (t_acc, "Train Acc (13 Subjects)", "#27ae60", "-"),
        (v_acc, "Validation Acc (Held-Out Val Subject)", "#2980b9", "--"),
    ]:
        mean = np.nanmean(mat, axis=0)
        std = np.nanstd(mat, axis=0)
        axes[0].plot(epochs, mean, color=color, linestyle=ls, linewidth=2, label=label)
        axes[0].fill_between(epochs, mean - std, mean + std, color=color, alpha=0.15)
    axes[0].set_title("Nested-LOSO Accuracy Curves (Mean +/- SD)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, 105)
    axes[0].legend(loc="lower right")

    for mat, label, color, ls in [
        (t_loss, "Train Loss", "#c0392b", "-"),
        (v_loss, "Validation Loss", "#e67e22", "--"),
    ]:
        mean = np.nanmean(mat, axis=0)
        std = np.nanstd(mat, axis=0)
        axes[1].plot(epochs, mean, color=color, linestyle=ls, linewidth=2, label=label)
        axes[1].fill_between(epochs, np.maximum(0, mean - std), mean + std, color=color, alpha=0.15)
    axes[1].set_title("Nested-LOSO Cross-Entropy Loss (Mean +/- SD)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Figure_3_Training_Curves.png"), dpi=300)
    plt.close()
    print("Saved Figure_3_Training_Curves.png")


def plot_confusion_matrices():
    """Figure 4: Real confusion matrices (Generic Nested-LOSO vs Personalized 20% Contiguous)."""
    loso_npz = np.load(os.path.join(OUTPUT_DIR, "loso_predictions.npz"))
    pers_npz = np.load(os.path.join(OUTPUT_DIR, "personalization_predictions.npz"))

    cm_gen = confusion_matrix(loso_npz["labels"], loso_npz["preds"])
    cm_pers = confusion_matrix(pers_npz["labels"], pers_npz["preds"])

    gen_acc = np.trace(cm_gen) / np.sum(cm_gen) * 100.0
    pers_acc = np.trace(cm_pers) / np.sum(cm_pers) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    sns.heatmap(cm_gen, annot=True, fmt="d", cmap="Oranges", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=axes[0], annot_kws={"size": 12})
    axes[0].set_title(f"Generic Nested-LOSO (Pooled Acc: {gen_acc:.2f}%, N={np.sum(cm_gen)})")
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("True Label")

    sns.heatmap(cm_pers, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=axes[1], annot_kws={"size": 12})
    axes[1].set_title(f"Personalized 20% Contiguous (Pooled Acc: {pers_acc:.2f}%, N={np.sum(cm_pers)})")
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("True Label")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Figure_4_Confusion_Matrices.png"), dpi=300)
    plt.close()
    print("Saved Figure_4_Confusion_Matrices.png")


def plot_ablation_and_budgets():
    """Figure 5: Real architectural ablation (LOSO) and personalization calibration/freezing comparison."""
    with open(os.path.join(OUTPUT_DIR, "loso_ablation_results.json"), "r") as f:
        loso_ab = json.load(f)
    with open(os.path.join(OUTPUT_DIR, "personalization_ablation_results.json"), "r") as f:
        pers_ab = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    loso_keys = ["ecg_only", "eda_only", "dual_stream", "dual_no_attn", "joint_fusion"]
    loso_labels = ["ECG Only\n(1D-CNN)", "EDA Only\n(LSTM+Attn)", "Dual-Stream\n(Isolated)", "Dual-Stream\n(No Attn)", "Joint Hybrid\n(Proposed)"]
    loso_means = [loso_ab[k]["mean_fold_acc"] * 100.0 for k in loso_keys]
    loso_f1s = [loso_ab[k]["pooled_macro_f1"] * 100.0 for k in loso_keys]

    x = np.arange(len(loso_keys))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, loso_means, width=w, label="Mean Fold Acc (%)", color="#3498db")
    b2 = axes[0].bar(x + w / 2, loso_f1s, width=w, label="Pooled Macro-F1 (%)", color="#9b59b6")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2.0, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(loso_labels, fontsize=9)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title("Architecture Ablation (Leakage-Free Nested LOSO)")
    axes[0].legend(loc="upper left")

    pers_keys = ["generic_0pct", "frozen_cnn_5pct", "frozen_cnn_10pct", "frozen_cnn_20pct", "head_only_20pct", "full_unfrozen_20pct"]
    pers_labels = ["Generic\n(0%)", "Frozen CNN\n(5%)", "Frozen CNN\n(10%)", "Frozen CNN\n(20%)", "Head Only\n(20%)", "Full Unfrozen\n(20%)"]
    pers_means = [pers_ab[k]["mean_fold_acc"] * 100.0 for k in pers_keys]
    pers_f1s = [pers_ab[k]["pooled_macro_f1"] * 100.0 for k in pers_keys]

    x2 = np.arange(len(pers_keys))
    b3 = axes[1].bar(x2 - w / 2, pers_means, width=w, label="Mean Fold Acc (%)", color="#2ecc71")
    b4 = axes[1].bar(x2 + w / 2, pers_f1s, width=w, label="Pooled Macro-F1 (%)", color="#1abc9c")
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(pers_labels, fontsize=8.5)
    axes[1].set_ylim(0, 110)
    axes[1].set_ylabel("Score (%)")
    axes[1].set_title("Contiguous Calibration Budget & Layer Freezing Ablation")
    axes[1].legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Figure_5_Ablation_Comparison.png"), dpi=300)
    plt.close()
    print("Saved Figure_5_Ablation_Comparison.png")


def plot_subject_comparison():
    """Figure 6: Real per-subject Generic vs Personalized accuracy on identical eval windows."""
    with open(os.path.join(OUTPUT_DIR, "personalization_details.json"), "r") as f:
        data = json.load(f)

    subjects = data["subjects"]
    gen = [v * 100.0 for v in data["generic_accuracy"]]
    frozen = [v * 100.0 for v in data["frozen_cnn_accuracy"]]
    pers = [v * 100.0 for v in data["personalized_accuracy"]]

    x = np.arange(len(subjects))
    w = 0.27

    plt.figure(figsize=(14, 5.5))
    plt.bar(x - w, gen, width=w, label=f"Generic 0% (Mean {np.mean(gen):.2f}%)", color="#e67e22")
    plt.bar(x, frozen, width=w, label=f"Frozen-CNN 20% (Mean {np.mean(frozen):.2f}%)", color="#2980b9")
    plt.bar(x + w, pers, width=w, label=f"Full-Unfrozen 20% (Mean {np.mean(pers):.2f}%)", color="#27ae60")

    plt.axhline(np.mean(gen), color="#e67e22", linestyle="--", alpha=0.6)
    plt.axhline(np.mean(frozen), color="#2980b9", linestyle="--", alpha=0.6)
    plt.axhline(np.mean(pers), color="#27ae60", linestyle="--", alpha=0.6)

    plt.xticks(x, subjects)
    plt.ylim(0, 118)
    plt.xlabel("Held-Out Target Subject")
    plt.ylabel("Evaluation Accuracy (%)")
    plt.title("Per-Subject Impact of Contiguous Non-Overlapping Calibration (WESAD)", pad=12)
    plt.legend(loc="upper center", ncol=3, frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Figure_6_Subject_Personalization.png"), dpi=300)
    plt.close()
    print("Saved Figure_6_Subject_Personalization.png")


def plot_roc_and_calibration():
    """Figure 7: Real multi-class ROC curves and reliability calibration plot."""
    pers_npz = np.load(os.path.join(OUTPUT_DIR, "personalization_predictions.npz"))
    y_true = pers_npz["labels"]
    probs_pers = pers_npz["probs"]
    probs_gen = pers_npz["generic_probs"]

    y_bin = label_binarize(y_true, classes=[0, 1, 2])
    colors = ["#2980b9", "#c0392b", "#27ae60"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    for i, (cls_name, color) in enumerate(zip(CLASS_NAMES, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs_pers[:, i])
        roc_auc = auc(fpr, tpr)
        axes[0].plot(fpr, tpr, color=color, lw=2, label=f"{cls_name} (AUC = {roc_auc:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1.2)
    axes[0].set_xlim([0.0, 1.0])
    axes[0].set_ylim([0.0, 1.03])
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("One-vs-Rest ROC Curves (Personalized Model)")
    axes[0].legend(loc="lower right")

    y_stress = (y_true == 1).astype(int)
    prob_pos_gen, pred_pos_gen = calibration_curve(y_stress, probs_gen[:, 1], n_bins=10, strategy="uniform")
    prob_pos_pers, pred_pos_pers = calibration_curve(y_stress, probs_pers[:, 1], n_bins=10, strategy="uniform")

    axes[1].plot([0, 1], [0, 1], "k:", label="Perfectly Calibrated")
    axes[1].plot(pred_pos_gen, prob_pos_gen, "s-", color="#e74c3c", label="Generic Model (0% Calib)")
    axes[1].plot(pred_pos_pers, prob_pos_pers, "o-", color="#2ecc71", label="Personalized Model (20% Calib)")
    axes[1].set_xlabel("Mean Predicted Confidence (Stress Class)")
    axes[1].set_ylabel("Empirical Positive Fraction")
    axes[1].set_title("Reliability Diagram (Stress Detection Calibration)")
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Figure_7_ROC_and_Calibration.png"), dpi=300)
    plt.close()
    print("Saved Figure_7_ROC_and_Calibration.png")


if __name__ == "__main__":
    plot_real_wesad_samples("S2")
    plot_architecture_diagram()
    plot_training_curves()
    plot_confusion_matrices()
    plot_ablation_and_budgets()
    plot_subject_comparison()
    plot_roc_and_calibration()
    print("\nAll REAL figures generated successfully in results/")
