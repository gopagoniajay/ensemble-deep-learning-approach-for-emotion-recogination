import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from scipy.signal import medfilt
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.ensemble import EnsembleModel
from src.augmentation import augment_data
from src.utils import fit_transform_robust_scaler, set_seed

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_data():
    if not os.path.exists("data/processed_X.npy"):
        raise FileNotFoundError("Processed data not found. Run src/prepare_data.py first.")
    X = np.load("data/processed_X.npy")
    y = np.load("data/processed_y.npy")
    subjects = np.load("data/processed_subjects.npy")
    return X, y, subjects


def evaluate_loader(model, loader, criterion=None):
    model.eval()
    all_probs, all_preds, all_labels = [], [], []
    total_loss = 0.0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            logits = model(inputs)
            if criterion is not None:
                total_loss += criterion(logits, labels).item() * len(labels)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            all_probs.append(probs.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    probs_np = np.concatenate(all_probs, axis=0)
    preds_np = np.concatenate(all_preds, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    avg_loss = total_loss / len(labels_np) if criterion is not None else 0.0
    return probs_np, preds_np, labels_np, avg_loss


def train_nested_fold(X_train, y_train, X_val, y_val, X_test, y_test, variant="dual_stream", fold_idx=0, epochs=35, patience=8):
    class_weights = compute_class_weight(class_weight="balanced", classes=np.unique(y_train), y=y_train)
    class_weights_t = torch.tensor(class_weights, dtype=torch.float32, device=device)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train).float(), torch.from_numpy(y_train).long()),
        batch_size=128,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val).float(), torch.from_numpy(y_val).long()),
        batch_size=128,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test).float(), torch.from_numpy(y_test).long()),
        batch_size=128,
        shuffle=False,
    )

    in_channels = X_train.shape[2]
    model = EnsembleModel(num_classes=3, variant=variant, in_channels=in_channels).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_t)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    best_val_acc = -1.0
    no_improve = 0
    ckpt_path = f"temp_{variant}_fold_{fold_idx}.pth"
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(labels)
            correct_train += (torch.argmax(logits, dim=1) == labels).sum().item()
            total_train += len(labels)

        train_loss = running_loss / total_train
        train_acc = correct_train / total_train

        _, val_preds, val_labels, val_loss = evaluate_loader(model, val_loader, criterion=criterion)
        val_acc = accuracy_score(val_labels, val_preds)
        scheduler.step(val_acc)

        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["train_acc"].append(float(train_acc))
        history["val_acc"].append(float(val_acc))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    # Load best validation checkpoint and evaluate ONCE on unseen test subject
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        os.remove(ckpt_path)

    test_probs, test_preds, test_labels, _ = evaluate_loader(model, test_loader)
    return model, test_probs, test_preds, test_labels, best_val_acc, history


def run_loso_variant(X, y, subjects, variant="dual_stream", seed=42):
    set_seed(seed)
    unique_subjects = sorted(np.unique(subjects).tolist())
    n_sub = len(unique_subjects)

    fold_accs, fold_accs_smooth, fold_macro_f1 = [], [], []
    all_probs, all_preds, all_preds_smooth, all_labels = [], [], [], []
    histories = []

    t0 = time.time()
    print(f"\n=== Running Nested LOSO for variant: {variant} ({n_sub} folds) ===")

    for i, test_sub in enumerate(unique_subjects):
        val_sub = unique_subjects[(i + 1) % n_sub]
        test_mask = subjects == test_sub
        val_mask = subjects == val_sub
        train_mask = ~(test_mask | val_mask)

        X_train_raw, y_train = X[train_mask], y[train_mask]
        X_val_raw, y_val = X[val_mask], y[val_mask]
        X_test_raw, y_test = X[test_mask], y[test_mask]

        # Scale strictly using training subjects only
        X_train_s, X_val_s, X_test_s = fit_transform_robust_scaler(X_train_raw, X_val_raw, X_test_raw)
        X_train_aug, y_train_aug = augment_data(X_train_s, y_train)

        _, test_probs, test_preds, test_labels, best_val_acc, hist = train_nested_fold(
            X_train_aug, y_train_aug, X_val_s, y_val, X_test_s, y_test, variant=variant, fold_idx=i
        )

        test_preds_smooth = medfilt(test_preds, kernel_size=5).astype(np.int64)
        acc = float(accuracy_score(test_labels, test_preds))
        acc_smooth = float(accuracy_score(test_labels, test_preds_smooth))
        macro_f1 = float(f1_score(test_labels, test_preds, average="macro"))

        fold_accs.append(acc)
        fold_accs_smooth.append(acc_smooth)
        fold_macro_f1.append(macro_f1)
        all_probs.append(test_probs)
        all_preds.append(test_preds)
        all_preds_smooth.append(test_preds_smooth)
        all_labels.append(test_labels)
        histories.append(hist)

        print(f"  [{i+1:2d}/{n_sub}] Test={test_sub} (Val={val_sub}, val_acc={best_val_acc:.3f}) -> Raw Acc={acc:.4f}, Macro-F1={macro_f1:.4f}, Smooth={acc_smooth:.4f}", flush=True)

    elapsed = time.time() - t0
    all_probs_np = np.concatenate(all_probs, axis=0)
    all_preds_np = np.concatenate(all_preds, axis=0)
    all_preds_smooth_np = np.concatenate(all_preds_smooth, axis=0)
    all_labels_np = np.concatenate(all_labels, axis=0)

    overall_acc = float(accuracy_score(all_labels_np, all_preds_np))
    overall_macro_f1 = float(f1_score(all_labels_np, all_preds_np, average="macro"))
    overall_weighted_f1 = float(f1_score(all_labels_np, all_preds_np, average="weighted"))

    print(
        f"-> [{variant}] Mean Fold Acc: {np.mean(fold_accs):.4f} +/- {np.std(fold_accs):.4f} | "
        f"Pooled Acc: {overall_acc:.4f} | Macro-F1: {overall_macro_f1:.4f} | Smooth Acc: {np.mean(fold_accs_smooth):.4f} ({elapsed:.1f}s)"
    )

    return {
        "variant": variant,
        "subjects": unique_subjects,
        "accuracies": fold_accs,
        "smoothed_accuracies": fold_accs_smooth,
        "macro_f1_per_fold": fold_macro_f1,
        "mean_fold_acc": float(np.mean(fold_accs)),
        "std_fold_acc": float(np.std(fold_accs)),
        "mean_fold_smooth_acc": float(np.mean(fold_accs_smooth)),
        "pooled_acc": overall_acc,
        "pooled_macro_f1": overall_macro_f1,
        "pooled_weighted_f1": overall_weighted_f1,
        "classification_report": classification_report(
            all_labels_np, all_preds_np, target_names=["Baseline", "Stress", "Amusement"], output_dict=True
        ),
        "classification_report_text": classification_report(
            all_labels_np, all_preds_np, target_names=["Baseline", "Stress", "Amusement"], digits=4
        ),
        "histories": histories,
        "probs": all_probs_np,
        "preds": all_preds_np,
        "preds_smooth": all_preds_smooth_np,
        "labels": all_labels_np,
    }


def main():
    print(f"Running Nested LOSO on device: {device}", flush=True)
    X, y, subjects = load_data()

    variants = ["ecg_only", "eda_only", "dual_no_attn", "dual_stream"]
    ablation_summary = {}

    os.makedirs("results", exist_ok=True)
    os.makedirs("loso results", exist_ok=True)

    for variant in variants:
        res = run_loso_variant(X, y, subjects, variant=variant, seed=42)
        ablation_summary[variant] = {
            "mean_fold_acc": res["mean_fold_acc"],
            "std_fold_acc": res["std_fold_acc"],
            "mean_fold_smooth_acc": res["mean_fold_smooth_acc"],
            "pooled_acc": res["pooled_acc"],
            "pooled_macro_f1": res["pooled_macro_f1"],
            "pooled_weighted_f1": res["pooled_weighted_f1"],
            "classification_report": res["classification_report"],
            "accuracies": res["accuracies"],
            "smoothed_accuracies": res["smoothed_accuracies"],
            "macro_f1_per_fold": res["macro_f1_per_fold"],
            "subjects": res["subjects"],
        }

    # Load exact joint_fusion results computed in Stage 1 of personalize.py
    with open(os.path.join("results", "loso_details.json"), "r") as f:
        jf_details = json.load(f)
    jf_npz = np.load(os.path.join("results", "loso_predictions.npz"))
    ablation_summary["joint_fusion"] = {
        "mean_fold_acc": jf_details["mean_fold_acc"],
        "std_fold_acc": jf_details["std_fold_acc"],
        "mean_fold_smooth_acc": float(np.mean(jf_details["smoothed_accuracies"])),
        "pooled_acc": jf_details["pooled_acc"],
        "pooled_macro_f1": jf_details["pooled_macro_f1"],
        "pooled_weighted_f1": jf_details["pooled_weighted_f1"],
        "classification_report": classification_report(
            jf_npz["labels"], jf_npz["preds"], target_names=["Baseline", "Stress", "Amusement"], output_dict=True
        ),
        "accuracies": jf_details["accuracies"],
        "smoothed_accuracies": jf_details["smoothed_accuracies"],
        "macro_f1_per_fold": jf_details["macro_f1_per_fold"],
        "subjects": jf_details["subjects"],
    }

    with open(os.path.join("results", "loso_ablation_results.json"), "w") as f:
        json.dump(ablation_summary, f, indent=4)
    print("\nSaved results/loso_ablation_results.json")


if __name__ == "__main__":
    main()
