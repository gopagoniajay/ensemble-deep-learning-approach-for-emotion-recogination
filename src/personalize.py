import copy
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from scipy.signal import medfilt
from scipy.stats import wilcoxon
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.augmentation import augment_data, jitter, scaling
from src.train_loso import evaluate_loader, train_nested_fold
from src.utils import contiguous_class_split, fit_transform_robust_scaler, set_seed

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_data():
    if not os.path.exists("data/processed_X.npy") or not os.path.exists("data/processed_starts.npy"):
        raise FileNotFoundError("Processed data or starts missing. Run src/prepare_data.py first.")
    X = np.load("data/processed_X.npy")
    y = np.load("data/processed_y.npy")
    subjects = np.load("data/processed_subjects.npy")
    starts = np.load("data/processed_starts.npy")
    return X, y, subjects, starts


def configure_trainable_layers(model, mode):
    for p in model.parameters():
        p.requires_grad = True

    if mode == "frozen_cnn":
        if model.cnn is not None:
            for p in model.cnn.parameters():
                p.requires_grad = False
            model.cnn.eval()
    elif mode == "head_only":
        if model.cnn is not None:
            for p in model.cnn.parameters():
                p.requires_grad = False
            model.cnn.eval()
        if model.lstm is not None:
            for p in model.lstm.parameters():
                p.requires_grad = False
            model.lstm.eval()
    elif mode == "full_unfrozen":
        pass
    else:
        raise ValueError(f"Unknown fine-tune mode: {mode}")


def fine_tune_model(base_model, X_calib, y_calib, X_eval=None, y_eval=None, mode="frozen_cnn", epochs=20, lr=5e-4):
    model = copy.deepcopy(base_model).to(device)
    configure_trainable_layers(model, mode)

    # Smoothed class weights to counter Minority Amusement imbalance in calibration
    classes_present = np.unique(y_calib)
    raw_weights = compute_class_weight(class_weight="balanced", classes=classes_present, y=y_calib)
    weight_vec = np.ones(3, dtype=np.float32)
    for cls, w in zip(classes_present, raw_weights):
        weight_vec[int(cls)] = float(np.sqrt(w))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weight_vec, dtype=torch.float32, device=device))

    # Light training-only calibration augmentation (3x) to prevent small-set overfitting
    X_cal_aug = np.concatenate([X_calib, jitter(X_calib, sigma=0.02), scaling(X_calib, sigma=0.05)], axis=0)
    y_cal_aug = np.concatenate([y_calib, y_calib, y_calib], axis=0)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=5e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    calib_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_cal_aug).float(), torch.from_numpy(y_cal_aug).long()),
        batch_size=16,
        shuffle=True,
    )
    eval_loader = None
    if X_eval is not None and y_eval is not None:
        eval_loader = DataLoader(
            TensorDataset(torch.from_numpy(X_eval).float(), torch.from_numpy(y_eval).long()),
            batch_size=128,
            shuffle=False,
        )

    history = {"calib_loss": [], "calib_acc": [], "eval_loss": [], "eval_acc": []}

    for _ in range(epochs):
        model.train()
        if mode in ("frozen_cnn", "head_only") and model.cnn is not None:
            model.cnn.eval()
        if mode == "head_only" and model.lstm is not None:
            model.lstm.eval()

        running_loss = 0.0
        correct = 0
        total = 0
        for inputs, labels in calib_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(labels)
            correct += (torch.argmax(logits, dim=1) == labels).sum().item()
            total += len(labels)

        scheduler.step()
        history["calib_loss"].append(float(running_loss / total))
        history["calib_acc"].append(float(correct / total))

        if eval_loader is not None:
            _, ep_preds, ep_labels, ep_loss = evaluate_loader(model, eval_loader, criterion=criterion)
            history["eval_loss"].append(float(ep_loss))
            history["eval_acc"].append(float(accuracy_score(ep_labels, ep_preds)))

    return model, history


def main():
    print(f"Running Leakage-Free Contiguous Personalization on device: {device}", flush=True)
    X, y, subjects, starts = load_data()
    unique_subjects = sorted(np.unique(subjects).tolist())
    n_sub = len(unique_subjects)

    # Stage 1: Train the 15 joint_fusion base models with the exact same RNG sequence as train_loso.py
    set_seed(42)
    base_folds = []
    full_loso_store = {
        "accs": [],
        "accs_smooth": [],
        "macro_f1s": [],
        "probs": [],
        "preds": [],
        "preds_smooth": [],
        "labels": [],
        "histories": [],
    }

    t0 = time.time()
    print("\n--- Stage 1: Training 15 Generic Nested-LOSO Base Models (joint_fusion) ---", flush=True)
    for i, test_sub in enumerate(unique_subjects):
        val_sub = unique_subjects[(i + 1) % n_sub]
        test_mask = subjects == test_sub
        val_mask = subjects == val_sub
        train_mask = ~(test_mask | val_mask)

        X_train_raw, y_train = X[train_mask], y[train_mask]
        X_val_raw, y_val = X[val_mask], y[val_mask]
        X_target_raw, y_target, starts_target = X[test_mask], y[test_mask], starts[test_mask]

        X_train_s, X_val_s, X_target_s = fit_transform_robust_scaler(X_train_raw, X_val_raw, X_target_raw)
        X_train_aug, y_train_aug = augment_data(X_train_s, y_train)

        base_model, full_probs, full_preds, full_labels, val_acc, fold_hist = train_nested_fold(
            X_train_aug, y_train_aug, X_val_s, y_val, X_target_s, y_target, variant="joint_fusion", fold_idx=i
        )
        full_preds_smooth = medfilt(full_preds, kernel_size=5).astype(np.int64)
        acc = float(accuracy_score(full_labels, full_preds))
        acc_s = float(accuracy_score(full_labels, full_preds_smooth))
        mf1 = float(f1_score(full_labels, full_preds, average="macro"))

        full_loso_store["accs"].append(acc)
        full_loso_store["accs_smooth"].append(acc_s)
        full_loso_store["macro_f1s"].append(mf1)
        full_loso_store["probs"].append(full_probs)
        full_loso_store["preds"].append(full_preds)
        full_loso_store["preds_smooth"].append(full_preds_smooth)
        full_loso_store["labels"].append(full_labels)
        full_loso_store["histories"].append(fold_hist)

        base_folds.append(
            {
                "subject": test_sub,
                "val_sub": val_sub,
                "base_state": copy.deepcopy(base_model.state_dict()),
                "X_target_s": X_target_s,
                "y_target": y_target,
                "starts_target": starts_target,
            }
        )
        print(f"  [Base {i+1:2d}/{n_sub}] {test_sub} (val={val_sub}, val_acc={val_acc:.3f}) -> Full LOSO Acc={acc:.4f}, Macro-F1={mf1:.4f}", flush=True)

    # Stage 2: Contiguous non-overlapping calibration across budgets & freezing regimes
    from models.ensemble import EnsembleModel

    set_seed(42)
    experiments = {
        "generic_0pct": {"budget": 0.0, "mode": None},
        "frozen_cnn_5pct": {"budget": 0.05, "mode": "frozen_cnn"},
        "frozen_cnn_10pct": {"budget": 0.10, "mode": "frozen_cnn"},
        "frozen_cnn_20pct": {"budget": 0.20, "mode": "frozen_cnn"},
        "head_only_20pct": {"budget": 0.20, "mode": "head_only"},
        "full_unfrozen_20pct": {"budget": 0.20, "mode": "full_unfrozen"},
    }

    results_store = {
        k: {"accs": [], "macro_f1s": [], "probs": [], "preds": [], "labels": [], "histories": []}
        for k in experiments
    }

    print("\n--- Stage 2: Contiguous Non-Overlapping Calibration & Freezing Ablation ---", flush=True)
    for i, fold in enumerate(base_folds):
        test_sub = fold["subject"]
        X_target_s = fold["X_target_s"]
        y_target = fold["y_target"]
        starts_target = fold["starts_target"]

        base_model = EnsembleModel(num_classes=3, variant="joint_fusion", in_channels=X.shape[2]).to(device)
        base_model.load_state_dict(fold["base_state"])

        _, _, X_eval, y_eval = contiguous_class_split(
            X_target_s, y_target, starts_target, calib_ratio=0.20, eval_start_ratio=0.20, window_size=320
        )
        eval_loader = DataLoader(
            TensorDataset(torch.from_numpy(X_eval).float(), torch.from_numpy(y_eval).long()),
            batch_size=128,
            shuffle=False,
        )

        gen_probs, gen_preds, gen_labels, _ = evaluate_loader(base_model, eval_loader)
        gen_acc = float(accuracy_score(gen_labels, gen_preds))
        gen_f1 = float(f1_score(gen_labels, gen_preds, average="macro"))
        results_store["generic_0pct"]["accs"].append(gen_acc)
        results_store["generic_0pct"]["macro_f1s"].append(gen_f1)
        results_store["generic_0pct"]["probs"].append(gen_probs)
        results_store["generic_0pct"]["preds"].append(gen_preds)
        results_store["generic_0pct"]["labels"].append(gen_labels)

        msg_parts = [f"Gen={gen_acc:.3f}"]
        for exp_name, cfg in experiments.items():
            if cfg["mode"] is None:
                continue
            X_calib, y_calib, _, _ = contiguous_class_split(
                X_target_s, y_target, starts_target, calib_ratio=cfg["budget"], eval_start_ratio=0.20, window_size=320
            )
            adapted_model, hist = fine_tune_model(
                base_model,
                X_calib,
                y_calib,
                X_eval=X_eval if exp_name == "full_unfrozen_20pct" else None,
                y_eval=y_eval if exp_name == "full_unfrozen_20pct" else None,
                mode=cfg["mode"],
                epochs=20,
                lr=5e-4,
            )
            probs, preds, labels, _ = evaluate_loader(adapted_model, eval_loader)
            acc = float(accuracy_score(labels, preds))
            f1 = float(f1_score(labels, preds, average="macro"))

            results_store[exp_name]["accs"].append(acc)
            results_store[exp_name]["macro_f1s"].append(f1)
            results_store[exp_name]["probs"].append(probs)
            results_store[exp_name]["preds"].append(preds)
            results_store[exp_name]["labels"].append(labels)
            if hist["eval_acc"]:
                results_store[exp_name]["histories"].append(hist)
            msg_parts.append(f"{exp_name}={acc:.3f}")

        print(f"  [{i+1:2d}/{n_sub}] {test_sub} (n_eval={len(y_eval)}): " + " | ".join(msg_parts), flush=True)

    print(f"\nCompleted Stage 1 + Stage 2 in {time.time() - t0:.1f}s")

    os.makedirs("results", exist_ok=True)
    os.makedirs("loso results", exist_ok=True)
    os.makedirs("personalization loso results", exist_ok=True)

    # Save consistent joint_fusion Nested-LOSO outputs
    fl_labels = np.concatenate(full_loso_store["labels"], axis=0)
    fl_preds = np.concatenate(full_loso_store["preds"], axis=0)
    fl_preds_smooth = np.concatenate(full_loso_store["preds_smooth"], axis=0)
    fl_probs = np.concatenate(full_loso_store["probs"], axis=0)

    with open(os.path.join("results", "loso_details.json"), "w") as f:
        json.dump(
            {
                "subjects": unique_subjects,
                "accuracies": full_loso_store["accs"],
                "smoothed_accuracies": full_loso_store["accs_smooth"],
                "macro_f1_per_fold": full_loso_store["macro_f1s"],
                "mean_fold_acc": float(np.mean(full_loso_store["accs"])),
                "std_fold_acc": float(np.std(full_loso_store["accs"])),
                "pooled_acc": float(accuracy_score(fl_labels, fl_preds)),
                "pooled_macro_f1": float(f1_score(fl_labels, fl_preds, average="macro")),
                "pooled_weighted_f1": float(f1_score(fl_labels, fl_preds, average="weighted")),
            },
            f,
            indent=4,
        )
    with open(os.path.join("results", "loso_history.json"), "w") as f:
        json.dump(full_loso_store["histories"], f, indent=2)
    np.savez(
        os.path.join("results", "loso_predictions.npz"),
        labels=fl_labels,
        preds=fl_preds,
        preds_smooth=fl_preds_smooth,
        probs=fl_probs,
    )
    with open(os.path.join("loso results", "loso_results.txt"), "w") as f:
        f.write(
            f"Mean Nested-LOSO Accuracy [Raw]: {np.mean(full_loso_store['accs']):.4f} +/- {np.std(full_loso_store['accs']):.4f}\n"
        )
        f.write(f"Mean Nested-LOSO Accuracy [Smoothed]: {np.mean(full_loso_store['accs_smooth']):.4f}\n")
        f.write(f"Pooled Accuracy [Raw]: {accuracy_score(fl_labels, fl_preds):.4f}\n")
        f.write(f"Pooled Macro-F1 [Raw]: {f1_score(fl_labels, fl_preds, average='macro'):.4f}\n\n")
        f.write("Global Classification Report (Raw Best Validation Checkpoints):\n")
        f.write(classification_report(fl_labels, fl_preds, target_names=["Baseline", "Stress", "Amusement"], digits=4))

    # Summarize all personalization regimes
    summary = {}
    for exp_name, data in results_store.items():
        all_labels = np.concatenate(data["labels"], axis=0)
        all_preds = np.concatenate(data["preds"], axis=0)

        mean_acc = float(np.mean(data["accs"]))
        std_acc = float(np.std(data["accs"]))
        pooled_acc = float(accuracy_score(all_labels, all_preds))
        pooled_macro_f1 = float(f1_score(all_labels, all_preds, average="macro"))
        pooled_weighted_f1 = float(f1_score(all_labels, all_preds, average="weighted"))
        report_dict = classification_report(
            all_labels, all_preds, target_names=["Baseline", "Stress", "Amusement"], output_dict=True
        )

        p_val = None
        if exp_name != "generic_0pct":
            _, p_val = wilcoxon(data["accs"], results_store["generic_0pct"]["accs"])
            p_val = float(p_val)

        summary[exp_name] = {
            "subjects": unique_subjects,
            "accuracies": data["accs"],
            "macro_f1s": data["macro_f1s"],
            "mean_fold_acc": mean_acc,
            "std_fold_acc": std_acc,
            "pooled_acc": pooled_acc,
            "pooled_macro_f1": pooled_macro_f1,
            "pooled_weighted_f1": pooled_weighted_f1,
            "wilcoxon_p_vs_generic": p_val,
            "classification_report": report_dict,
        }
        print(
            f"-> [{exp_name:20s}] Mean Acc: {mean_acc:.4f} +/- {std_acc:.4f} | "
            f"Pooled Acc: {pooled_acc:.4f} | Macro-F1: {pooled_macro_f1:.4f} | p={p_val}"
        )

    primary = "full_unfrozen_20pct"
    primary_labels = np.concatenate(results_store[primary]["labels"], axis=0)
    primary_preds = np.concatenate(results_store[primary]["preds"], axis=0)
    primary_probs = np.concatenate(results_store[primary]["probs"], axis=0)
    primary_preds_smooth = medfilt(primary_preds, kernel_size=5).astype(np.int64)
    print(
        f"-> [{primary:20s} + 5-Win Smooth] Pooled Acc: {accuracy_score(primary_labels, primary_preds_smooth):.4f} | "
        f"Macro-F1: {f1_score(primary_labels, primary_preds_smooth, average='macro'):.4f}"
    )
    gen_probs = np.concatenate(results_store["generic_0pct"]["probs"], axis=0)
    gen_preds = np.concatenate(results_store["generic_0pct"]["preds"], axis=0)

    with open(os.path.join("results", "personalization_ablation_results.json"), "w") as f:
        json.dump(summary, f, indent=4)

    with open(os.path.join("results", "personalization_details.json"), "w") as f:
        json.dump(
            {
                "subjects": unique_subjects,
                "personalized_accuracy": summary[primary]["accuracies"],
                "generic_accuracy": summary["generic_0pct"]["accuracies"],
                "frozen_cnn_accuracy": summary["frozen_cnn_20pct"]["accuracies"],
                "full_unfrozen_accuracy": summary["full_unfrozen_20pct"]["accuracies"],
                "head_only_accuracy": summary["head_only_20pct"]["accuracies"],
                "mean_personalized": summary[primary]["mean_fold_acc"],
                "std_personalized": summary[primary]["std_fold_acc"],
                "mean_generic": summary["generic_0pct"]["mean_fold_acc"],
                "std_generic": summary["generic_0pct"]["std_fold_acc"],
            },
            f,
            indent=4,
        )

    with open(os.path.join("results", "personalization_history.json"), "w") as f:
        json.dump(results_store[primary]["histories"], f, indent=2)

    np.savez(
        os.path.join("results", "personalization_predictions.npz"),
        labels=primary_labels,
        preds=primary_preds,
        probs=primary_probs,
        generic_preds=gen_preds,
        generic_probs=gen_probs,
    )

    with open(os.path.join("personalization loso results", "personalization_results.txt"), "w") as f:
        f.write(
            f"Mean Contiguous Personalized LOSO Accuracy ({primary}): "
            f"{summary[primary]['mean_fold_acc']:.4f} +/- {summary[primary]['std_fold_acc']:.4f}\n"
        )
        f.write(
            f"Mean Paired Generic Accuracy (0% Calib on same eval windows): "
            f"{summary['generic_0pct']['mean_fold_acc']:.4f} +/- {summary['generic_0pct']['std_fold_acc']:.4f}\n"
        )
        f.write(f"Wilcoxon p-value vs Generic: {summary[primary]['wilcoxon_p_vs_generic']:.6e}\n\n")
        f.write("Global Classification Report (Full Unfrozen 20% Contiguous Calibration):\n")
        f.write(
            classification_report(
                primary_labels, primary_preds, target_names=["Baseline", "Stress", "Amusement"], digits=4
            )
        )
        f.write("\nFrozen CNN 20% Classification Report:\n")
        f_labels = np.concatenate(results_store["frozen_cnn_20pct"]["labels"], axis=0)
        f_preds = np.concatenate(results_store["frozen_cnn_20pct"]["preds"], axis=0)
        f.write(
            classification_report(f_labels, f_preds, target_names=["Baseline", "Stress", "Amusement"], digits=4)
        )


if __name__ == "__main__":
    main()
