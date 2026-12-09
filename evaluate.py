import os
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from models.ensemble import EnsembleModel
from src.utils import fit_transform_robust_scaler

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_test_data():
    if not os.path.exists("data/processed_X.npy") or not os.path.exists("data/processed_y.npy"):
        raise FileNotFoundError("Processed data not found. Run src/prepare_data.py first.")

    X = np.load("data/processed_X.npy")
    y = np.load("data/processed_y.npy")
    subjects = np.load("data/processed_subjects.npy")

    unique_subjects = sorted(np.unique(subjects).tolist())
    train_subs, test_subs = train_test_split(unique_subjects, test_size=0.2, random_state=42)
    X_train_raw = X[np.isin(subjects, train_subs)]
    X_test_raw = X[np.isin(subjects, test_subs)]
    y_test = y[np.isin(subjects, test_subs)]

    _, X_test_s = fit_transform_robust_scaler(X_train_raw, X_test_raw)
    return X_test_s, y_test


def evaluate_model():
    X_test, y_test = load_test_data()
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test).float(), torch.from_numpy(y_test).long()),
        batch_size=128,
        shuffle=False,
    )

    model = EnsembleModel(num_classes=3, variant="joint_fusion", in_channels=X_test.shape[2]).to(device)
    model_path = "best_ensemble_model.pth"
    if not os.path.exists(model_path):
        print("Model file not found. Please run train.py first.")
        return

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            preds = torch.argmax(model(inputs), dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    acc = accuracy_score(all_labels, all_preds)
    print(f"\nSubject-Disjoint Test Accuracy: {acc:.4f}")
    class_names = ["Baseline", "Stress", "Amusement"]
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix - Subject-Disjoint Test Set")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    evaluate_model()
