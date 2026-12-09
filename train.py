import os
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

from models.ensemble import EnsembleModel
from src.augmentation import augment_data
from src.utils import fit_transform_robust_scaler, set_seed

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_data():
    if not os.path.exists("data/processed_X.npy") or not os.path.exists("data/processed_y.npy"):
        raise FileNotFoundError("Processed data not found. Run src/prepare_data.py first.")
    X = np.load("data/processed_X.npy")
    y = np.load("data/processed_y.npy")
    subjects = np.load("data/processed_subjects.npy")
    return X, y, subjects


def train_model():
    set_seed(42)
    X, y, subjects = load_data()

    # Subject-disjoint 80/20 split (12 train subjects, 3 test subjects) to avoid window leakage
    unique_subjects = sorted(np.unique(subjects).tolist())
    train_subs, test_subs = train_test_split(unique_subjects, test_size=0.2, random_state=42)
    train_mask = np.isin(subjects, train_subs)
    test_mask = np.isin(subjects, test_subs)

    X_train_raw, y_train = X[train_mask], y[train_mask]
    X_test_raw, y_test = X[test_mask], y[test_mask]

    X_train_s, X_test_s = fit_transform_robust_scaler(X_train_raw, X_test_raw)
    X_train_aug, y_train_aug = augment_data(X_train_s, y_train)

    class_weights = compute_class_weight(class_weight="balanced", classes=np.unique(y_train_aug), y=y_train_aug)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train_aug).float(), torch.from_numpy(y_train_aug).long()),
        batch_size=128,
        shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test_s).float(), torch.from_numpy(y_test).long()),
        batch_size=128,
        shuffle=False,
    )

    model = EnsembleModel(num_classes=3, variant="joint_fusion", in_channels=X.shape[2]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)

    best_acc = 0.0
    for epoch in range(25):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(device)
                preds = torch.argmax(model(inputs), dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())

        acc = accuracy_score(all_labels, all_preds)
        print(f"Epoch {epoch+1}/25 - Loss: {running_loss/len(train_loader):.4f} - Test Acc: {acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), "best_ensemble_model.pth")

    print("\nFinal Evaluation on Subject-Disjoint Test Set:")
    print(classification_report(all_labels, all_preds, target_names=["Baseline", "Stress", "Amusement"], digits=4))
    print(f"Best Accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    train_model()
