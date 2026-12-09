import os
import sys
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_wesad_subject
from src.preprocessing import preprocess_signals, create_gpu_tensors


def main():
    wesad_path = "data/WESAD"
    subjects = sorted(
        s for s in os.listdir(wesad_path)
        if s.startswith("S") and os.path.isdir(os.path.join(wesad_path, s))
    )
    print(f"Found {len(subjects)} subjects: {subjects}")

    all_X, all_y, all_subjects, all_starts = [], [], [], []

    for subject in subjects:
        subject_path = os.path.join(wesad_path, subject, f"{subject}.pkl")
        if not os.path.exists(subject_path):
            print(f"Warning: Data file not found for {subject} at {subject_path}, skipping.")
            continue

        raw_data = load_wesad_subject(subject_path)
        features, labels = preprocess_signals(raw_data, target_fs=32)
        X, y, sub, starts = create_gpu_tensors(features, labels, subject_id=subject)

        all_X.append(X)
        all_y.append(y)
        all_subjects.append(sub)
        all_starts.append(starts)
        counts = np.bincount(y, minlength=3)
        print(f"  -> {subject}: X={X.shape}, counts(B/S/A)={counts.tolist()}, EDA_std_med={np.median(X[:, :, 1].std(axis=1)):.4f}")

    final_X = np.concatenate(all_X, axis=0)
    final_y = np.concatenate(all_y, axis=0)
    final_subjects = np.concatenate(all_subjects, axis=0)
    final_starts = np.concatenate(all_starts, axis=0)

    os.makedirs("data", exist_ok=True)
    np.save("data/processed_X.npy", final_X)
    np.save("data/processed_y.npy", final_y)
    np.save("data/processed_subjects.npy", final_subjects)
    np.save("data/processed_starts.npy", final_starts)

    print(f"\nSaved processed dataset: X={final_X.shape}, y={final_y.shape}, counts={np.bincount(final_y).tolist()}")


if __name__ == "__main__":
    main()
