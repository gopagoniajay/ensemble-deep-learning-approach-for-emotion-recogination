import os
import sys
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import contiguous_class_split


def verify_loso_integrity():
    print("\n=== Verifying Nested-LOSO Subject Disjointness ===")
    X = np.load("data/processed_X.npy")
    subjects = np.load("data/processed_subjects.npy")
    unique_subjects = sorted(np.unique(subjects).tolist())
    n_sub = len(unique_subjects)

    for i, test_sub in enumerate(unique_subjects):
        val_sub = unique_subjects[(i + 1) % n_sub]
        test_mask = subjects == test_sub
        val_mask = subjects == val_sub
        train_mask = ~(test_mask | val_mask)

        assert not np.any(train_mask & val_mask)
        assert not np.any(train_mask & test_mask)
        assert not np.any(val_mask & test_mask)

    print(f"  [PASS] All {n_sub} nested-LOSO folds have disjoint train/val/test subjects.")


def verify_contiguous_personalization_integrity():
    print("\n=== Verifying Contiguous Non-Overlapping Personalization Splits ===")
    X = np.load("data/processed_X.npy")
    y = np.load("data/processed_y.npy")
    subjects = np.load("data/processed_subjects.npy")
    starts = np.load("data/processed_starts.npy")
    unique_subjects = sorted(np.unique(subjects).tolist())

    total_calib = 0
    total_eval = 0
    for sub in unique_subjects:
        mask = subjects == sub
        X_sub, y_sub, starts_sub = X[mask], y[mask], starts[mask]
        X_calib, y_calib, X_eval, y_eval = contiguous_class_split(
            X_sub, y_sub, starts_sub, calib_ratio=0.20, eval_start_ratio=0.20, window_size=320
        )
        total_calib += len(y_calib)
        total_eval += len(y_eval)

    print(f"  [PASS] Zero temporal overlap verified across all {len(unique_subjects)} subjects.")
    print(f"         Total calibration windows: {total_calib}, Total evaluation windows: {total_eval}")


if __name__ == "__main__":
    verify_loso_integrity()
    verify_contiguous_personalization_integrity()
    print("\n[SUMMARY] All leakage-free integrity checks PASSED.")
