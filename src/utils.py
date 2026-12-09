import random
import numpy as np
import torch
from sklearn.preprocessing import RobustScaler


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def fit_transform_robust_scaler(X_train, *others):
    """
    Fit RobustScaler strictly on X_train across timesteps and transform
    X_train plus any validation/calibration/test arrays without leakage.
    """
    n_features = X_train.shape[2]
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train.reshape(-1, n_features)).reshape(X_train.shape).astype(np.float32)

    transformed = [X_train_scaled]
    for arr in others:
        if arr is None or len(arr) == 0:
            transformed.append(arr)
        else:
            arr_scaled = scaler.transform(arr.reshape(-1, n_features)).reshape(arr.shape).astype(np.float32)
            transformed.append(arr_scaled)
    return tuple(transformed)


def contiguous_class_split(X_sub, y_sub, starts_sub, calib_ratio=0.20, eval_start_ratio=0.20, window_size=320):
    """
    Leakage-free chronological split within each class block of a target subject.
    - Calibration takes the earliest `calib_ratio` fraction of windows per class.
    - Evaluation always starts after the `eval_start_ratio` boundary + guard gap
      (starts >= last_boundary_start + window_size), ensuring zero sample overlap
      and an identical evaluation set across calibration budget experiments (5%, 10%, 20%).
    """
    calib_idx = []
    eval_idx = []

    for cls in np.unique(y_sub):
        cls_indices = np.where(y_sub == cls)[0]
        order = np.argsort(starts_sub[cls_indices])
        cls_sorted = cls_indices[order]
        cls_starts = starts_sub[cls_sorted]

        n_cls = len(cls_sorted)
        n_calib = max(1, int(np.floor(calib_ratio * n_cls)))
        n_boundary = max(1, int(np.floor(eval_start_ratio * n_cls)))

        chosen_calib = cls_sorted[:n_calib]
        boundary_end_sample = cls_starts[n_boundary - 1] + window_size

        chosen_eval = cls_sorted[cls_starts >= boundary_end_sample]
        calib_idx.extend(chosen_calib.tolist())
        eval_idx.extend(chosen_eval.tolist())

        # Hard guarantee: zero temporal overlap between calib and eval for this class
        if len(chosen_calib) > 0 and len(chosen_eval) > 0:
            max_calib_end = int(np.max(starts_sub[chosen_calib]) + window_size)
            min_eval_start = int(np.min(starts_sub[chosen_eval]))
            assert max_calib_end <= min_eval_start, (
                f"Overlap detected for class {cls}: calib_end={max_calib_end} > eval_start={min_eval_start}"
            )

    calib_idx = np.array(calib_idx, dtype=np.int64)
    eval_idx = np.array(eval_idx, dtype=np.int64)
    return X_sub[calib_idx], y_sub[calib_idx], X_sub[eval_idx], y_sub[eval_idx]
