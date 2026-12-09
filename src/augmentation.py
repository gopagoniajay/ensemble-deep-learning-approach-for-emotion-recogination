import numpy as np
from scipy.interpolate import CubicSpline


def jitter(x, sigma=0.03):
    return x + np.random.normal(loc=0.0, scale=sigma, size=x.shape).astype(np.float32)


def scaling(x, sigma=0.1):
    factor = np.random.normal(loc=1.0, scale=sigma, size=(x.shape[0], 1, x.shape[2])).astype(np.float32)
    return (x * factor).astype(np.float32)


def time_warp(x, sigma=0.2, knot=4):
    """Vectorized smooth magnitude warping via CubicSpline across all samples."""
    n_samples, seq_len, n_channels = x.shape
    orig_steps = np.arange(seq_len)
    knot_points = np.linspace(0, seq_len - 1, knot + 2)
    random_warps = np.random.normal(loc=1.0, scale=sigma, size=(knot + 2, n_samples * n_channels))
    warper = CubicSpline(knot_points, random_warps, axis=0)(orig_steps)  # [seq_len, N*C]
    warper = warper.T.reshape(n_samples, n_channels, seq_len).transpose(0, 2, 1).astype(np.float32)
    return (x * warper).astype(np.float32)


def augment_data(X, y):
    X_jitter = jitter(X)
    X_scale = scaling(X)
    X_warp = time_warp(X)

    X_aug = np.concatenate((X, X_jitter, X_scale, X_warp), axis=0)
    y_aug = np.concatenate((y, y, y, y), axis=0)
    return X_aug, y_aug
