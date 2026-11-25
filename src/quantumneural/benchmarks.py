"""Benchmarks reproducing experiments from both Qubit Neural Network papers.

1. 4-Bit Parity Check (Matsui et al., 2000)
2. Arbitrary Function Identification: p(x) = (exp(-x)*sin(5x) + 0.6)/1.4 (Matsui et al., 2000)
3. Iris Data Classification (Mori et al., 2006)
4. Night Vision Image Enhancement (Mori et al., 2006)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.datasets import load_iris

from .network import ClassicalBPNetwork, QubitNeuralNetwork


@dataclass
class BenchmarkResult:
    name: str
    qbp_params: int
    cbp_params: int
    qbp_metrics: dict[str, float | bool | int]
    cbp_metrics: dict[str, float | bool | int]


def run_parity_4bit(
    *,
    epochs: int = 1500,
    qbp_lr: float = 0.4,
    cbp_lr: float = 0.7,
    tol: float = 0.01,
    seed: int = 42,
) -> BenchmarkResult:
    """4-bit parity check: QBP (4-5-1: 37 params) vs CBP (4-6-1: 37 params)."""
    X = np.array([[(i >> b) & 1 for b in range(4)] for i in range(16)], dtype=np.float64)
    y = (np.sum(X, axis=1) % 2).astype(np.float64)[:, np.newaxis]

    qbp = QubitNeuralNetwork(4, 5, 1, seed=seed)
    cbp = ClassicalBPNetwork(4, 6, 1, seed=seed)

    q_hist = qbp.fit(X, y, epochs=epochs, lr=qbp_lr, tol=tol, seed=seed, classification=True)
    c_hist = cbp.fit(X, y, epochs=epochs, lr=cbp_lr, tol=tol, seed=seed, classification=True)

    q_acc = float(np.mean(qbp.predict_classes(X) == y.ravel().astype(int)))
    c_acc = float(np.mean((cbp.predict(X).ravel() >= 0.5).astype(int) == y.ravel().astype(int)))

    return BenchmarkResult(
        name="4-Bit Parity Check",
        qbp_params=qbp.num_parameters,
        cbp_params=cbp.num_parameters,
        qbp_metrics={
            "converged": q_hist.converged,
            "epochs": q_hist.epochs_run,
            "final_error": round(q_hist.total_squared_error[-1], 6),
            "accuracy": round(q_acc, 4),
        },
        cbp_metrics={
            "converged": c_hist.converged,
            "epochs": c_hist.epochs_run,
            "final_error": round(c_hist.total_squared_error[-1], 6),
            "accuracy": round(c_acc, 4),
        },
    )


def run_function_identification(
    *,
    n_points: int = 18,
    epochs: int = 1500,
    qbp_lr: float = 0.4,
    cbp_lr: float = 0.4,
    tol: float = 0.001,
    seed: int = 42,
) -> BenchmarkResult:
    """Arbitrary function identification p(x) = (exp(-x)sin(5x) + 0.6)/1.4 on [0, 4]."""
    x_raw = np.linspace(0.0, 4.0, n_points)
    y_true = (np.exp(-x_raw) * np.sin(5.0 * x_raw) + 0.6) / 1.4
    x_norm = (x_raw / 4.0)[:, np.newaxis]
    y_target = y_true[:, np.newaxis]

    qbp = QubitNeuralNetwork(1, 14, 1, seed=seed)
    cbp = ClassicalBPNetwork(1, 20, 1, seed=seed)

    q_hist = qbp.fit(x_norm, y_target, epochs=epochs, lr=qbp_lr, tol=tol, seed=seed)
    c_hist = cbp.fit(x_norm, y_target, epochs=epochs, lr=cbp_lr, tol=tol, seed=seed)

    return BenchmarkResult(
        name="Function Identification",
        qbp_params=qbp.num_parameters,
        cbp_params=cbp.num_parameters,
        qbp_metrics={
            "converged": q_hist.converged,
            "epochs": q_hist.epochs_run,
            "final_error": round(q_hist.total_squared_error[-1], 6),
            "nce": round(q_hist.nce, 6),
        },
        cbp_metrics={
            "converged": c_hist.converged,
            "epochs": c_hist.epochs_run,
            "final_error": round(c_hist.total_squared_error[-1], 6),
            "nce": round(c_hist.nce, 6),
        },
    )


def run_iris_classification(
    *,
    epochs: int = 500,
    qbp_lr: float = 0.1,
    cbp_lr: float = 0.5,
    seed: int = 42,
) -> BenchmarkResult:
    """Iris classification (4-5-3: 51 params QBP vs 4-6-3: 51 params CBP) with 80/20 split."""
    iris = load_iris()
    X_raw = iris.data.astype(np.float64)
    X_min = X_raw.min(axis=0, keepdims=True)
    X_max = X_raw.max(axis=0, keepdims=True)
    X = (X_raw - X_min) / (X_max - X_min)

    y_idx = iris.target
    y = np.eye(3, dtype=np.float64)[y_idx]

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    split = int(0.8 * len(X))
    train_idx, test_idx = perm[:split], perm[split:]

    qbp = QubitNeuralNetwork(4, 5, 3, seed=seed)
    cbp = ClassicalBPNetwork(4, 6, 3, seed=seed)

    q_hist = qbp.fit(
        X[train_idx],
        y[train_idx],
        epochs=epochs,
        lr=qbp_lr,
        seed=seed,
        eval_X=X[test_idx],
        eval_y=y[test_idx],
        classification=True,
    )
    c_hist = cbp.fit(
        X[train_idx],
        y[train_idx],
        epochs=epochs,
        lr=cbp_lr,
        seed=seed,
        eval_X=X[test_idx],
        eval_y=y[test_idx],
        classification=True,
    )

    q_test_acc = float(np.mean(qbp.predict_classes(X[test_idx]) == y_idx[test_idx]))
    c_test_acc = float(np.mean(np.argmax(cbp.predict(X[test_idx]), axis=1) == y_idx[test_idx]))

    return BenchmarkResult(
        name="Iris Data Classification",
        qbp_params=qbp.num_parameters,
        cbp_params=cbp.num_parameters,
        qbp_metrics={
            "epochs": q_hist.epochs_run,
            "final_error": round(q_hist.total_squared_error[-1], 4),
            "test_accuracy": round(q_test_acc, 4),
            "ncr": round(q_hist.ncr, 4),
        },
        cbp_metrics={
            "epochs": c_hist.epochs_run,
            "final_error": round(c_hist.total_squared_error[-1], 4),
            "test_accuracy": round(c_test_acc, 4),
            "ncr": round(c_hist.ncr, 4),
        },
    )


def _extract_3x3_patches(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract 3x3 neighborhood patches (9 features) and center target pixel coords."""
    h, w = img.shape
    patches = []
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            patch = img[y - 1 : y + 2, x - 1 : x + 2].ravel()
            patches.append(patch)
    return np.array(patches, dtype=np.float64), img[1:-1, 1:-1].ravel()[:, np.newaxis]


def run_night_vision_demo(
    *,
    width: int = 32,
    height: int = 24,
    epochs: int = 120,
    qbp_lr: float = 0.05,
    cbp_lr: float = 0.5,
    seed: int = 42,
) -> BenchmarkResult:
    """Night vision 9-5-1:62 QBP vs 9-6-1:67 CBP on synthetic low-light -> bright-light scene."""
    yy, xx = np.meshgrid(np.linspace(0, 1, height), np.linspace(0, 1, width), indexing="ij")
    bright = np.clip(
        0.5 + 0.35 * np.sin(3.0 * np.pi * xx) * np.cos(2.0 * np.pi * yy) + 0.15 * xx,
        0.05,
        0.95,
    )
    rng = np.random.default_rng(seed)
    dark = np.clip(0.18 * (bright**1.5) + rng.normal(0.0, 0.008, size=bright.shape), 0.0, 1.0)

    X_patches, _ = _extract_3x3_patches(dark)
    _, y_targets = _extract_3x3_patches(bright)

    qbp = QubitNeuralNetwork(9, 5, 1, seed=seed)
    cbp = ClassicalBPNetwork(9, 6, 1, seed=seed)

    q_hist = qbp.fit(X_patches, y_targets, epochs=epochs, lr=qbp_lr, seed=seed)
    c_hist = cbp.fit(X_patches, y_targets, epochs=epochs, lr=cbp_lr, seed=seed)

    q_pred = qbp.predict(X_patches)
    c_pred = cbp.predict(X_patches)

    q_mse = float(np.mean((y_targets - q_pred) ** 2))
    c_mse = float(np.mean((y_targets - c_pred) ** 2))
    q_psnr = float(10.0 * np.log10(1.0 / max(q_mse, 1e-12)))
    c_psnr = float(10.0 * np.log10(1.0 / max(c_mse, 1e-12)))

    return BenchmarkResult(
        name="Night Vision Enhancement",
        qbp_params=qbp.num_parameters,
        cbp_params=cbp.num_parameters,
        qbp_metrics={
            "epochs": q_hist.epochs_run,
            "final_error": round(q_hist.total_squared_error[-1], 4),
            "mse": round(q_mse, 6),
            "psnr_db": round(q_psnr, 2),
        },
        cbp_metrics={
            "epochs": c_hist.epochs_run,
            "final_error": round(c_hist.total_squared_error[-1], 4),
            "mse": round(c_mse, 6),
            "psnr_db": round(c_psnr, 2),
        },
    )
