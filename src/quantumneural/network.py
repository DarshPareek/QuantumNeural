"""Qubit Neural Network (QNN) with Quantum Back Propagation (QBP) and Classical BP baseline.

Implements the 3-layered feed-forward Qubit Neural Network and QBP learning rule
described in:
- Matsui, Kouda, & Nishimura (2000), IJCNN
- Mori, Isokawa, Kouda, Matsui, & Nishimura (2006), IJCNN
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from .quantum_ops import (
    input_to_qubit_state,
    measure_firing_probability,
    qubit_state,
    rotation_gate,
    state_to_complex,
)


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    """Numerically stable logistic sigmoid g(x) = 1 / (1 + exp(-x))."""
    x_arr = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x_arr)
    pos = x_arr >= 0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-x_arr[pos]))
    exp_x = np.exp(x_arr[neg])
    out[neg] = exp_x / (1.0 + exp_x)
    return float(out) if np.ndim(x) == 0 else out


@dataclass
class TrainingHistory:
    """Metrics recorded during QBP or CBP training."""

    total_squared_error: list[float] = field(default_factory=list)
    accuracy: list[float] = field(default_factory=list)
    epochs_run: int = 0
    converged: bool = False

    @property
    def nce(self) -> float:
        """Normalized Cumulative Error NCE = (1 / L) * sum_l E(l) (Eq. 17)."""
        if not self.total_squared_error:
            return 0.0
        return float(np.mean(self.total_squared_error))

    @property
    def ncr(self) -> float:
        """Normalized Cumulative Right Answer NCR = (1 / L) * sum_l R_A(l) (Eq. 19)."""
        if not self.accuracy:
            return 0.0
        return float(np.mean(self.accuracy))


class QubitNeuralNetwork:
    """Three-layered feed-forward Qubit Neural Network trained with QBP.

    Architecture: n_inputs -> n_hidden -> n_outputs.
    Parameters:
    - theta_ih: (n_inputs, n_hidden) synaptic phase parameters (input -> hidden)
    - lambda_h: (n_hidden,) threshold phase parameters (hidden)
    - delta_h:  (n_hidden,) reversal parameters (hidden)
    - theta_ho: (n_hidden, n_outputs) synaptic phase parameters (hidden -> output)
    - lambda_o: (n_outputs,) threshold phase parameters (output)
    - delta_o:  (n_outputs,) reversal parameters (output)

    Total parameters = n_inputs*n_hidden + n_hidden*n_outputs + 2*(n_hidden + n_outputs).
    For example: 4-5-1 -> 37, 4-5-3 -> 51, 9-5-1 -> 62.
    """

    def __init__(
        self,
        n_inputs: int,
        n_hidden: int,
        n_outputs: int,
        *,
        input_scale: float = np.pi / 2.0,
        seed: int | None = None,
    ) -> None:
        self.n_inputs = int(n_inputs)
        self.n_hidden = int(n_hidden)
        self.n_outputs = int(n_outputs)
        self.input_scale = float(input_scale)

        rng = np.random.default_rng(seed)
        # Initialize phase parameters in [-pi, pi] and reversal parameters near 0
        self.theta_ih = rng.uniform(-np.pi, np.pi, size=(self.n_inputs, self.n_hidden))
        self.lambda_h = rng.uniform(-np.pi, np.pi, size=(self.n_hidden,))
        self.delta_h = rng.uniform(-1.0, 1.0, size=(self.n_hidden,))

        self.theta_ho = rng.uniform(-np.pi, np.pi, size=(self.n_hidden, self.n_outputs))
        self.lambda_o = rng.uniform(-np.pi, np.pi, size=(self.n_outputs,))
        self.delta_o = rng.uniform(-1.0, 1.0, size=(self.n_outputs,))

        self._eps = 1e-12
        self._cache: dict[str, np.ndarray] = {}

    @property
    def num_parameters(self) -> int:
        """Total number of trainable scalar parameters."""
        return (
            self.theta_ih.size
            + self.lambda_h.size
            + self.delta_h.size
            + self.theta_ho.size
            + self.lambda_o.size
            + self.delta_o.size
        )

    def forward_qutip_single(self, x: np.ndarray) -> np.ndarray:
        """Execute a single-sample forward pass explicitly using QuTiP kets, gates, and expect().

        Converts inputs into QuTiP qubit states, applies single-qubit rotation gates U_theta,
        combines superpositions, applies reversal/phase activation, and measures |1><1|.
        """
        x_arr = np.asarray(x, dtype=np.float64).ravel()
        if x_arr.shape[0] != self.n_inputs:
            raise ValueError(f"Expected {self.n_inputs} inputs, got {x_arr.shape[0]}")

        # Input layer: encode classical values in [0, 1] as QuTiP qubit states
        input_kets = [input_to_qubit_state(val, self.input_scale) for val in x_arr]

        # Hidden layer
        hidden_kets = []
        for h in range(self.n_hidden):
            u_h = 0.0 + 0.0j
            for l in range(self.n_inputs):
                rotated_ket = rotation_gate(self.theta_ih[l, h]) * input_kets[l]
                u_h += state_to_complex(rotated_ket)
            u_h -= state_to_complex(qubit_state(self.lambda_h[h]))

            y_h = (np.pi / 2.0) * float(_sigmoid(self.delta_h[h])) - float(np.angle(u_h))
            hidden_kets.append(qubit_state(y_h))

        # Output layer
        outputs = np.empty(self.n_outputs, dtype=np.float64)
        for o in range(self.n_outputs):
            u_o = 0.0 + 0.0j
            for h in range(self.n_hidden):
                rotated_ket = rotation_gate(self.theta_ho[h, o]) * hidden_kets[h]
                u_o += state_to_complex(rotated_ket)
            u_o -= state_to_complex(qubit_state(self.lambda_o[o]))

            y_o = (np.pi / 2.0) * float(_sigmoid(self.delta_o[o])) - float(np.angle(u_o))
            z_o_ket = qubit_state(y_o)
            outputs[o] = measure_firing_probability(z_o_ket)

        return outputs

    def forward(self, X: np.ndarray, *, use_qutip: bool = False) -> np.ndarray:
        """Compute network outputs for a 1D sample or 2D batch (n_samples, n_inputs)."""
        X_arr = np.asarray(X, dtype=np.float64)
        single = X_arr.ndim == 1
        if single:
            X_arr = X_arr[np.newaxis, :]

        if use_qutip:
            preds = np.vstack([self.forward_qutip_single(row) for row in X_arr])
            return preds[0] if single else preds

        # Input layer phases: (B, n_inputs)
        y_i = self.input_scale * X_arr

        # Hidden layer: u_h = sum_l exp(i*(theta_lh + y_l^I)) - exp(i*lambda_h)
        phi_ih = y_i[:, :, np.newaxis] + self.theta_ih[np.newaxis, :, :]  # (B, I, H)
        u_h = np.sum(np.exp(1j * phi_ih), axis=1) - np.exp(1j * self.lambda_h)[np.newaxis, :]
        g_dh = _sigmoid(self.delta_h)
        y_h = (np.pi / 2.0) * g_dh[np.newaxis, :] - np.angle(u_h)  # (B, H)

        # Output layer: u_o = sum_h exp(i*(theta_ho + y_h^H)) - exp(i*lambda_o)
        phi_ho = y_h[:, :, np.newaxis] + self.theta_ho[np.newaxis, :, :]  # (B, H, O)
        u_o = np.sum(np.exp(1j * phi_ho), axis=1) - np.exp(1j * self.lambda_o)[np.newaxis, :]
        g_do = _sigmoid(self.delta_o)
        y_o = (np.pi / 2.0) * g_do[np.newaxis, :] - np.angle(u_o)  # (B, O)

        outputs = np.sin(y_o) ** 2

        self._cache = {
            "y_i": y_i,
            "phi_ih": phi_ih,
            "u_h": u_h,
            "g_dh": g_dh,
            "y_h": y_h,
            "phi_ho": phi_ho,
            "u_o": u_o,
            "g_do": g_do,
            "y_o": y_o,
            "outputs": outputs,
        }
        return outputs[0] if single else outputs

    def compute_gradients(self, target: np.ndarray) -> dict[str, np.ndarray]:
        """Compute exact analytical QBP gradients dE/d(params) for the last forward() call."""
        t = np.asarray(target, dtype=np.float64)
        if t.ndim == 1:
            t = t[np.newaxis, :]

        outputs = self._cache["outputs"]
        y_o = self._cache["y_o"]
        u_o = self._cache["u_o"]
        phi_ho = self._cache["phi_ho"]
        g_do = self._cache["g_do"]

        u_h = self._cache["u_h"]
        phi_ih = self._cache["phi_ih"]
        g_dh = self._cache["g_dh"]

        # dE / dy_o = (output - t) * sin(2 * y_o)
        delta_y_o = (outputs - t) * np.sin(2.0 * y_o)  # (B, O)

        # Output layer gradients
        grad_delta_o = np.sum(delta_y_o, axis=0) * (np.pi / 2.0) * g_do * (1.0 - g_do)

        r_o = np.real(u_o)
        i_o = np.imag(u_o)
        mag2_o = np.maximum(r_o**2 + i_o**2, self._eps)

        # d(arg(u_o))/d(phi_ho) = (R_o cos(phi) + I_o sin(phi)) / |u_o|^2
        darg_dphi_ho = (
            r_o[:, np.newaxis, :] * np.cos(phi_ho) + i_o[:, np.newaxis, :] * np.sin(phi_ho)
        ) / mag2_o[:, np.newaxis, :]

        grad_theta_ho = -np.sum(delta_y_o[:, np.newaxis, :] * darg_dphi_ho, axis=0)

        darg_dlam_o = -(
            r_o * np.cos(self.lambda_o)[np.newaxis, :] + i_o * np.sin(self.lambda_o)[np.newaxis, :]
        ) / mag2_o
        grad_lambda_o = -np.sum(delta_y_o * darg_dlam_o, axis=0)

        # Backpropagate to hidden layer phases y_h: (B, H)
        delta_y_h = -np.sum(delta_y_o[:, np.newaxis, :] * darg_dphi_ho, axis=2)

        # Hidden layer gradients
        grad_delta_h = np.sum(delta_y_h, axis=0) * (np.pi / 2.0) * g_dh * (1.0 - g_dh)

        r_h = np.real(u_h)
        i_h = np.imag(u_h)
        mag2_h = np.maximum(r_h**2 + i_h**2, self._eps)

        darg_dphi_ih = (
            r_h[:, np.newaxis, :] * np.cos(phi_ih) + i_h[:, np.newaxis, :] * np.sin(phi_ih)
        ) / mag2_h[:, np.newaxis, :]

        grad_theta_ih = -np.sum(delta_y_h[:, np.newaxis, :] * darg_dphi_ih, axis=0)

        darg_dlam_h = -(
            r_h * np.cos(self.lambda_h)[np.newaxis, :] + i_h * np.sin(self.lambda_h)[np.newaxis, :]
        ) / mag2_h
        grad_lambda_h = -np.sum(delta_y_h * darg_dlam_h, axis=0)

        return {
            "theta_ih": grad_theta_ih,
            "lambda_h": grad_lambda_h,
            "delta_h": grad_delta_h,
            "theta_ho": grad_theta_ho,
            "lambda_o": grad_lambda_o,
            "delta_o": grad_delta_o,
        }

    def step(self, grads: dict[str, np.ndarray], lr: float) -> None:
        """Apply steepest-descent QBP parameter update (Eqs. 13-15)."""
        self.theta_ih -= lr * grads["theta_ih"]
        self.lambda_h -= lr * grads["lambda_h"]
        self.delta_h -= lr * grads["delta_h"]
        self.theta_ho -= lr * grads["theta_ho"]
        self.lambda_o -= lr * grads["lambda_o"]
        self.delta_o -= lr * grads["delta_o"]

    @staticmethod
    def squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute total squared error E = 0.5 * sum((t - output)^2) (Eqs. 16, 18)."""
        return float(0.5 * np.sum((y_true - y_pred) ** 2))

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        epochs: int = 1000,
        lr: float = 0.4,
        tol: float | None = None,
        online: bool = True,
        shuffle: bool = True,
        seed: int | None = None,
        eval_X: np.ndarray | None = None,
        eval_y: np.ndarray | None = None,
        classification: bool = False,
    ) -> TrainingHistory:
        """Train the Qubit Neural Network using Quantum Back Propagation (QBP).

        Args:
            X: Training inputs of shape (n_samples, n_inputs) in [0, 1].
            y: Training targets of shape (n_samples, n_outputs) in [0, 1].
            epochs: Maximum number of learning iterations (L_upper).
            lr: Learning rate eta.
            tol: Optional convergence threshold E_lower on total squared error.
            online: If True, update weights per pattern (as in Eqs. 13-16); else full-batch.
            shuffle: Shuffle pattern order each epoch when online=True.
            seed: Optional RNG seed for shuffling.
            eval_X: Optional test inputs for per-epoch accuracy tracking R_A(l).
            eval_y: Optional test targets for per-epoch accuracy tracking R_A(l).
            classification: Whether to record classification accuracy R_A(l).
        """
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if y_arr.ndim == 1:
            y_arr = y_arr[:, np.newaxis]

        n_samples = X_arr.shape[0]
        rng = np.random.default_rng(seed)
        history = TrainingHistory()

        for epoch in range(1, epochs + 1):
            if online:
                indices = rng.permutation(n_samples) if shuffle else np.arange(n_samples)
                for idx in indices:
                    self.forward(X_arr[idx : idx + 1])
                    grads = self.compute_gradients(y_arr[idx : idx + 1])
                    self.step(grads, lr)
            else:
                self.forward(X_arr)
                grads = self.compute_gradients(y_arr)
                self.step(grads, lr)

            preds = self.forward(X_arr)
            err = self.squared_error(y_arr, preds)
            history.total_squared_error.append(err)
            history.epochs_run = epoch

            if classification:
                tx = X_arr if eval_X is None else np.asarray(eval_X, dtype=np.float64)
                ty = y_arr if eval_y is None else np.asarray(eval_y, dtype=np.float64)
                if ty.ndim == 1:
                    ty = ty[:, np.newaxis]
                tpreds = self.forward(tx)
                if self.n_outputs == 1:
                    acc = float(np.mean((tpreds >= 0.5).astype(int) == (ty >= 0.5).astype(int)))
                else:
                    acc = float(np.mean(np.argmax(tpreds, axis=1) == np.argmax(ty, axis=1)))
                history.accuracy.append(acc)

            if tol is not None and err < tol:
                history.converged = True
                break

        return history

    def predict(self, X: np.ndarray, *, use_qutip: bool = False) -> np.ndarray:
        """Predict continuous firing probabilities in [0, 1]."""
        return self.forward(X, use_qutip=use_qutip)

    def predict_classes(self, X: np.ndarray, *, use_qutip: bool = False) -> np.ndarray:
        """Predict discrete class labels (argmax for multi-output, threshold 0.5 for 1-output)."""
        preds = self.forward(X, use_qutip=use_qutip)
        if preds.ndim == 1:
            return (preds >= 0.5).astype(int) if self.n_outputs == 1 else int(np.argmax(preds))
        if self.n_outputs == 1:
            return (preds[:, 0] >= 0.5).astype(int)
        return np.argmax(preds, axis=1)


class ClassicalBPNetwork:
    """Conventional 3-layer sigmoid MLP with Backpropagation (CBP) for baseline comparison."""

    def __init__(
        self,
        n_inputs: int,
        n_hidden: int,
        n_outputs: int,
        *,
        seed: int | None = None,
    ) -> None:
        self.n_inputs = int(n_inputs)
        self.n_hidden = int(n_hidden)
        self.n_outputs = int(n_outputs)

        rng = np.random.default_rng(seed)
        self.w_ih = rng.uniform(-1.0, 1.0, size=(self.n_inputs, self.n_hidden))
        self.b_h = rng.uniform(-1.0, 1.0, size=(self.n_hidden,))
        self.w_ho = rng.uniform(-1.0, 1.0, size=(self.n_hidden, self.n_outputs))
        self.b_o = rng.uniform(-1.0, 1.0, size=(self.n_outputs,))

    @property
    def num_parameters(self) -> int:
        return self.w_ih.size + self.b_h.size + self.w_ho.size + self.b_o.size

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X_arr = np.asarray(X, dtype=np.float64)
        h = _sigmoid(X_arr @ self.w_ih + self.b_h)
        o = _sigmoid(h @ self.w_ho + self.b_o)
        return h, o

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        epochs: int = 1000,
        lr: float = 0.5,
        tol: float | None = None,
        shuffle: bool = True,
        seed: int | None = None,
        eval_X: np.ndarray | None = None,
        eval_y: np.ndarray | None = None,
        classification: bool = False,
    ) -> TrainingHistory:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if y_arr.ndim == 1:
            y_arr = y_arr[:, np.newaxis]

        n_samples = X_arr.shape[0]
        rng = np.random.default_rng(seed)
        history = TrainingHistory()

        for epoch in range(1, epochs + 1):
            indices = rng.permutation(n_samples) if shuffle else np.arange(n_samples)
            for idx in indices:
                xi = X_arr[idx : idx + 1]
                yi = y_arr[idx : idx + 1]
                h, o = self.forward(xi)

                delta_o = (o - yi) * o * (1.0 - o)
                delta_h = (delta_o @ self.w_ho.T) * h * (1.0 - h)

                self.w_ho -= lr * (h.T @ delta_o)
                self.b_o -= lr * np.sum(delta_o, axis=0)
                self.w_ih -= lr * (xi.T @ delta_h)
                self.b_h -= lr * np.sum(delta_h, axis=0)

            _, preds = self.forward(X_arr)
            err = float(0.5 * np.sum((y_arr - preds) ** 2))
            history.total_squared_error.append(err)
            history.epochs_run = epoch

            if classification:
                tx = X_arr if eval_X is None else np.asarray(eval_X, dtype=np.float64)
                ty = y_arr if eval_y is None else np.asarray(eval_y, dtype=np.float64)
                if ty.ndim == 1:
                    ty = ty[:, np.newaxis]
                _, tpreds = self.forward(tx)
                if self.n_outputs == 1:
                    acc = float(np.mean((tpreds >= 0.5).astype(int) == (ty >= 0.5).astype(int)))
                else:
                    acc = float(np.mean(np.argmax(tpreds, axis=1) == np.argmax(ty, axis=1)))
                history.accuracy.append(acc)

            if tol is not None and err < tol:
                history.converged = True
                break

        return history

    def predict(self, X: np.ndarray) -> np.ndarray:
        _, o = self.forward(X)
        return o
