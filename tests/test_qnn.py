"""Unit and integration tests for QubitNeuralNetwork and QBP learning."""

import numpy as np

from quantumneural import QubitNeuralNetwork, run_iris_classification, run_parity_4bit


def test_parameter_counts_match_papers() -> None:
    assert QubitNeuralNetwork(4, 5, 1).num_parameters == 37
    assert QubitNeuralNetwork(4, 5, 3).num_parameters == 51
    assert QubitNeuralNetwork(9, 5, 1).num_parameters == 62


def test_qutip_and_vectorized_forward_equivalence() -> None:
    qnn = QubitNeuralNetwork(4, 5, 3, seed=123)
    X = np.array(
        [
            [0.0, 0.25, 0.5, 1.0],
            [0.8, 0.1, 0.4, 0.9],
        ]
    )
    vec_out = qnn.forward(X, use_qutip=False)
    qt_out = qnn.forward(X, use_qutip=True)
    assert np.allclose(vec_out, qt_out, atol=1e-12)


def test_qbp_analytical_gradients_match_finite_difference() -> None:
    qnn = QubitNeuralNetwork(3, 4, 2, seed=7)
    x = np.array([[0.2, 0.7, 0.4]])
    t = np.array([[0.8, 0.1]])

    qnn.forward(x)
    analytic = qnn.compute_gradients(t)

    eps = 1e-6
    for name in ("theta_ih", "lambda_h", "delta_h", "theta_ho", "lambda_o", "delta_o"):
        param = getattr(qnn, name)
        num_grad = np.zeros_like(param)
        it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = param[idx]

            param[idx] = orig + eps
            e_plus = qnn.squared_error(t, qnn.forward(x))

            param[idx] = orig - eps
            e_minus = qnn.squared_error(t, qnn.forward(x))

            param[idx] = orig
            num_grad[idx] = (e_plus - e_minus) / (2.0 * eps)
            it.iternext()

        assert np.allclose(analytic[name], num_grad, atol=1e-5), f"Gradient mismatch for {name}"


def test_parity_4bit_converges() -> None:
    res = run_parity_4bit(epochs=1500, qbp_lr=0.4, tol=0.01, seed=42)
    assert res.qbp_metrics["accuracy"] == 1.0
    assert res.qbp_metrics["final_error"] < 0.05


def test_iris_classification_learns() -> None:
    res = run_iris_classification(epochs=300, qbp_lr=0.1, seed=42)
    assert res.qbp_metrics["test_accuracy"] >= 0.85
