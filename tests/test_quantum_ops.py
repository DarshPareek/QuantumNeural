"""Unit tests for QuTiP quantum state, gate, and measurement primitives."""

import numpy as np
import qutip

from quantumneural.quantum_ops import (
    KET_0,
    KET_1,
    cnot_reversal_gate,
    complex_to_state,
    input_to_qubit_state,
    measure_firing_probability,
    qubit_state,
    rotation_gate,
    state_to_complex,
)


def test_basis_states_and_probabilities() -> None:
    assert np.isclose(measure_firing_probability(KET_0), 0.0)
    assert np.isclose(measure_firing_probability(KET_1), 1.0)


def test_rotation_gate_unitarity_and_composition() -> None:
    t1, t2 = 0.37, 0.89
    u1 = rotation_gate(t1)
    u2 = rotation_gate(t2)
    u12 = rotation_gate(t1 + t2)

    assert u1.isunitary
    assert np.allclose((u1 * u2).full(), u12.full(), atol=1e-12)


def test_state_complex_roundtrip() -> None:
    theta = 0.65
    ket = qubit_state(theta)
    z = state_to_complex(ket)
    assert np.isclose(z, np.exp(1j * theta), atol=1e-12)

    ket_back = complex_to_state(z)
    assert np.isclose(qutip.fidelity(ket, ket_back), 1.0, atol=1e-12)
    assert np.isclose(measure_firing_probability(ket), np.sin(theta) ** 2, atol=1e-12)


def test_cnot_reversal_gate() -> None:
    theta = 0.42
    # gamma = 0 preserves firing probability sin^2(theta)
    ket_no_flip = cnot_reversal_gate(0, theta) * KET_0
    assert np.isclose(measure_firing_probability(ket_no_flip), np.sin(theta) ** 2, atol=1e-12)

    # gamma = 1 reverses firing probability to cos^2(theta) = 1 - sin^2(theta)
    ket_flip = cnot_reversal_gate(1, theta) * KET_0
    assert np.isclose(measure_firing_probability(ket_flip), np.cos(theta) ** 2, atol=1e-12)


def test_input_encoding() -> None:
    assert np.isclose(measure_firing_probability(input_to_qubit_state(0.0)), 0.0, atol=1e-12)
    assert np.isclose(measure_firing_probability(input_to_qubit_state(1.0)), 1.0, atol=1e-12)
    assert np.isclose(measure_firing_probability(input_to_qubit_state(0.5)), 0.5, atol=1e-12)
