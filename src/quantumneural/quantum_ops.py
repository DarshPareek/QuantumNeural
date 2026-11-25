"""QuTiP-backed quantum state, gate, and measurement primitives for Qubit Neural Networks.

Implements the complex-valued qubit neuron representation from:
- Matsui, Kouda, & Nishimura (2000), "Neural Network Based on QBP and Its Performance"
- Mori, Isokawa, Kouda, Matsui, & Nishimura (2006), "Qubit Inspired Neural Network
  towards Its Practical Applications"
"""

from __future__ import annotations

import numpy as np
import qutip

# Computational basis states |0> (non-firing) and |1> (firing)
KET_0: qutip.Qobj = qutip.basis(2, 0)
KET_1: qutip.Qobj = qutip.basis(2, 1)

# Measurement projector onto firing state |1><1|
PROJ_1: qutip.Qobj = qutip.ket2dm(KET_1)

# Pauli-X operator for generating rotation U(theta) = exp(i * theta * sigma_x)
_SIGMA_X: qutip.Qobj = qutip.sigmax()


def rotation_gate(theta: float) -> qutip.Qobj:
    """Construct the single-qubit rotation gate U_theta = exp(i * theta * sigma_x).

    Applying U_theta to |0> yields cos(theta)|0> + i*sin(theta)|1>, which maps
    directly to the complex representation f(theta) = exp(i * theta) = cos(theta) + i*sin(theta).
    Satisfies the composition law U(theta_1) * U(theta_2) = U(theta_1 + theta_2).
    """
    return (1j * float(theta) * _SIGMA_X).expm()


def cnot_reversal_gate(gamma: int | float, theta: float) -> qutip.Qobj:
    """Construct the controlled-NOT reversal operation f((pi/2)*gamma - theta).

    When gamma == 1, performs reversal rotation: sin(theta)|0> + i*cos(theta)|1>,
    inverting the firing probability from sin^2(theta) to cos^2(theta) = 1 - sin^2(theta).
    When gamma == 0, yields cos(theta)|0> - i*sin(theta)|1> with invariant firing probability.
    """
    angle = (np.pi / 2.0) * float(gamma) - float(theta)
    return rotation_gate(angle)


def qubit_state(theta: float) -> qutip.Qobj:
    """Prepare a single-qubit superposition state |psi(theta)> = U_theta |0>."""
    return rotation_gate(theta) * KET_0


def state_to_complex(state: qutip.Qobj) -> complex:
    """Convert a QuTiP qubit ket alpha|0> + beta|1> to complex amplitude alpha + beta.

    For |psi(theta)> = cos(theta)|0> + i*sin(theta)|1>, this returns
    cos(theta) + i*sin(theta) = exp(i * theta).
    """
    data = state.full().ravel()
    alpha = complex(data[0])
    beta = complex(data[1])
    return alpha + beta


def complex_to_state(z: complex) -> qutip.Qobj:
    """Convert a complex number z = r * exp(i * phi) to a normalized QuTiP qubit ket."""
    phase = float(np.angle(z))
    return qubit_state(phase)


def measure_firing_probability(state: qutip.Qobj) -> float:
    """Measure probability of observing |1> via <psi|1><1|psi> using qutip.expect."""
    prob = float(np.real(qutip.expect(PROJ_1, state)))
    return float(np.clip(prob, 0.0, 1.0))


def input_to_qubit_state(value: float, input_scale: float = np.pi / 2.0) -> qutip.Qobj:
    """Encode a normalized classical input in [0, 1] into a QuTiP qubit state.

    By default uses phase x^I = (pi / 2) * input (Eq. 10 of Mori et al., 2006),
    mapping 0 -> |0> (prob 0) and 1 -> |1> (prob 1).
    """
    phase = float(input_scale) * float(value)
    return qubit_state(phase)
