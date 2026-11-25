# QuantumNeural — Qubit Neural Network (QBP) in Python & QuTiP

A Python implementation of the **Qubit-Inspired Neural Network** with **Quantum Back Propagation (QBP)**, built using **QuTiP** for quantum state, gate, and measurement primitives alongside a vectorized NumPy engine for fast training.

## Reference Papers

This implementation follows the mathematical model, network architecture, learning rule, and benchmark tasks from:

1. **N. Matsui, N. Kouda, and H. Nishimura**, *"Neural Network Based on QBP and Its Performance"*, IEEE-INNS-ENNS International Joint Conference on Neural Networks (IJCNN), Vol. 3, pp. 247–252, 2000.
2. **K. Mori, T. Isokawa, N. Kouda, N. Matsui, and H. Nishimura**, *"Qubit Inspired Neural Network towards Its Practical Applications"*, International Joint Conference on Neural Networks (IJCNN), pp. 224–229, 2006.

---

## How It Works

### 1. Qubit State & Quantum Gate Representation
Each neuron state is modeled as a coherent superposition of the non-firing state $|0\rangle$ and firing state $|1\rangle$:

$$|\phi\rangle = \alpha |0\rangle + \beta |1\rangle, \qquad |\alpha|^2 + |\beta|^2 = 1$$

Using the complex-valued phase representation $f(\theta) = e^{i\theta} = \cos\theta + i\sin\theta$:
- **Single-qubit rotation gate**: $U_\theta = \exp(i\theta \sigma_x)$ maps $|0\rangle \mapsto \cos\theta |0\rangle + i\sin\theta |1\rangle$, satisfying $f(\theta_1 + \theta_2) = f(\theta_1)\cdot f(\theta_2)$.
- **Controlled-NOT reversal gate**: $f\left(\frac{\pi}{2}\gamma - \theta\right)$ flips the $|1\rangle$ firing probability from $\sin^2\theta$ to $\cos^2\theta$ when $\gamma = 1$, and preserves it when $\gamma = 0$.

In `quantumneural.quantum_ops`, these are implemented directly with QuTiP (`qutip.basis`, `qutip.sigmax`, `.expm()`, `qutip.ket2dm`, and `qutip.expect`).

### 2. Three-Layered Qubit Neuron Network
- **Input Layer**: Normalized inputs $\text{input}_l \in [0, 1]$ are encoded into qubit phases $x_l^I = \frac{\pi}{2} \cdot \text{input}_l$ and states $z_l^I = f(x_l^I)$.
- **Hidden & Output Layers**: Each neuron $k$ aggregates rotated incoming states and subtracts its threshold phase $\lambda_k$, then applies a sigmoid-modulated reversal parameter $\delta_k$:
  $$u_k = \sum_{l=1}^{L} f(\theta_{l,k}) \cdot z_l^{\text{prev}} - f(\lambda_k)$$
  $$y_k = \frac{\pi}{2} \cdot g(\delta_k) - \arg(u_k), \qquad z_k = f(y_k)$$
  where $g(\delta) = \frac{1}{1 + e^{-\delta}}$.
- **Measurement**: Network output is the probability of observing $|1\rangle$ on each output qubit:
  $$\text{output}_n = |\text{Im}(z_n^O)|^2 = \langle z_n^O | 1 \rangle \langle 1 | z_n^O \rangle = \sin^2(y_n^O)$$

### 3. Quantum Back Propagation (QBP)
Given the squared error $E_p = \frac{1}{2}\sum_n (t_n^p - \text{output}_n^p)^2$, parameters $(\theta, \lambda, \delta)$ are updated via steepest descent:

$$\theta^{\text{new}} = \theta^{\text{old}} - \eta \frac{\partial E_p}{\partial \theta^{\text{old}}}, \quad \lambda^{\text{new}} = \lambda^{\text{old}} - \eta \frac{\partial E_p}{\partial \lambda^{\text{old}}}, \quad \delta^{\text{new}} = \delta^{\text{old}} - \eta \frac{\partial E_p}{\partial \delta^{\text{old}}}$$

Analytical gradients are computed by differentiating $\text{output}_n = \sin^2(y_n^O)$ and $\arg(u_k) = \operatorname{atan2}(\operatorname{Im}(u_k), \operatorname{Re}(u_k))$ through the network layers, and verified against finite-difference gradients in the test suite.

---

## Tech Stack

| Component | Technology | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.12+ | Core implementation |
| **Quantum Library** | QuTiP (`qutip >= 5.3.1`) | Qubit kets (`basis`), Pauli/rotation operators (`sigmax`, `expm`), CNOT reversal, and `expect` measurement |
| **Numerical Computing** | NumPy (`>= 2.5.5`), SciPy (`>= 1.18.1`) | Vectorized complex-amplitude forward pass and analytical QBP gradients |
| **ML Datasets** | scikit-learn (`>= 1.9.1`) | Iris dataset loading for classification benchmark |
| **Visualization / Imaging** | Matplotlib, Pillow | Available for plotting and image processing workflows |
| **Package & Env Manager** | `uv` (`uv_build`) | Dependency management and CLI packaging |
| **Testing** | `pytest >= 9.2.0` | Unit, QuTiP-equivalence, finite-difference gradient, and benchmark tests |

---

## Project Structure

```text
QuantumNeural/
├── pyproject.toml
├── README.md
├── src/
│   └── quantumneural/
│       ├── __init__.py       # Public exports & CLI entrypoint
│       ├── quantum_ops.py    # QuTiP qubit states, gates, and |1><1| measurement
│       ├── network.py        # QubitNeuralNetwork (QBP) & ClassicalBPNetwork (CBP)
│       └── benchmarks.py     # Paper benchmarks (Parity, Function ID, Iris, Night Vision)
└── tests/
    ├── test_quantum_ops.py   # QuTiP gate unitarity, composition, CNOT, and measurement tests
    └── test_qnn.py           # Parameter counts, QuTiP equivalence, gradient checks, learning tests
```

---

## Setup & Usage

### Install dependencies
```bash
uv sync
```

### Run tests
```bash
uv run pytest -v
```

### Run paper benchmarks
```bash
uv run quantumneural --benchmark all
```
Available `--benchmark` options: `all`, `parity`, `function`, `iris`, `nightvision`.

### Python API example
```python
import numpy as np
from quantumneural import QubitNeuralNetwork

# 4-5-1 Qubit Neural Network (37 parameters)
qnn = QubitNeuralNetwork(4, 5, 1, seed=42)

# Verify QuTiP state/gate forward pass matches vectorized forward pass
x = np.array([0.0, 1.0, 0.0, 1.0])
out_vec = qnn.forward(x, use_qutip=False)
out_qutip = qnn.forward(x, use_qutip=True)
assert np.allclose(out_vec, out_qutip, atol=1e-12)
```

---

## Observed Benchmark Results

Running `uv run quantumneural --benchmark all`:

- **QuTiP vs. Vectorized Forward Max Difference**: `0.00e+00`
- **4-Bit Parity Check (`4-5-1` QBP: 37 params vs. `4-6-1` CBP: 37 params)**:
  - QBP: converged in `701` epochs, `final_error = 0.00999`, `accuracy = 1.0` (100%)
  - CBP: did not converge in `1500` epochs, `final_error = 2.000337`, `accuracy = 0.5`
- **Function Identification ($p(x) = \frac{e^{-x}\sin(5x) + 0.6}{1.4}$)**:
  - QBP (`1-14-1`, 58 params): `final_error = 0.252361`, `nce = 0.325696`
  - CBP (`1-20-1`, 61 params): `final_error = 0.22796`, `nce = 0.237498`
- **Iris Data Classification (`4-5-3` QBP: 51 params vs. `4-6-3` CBP: 51 params, 80/20 split)**:
  - QBP: `test_accuracy = 0.9667`, `ncr = 0.9495`
  - CBP: `test_accuracy = 0.9667`, `ncr = 0.9693`
- **Night Vision Enhancement (`9-5-1` QBP: 62 params vs. `9-6-1` CBP: 67 params, synthetic 32x24 scene)**:
  - QBP: `mse = 0.000935`, `psnr_db = 30.29`
  - CBP: `mse = 0.000346`, `psnr_db = 34.61`
