"""QuantumNeural: QuTiP-backed Qubit Neural Network with Quantum Back Propagation (QBP)."""

from __future__ import annotations

import argparse
import numpy as np

from .benchmarks import (
    run_function_identification,
    run_iris_classification,
    run_night_vision_demo,
    run_parity_4bit,
)
from .network import ClassicalBPNetwork, QubitNeuralNetwork, TrainingHistory
from .quantum_ops import (
    KET_0,
    KET_1,
    PROJ_1,
    cnot_reversal_gate,
    complex_to_state,
    input_to_qubit_state,
    measure_firing_probability,
    qubit_state,
    rotation_gate,
    state_to_complex,
)

__all__ = [
    "KET_0",
    "KET_1",
    "PROJ_1",
    "QubitNeuralNetwork",
    "ClassicalBPNetwork",
    "TrainingHistory",
    "rotation_gate",
    "cnot_reversal_gate",
    "qubit_state",
    "state_to_complex",
    "complex_to_state",
    "measure_firing_probability",
    "input_to_qubit_state",
    "run_parity_4bit",
    "run_function_identification",
    "run_iris_classification",
    "run_night_vision_demo",
    "main",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Qubit Neural Network (QBP) powered by QuTiP"
    )
    parser.add_argument(
        "--benchmark",
        choices=["all", "parity", "function", "iris", "nightvision"],
        default="all",
        help="Benchmark suite to execute (default: all)",
    )
    args = parser.parse_args()

    # Quick QuTiP equivalence check
    qnn = QubitNeuralNetwork(4, 5, 1, seed=0)
    sample = np.array([0.2, 0.5, 0.8, 1.0])
    diff = float(np.max(np.abs(qnn.forward(sample) - qnn.forward(sample, use_qutip=True))))
    print(f"QuTiP vs vectorized forward max diff: {diff:.2e}\n")

    runners = {
        "parity": run_parity_4bit,
        "function": run_function_identification,
        "iris": run_iris_classification,
        "nightvision": run_night_vision_demo,
    }
    selected = list(runners.keys()) if args.benchmark == "all" else [args.benchmark]
    for key in selected:
        res = runners[key]()
        print(f"=== {res.name} (QBP params={res.qbp_params}, CBP params={res.cbp_params}) ===")
        print(f"  QBP: {res.qbp_metrics}")
        print(f"  CBP: {res.cbp_metrics}\n")
