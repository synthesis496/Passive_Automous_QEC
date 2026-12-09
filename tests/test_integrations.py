import numpy as np
import cirq
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix
from fermison_hardware_compiler import FibonacciHardwareCompiler
from qutip_adapter import QuTiPFermisonAdapter
from fermison_plugin import UnifiedFermisonPlugin


def test_qutip_adapter_simulation():
    compiler = FibonacciHardwareCompiler(duration_ns=20.0, dt_ns=1.0)
    adapter = QuTiPFermisonAdapter(compiler)

    psi_0 = np.zeros((5, 1), dtype=complex)
    psi_0[1, 0] = 1.0 / np.sqrt(2.0)
    psi_0[3, 0] = 1.0 / np.sqrt(2.0)
    rho_A0 = psi_0 @ psi_0.conj().T

    t_list, traj = adapter.simulate(rho_A0, include_noise=True, one_over_f_mhz=0.2)
    rho_final = traj[-1]

    assert len(t_list) == len(traj)
    assert rho_final.shape == (5, 5)
    assert np.isclose(np.trace(rho_final), 1.0, atol=1e-4)


def test_qiskit_plugin_integration():
    plugin = UnifiedFermisonPlugin(mode="dual_rail", steps=20)
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.append(plugin.to_qiskit_instruction(), [0])

    state = DensityMatrix(qc).data
    assert state.shape == (2, 2)
    assert np.isclose(np.trace(state), 1.0, atol=1e-5)


def test_cirq_plugin_integration():
    plugin = UnifiedFermisonPlugin(mode="pulse", duration_ns=20.0, dt_ns=1.0)
    qudit = cirq.LineQid(0, dimension=5)
    circuit = cirq.Circuit(plugin.to_cirq_gate().on(qudit))

    psi_0 = np.zeros(5, dtype=complex)
    psi_0[1] = 1.0 / np.sqrt(2.0)
    psi_0[3] = 1.0 / np.sqrt(2.0)

    sim = cirq.DensityMatrixSimulator()
    result = sim.simulate(circuit, initial_state=psi_0)
    rho_final = result.final_density_matrix

    assert rho_final.shape == (5, 5)
    assert np.isclose(np.trace(rho_final), 1.0, atol=1e-4)
