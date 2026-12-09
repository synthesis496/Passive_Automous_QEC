import numpy as np
from fermison_architecture import FermisonArchitecture
from fermison_dual_rail import FermisonDualRail
from fermison_hardware_compiler import FibonacciHardwareCompiler


class UnifiedFermisonPlugin:
    def __init__(self, mode="dual_rail", include_noise=True, **kwargs):
        self.mode = mode
        self.include_noise = include_noise
        self.d = 5

        if mode == "single":
            self.model = FermisonArchitecture(**kwargs)
        elif mode == "dual_rail":
            self.model = FermisonDualRail(**kwargs)
        elif mode == "pulse":
            self.model = FibonacciHardwareCompiler(**kwargs)
        else:
            raise ValueError("Mode must be 'single', 'dual_rail', or 'pulse'")

    def _evolve_5d_state(self, rho_5d_in):
        if self.mode == "single":
            traj = self.model.engine.evolve_trajectory(rho_5d_in, self.model.steps)
            return traj[-1]
        elif self.mode == "dual_rail":
            traj, _ = self.model.evolve_interface(rho_5d_in, with_noise=self.include_noise)
            return traj[-1]
        elif self.mode == "pulse":
            _, traj = self.model.simulate_hardware_evolution(
                rho_5d_in, include_hardware_noise=self.include_noise
            )
            return traj[-1]

    def _encode_2d_to_5d(self, rho_2d):
        rho_5d = np.zeros((5, 5), dtype=complex)
        rho_5d[1, 1] = rho_2d[0, 0]
        rho_5d[1, 3] = rho_2d[0, 1]
        rho_5d[3, 1] = rho_2d[1, 0]
        rho_5d[3, 3] = rho_2d[1, 1]
        return rho_5d

    def _decode_5d_to_2d(self, rho_5d):
        rho_2d = np.array([
            [rho_5d[1, 1], rho_5d[1, 3]],
            [rho_5d[3, 1], rho_5d[3, 3]]
        ], dtype=complex)
        trace = np.trace(rho_2d)
        if np.abs(trace) > 1e-12:
            return rho_2d / trace
        return np.eye(2, dtype=complex) * 0.5

    def compute_kraus_operators(self, dim):
        choi = np.zeros((dim * dim, dim * dim), dtype=complex)
        for i in range(dim):
            for j in range(dim):
                e_ij = np.zeros((dim, dim), dtype=complex)
                e_ij[i, j] = 1.0
                if dim == 2:
                    rho_5d_in = self._encode_2d_to_5d(e_ij)
                    rho_5d_out = self._evolve_5d_state(rho_5d_in)
                    rho_out = self._decode_5d_to_2d(rho_5d_out)
                else:
                    rho_out = self._evolve_5d_state(e_ij)
                choi += np.kron(e_ij, rho_out)

        eigvals, eigvecs = np.linalg.eigh(choi)
        kraus_ops = []
        for val, vec in zip(eigvals, eigvecs.T):
            if val > 1e-10:
                kraus_ops.append(np.sqrt(val) * vec.reshape((dim, dim), order="F"))
        return kraus_ops

    def to_qiskit_instruction(self):
        from qiskit.quantum_info import Kraus
        kraus_ops = self.compute_kraus_operators(dim=2)
        return Kraus(kraus_ops).to_instruction()

    def to_cirq_gate(self):
        import cirq
        kraus_ops = self.compute_kraus_operators(dim=5)
        mode_name = self.mode

        class CirqFermisonGate(cirq.Gate):
            def _qid_shape_(self):
                return (5,)

            def _kraus_(self):
                return kraus_ops

            def _circuit_diagram_info_(self, args):
                return f"FibQEC[{mode_name}]"

        return CirqFermisonGate()


if __name__ == "__main__":
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import DensityMatrix
    import cirq

    plugin_dual = UnifiedFermisonPlugin(mode="dual_rail", steps=400)

    qc = QuantumCircuit(1)
    qc.h(0)
    qc.append(plugin_dual.to_qiskit_instruction(), [0])
    print("Qiskit Dual-Rail Output:\n", DensityMatrix(qc).data)

    plugin_pulse = UnifiedFermisonPlugin(mode="pulse", duration_ns=150.0, dt_ns=1.0)
    qudit = cirq.LineQid(0, dimension=5)
    circuit = cirq.Circuit(plugin_pulse.to_cirq_gate().on(qudit))
    psi_0 = np.zeros(5, dtype=complex)
    psi_0[1] = 1.0 / np.sqrt(2.0)
    psi_0[3] = 1.0 / np.sqrt(2.0)
    res = cirq.DensityMatrixSimulator().simulate(circuit, initial_state=psi_0)
    print("Cirq Pulse 5D Populations:\n", np.diag(res.final_density_matrix).real)
