import numpy as np
import cirq
from fermison_hardware_compiler import FibonacciHardwareCompiler


class CirqFermisonQuditChannel(cirq.Gate):
    def __init__(self, compiler: FibonacciHardwareCompiler, include_noise=True):
        super().__init__()
        self.comp = compiler
        self.include_noise = include_noise
        self._kraus_ops = self._compute_5d_kraus()

    def _qid_shape_(self):
        return (5,)

    def _compute_5d_kraus(self):
        d = 5
        choi = np.zeros((d * d, d * d), dtype=complex)
        for i in range(d):
            for j in range(d):
                e_ij = np.zeros((d, d), dtype=complex)
                e_ij[i, j] = 1.0
                _, traj = self.comp.simulate_hardware_evolution(
                    e_ij, include_hardware_noise=self.include_noise
                )
                choi += np.kron(e_ij, traj[-1])

        eigvals, eigvecs = np.linalg.eigh(choi)
        kraus = []
        for val, vec in zip(eigvals, eigvecs.T):
            if val > 1e-10:
                kraus.append(np.sqrt(val) * vec.reshape((d, d), order="F"))
        return kraus

    def _kraus_(self):
        return self._kraus_ops

    def _circuit_diagram_info_(self, args):
        return "FibQEC(5D)"


if __name__ == "__main__":
    compiler = FibonacciHardwareCompiler(duration_ns=200.0, dt_ns=1.0)
    qudit = cirq.LineQid(0, dimension=5)
    fib_gate = CirqFermisonQuditChannel(compiler, include_noise=True)

    circuit = cirq.Circuit(fib_gate.on(qudit))
    print(circuit)

    psi_0 = np.zeros(5, dtype=complex)
    psi_0[1] = 1.0 / np.sqrt(2.0)
    psi_0[3] = 1.0 / np.sqrt(2.0)

    sim = cirq.DensityMatrixSimulator()
    result = sim.simulate(circuit, initial_state=psi_0)
    print(np.diag(result.final_density_matrix).real)
