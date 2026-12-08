from functools import reduce
import numpy as np
import scipy.linalg as la


class _CoreEngine:
    def __init__(self, N=32, d=5, gamma=0.1, t0=0.01, beta=1.2, sigma=0.05):
        self.N = N
        self.d = d
        self.gamma = gamma
        self.t0 = t0
        self.beta = beta
        self.sigma = sigma
        self.phi = (1.0 + np.sqrt(5.0)) / 2.0
        self.psi = (1.0 - np.sqrt(5.0)) / 2.0
        self._build_operators()

    def _build_operators(self):
        d = self.d
        L = np.zeros((d, d), dtype=complex)
        L[0, 2] = np.sqrt(self.gamma)
        L[1, 3] = np.sqrt(self.gamma)
        L[0, 4] = np.sqrt(self.gamma)
        self.L_base = L
        self.L_dag = L.conj().T

        idx = np.arange(d)
        self.M = np.zeros((d, d), dtype=complex)
        self.M[idx, d - 1 - idx] = 1.0

        H_cycle = np.zeros((d, d), dtype=complex)
        H_cycle[0, 1] = self.beta
        H_cycle[1, 0] = self.beta
        self.H_eff = 0.5 * (H_cycle + self.M @ H_cycle @ self.M)

        self.L_super_base = self._build_lindblad(self.L_base)
        self.H_super = self._build_hamiltonian(self.H_eff)

    def _build_lindblad(self, L):
        d = self.d
        L_dag = L.conj().T
        t1 = np.kron(L, L.conj())
        t2 = np.kron(L_dag @ L, np.eye(d))
        t3 = np.kron(np.eye(d), (L_dag @ L).T)
        return t1 - 0.5 * (t2 + t3)

    def _build_hamiltonian(self, H):
        d = self.d
        return -1j * (np.kron(H, np.eye(d)) - np.kron(np.eye(d), H.T))

    def fibonacci(self, n):
        idx = np.arange(2, n + 2)
        return np.round(np.real((self.phi**idx - self.psi**idx) / np.sqrt(5.0))).astype(int)

    def fibonacci_time_steps(self, steps):
        k = np.arange(steps)
        word = np.floor((k + 2.0) * self.phi) - np.floor((k + 1.0) * self.phi)
        return self.t0 * (self.phi ** (word - 1.0))

    def fibonacci_time_grid(self, steps):
        dt_fib = self.fibonacci_time_steps(steps)
        return np.concatenate(([0.0], np.cumsum(dt_fib)))

    def t_fib_envelope(self, tau_array):
        F_n = self.fibonacci(self.N).astype(float)
        diff = tau_array[:, None] - (F_n[None, :] * self.t0)
        return np.sum(np.exp(-(diff**2) / (self.sigma**2)), axis=1)

    def t_fib_sym(self, tau_array):
        return self.t_fib_envelope(tau_array) + self.t_fib_envelope(-tau_array)

    def t_fib_fold(self, tau_array):
        folded_tau = np.mod(tau_array * self.phi, 1.0)
        return self.t_fib_envelope(folded_tau)

    def _build_propagators(self, steps):
        dt_fib = self.fibonacci_time_steps(steps)
        tau_nodes = np.cumsum(dt_fib) - dt_fib
        gate_tau = (1.0 + self.t_fib_fold(tau_nodes))[:, None, None]
        L_total_tau = self.H_super[None, :, :] + gate_tau * self.L_super_base[None, :, :]
        return la.expm(L_total_tau * dt_fib[:, None, None])

    def evolve(self, rho0, steps):
        propagators = self._build_propagators(steps)
        U_total = reduce(np.matmul, propagators[::-1])
        rho_t = U_total @ rho0.flatten()
        return rho_t.reshape((self.d, self.d))

    def evolve_trajectory(self, rho0, steps):
        propagators = self._build_propagators(steps)
        cum_props = list(
            reduce(
                lambda acc, U: acc + [U @ acc[-1]],
                propagators,
                [np.eye(self.d**2, dtype=complex)],
            )
        )
        rho_vecs = np.array(cum_props) @ rho0.flatten()
        return rho_vecs.reshape((steps + 1, self.d, self.d))

    def omni_mirror(self):
        A = np.zeros((self.N, self.N), dtype=float)
        idx = np.arange(self.N)
        A[idx, self.N - 1 - idx] = 1.0
        return A

    def eigen_gap(self):
        reals = np.real(la.eigvals(self.L_super_base))
        decaying_modes = reals[reals < -1e-10]
        return float(-np.max(decaying_modes))

    def check_mirror_involution(self):
        return bool(np.allclose(self.M @ self.M, np.eye(self.d)))

    def check_hamiltonian_mirror_symmetry(self):
        commutator = self.H_eff @ self.M - self.M @ self.H_eff
        return bool(np.allclose(commutator, 0.0, atol=1e-12))

    def check_anti_cascade_cancellation(self, rho):
        rho_anti = 0.5 * (rho - self.M @ rho @ self.M)
        projector_plus = np.eye(self.d) + self.M
        residual = projector_plus @ rho_anti @ projector_plus
        return bool(np.allclose(residual, 0.0, atol=1e-12))

    def limit_cycle_check(self, trajectory):
        tail = trajectory[len(trajectory) // 2 :]
        step_diffs = np.linalg.norm(tail[1:] - tail[:-1], axis=(1, 2))
        persistent_orbit = np.mean(step_diffs) > 1e-4
        energies = np.real(np.einsum("ij,tji->t", self.H_eff, tail))
        delta_q = np.abs(energies[-1] - energies[0])
        thermodynamic_steady = delta_q < 1e-2
        return bool(persistent_orbit and thermodynamic_steady)
