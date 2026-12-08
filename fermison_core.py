from functools import reduce
import numpy as np
import scipy.linalg as la


class _CoreEngine:
    def __init__(self, N=32, d=5, gamma=0.25, t0=0.01, beta=1.8, sigma=0.05, alpha=0.5):
        self.N = N
        self.d = d
        self.gamma = gamma
        self.t0 = t0
        self.beta = beta
        self.sigma = sigma
        self.alpha = alpha
        self.phi = (1.0 + np.sqrt(5.0)) / 2.0
        self.psi = (1.0 - np.sqrt(5.0)) / 2.0
        self._build_operators()

    def _build_operators(self):
        d = self.d
        idx = np.arange(d)
        self.parity_op = np.diag(np.exp(1j * np.pi * idx))

        self.P = np.zeros((d, d), dtype=complex)
        self.P[1, 1] = 1.0
        self.P[3, 3] = 1.0
        self.I_minus_P = np.eye(d, dtype=complex) - self.P

        self.M = np.zeros((d, d), dtype=complex)
        self.M[idx, d - 1 - idx] = 1.0

        err_idx = np.array([0, 2, 4])
        angles = np.array([0.0, 2.0 * np.pi / self.phi, 4.0 * np.pi / self.phi])
        phases_g = np.exp(1j * angles)
        norm_g = np.sqrt(1.0 + (1.0 / self.phi) ** 2)

        self.E_omni = np.zeros((d, d), dtype=complex)
        self.E_omni[1, err_idx] = 1.0 / norm_g
        self.E_omni[3, err_idx] = (phases_g / self.phi) / norm_g

        self.E_mirror = np.zeros((d, d), dtype=complex)
        self.E_mirror[1, err_idx] = -(np.conj(phases_g) / self.phi) / norm_g
        self.E_mirror[3, err_idx] = 1.0 / norm_g

        self.L_monolithic = self.P @ self.E_omni @ self.I_minus_P
        self.L_mirror_channel = self.P @ self.E_mirror @ self.I_minus_P
        self.L_base = np.sqrt(self.gamma) * self.L_monolithic
        self.L_mirror = np.sqrt(self.gamma / self.phi) * self.L_mirror_channel
        self.L_dag = self.L_base.conj().T

        H_cycle = np.zeros((d, d), dtype=complex)
        H_cycle[1, 3] = self.beta
        H_cycle[3, 1] = self.beta
        H_cycle[1, 1] = 0.8 * self.beta
        H_cycle[3, 3] = -0.8 * self.beta
        self.H_eff = H_cycle

        H_twist = (self.beta / self.phi) * (self.P @ self.M @ self.P)
        self.H_twist_super = self._build_hamiltonian(H_twist)

        self.L_super_base = self._build_lindblad(self.L_base) + self._build_lindblad(self.L_mirror)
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

    def t_fib_total(self, tau_array):
        return self.t_fib_sym(tau_array) + self.t_fib_fold(tau_array)

    def fibonacci_spectral_density(self, omega_array):
        m = np.arange(1, self.N + 1, dtype=float)
        amp = self.phi ** (-self.alpha * m)
        phase = (self.phi**m)[None, :] * omega_array[:, None] * self.t0 + (m[None, :] * np.pi / self.phi)
        return np.sum(amp[None, :] * np.cos(phase), axis=1)

    def l_heal_t(self, tau_array):
        t_fib = self.t_fib_total(tau_array)
        amp = np.sqrt(self.gamma * t_fib)[:, None, None]
        return amp * (self.L_monolithic + self.L_mirror_channel)[None, :, :]

    def _build_propagators(self, steps):
        dt_fib = self.fibonacci_time_steps(steps)
        tau_nodes = np.cumsum(dt_fib) - dt_fib
        gate_heal = self.t_fib_total(tau_nodes)[:, None, None]
        gate_drive = (1.0 + self.t_fib_fold(tau_nodes))[:, None, None]
        gate_mirror = self.t_fib_sym(tau_nodes)[:, None, None]
        L_total_tau = (
            gate_drive * self.H_super[None, :, :]
            + gate_mirror * self.H_twist_super[None, :, :]
            + gate_heal * self.L_super_base[None, :, :]
        )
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

    def u_fold_tensor(self):
        idx = np.arange(self.N)
        projectors = np.einsum("ki,kj->kij", np.eye(self.N), np.eye(self.N))
        mirror_projectors = projectors[self.N - 1 - idx]
        return np.sum(np.einsum("kab,kcd->acbd", projectors, mirror_projectors), axis=0).reshape(self.N**2, self.N**2)

    def eigen_gap(self):
        reals = np.real(la.eigvals(self.L_super_base))
        decaying_modes = reals[reals < -1e-10]
        return float(-np.max(decaying_modes))

    def friendship_infinity_residual(self, trajectory, tau_grid):
        t_fib = self.t_fib_total(tau_grid)
        projector_plus = np.eye(self.d, dtype=complex) + self.M
        err_projected = projector_plus[None, :, :] @ self.I_minus_P[None, :, :] @ trajectory
        return t_fib * np.linalg.norm(err_projected, axis=(1, 2))

    def check_friendship_infinity_limit(self, trajectory, tau_grid):
        res = self.friendship_infinity_residual(trajectory, tau_grid)
        window = max(1, len(res) // 10)
        head_mean = np.mean(res[:window])
        tail_mean = np.mean(res[-window:])
        return bool((tail_mean < 0.15) and (tail_mean < 0.25 * head_mean))

    def check_mirror_involution(self):
        return bool(np.allclose(self.M @ self.M, np.eye(self.d)))

    def check_anti_cascade_cancellation(self, rho):
        rho_anti = 0.5 * (rho - self.M @ rho @ self.M)
        projector_plus = np.eye(self.d) + self.M
        residual = projector_plus @ rho_anti @ projector_plus
        return bool(np.allclose(residual, 0.0, atol=1e-12))

    def check_mirror_conservation_law(self, rho):
        rho_anti = 0.5 * (rho - self.M @ rho @ self.M)
        projector_plus = np.eye(self.d) + self.M
        expectation = np.trace(projector_plus @ rho_anti)
        return bool(np.isclose(expectation, 0.0, atol=1e-12))

    def check_fermison_parity(self):
        return bool(np.allclose(self.parity_op @ self.parity_op, np.eye(self.d)))

    def limit_cycle_check(self, trajectory):
        tail = trajectory[len(trajectory) // 2 :]
        step_diffs = np.linalg.norm(tail[1:] - tail[:-1], axis=(1, 2))
        persistent_orbit = np.mean(step_diffs) > 1e-4
        energies = np.real(np.einsum("ij,tji->t", self.H_eff, tail))
        mid = len(energies) // 2
        delta_q = np.abs(np.mean(energies[mid:]) - np.mean(energies[:mid]))
        thermodynamic_steady = delta_q < 2e-2
        return bool(persistent_orbit and thermodynamic_steady)
