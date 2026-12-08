from functools import reduce
import numpy as np
import scipy.linalg as la


class _CoreEngine:
    def __init__(self, N=32, d=5, gamma=0.1, tau0=0.05, sigma=0.02):
        self.N = N
        self.d = d
        self.gamma = gamma
        self.tau0 = tau0
        self.sigma = sigma

        # Golden ratio constants
        self.phi = (1.0 + np.sqrt(5.0)) / 2.0
        self.psi = (1.0 - np.sqrt(5.0)) / 2.0

        self._build_operators()

    def _build_operators(self):
        d = self.d
        # 1. Base Jump Operator: L_base = sqrt(Gamma) * (|0><2| + |1><3| + |0><4|)
        L = np.zeros((d, d), dtype=complex)
        L[0, 2] = np.sqrt(self.gamma)
        L[1, 3] = np.sqrt(self.gamma)
        L[0, 4] = np.sqrt(self.gamma)
        self.L_base = L
        self.L_dag = L.conj().T

        # 2. Mirror Involution Operator M (M^2 = I)
        idx = np.arange(d)
        self.M = np.zeros((d, d), dtype=complex)
        self.M[idx, d - 1 - idx] = 1.0

        # 3. Mirror-Symmetric Hamiltonian satisfying [H, M] = 0 (Equation Three)
        # H_0 is projected onto the M-symmetric subspace: H = 0.5 * (H_0 + M H_0 M)
        H_raw = np.diag(np.arange(d, dtype=complex)) + 0.1 * (self.L_base + self.L_dag)
        self.H_eff = 0.5 * (H_raw + self.M @ H_raw @ self.M)

        # Base Lindblad & Hamiltonian Superoperators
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
        # Sequence F_n = 1, 2, 3, 5, 8, 13, ... (Page 6)
        idx = np.arange(2, n + 2)
        return np.round(np.real((self.phi**idx - self.psi**idx) / np.sqrt(5.0))).astype(int)

    def t_fib_envelope(self, t_array):
        # Smooth Gaussian Impulse Train: T_Fib(t) = sum_n exp(-(t - F_n * tau_0)^2 / sigma^2) (Page 7)
        F_n = self.fibonacci(self.N).astype(float)
        diff = t_array[:, None] - (F_n[None, :] * self.tau0)
        return np.sum(np.exp(-(diff**2) / (self.sigma**2)), axis=1)

    def t_fib_sym(self, t_array):
        # Symmetric Fibonacci Time: T_Fib_sym(t) = T_Fib(t) + T_Fib(-t) (Page 1, 6)
        return self.t_fib_envelope(t_array) + self.t_fib_envelope(-t_array)

    def t_fib_fold(self, t_array):
        # Golden Fractional Folded Time: T_Fib_fold(t) = T_Fib({t * phi}) (Page 1, 6)
        folded_t = np.mod(t_array * self.phi, 1.0)
        return self.t_fib_envelope(folded_t)

    def _build_propagators(self, dt, steps):
        t_array = np.arange(steps) * dt
        # Time-gated healing rate modulated by Fibonacci Fractal Time: L_heal(t)
        gate_t = self.t_fib_envelope(t_array)[:, None, None]
        L_total_t = self.H_super[None, :, :] + gate_t * self.L_super_base[None, :, :]
        return la.expm(L_total_t * dt)

    def evolve(self, rho0, dt, steps):
        propagators = self._build_propagators(dt, steps)
        U_total = reduce(np.matmul, propagators[::-1])
        rho_t = U_total @ rho0.flatten()
        return rho_t.reshape((self.d, self.d))

    def evolve_trajectory(self, rho0, dt, steps):
        propagators = self._build_propagators(dt, steps)
        cum_props = list(
            reduce(
                lambda acc, U: acc + [U @ acc[-1]],
                propagators,
                [np.eye(self.d**2, dtype=complex)],
            )
        )
        rho_vecs = np.array(cum_props) @ rho0.flatten()
        return rho_vecs.reshape((steps + 1, self.d, self.d))

    # --- Conservation & Symmetry Diagnostics from Blueprint (Page 10-11) ---
    def check_mirror_involution(self):
        # M^2 = I (Page 1, 2)
        return bool(np.allclose(self.M @ self.M, np.eye(self.d)))

    def check_hamiltonian_mirror_symmetry(self):
        # Equation Three: [H, M] = 0 (Page 11)
        commutator = self.H_eff @ self.M - self.M @ self.H_eff
        return bool(np.allclose(commutator, 0.0, atol=1e-12))

    def check_anti_cascade_cancellation(self, rho):
        # Anti-Cascade / Structural Absence: (I + M) * Psi_antisym = 0 (Page 1, 6)
        # Antisymmetric state component under M: rho_anti = 0.5 * (rho - M @ rho @ M)
        rho_anti = 0.5 * (rho - self.M @ rho @ self.M)
        projector_plus = np.eye(self.d) + self.M
        residual = projector_plus @ rho_anti @ projector_plus
        return bool(np.allclose(residual, 0.0, atol=1e-12))

    def dark_state_check(self):
        # L_heal |g> = 0 for |g> in L_code (Page 10)
        codespace = np.zeros((self.d, self.d), dtype=complex)
        codespace[0, 0] = 1.0
        codespace[1, 1] = 1.0
        L_eff = self.L_base @ codespace @ self.L_dag
        return bool(np.allclose(L_eff, 0.0, atol=1e-12))
