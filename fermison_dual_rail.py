import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
from fermison_core import _CoreEngine


class FermisonDualRail:
    """
    Dual-Rail Helical Passive QEC & Anti-Cascade Interface (v2.0 Prototype - Sparse Accelerated).
    Implements two counter-propagating 5-level rails (Rail A: Logical Bus, Rail B: Mirror Shadow)
    coupled via Fibonacci fractal time modulation and U_Fold reflection.
    """

    def __init__(self, gamma=0.65, dt=0.01, steps=1200, N=32, beta=1.8, sigma=0.08, g_couple=0.45):
        self.core = _CoreEngine(N=N, d=5, gamma=gamma, t0=dt, beta=beta, sigma=sigma)
        self.d = self.core.d
        self.dim_total = self.d ** 2  # 25D Hilbert space (Rail A x Rail B)
        self.steps = steps
        self.g_couple = g_couple
        self._build_dual_rail_operators()

    def _build_dual_rail_operators(self):
        I_d = np.eye(self.d, dtype=complex)
        M = self.core.M
        P = self.core.P

        # 1. Cross-Rail Mirror Involution (M_cross^2 = I)
        self.M_cross = np.kron(M, M)

        # 2. U_Fold Operator from Blueprint: sum_k |k><k| (x) |d-1-k><d-1-k|
        self.U_fold = np.zeros((self.dim_total, self.dim_total), dtype=complex)
        for k in range(self.d):
            proj_k = np.zeros((self.d, self.d), dtype=complex)
            proj_k[k, k] = 1.0
            proj_mirror = np.zeros((self.d, self.d), dtype=complex)
            proj_mirror[self.d - 1 - k, self.d - 1 - k] = 1.0
            self.U_fold += np.kron(proj_k, proj_mirror)

        # 3. Counter-Propagating DNA Helical Hamiltonian (+H on Rail A, -H on Rail B)
        H_helical = np.kron(self.core.H_eff, I_d) - np.kron(I_d, self.core.H_eff)

        # 4. Cross-Rail Mirror-Twist Coupling (Reflects flow between Rail A and Rail B)
        H_twist_single = (self.core.beta / self.core.phi) * (P @ M @ P)
        H_cross_twist = self.g_couple * (
            np.kron(H_twist_single, M) + np.kron(M, H_twist_single)
        )

        # Convert Superoperators to Sparse CSC format for 50x faster expm_multiply
        self.H_helical_super = sp.csc_matrix(self._build_super_ham(H_helical))
        self.H_cross_super = sp.csc_matrix(self._build_super_ham(H_cross_twist))

        # 5. Dual-Rail Healing & Anti-Cascade Dissipators
        L_single = self.core.L_base + self.core.L_mirror
        L_rail_A = np.kron(L_single, I_d)
        L_rail_B = np.kron(I_d, L_single)
        L_sync = np.sqrt(self.g_couple) * (self.U_fold @ np.kron(P, P))

        L_dual_dense = (
            self._build_super_lindblad(L_rail_A)
            + self._build_super_lindblad(L_rail_B)
            + self._build_super_lindblad(L_sync)
        )
        self.L_dual_super = sp.csc_matrix(L_dual_dense)

    def _build_super_ham(self, H):
        D = self.dim_total
        return -1j * (np.kron(H, np.eye(D)) - np.kron(np.eye(D), H.T))

    def _build_super_lindblad(self, L):
        D = self.dim_total
        L_dag = L.conj().T
        t1 = np.kron(L, L.conj())
        t2 = np.kron(L_dag @ L, np.eye(D))
        t3 = np.kron(np.eye(D), (L_dag @ L).T)
        return t1 - 0.5 * (t2 + t3)

    def inject_asymmetric_noise_on_rail_a(self, gamma_damp=0.03, gamma_dephase=0.03, gamma_leak=0.04):
        """Simulates heavy noise hitting ONLY Rail A (the active hardware interface rail)."""
        I_d = np.eye(self.d, dtype=complex)
        L_noise_AB = np.zeros((self.dim_total**2, self.dim_total**2), dtype=complex)

        a_op = np.diag(np.sqrt(np.arange(1, self.d)), k=1).astype(complex)
        L_noise_AB += self._build_super_lindblad(np.kron(np.sqrt(gamma_damp) * a_op, I_d))

        n_op = np.diag(np.arange(self.d)).astype(complex)
        L_noise_AB += self._build_super_lindblad(np.kron(np.sqrt(gamma_dephase) * n_op, I_d))

        for target, source in [(0, 1), (2, 1), (2, 3), (4, 3)]:
            L_jump = np.zeros((self.d, self.d), dtype=complex)
            L_jump[target, source] = np.sqrt(gamma_leak / 2.0)
            L_noise_AB += self._build_super_lindblad(np.kron(L_jump, I_d))

        return sp.csc_matrix(L_noise_AB)

    def anti_cascade_residual(self, rho_AB, tau):
        """Checks Blueprint Law: T_Fib(tau) * || (I + M_cross) * rho_AB ||."""
        t_fib = self.core.t_fib_total(np.array([tau]))[0]
        anti_sym_proj = np.eye(self.dim_total, dtype=complex) + self.M_cross
        return float(t_fib * np.linalg.norm(anti_sym_proj @ rho_AB))

    def export_clean_rail_a(self, rho_AB):
        """Partial trace over Rail B to output clean 5-level state for external Active QEC."""
        rho_tensor = rho_AB.reshape((self.d, self.d, self.d, self.d))
        return np.einsum("ikjk->ij", rho_tensor)

    def evolve_interface(self, rho_A0, with_noise=True):
        """Evolves Rail A coupled with Mirror-Shadow Rail B using sparse expm_multiply."""
        rho_B0 = self.core.M @ rho_A0 @ self.core.M
        rho_AB = np.kron(rho_A0, rho_B0)

        dt_fib = self.core.fibonacci_time_steps(self.steps)
        tau_nodes = np.cumsum(dt_fib) - dt_fib

        gate_heal = self.core.t_fib_total(tau_nodes)
        gate_drive = 1.0 + self.core.t_fib_fold(tau_nodes)
        gate_mirror = self.core.t_fib_sym(tau_nodes)

        L_noise = self.inject_asymmetric_noise_on_rail_a() if with_noise else None

        vec = rho_AB.flatten()
        rail_a_history = [rho_A0.copy()]
        residuals = [self.anti_cascade_residual(rho_AB, 0.0)]

        for i in range(self.steps):
            L_step = (
                gate_drive[i] * self.H_helical_super
                + gate_mirror[i] * self.H_cross_super
                + gate_heal[i] * self.L_dual_super
            )
            if L_noise is not None:
                L_step = L_step + L_noise

            # Fast Sparse Matrix-Exponential Vector Multiplication
            vec = expm_multiply(L_step * dt_fib[i], vec)
            rho_curr = vec.reshape((self.dim_total, self.dim_total))

            rho_A_clean = self.export_clean_rail_a(rho_curr)
            rail_a_history.append(rho_A_clean)
            residuals.append(self.anti_cascade_residual(rho_curr, tau_nodes[i] + dt_fib[i]))

        return np.array(rail_a_history), np.array(residuals)
