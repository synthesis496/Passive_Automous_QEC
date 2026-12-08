from functools import reduce
import numpy as np
import scipy.linalg as la


class FermisonArchitecture:
    def __init__(self, gamma=0.1, dt=0.01, steps=1000, N=32, drive_strength=0.05):
        self.gamma = gamma
        self.dt = dt
        self.steps = steps
        self.N = N
        self.drive_strength = drive_strength
        self.d = 5
        self.code_dim = 2

        # Golden ratio constants
        self.phi = (1 + np.sqrt(5)) / 2
        self.psi = (1 - np.sqrt(5)) / 2

        # Core operators
        self.L_heal = self._build_l_heal()
        self.U_fold = self._build_u_fold()
        self.H_eff = self._build_h_eff()

        # Superoperators
        self.L_super = self._build_lindblad_super()
        self.H_super = self._build_hamiltonian_super()
        self.rho0 = self._build_initial_state()

    def _build_l_heal(self):
        L = np.zeros((self.d, self.d), dtype=complex)
        L[0, 2] = np.sqrt(self.gamma)
        L[1, 3] = np.sqrt(self.gamma)
        L[0, 4] = np.sqrt(self.gamma)
        return L

    def _build_u_fold(self):
        U = np.zeros((self.d, self.d), dtype=complex)
        indices = np.arange(self.d)
        mirror_indices = self.d - 1 - indices
        U[indices, mirror_indices] = 1.0
        return U

    def _build_h_eff(self):
        # Hermitian Hamiltonian coupling the mirror fold operator with system energy
        number_op = np.diag(np.arange(self.d, dtype=complex))
        H_raw = self.drive_strength * (self.U_fold @ number_op + number_op @ self.U_fold)
        return 0.5 * (H_raw + H_raw.conj().T)

    def _build_lindblad_super(self):
        L = self.L_heal
        L_dag = L.conj().T
        term1 = np.kron(L, L.conj())
        term2 = np.kron(L_dag @ L, np.eye(self.d))
        term3 = np.kron(np.eye(self.d), (L_dag @ L).T)
        return term1 - 0.5 * (term2 + term3)

    def _build_hamiltonian_super(self):
        H = self.H_eff
        term1 = np.kron(H, np.eye(self.d))
        term2 = np.kron(np.eye(self.d), H.T)
        return -1j * (term1 - term2)

    def _build_initial_state(self):
        rho = np.zeros((self.d, self.d), dtype=complex)
        rho[2, 2] = 1.0
        return rho

    def get_fibonacci_sequence(self, n):
        indices = np.arange(n)
        F_n = (self.phi**indices - self.psi**indices) / np.sqrt(5)
        return np.round(np.real(F_n)).astype(int)

    def build_omni_mirror_network(self):
        A = np.zeros((self.N, self.N), dtype=float)
        indices = np.arange(self.N)
        mirror_indices = self.N - 1 - indices
        A[indices, mirror_indices] = 1.0
        return A

    def build_fibonacci_clock(self):
        n = np.arange(1, self.N + 1)
        F_n = (self.phi**n - self.psi**n) / np.sqrt(5)
        freq = 1.0 / np.round(np.real(F_n)).astype(float)
        return freq

    def get_modulation_schedule(self):
        # Map Fibonacci clock onto total steps purely via modulo indexing (no if-else)
        base_clock = self.build_fibonacci_clock()
        step_indices = np.arange(self.steps) % self.N
        omega_t = base_clock[step_indices]
        return np.cos(2.0 * np.pi * omega_t * np.arange(self.steps) * self.dt)

    def evolve(self):
        # Time-modulated Liouvillian stack: L(t) = L_super + f(t) * H_super
        mod_signal = self.get_modulation_schedule()[:, None, None]
        L_t = self.L_super[None, :, :] + mod_signal * self.H_super[None, :, :]

        # Batch matrix exponential across all time steps and reduce sequentially
        propagators = la.expm(L_t * self.dt)
        U_total = reduce(np.matmul, propagators[::-1])

        rho_t = U_total @ self.rho0.flatten()
        return rho_t.reshape((self.d, self.d))

    def validate_dark_state(self):
        codespace = np.zeros((self.d, self.d), dtype=complex)
        codespace[0, 0] = 1.0
        codespace[1, 1] = 1.0
        L_eff = self.L_heal @ codespace @ self.L_heal.conj().T
        return bool(np.allclose(L_eff, 0.0, atol=1e-12))

    def validate_no_traps(self):
        eigenvalues = la.eigvals(self.L_super)
        reals = np.real(eigenvalues)
        zero_modes = np.sum(np.abs(reals) < 1e-10)
        no_instability = np.max(reals) < 1e-10
        return bool((zero_modes == self.code_dim**2) and no_instability)

    def validate_convergence(self):
        eigenvalues = la.eigvals(self.L_super)
        reals = np.real(eigenvalues)
        decaying_modes = reals[reals < -1e-10]
        spectral_gap = -np.max(decaying_modes)
        return bool(spectral_gap > 0.0)
