import numpy as np
import scipy.linalg as la
from fermison_core import _CoreEngine


class FermisonArchitecture:
    def __init__(self, gamma=0.25, dt=0.01, steps=2000, N=32, beta=1.8, sigma=0.05, alpha=0.5):
        self.gamma = gamma
        self.dt = dt
        self.steps = steps
        self.N = N
        self.d = 5
        self.attractor_dim = 2
        self.engine = _CoreEngine(N=N, d=self.d, gamma=gamma, t0=dt, beta=beta, sigma=sigma, alpha=alpha)
        self.L_heal = self.engine.L_base
        self.U_fold = self.engine.M
        self.H_eff = self.engine.H_eff
        self.L_super = self.engine.L_super_base
        self.H_super = self.engine.H_super
        self.rho0 = self._build_initial_state()

    def _build_initial_state(self):
        rho = np.zeros((self.d, self.d), dtype=complex)
        rho[0, 0] = 0.5
        rho[4, 4] = 0.5
        return rho

    def evolve(self):
        return self.engine.evolve(self.rho0, self.steps)

    def evolve_trajectory(self):
        return self.engine.evolve_trajectory(self.rho0, self.steps)

    def get_fibonacci_time_grid(self):
        return self.engine.fibonacci_time_grid(self.steps)

    def get_friendship_residual(self):
        traj = self.evolve_trajectory()
        tau_grid = self.get_fibonacci_time_grid()
        return self.engine.friendship_infinity_residual(traj, tau_grid)

    def validate_limit_cycle(self):
        traj = self.evolve_trajectory()
        return self.engine.limit_cycle_check(traj)

    def validate_no_traps(self):
        reals = np.real(la.eigvals(self.L_super))
        zero_modes = np.sum(np.abs(reals) < 1e-10)
        no_instability = np.max(reals) < 1e-10
        return bool((zero_modes == self.attractor_dim**2) and no_instability)

    def validate_convergence(self):
        return bool(self.engine.eigen_gap() > 0.0)

    def validate_blueprint_symmetries(self, rho):
        traj = self.evolve_trajectory()
        tau_grid = self.get_fibonacci_time_grid()
        involution = self.engine.check_mirror_involution()
        friendship_limit = self.engine.check_friendship_infinity_limit(traj, tau_grid)
        anti_cascade = self.engine.check_anti_cascade_cancellation(rho)
        conservation = self.engine.check_mirror_conservation_law(rho)
        parity = self.engine.check_fermison_parity()
        return bool(involution and friendship_limit and anti_cascade and conservation and parity)

    def get_fibonacci_sequence(self, n):
        return self.engine.fibonacci(n)

    def build_omni_mirror_network(self):
        return self.engine.omni_mirror()

    def build_fibonacci_clock(self):
        tau_grid = self.engine.fibonacci_time_grid(self.N)[:-1]
        return self.engine.t_fib_total(tau_grid)

    def get_spectral_density(self, omega_array):
        return self.engine.fibonacci_spectral_density(omega_array)
