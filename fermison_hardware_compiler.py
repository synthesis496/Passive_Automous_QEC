import json
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply


class FibonacciHardwareCompiler:
    def __init__(
        self,
        d=5,
        duration_ns=500.0,
        dt_ns=0.5,
        anharmonicity_mhz=-250.0,
        drive_mhz=45.0,
        coupling_mhz=30.0,
        pump_mhz=18.0,
        T1_us=80.0,
        T2_us=60.0,
        N_fib=32,
        sigma_ns=4.0,
        realistic_transmon=False,
    ):
        self.d = d
        self.dim_total = d ** 2
        self.duration_ns = duration_ns
        self.dt_ns = dt_ns
        self.steps = int(np.round(duration_ns / dt_ns))
        self.phi = (1.0 + np.sqrt(5.0)) / 2.0
        self.psi = (1.0 - np.sqrt(5.0)) / 2.0
        self.N_fib = N_fib
        self.sigma_ns = sigma_ns
        self.realistic_transmon = realistic_transmon

        self.alpha_rad_ns = 2.0 * np.pi * (anharmonicity_mhz * 1e-3)
        self.omega_drive = 2.0 * np.pi * (drive_mhz * 1e-3)
        self.g_cross = 2.0 * np.pi * (coupling_mhz * 1e-3)
        self.gamma_pump = 2.0 * np.pi * (pump_mhz * 1e-3)

        self.gamma_1 = 1.0 / (T1_us * 1e3)
        gamma_2 = 1.0 / (T2_us * 1e3)
        self.gamma_phi = max(0.0, gamma_2 - 0.5 * self.gamma_1)

        self._build_physical_operators()

    def _build_physical_operators(self):
        d = self.d
        I_d = np.eye(d, dtype=complex)

        self.a = np.diag(np.sqrt(np.arange(1, d)), k=1).astype(complex)
        self.a_dag = self.a.conj().T
        self.n_op = self.a_dag @ self.a

        idx = np.arange(d)
        self.M = np.zeros((d, d), dtype=complex)
        self.M[idx, d - 1 - idx] = 1.0
        self.M_cross = np.kron(self.M, self.M)

        self.P = np.zeros((d, d), dtype=complex)
        for k in range(1, d, 2):
            self.P[k, k] = 1.0
        self.I_minus_P = I_d - self.P

        H_anharm_single = 0.5 * self.alpha_rad_ns * (self.a_dag @ self.a_dag @ self.a @ self.a)
        H_drive_single = self.omega_drive * (self.a + self.a_dag)
        H_rail = H_anharm_single + H_drive_single

        H_helical = np.kron(H_rail, I_d) - np.kron(I_d, H_rail)
        H_bs = self.g_cross * (np.kron(self.a_dag, self.a) + np.kron(self.a, self.a_dag))

        self.H_helical_super = sp.csc_matrix(self._super_ham(H_helical))
        self.H_bs_super = sp.csc_matrix(self._super_ham(H_bs))

        L_two_photon_A = np.sqrt(self.gamma_pump) * np.kron(self.P @ (self.a @ self.a) @ self.I_minus_P, I_d)
        L_one_photon_A = np.sqrt(self.gamma_pump) * np.kron(self.P @ self.a @ self.I_minus_P, I_d)
        L_up_pump_A = np.sqrt(self.gamma_pump) * np.kron(self.P @ self.a_dag @ self.I_minus_P, I_d)

        L_two_photon_B = np.sqrt(self.gamma_pump) * np.kron(I_d, self.P @ (self.a @ self.a) @ self.I_minus_P)
        L_one_photon_B = np.sqrt(self.gamma_pump) * np.kron(I_d, self.P @ self.a @ self.I_minus_P)
        L_up_pump_B = np.sqrt(self.gamma_pump) * np.kron(I_d, self.P @ self.a_dag @ self.I_minus_P)

        L_coop_filter = np.sqrt(self.gamma_pump * 2.0) * np.kron(
            self.P @ (self.a + self.a_dag) @ self.I_minus_P, self.P
        )

        L_eng_dense = (
            self._super_lindblad(L_two_photon_A)
            + self._super_lindblad(L_one_photon_A)
            + self._super_lindblad(L_up_pump_A)
            + self._super_lindblad(L_two_photon_B)
            + self._super_lindblad(L_one_photon_B)
            + self._super_lindblad(L_up_pump_B)
            + self._super_lindblad(L_coop_filter)
        )
        self.L_engineered_super = sp.csc_matrix(L_eng_dense)

        L_t1_A = np.sqrt(self.gamma_1) * np.kron(self.a, I_d)
        if self.realistic_transmon:
            L_t1_B = np.sqrt(self.gamma_1) * np.kron(I_d, self.a)
            base_weights = np.array([0.0, 1.0, 2.5, 6.0, 15.0])
            if d <= len(base_weights):
                dephasing_weights = base_weights[:d]
            else:
                extra = 15.0 * (2.5 ** np.arange(1, d - len(base_weights) + 1))
                dephasing_weights = np.concatenate([base_weights, extra])
            n_transmon = np.diag(np.sqrt(dephasing_weights)).astype(complex)
            L_tphi_A = np.sqrt(self.gamma_phi) * np.kron(n_transmon, I_d)
            L_tphi_B = np.sqrt(self.gamma_phi) * np.kron(I_d, n_transmon)
            self.L_hardware_noise_super = sp.csc_matrix(
                self._super_lindblad(L_t1_A)
                + self._super_lindblad(L_tphi_A)
                + self._super_lindblad(L_t1_B)
                + self._super_lindblad(L_tphi_B)
            )
        else:
            L_tphi_A = np.sqrt(self.gamma_phi) * np.kron(self.n_op, I_d)
            self.L_hardware_noise_super = sp.csc_matrix(
                self._super_lindblad(L_t1_A) + self._super_lindblad(L_tphi_A)
            )

    def _super_ham(self, H):
        D = self.dim_total
        return -1j * (np.kron(H, np.eye(D)) - np.kron(np.eye(D), H.T))

    def _super_lindblad(self, L):
        D = self.dim_total
        L_dag = L.conj().T
        return np.kron(L, L.conj()) - 0.5 * (
            np.kron(L_dag @ L, np.eye(D)) + np.kron(np.eye(D), (L_dag @ L).T)
        )

    def fibonacci_sequence(self):
        idx = np.arange(2, self.N_fib + 2)
        return np.round(np.real((self.phi**idx - self.psi**idx) / np.sqrt(5.0))).astype(float)

    def compile_awg_waveforms(self):
        t_ns = np.arange(self.steps) * self.dt_ns
        F_n = self.fibonacci_sequence() * self.dt_ns

        diff_pos = t_ns[:, None] - F_n[None, :]
        diff_neg = -t_ns[:, None] - F_n[None, :]
        folded_t = np.mod(t_ns * self.phi, 1.0 * self.dt_ns)
        diff_fold = folded_t[:, None] - F_n[None, :]

        env_sym = np.sum(np.exp(-(diff_pos**2 + diff_neg**2) / (self.sigma_ns**2)), axis=1)
        env_fold = np.sum(np.exp(-(diff_fold**2) / (self.sigma_ns**2)), axis=1)

        k = np.arange(self.steps)
        sturmian_word = np.floor((k + 2.0) * self.phi) - np.floor((k + 1.0) * self.phi)
        dt_grid = self.dt_ns * (self.phi ** (sturmian_word - 1.0))

        i_channel_mhz = (self.omega_drive / (2.0 * np.pi) * 1e3) * (1.0 + env_fold)
        q_channel_mhz = (self.g_cross / (2.0 * np.pi) * 1e3) * (1.0 + env_sym)
        pump_envelope = 1.0 + env_sym + env_fold

        return {
            "time_ns": t_ns,
            "dt_sturmian_ns": dt_grid,
            "I_drive_MHz": i_channel_mhz,
            "Q_coupler_MHz": q_channel_mhz,
            "pump_modulation": pump_envelope,
        }

    def export_pulse_schedule(self, filepath="results/awg_fibonacci_schedule.json"):
        wf = self.compile_awg_waveforms()
        payload = {
            "compiler": "FibonacciHardwareCompiler v3.0",
            "qudit_levels": self.d,
            "sample_rate_GSps": 1.0 / self.dt_ns,
            "total_duration_ns": float(wf["time_ns"][-1] + self.dt_ns),
            "I_drive_MHz": wf["I_drive_MHz"].tolist(),
            "Q_coupler_MHz": wf["Q_coupler_MHz"].tolist(),
            "pump_modulation": wf["pump_modulation"].tolist(),
        }
        with open(filepath, "w") as f:
            json.dump(payload, f, indent=2)

    def simulate_hardware_evolution(self, rho_A0, include_hardware_noise=True):
        wf = self.compile_awg_waveforms()
        dt_grid = wf["dt_sturmian_ns"]
        g_drive = wf["I_drive_MHz"] / max(np.mean(wf["I_drive_MHz"]), 1e-12)
        g_coupler = wf["Q_coupler_MHz"] / max(np.mean(wf["Q_coupler_MHz"]), 1e-12)
        g_pump = wf["pump_modulation"]

        rho_B0 = self.M @ rho_A0 @ self.M
        rho_AB = np.kron(rho_A0, rho_B0)
        vec = rho_AB.flatten()

        rail_a_traj = [rho_A0.copy()]
        for i in range(self.steps):
            L_tot = (
                g_drive[i] * self.H_helical_super
                + g_coupler[i] * self.H_bs_super
                + g_pump[i] * self.L_engineered_super
            )
            if include_hardware_noise:
                L_tot = L_tot + self.L_hardware_noise_super

            vec = expm_multiply(L_tot * dt_grid[i], vec)
            rho_curr = vec.reshape((self.dim_total, self.dim_total))
            rho_tensor = rho_curr.reshape((self.d, self.d, self.d, self.d))
            rail_a_traj.append(np.einsum("ikjk->ij", rho_tensor))

        t_cumulative_ns = np.concatenate(([0.0], np.cumsum(dt_grid)))
        return t_cumulative_ns, np.array(rail_a_traj)
