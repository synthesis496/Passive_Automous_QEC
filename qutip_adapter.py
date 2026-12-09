import numpy as np
import qutip as qt
from fermison_hardware_compiler import FibonacciHardwareCompiler


class QuTiPFermisonAdapter:
    def __init__(self, compiler: FibonacciHardwareCompiler):
        self.comp = compiler
        self.d = compiler.d
        self._build_qutip_operators()

    def _build_qutip_operators(self):
        d = self.d
        I_d = qt.qeye(d)
        a = qt.destroy(d)
        a_dag = a.dag()
        n_op = a_dag * a

        P = qt.Qobj(self.comp.P)
        I_minus_P = qt.Qobj(self.comp.I_minus_P)
        self.M = qt.Qobj(self.comp.M)

        H_anharm = 0.5 * self.comp.alpha_rad_ns * (a_dag * a_dag * a * a)
        H_drive = self.comp.omega_drive * (a + a_dag)
        H_rail = H_anharm + H_drive

        self.H_helical = qt.tensor(H_rail, I_d) - qt.tensor(I_d, H_rail)
        self.H_bs = self.comp.g_cross * (qt.tensor(a_dag, a) + qt.tensor(a, a_dag))

        gp = np.sqrt(self.comp.gamma_pump)
        self.c_ops_engineered = [
            gp * qt.tensor(P * (a * a) * I_minus_P, I_d),
            gp * qt.tensor(P * a * I_minus_P, I_d),
            gp * qt.tensor(P * a_dag * I_minus_P, I_d),
            gp * qt.tensor(I_d, P * (a * a) * I_minus_P),
            gp * qt.tensor(I_d, P * a * I_minus_P),
            gp * qt.tensor(I_d, P * a_dag * I_minus_P),
            np.sqrt(self.comp.gamma_pump * 2.0) * qt.tensor(P * (a + a_dag) * I_minus_P, P),
        ]

        self.c_ops_noise = [
            np.sqrt(self.comp.gamma_1) * qt.tensor(a, I_d),
            np.sqrt(self.comp.gamma_phi) * qt.tensor(n_op, I_d),
        ]

        self.H_detuning_op = qt.tensor(n_op, I_d) + qt.tensor(I_d, n_op)

    def _generate_1f_noise(self, steps, amplitude_mhz=0.5, seed=42):
        rng = np.random.default_rng(seed)
        white = rng.standard_normal(steps)
        fft_white = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(steps)
        freqs[0] = 1e-6
        pink_fft = fft_white / np.sqrt(freqs)
        pink = np.fft.irfft(pink_fft, n=steps)
        pink = pink / (np.std(pink) + 1e-12)
        return 2.0 * np.pi * (amplitude_mhz * 1e-3) * pink

    def simulate(self, rho_A0_np, include_noise=True, one_over_f_mhz=0.0):
        wf = self.comp.compile_awg_waveforms()
        dt_grid = wf["dt_sturmian_ns"]
        t_list = np.concatenate(([0.0], np.cumsum(dt_grid)))[:-1]

        g_drive = wf["I_drive_MHz"] / max(np.mean(wf["I_drive_MHz"]), 1e-12)
        g_coupler = wf["Q_coupler_MHz"] / max(np.mean(wf["Q_coupler_MHz"]), 1e-12)
        sqrt_g_pump = np.sqrt(wf["pump_modulation"])

        H_total = [
            [self.H_helical, g_drive],
            [self.H_bs, g_coupler],
        ]

        if one_over_f_mhz > 0.0:
            noise_traj = self._generate_1f_noise(len(t_list), amplitude_mhz=one_over_f_mhz)
            H_total.append([self.H_detuning_op, noise_traj])

        c_ops = [[op, sqrt_g_pump] for op in self.c_ops_engineered]
        if include_noise:
            c_ops.extend(self.c_ops_noise)

        rho_A0 = qt.Qobj(rho_A0_np)
        rho_B0 = self.M * rho_A0 * self.M
        rho_AB0 = qt.tensor(rho_A0, rho_B0)

        result = qt.mesolve(
            H_total,
            rho_AB0,
            t_list,
            c_ops=c_ops,
            options={"nsteps": 10000, "atol": 1e-8, "rtol": 1e-6},
        )

        rail_a_traj = [state.ptrace(0).full() for state in result.states]
        return t_list, np.array(rail_a_traj)


if __name__ == "__main__":
    compiler = FibonacciHardwareCompiler(duration_ns=400.0, dt_ns=0.5)
    adapter = QuTiPFermisonAdapter(compiler)

    psi_0 = np.zeros((5, 1), dtype=complex)
    psi_0[1, 0] = 1.0 / np.sqrt(2.0)
    psi_0[3, 0] = 1.0 / np.sqrt(2.0)
    rho_A0 = psi_0 @ psi_0.conj().T

    t_qt, traj_qt = adapter.simulate(rho_A0, include_noise=True, one_over_f_mhz=0.0)
    fidelity_qt = np.real(np.trace(traj_qt[-1] @ rho_A0))

    _, traj_1f = adapter.simulate(rho_A0, include_noise=True, one_over_f_mhz=0.5)
    fidelity_1f = np.real(np.trace(traj_1f[-1] @ rho_A0))

    print(f"QuTiP Final Fidelity (Standard Noise): {fidelity_qt:.6f}")
    print(f"QuTiP Final Fidelity (+ 1/f Noise):    {fidelity_1f:.6f}")
