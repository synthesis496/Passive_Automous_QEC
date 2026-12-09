import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg as la
from fermison_architecture import FermisonArchitecture


def state_fidelity(rho1, rho2):
    sqrt_rho1 = la.sqrtm(rho1)
    term = sqrt_rho1 @ rho2 @ sqrt_rho1
    return float(np.real(np.trace(la.sqrtm(term))) ** 2)


def build_standard_qudit_noise_superoperator(engine, gamma_damp=0.04, gamma_dephase=0.04, gamma_leak=0.04):
    d = engine.d
    L_noise_super = np.zeros((d**2, d**2), dtype=complex)

    a_op = np.diag(np.sqrt(np.arange(1, d)), k=1).astype(complex)
    L_noise_super += engine._build_lindblad(np.sqrt(gamma_damp) * a_op)

    n_op = np.diag(np.arange(d)).astype(complex)
    L_noise_super += engine._build_lindblad(np.sqrt(gamma_dephase) * n_op)

    leak_pairs = [(0, 1), (2, 1), (2, 3), (4, 3)]
    for target, source in leak_pairs:
        L_jump = np.zeros((d, d), dtype=complex)
        L_jump[target, source] = np.sqrt(gamma_leak / 2.0)
        L_noise_super += engine._build_lindblad(L_jump)

    return L_noise_super


def get_logical_bloch_states(d=5):
    states = {}
    basis_configs = {
        "|1>_L (North Pole)": (1.0, 0.0),
        "|3>_L (South Pole)": (0.0, 1.0),
        "|+>_L (X-Axis +)": (1.0 / np.sqrt(2), 1.0 / np.sqrt(2)),
        "|->_L (X-Axis -)": (1.0 / np.sqrt(2), -1.0 / np.sqrt(2)),
        "|+i>_L (Y-Axis +)": (1.0 / np.sqrt(2), 1j / np.sqrt(2)),
        "|-i>_L (Y-Axis -)": (1.0 / np.sqrt(2), -1j / np.sqrt(2)),
    }
    for name, (c1, c3) in basis_configs.items():
        psi = np.zeros(d, dtype=complex)
        psi[1] = c1
        psi[3] = c3
        states[name] = np.outer(psi, psi.conj())
    return states


def build_propagators_for_mode(arch, L_noise_super, mode="fibonacci"):
    eng = arch.engine
    steps = arch.steps
    dt_fib = eng.fibonacci_time_steps(steps)
    tau_nodes = np.cumsum(dt_fib) - dt_fib
    dt_uniform = np.full(steps, np.mean(dt_fib))

    if mode == "ideal_fib":
        gate_drive = (1.0 + eng.t_fib_fold(tau_nodes))[:, None, None]
        gate_mirror = eng.t_fib_sym(tau_nodes)[:, None, None]
        L_total = gate_drive * eng.H_super[None, :, :] + gate_mirror * eng.H_twist_super[None, :, :]
        return la.expm(L_total * dt_fib[:, None, None])

    elif mode == "ideal_uniform":
        L_total = eng.H_super[None, :, :] + eng.H_twist_super[None, :, :]
        return la.expm(L_total * dt_uniform[:, None, None])

    elif mode == "unprotected":
        L_total = eng.H_super[None, :, :] + eng.H_twist_super[None, :, :] + L_noise_super[None, :, :]
        return la.expm(L_total * dt_uniform[:, None, None])

    elif mode == "standard":
        L_total = (
            eng.H_super[None, :, :]
            + eng.H_twist_super[None, :, :]
            + eng.L_super_base[None, :, :]
            + L_noise_super[None, :, :]
        )
        return la.expm(L_total * dt_uniform[:, None, None])

    elif mode == "fibonacci":
        gate_heal = eng.t_fib_total(tau_nodes)[:, None, None]
        gate_drive = (1.0 + eng.t_fib_fold(tau_nodes))[:, None, None]
        gate_mirror = eng.t_fib_sym(tau_nodes)[:, None, None]
        L_total = (
            gate_drive * eng.H_super[None, :, :]
            + gate_mirror * eng.H_twist_super[None, :, :]
            + gate_heal * eng.L_super_base[None, :, :]
            + L_noise_super[None, :, :]
        )
        return la.expm(L_total * dt_fib[:, None, None])
def propagate_trajectory(propagators, rho0, d=5):
    steps = len(propagators)
    traj = np.empty((steps + 1, d, d), dtype=complex)
    traj[0] = rho0
    vec = rho0.flatten()
    for i in range(steps):
        vec = propagators[i] @ vec
        traj[i + 1] = vec.reshape((d, d))
    return traj


def main():
    os.makedirs("results", exist_ok=True)

    arch = FermisonArchitecture(gamma=0.65, dt=0.01, steps=2000, N=32, beta=1.8, sigma=0.08, alpha=0.5)
    tau_grid = arch.get_fibonacci_time_grid()

    gamma_damp = 0.03
    gamma_dephase = 0.03
    gamma_leak = 0.04
    L_noise = build_standard_qudit_noise_superoperator(
        arch.engine, gamma_damp=gamma_damp, gamma_dephase=gamma_dephase, gamma_leak=gamma_leak
    )

    props_ideal_fib = build_propagators_for_mode(arch, L_noise, mode="ideal_fib")
    props_ideal_uni = build_propagators_for_mode(arch, L_noise, mode="ideal_uniform")
    props_unprotected = build_propagators_for_mode(arch, L_noise, mode="unprotected")
    props_standard = build_propagators_for_mode(arch, L_noise, mode="standard")
    props_fibonacci = build_propagators_for_mode(arch, L_noise, mode="fibonacci")

    bloch_states = get_logical_bloch_states(d=arch.d)
    all_fid_unprotected = []
    all_fid_standard = []
    all_fid_fibonacci = []
    per_state_summary = {}

    for label, rho0 in bloch_states.items():
        traj_id_fib = propagate_trajectory(props_ideal_fib, rho0)
        traj_id_uni = propagate_trajectory(props_ideal_uni, rho0)
        traj_unp = propagate_trajectory(props_unprotected, rho0)
        traj_std = propagate_trajectory(props_standard, rho0)
        traj_fib = propagate_trajectory(props_fibonacci, rho0)

        f_unp = [state_fidelity(traj_id_uni[t], traj_unp[t]) for t in range(len(tau_grid))]
        f_std = [state_fidelity(traj_id_uni[t], traj_std[t]) for t in range(len(tau_grid))]
        f_fib = [state_fidelity(traj_id_fib[t], traj_fib[t]) for t in range(len(tau_grid))]

        all_fid_unprotected.append(f_unp)
        all_fid_standard.append(f_std)
        all_fid_fibonacci.append(f_fib)

        per_state_summary[label] = {
            "unprotected_tail": float(np.mean(f_unp[1000:])),
            "standard_tail": float(np.mean(f_std[1000:])),
            "fibonacci_tail": float(np.mean(f_fib[1000:])),
        }

    mean_curve_unp = np.mean(all_fid_unprotected, axis=0)
    mean_curve_std = np.mean(all_fid_standard, axis=0)
    mean_curve_fib = np.mean(all_fid_fibonacci, axis=0)

    steady_unprotected = float(np.mean(mean_curve_unp[1000:]))
    steady_standard = float(np.mean(mean_curve_std[1000:]))
    steady_fibonacci = float(np.mean(mean_curve_fib[1000:]))
    protection_gain = steady_fibonacci / max(steady_unprotected, 1e-6)

    metrics = {
        "noise_model": {
            "type": "Composite Standard Qudit Noise (Amplitude Damping + Pure Dephasing + Core Leakage)",
            "gamma_damping": gamma_damp,
            "gamma_dephasing": gamma_dephase,
            "gamma_leakage": gamma_leak,
        },
        "average_bloch_steady_fidelity_unprotected": steady_unprotected,
        "average_bloch_steady_fidelity_standard_qec": steady_standard,
        "average_bloch_steady_fidelity_fibonacci_qec": steady_fibonacci,
        "quantum_survival_gain_factor": float(protection_gain),
        "break_even_achieved": bool(steady_fibonacci > steady_standard and steady_fibonacci > steady_unprotected),
        "per_bloch_state_metrics": per_state_summary,
    }

    with open("results/fidelity_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=150)

    ax1.plot(tau_grid, mean_curve_unp, color="#7f7f7f", linestyle="--", linewidth=1.6,
             label=f"Unprotected Free Decay (Mean: {steady_unprotected:.3f})")
    ax1.plot(tau_grid, mean_curve_std, color="#ff7f0e", linewidth=1.8,
             label=f"Standard Uniform QEC (Mean: {steady_standard:.3f})")
    ax1.plot(tau_grid, mean_curve_fib, color="#2ca02c", linewidth=2.2,
             label=f"Fibonacci Passive QEC (Mean: {steady_fibonacci:.3f})")
    ax1.fill_between(tau_grid, mean_curve_unp, mean_curve_fib, color="#2ca02c", alpha=0.12,
                     label=f"Protection Gain ({protection_gain:.2f}x)")

    ax1.set_title("6-State Bloch Average Fidelity (Damping + Dephasing + Leakage)")
    ax1.set_xlabel("Time (tau)")
    ax1.set_ylabel("Average Logical Fidelity")
    ax1.set_ylim(0.0, 1.05)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower left", fontsize=8.5, framealpha=0.9)

    for label, f_curve in zip(bloch_states.keys(), all_fid_fibonacci):
        ax2.plot(tau_grid, f_curve, linewidth=1.5, alpha=0.85, label=label)

    ax2.set_title("Fibonacci QEC Performance Across All 6 Bloch Poles")
    ax2.set_xlabel("Fibonacci Fractal Time (tau)")
    ax2.set_ylabel("State Fidelity")
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower left", fontsize=8.5, framealpha=0.9)

    plt.tight_layout()
    plt.savefig("results/fidelity_recovery.png")
    plt.close(fig)

    rows = [
        "\n### Standard Qudit Noise Stress Test (Damping + Dephasing + Leakage)\n",
        "| Architecture Mode | Avg. Bloch Steady Fidelity | Protection Gain vs. Unprotected |",
        "| :--- | :--- | :--- |",
        f"| **Unprotected (Free Decay)** | `{steady_unprotected:.4f}` | `1.00x (Baseline)` |",
        f"| **Standard Uniform QEC** | `{steady_standard:.4f}` | `{steady_standard / max(steady_unprotected, 1e-6):.2f}x` |",
        f"| **Fibonacci Passive QEC (Ours)** | **`{steady_fibonacci:.4f}`** | **`{protection_gain:.2f}x`** |\n",
    ]
    summary_file = os.getenv("GITHUB_STEP_SUMMARY", "results/summary.md")
    with open(summary_file, "a") as f:
        f.write("\n".join(rows))


if __name__ == "__main__":
    main()
