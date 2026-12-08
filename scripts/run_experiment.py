import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fermison_architecture import FermisonArchitecture


def main():
    os.makedirs("results", exist_ok=True)

    arch = FermisonArchitecture(gamma=0.25, dt=0.01, steps=2000, N=32, beta=1.8, sigma=0.05, alpha=0.5)
    tau_grid = arch.get_fibonacci_time_grid()
    traj = arch.evolve_trajectory()
    rho_final = traj[-1]

    populations = np.real(np.diagonal(traj, axis1=1, axis2=2))
    coherence_13 = traj[:, 1, 3]
    gate_total = arch.engine.t_fib_total(tau_grid)
    gate_sym = arch.engine.t_fib_sym(tau_grid)
    gate_fold = arch.engine.t_fib_fold(tau_grid)

    omega_grid = np.linspace(0.1, 25.0, 400)
    spectral_density = arch.get_spectral_density(omega_grid)

    odd_parity_weight = float(populations[-1, 1] + populations[-1, 3])
    even_parity_residual = float(populations[-1, 0] + populations[-1, 2] + populations[-1, 4])

    metrics = {
        "limit_cycle_valid": bool(arch.validate_limit_cycle()),
        "no_traps_valid": bool(arch.validate_no_traps()),
        "convergence_valid": bool(arch.validate_convergence()),
        "blueprint_symmetries_valid": bool(arch.validate_blueprint_symmetries(rho_final)),
        "mirror_conservation_valid": bool(arch.engine.check_mirror_conservation_law(rho_final)),
        "total_fibonacci_time": float(tau_grid[-1]),
        "trace_final_state": float(np.real(np.trace(rho_final))),
        "final_populations": populations[-1].tolist(),
        "odd_parity_core_weight_P1_P3": odd_parity_weight,
        "even_parity_residual_P0_P2_P4": even_parity_residual,
    }

    with open("results/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

    for state_idx in range(5):
        axes[0].plot(tau_grid, populations[:, state_idx], label=f"State |{state_idx}>", linewidth=1.8)
    axes[0].set_title("Parity -1 Folding into Odd-Parity Core (|1>, |3>)")
    axes[0].set_xlabel("Fibonacci Fractal Time (tau)")
    axes[0].set_ylabel("Population")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    tail_start = len(traj) // 3
    axes[1].plot(
        np.real(coherence_13[tail_start:]),
        np.imag(coherence_13[tail_start:]),
        color="#d62728",
        linewidth=1.5,
    )
    axes[1].set_title("2D Nonlinear Limit Cycle Orbit (Re vs Im rho_13)")
    axes[1].set_xlabel("Re(rho_13)")
    axes[1].set_ylabel("Im(rho_13)")
    axes[1].grid(True, alpha=0.3)
    axes[1].axis("equal")

    plt.tight_layout()
    plt.savefig("results/limit_cycle_evolution.png")
    plt.close(fig)

    fig_clock, axes_clock = plt.subplots(1, 2, figsize=(13, 4), dpi=150)
    axes_clock[0].plot(tau_grid, gate_total, label="T_Fib_total(tau)", color="#1f77b4", linewidth=1.2)
    axes_clock[0].plot(tau_grid, gate_sym, label="T_Fib_sym(tau)", color="#2ca02c", alpha=0.7, linewidth=1.0)
    axes_clock[0].plot(tau_grid, gate_fold, label="T_Fib_fold(tau)", color="#ff7f0e", alpha=0.7, linewidth=1.0)
    axes_clock[0].set_title("Fibonacci Fractal Time Gate Components")
    axes_clock[0].set_xlabel("Fibonacci Fractal Time (tau)")
    axes_clock[0].set_ylabel("Amplitude")
    axes_clock[0].grid(True, alpha=0.3)
    axes_clock[0].legend(loc="best")

    axes_clock[1].plot(omega_grid, spectral_density, color="#9467bd", linewidth=1.3)
    axes_clock[1].set_title("Quasi-Periodic Fibonacci Spectral Density Psi_phi(omega)")
    axes_clock[1].set_xlabel("Frequency (omega)")
    axes_clock[1].set_ylabel("Psi_phi(omega)")
    axes_clock[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/fibonacci_time_and_spectrum.png")
    plt.close(fig_clock)

    summary_md = f"""
### Passive Autonomous QEC — Parity -1 & Fibonacci Time Limit Cycle Results

| Blueprint Validation Metric | Status / Value |
| :--- | :--- |
| **Limit Cycle Orbit (Delta Q = 0)** | `{metrics['limit_cycle_valid']}` |
| **No-Traps Condition** | `{metrics['no_traps_valid']}` |
| **Spectral Convergence** | `{metrics['convergence_valid']}` |
| **All Blueprint Symmetries & Laws** | `{metrics['blueprint_symmetries_valid']}` |
| **Mirror Conservation Law** | `{metrics['mirror_conservation_valid']}` |
| **Total Fibonacci Time (tau_max)** | `{metrics['total_fibonacci_time']:.4f}` |
| **Trace(rho_final)** | `{metrics['trace_final_state']:.6f}` |
| **Odd-Parity Core Weight (P1 + P3)** | `{metrics['odd_parity_core_weight_P1_P3']:.6f}` |
| **Even-Parity Error Residual (P0 + P2 + P4)** | `{metrics['even_parity_residual_P0_P2_P4']:.6f}` |

**Final State Populations (|0> to |4>):**
`{[round(p, 5) for p in metrics['final_populations']]}`
"""
    summary_file = os.getenv("GITHUB_STEP_SUMMARY", "results/summary.md")
    with open(summary_file, "a") as f:
        f.write(summary_md)


if __name__ == "__main__":
    main()
