import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fermison_architecture import FermisonArchitecture


def main():
    os.makedirs("results", exist_ok=True)

    arch = FermisonArchitecture(gamma=0.1, dt=0.01, steps=1000, N=32, beta=1.2, sigma=0.05, alpha=0.5)
    tau_grid = arch.get_fibonacci_time_grid()
    traj = arch.evolve_trajectory()
    rho_final = traj[-1]

    populations = np.real(np.diagonal(traj, axis1=1, axis2=2))
    coherence_01 = traj[:, 0, 1]
    gate_total = arch.engine.t_fib_total(tau_grid)
    gate_sym = arch.engine.t_fib_sym(tau_grid)
    gate_fold = arch.engine.t_fib_fold(tau_grid)

    omega_grid = np.linspace(0.1, 25.0, 400)
    spectral_density = arch.get_spectral_density(omega_grid)

    metrics = {
        "limit_cycle_valid": bool(arch.validate_limit_cycle()),
        "no_traps_valid": bool(arch.validate_no_traps()),
        "convergence_valid": bool(arch.validate_convergence()),
        "blueprint_symmetries_valid": bool(arch.validate_blueprint_symmetries(rho_final)),
        "knill_laflamme_valid": bool(arch.engine.check_knill_laflamme()),
        "mirror_conservation_valid": bool(arch.engine.check_mirror_conservation_law(rho_final)),
        "total_fibonacci_time": float(tau_grid[-1]),
        "trace_final_state": float(np.real(np.trace(rho_final))),
        "final_populations": populations[-1].tolist(),
        "attractor_subspace_weight": float(np.sum(populations[-1, :2])),
    }

    with open("results/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

    for state_idx in range(5):
        axes[0].plot(tau_grid, populations[:, state_idx], label=f"State |{state_idx}>", linewidth=1.8)
    axes[0].set_title("State Populations over Fibonacci Fractal Time")
    axes[0].set_xlabel("Fibonacci Fractal Time (tau)")
    axes[0].set_ylabel("Population")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    tail_start = len(traj) // 2
    axes[1].plot(
        np.real(coherence_01[tail_start:]),
        np.imag(coherence_01[tail_start:]),
        color="#d62728",
        linewidth=1.5,
    )
    axes[1].set_title("Attractor Limit Cycle Orbit (Re vs Im Coherence)")
    axes[1].set_xlabel("Re(rho_01)")
    axes[1].set_ylabel("Im(rho_01)")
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
### Passive Autonomous QEC — Full Blueprint Simulation Results

| Blueprint Validation Metric | Status / Value |
| :--- | :--- |
| **Limit Cycle Orbit (Delta Q = 0)** | `{metrics['limit_cycle_valid']}` |
| **No-Traps Condition** | `{metrics['no_traps_valid']}` |
| **Spectral Convergence** | `{metrics['convergence_valid']}` |
| **All Blueprint Symmetries & Laws** | `{metrics['blueprint_symmetries_valid']}` |
| **Knill-Laflamme Condition (P E_a^dag E_b P = C_ab P)** | `{metrics['knill_laflamme_valid']}` |
| **Mirror Conservation Law** | `{metrics['mirror_conservation_valid']}` |
| **Total Fibonacci Time (tau_max)** | `{metrics['total_fibonacci_time']:.4f}` |
| **Trace(rho_final)** | `{metrics['trace_final_state']:.6f}` |
| **Attractor Subspace Weight (P0 + P1)** | `{metrics['attractor_subspace_weight']:.6f}` |

**Final State Populations (|0> to |4>):**
`{[round(p, 5) for p in metrics['final_populations']]}`
"""
    summary_file = os.getenv("GITHUB_STEP_SUMMARY", "results/summary.md")
    with open(summary_file, "a") as f:
        f.write(summary_md)


if __name__ == "__main__":
    main()
