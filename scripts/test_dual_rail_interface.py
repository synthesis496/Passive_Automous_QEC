import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg as la

from fermison_dual_rail import FermisonDualRail
from scripts.test_fidelity import (
    build_propagators_for_mode,
    build_standard_qudit_noise_superoperator,
    get_logical_bloch_states,
    propagate_trajectory,
    state_fidelity,
)
from fermison_architecture import FermisonArchitecture


def compute_leakage(traj, P_op):
    """Computes population leaked outside the logical subspace P = |1><1| + |3><3|."""
    I_minus_P = np.eye(P_op.shape[0], dtype=complex) - P_op
    return np.array([float(np.real(np.trace(I_minus_P @ rho))) for rho in traj])


def main():
    os.makedirs("results", exist_ok=True)

    steps = 1200  # Optimized step count for 25D superoperator propagation
    dt = 0.01
    gamma = 0.65
    beta = 1.8
    sigma = 0.08
    g_couple = 0.45

    print("Initializing Dual-Rail Helical Interface (25D)...")
    dual_rail = FermisonDualRail(
        gamma=gamma, dt=dt, steps=steps, N=32, beta=beta, sigma=sigma, g_couple=g_couple
    )
    tau_grid = dual_rail.core.fibonacci_time_grid(steps)

    # Single-Rail baseline for fair comparison on Rail A
    single_arch = FermisonArchitecture(
        gamma=gamma, dt=dt, steps=steps, N=32, beta=beta, sigma=sigma
    )
    L_noise_single = build_standard_qudit_noise_superoperator(
        single_arch.engine, gamma_damp=0.03, gamma_dephase=0.03, gamma_leak=0.04
    )
    props_single_fib = build_propagators_for_mode(single_arch, L_noise_single, mode="fibonacci")

    bloch_states = get_logical_bloch_states(d=5)
    P_op = dual_rail.core.P

    fid_single_all = []
    fid_dual_all = []
    leak_single_all = []
    leak_dual_all = []
    anti_cascade_all = []

    print("Running 6-Pole Bloch Interface Stress Test (Asymmetric Noise on Rail A)...")
    for label, rho_A0 in bloch_states.items():
        # 1. Ideal reference trajectory (noiseless dual-rail evolution)
        traj_ideal_A, _ = dual_rail.evolve_interface(rho_A0, with_noise=False)

        # 2. Noisy Dual-Rail trajectory (Noise injected ONLY on Rail A, protected by Rail B)
        traj_dual_A, res_anti = dual_rail.evolve_interface(rho_A0, with_noise=True)

        # 3. Noisy Single-Rail trajectory (1-rail Fibonacci QEC without Mirror Shadow Rail B)
        traj_single_A = propagate_trajectory(props_single_fib, rho_A0)

        f_single = [state_fidelity(traj_ideal_A[t], traj_single_A[t]) for t in range(len(tau_grid))]
        f_dual = [state_fidelity(traj_ideal_A[t], traj_dual_A[t]) for t in range(len(tau_grid))]

        fid_single_all.append(f_single)
        fid_dual_all.append(f_dual)
        leak_single_all.append(compute_leakage(traj_single_A, P_op))
        leak_dual_all.append(compute_leakage(traj_dual_A, P_op))
        anti_cascade_all.append(res_anti)

    mean_fid_single = np.mean(fid_single_all, axis=0)
    mean_fid_dual = np.mean(fid_dual_all, axis=0)
    mean_leak_single = np.mean(leak_single_all, axis=0)
    mean_leak_dual = np.mean(leak_dual_all, axis=0)
    mean_anti_res = np.mean(anti_cascade_all, axis=0)

    half = steps // 2
    steady_fid_single = float(np.mean(mean_fid_single[half:]))
    steady_fid_dual = float(np.mean(mean_fid_dual[half:]))
    steady_leak_single = float(np.mean(mean_leak_single[half:]))
    steady_leak_dual = float(np.mean(mean_leak_dual[half:]))
    final_anti_res = float(np.mean(mean_anti_res[half:]))

    metrics = {
        "architecture": "Dual-Rail Helical Fibonacci Interface (v2.0 Prototype)",
        "coupling_strength_g": g_couple,
        "steady_rail_a_fidelity_single_rail": steady_fid_single,
        "steady_rail_a_fidelity_dual_rail": steady_fid_dual,
        "dual_rail_fidelity_advantage": float(steady_fid_dual - steady_fid_single),
        "steady_leakage_population_single_rail": steady_leak_single,
        "steady_leakage_population_dual_rail": steady_leak_dual,
        "leakage_reduction_factor": float(steady_leak_single / max(steady_leak_dual, 1e-8)),
        "anti_cascade_steady_residual": final_anti_res,
    }

    with open("results/dual_rail_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    # Plotting 3-panel Interface Benchmark
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5), dpi=150)

    # Panel 1: Rail A Logical Fidelity
    ax1.plot(tau_grid, mean_fid_single, color="#ff7f0e", linestyle="--", linewidth=1.8,
             label=f"Single-Rail Fib QEC (Mean: {steady_fid_single:.3f})")
    ax1.plot(tau_grid, mean_fid_dual, color="#1f77b4", linewidth=2.2,
             label=f"Dual-Rail Helical Bus (Mean: {steady_fid_dual:.3f})")
    ax1.set_title("Rail A Output Fidelity (Active QEC Interface)")
    ax1.set_xlabel("Fibonacci Time (tau)")
    ax1.set_ylabel("Bloch State Fidelity")
    ax1.set_ylim(0.0, 1.05)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower left", fontsize=8.5)

    # Panel 2: Leakage Suppression (Pre-filter capability)
    ax2.plot(tau_grid, mean_leak_single * 100, color="#d62728", linestyle="--", linewidth=1.8,
             label=f"Single-Rail Leakage ({steady_leak_single*100:.2f}%)")
    ax2.plot(tau_grid, mean_leak_dual * 100, color="#2ca02c", linewidth=2.2,
             label=f"Dual-Rail Pre-Filter ({steady_leak_dual*100:.2f}%)")
    ax2.set_title("Leakage Error Suppression (Outside |1>, |3>)")
    ax2.set_xlabel("Fibonacci Time (tau)")
    ax2.set_ylabel("Leaked Population (%)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8.5)

    # Panel 3: Anti-Cascade Conservation Law
    ax3.plot(tau_grid, mean_anti_res, color="#9467bd", linewidth=2.0,
             label=f"Anti-Cascade Residual (Steady: {final_anti_res:.4f})")
    ax3.set_title("Cross-Rail Anti-Cascade Cancellation")
    ax3.set_xlabel("Fibonacci Time (tau)")
    ax3.set_ylabel("T_Fib * ||(I + M_cross) rho_AB||")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig("results/dual_rail_interface.png")
    plt.close(fig)
    print("Done! Saved results/dual_rail_metrics.json and results/dual_rail_interface.png")


if __name__ == "__main__":
    main()
