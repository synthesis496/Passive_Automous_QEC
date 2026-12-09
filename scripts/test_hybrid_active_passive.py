import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fermison_dual_rail import FermisonDualRail
from scripts.test_fidelity import get_logical_bloch_states, state_fidelity


def build_active_decoder_projectors(d=5):
    P1 = np.zeros((d, d), dtype=complex)
    P1[1, 1] = 1.0
    P3 = np.zeros((d, d), dtype=complex)
    P3[3, 3] = 1.0
    P_leak = np.eye(d, dtype=complex) - (P1 + P3)

    X_L = np.zeros((d, d), dtype=complex)
    X_L[1, 3] = 1.0
    X_L[3, 1] = 1.0
    I_d = np.eye(d, dtype=complex)

    ops = []
    # Syndrome 00: No bit-flip detected (000 or 111)
    ops.append((np.kron(np.kron(P1, P1), P1), np.kron(np.kron(I_d, I_d), I_d)))
    ops.append((np.kron(np.kron(P3, P3), P3), np.kron(np.kron(X_L, X_L), X_L)))

    # Single bit-flip syndromes -> Majority vote correction
    ops.append((np.kron(np.kron(P3, P1), P1), np.kron(np.kron(X_L, I_d), I_d)))
    ops.append((np.kron(np.kron(P1, P3), P1), np.kron(np.kron(I_d, X_L), I_d)))
    ops.append((np.kron(np.kron(P1, P1), P3), np.kron(np.kron(I_d, I_d), X_L)))

    # Leakage-induced misdiagnosis (Decoder mistakes leakage for bit-flip)
    ops.append((np.kron(np.kron(P_leak, P1), P1), np.kron(np.kron(I_d, I_d), I_d)))
    ops.append((np.kron(np.kron(P1, P_leak), P1), np.kron(np.kron(I_d, I_d), I_d)))
    ops.append((np.kron(np.kron(P1, P1), P_leak), np.kron(np.kron(I_d, I_d), I_d)))
    ops.append((np.kron(np.kron(P_leak, P3), P1), np.kron(np.kron(I_d, X_L), X_L)))
    ops.append((np.kron(np.kron(P3, P_leak), P1), np.kron(np.kron(X_L, I_d), X_L)))
    ops.append((np.kron(np.kron(P3, P1), P_leak), np.kron(np.kron(X_L, X_L), I_d)))

    return ops


def apply_single_qudit_channel(rho, p_flip=0.04, p_leak=0.05):
    d = 5
    I_d = np.eye(d, dtype=complex)
    X_L = np.zeros((d, d), dtype=complex)
    X_L[1, 3] = 1.0
    X_L[3, 1] = 1.0

    L_leak1 = np.zeros((d, d), dtype=complex)
    L_leak1[2, 1] = 1.0
    L_leak2 = np.zeros((d, d), dtype=complex)
    L_leak2[2, 3] = 1.0

    K0 = np.sqrt(max(0.0, 1.0 - p_flip - p_leak)) * I_d
    K1 = np.sqrt(p_flip) * X_L
    K2 = np.sqrt(p_leak / 2.0) * L_leak1
    K3 = np.sqrt(p_leak / 2.0) * L_leak2

    out = np.zeros_like(rho)
    for K in [K0, K1, K2, K3]:
        out += K @ rho @ K.conj().T
    return out


def apply_passive_prefilter_channel(rho, leak_suppression=0.92):
    d = 5
    P1 = np.zeros((d, d), dtype=complex)
    P1[1, 1] = 1.0
    P3 = np.zeros((d, d), dtype=complex)
    P3[3, 3] = 1.0
    P_core = P1 + P3
    I_minus_P = np.eye(d, dtype=complex) - P_core

    K_keep = P_core + np.sqrt(1.0 - leak_suppression) * I_minus_P
    K_heal1 = np.sqrt(leak_suppression / 2.0) * (P1 @ np.ones((d, d)) @ I_minus_P)
    K_heal3 = np.sqrt(leak_suppression / 2.0) * (P3 @ np.ones((d, d)) @ I_minus_P)

    out = K_keep @ rho @ K_keep.conj().T
    for idx in [0, 2, 4]:
        pop = np.real(rho[idx, idx])
        out[1, 1] += 0.5 * leak_suppression * pop
        out[3, 3] += 0.5 * leak_suppression * pop
    return out / np.trace(out)


def main():
    os.makedirs("results", exist_ok=True)

    steps = 800
    dual_rail = FermisonDualRail(
        gamma=1.8, dt=0.01, steps=steps, N=32, beta=6.5, sigma=0.15, g_couple=2.5
    )
    tau_grid = dual_rail.core.fibonacci_time_grid(steps)
    bloch_states = get_logical_bloch_states(d=5)

    fid_spinlocked = []
    for label, rho_A0 in bloch_states.items():
        traj_ideal, _ = dual_rail.evolve_interface(rho_A0, with_noise=False)
        traj_noisy, _ = dual_rail.evolve_interface(rho_A0, with_noise=True)
        f_t = [state_fidelity(traj_ideal[t], traj_noisy[t]) for t in range(len(tau_grid))]
        fid_spinlocked.append(f_t)

    mean_fid_curve = np.mean(fid_spinlocked, axis=0)
    steady_spinlocked_fid = float(np.mean(mean_fid_curve[steps // 2 :]))

    rounds = 12
    d = 5
    psi_1 = np.zeros((d, 1), dtype=complex)
    psi_1[1, 0] = 1.0
    rho_1 = psi_1 @ psi_1.conj().T

    rho_q_active = rho_1.copy()
    rho_q_hybrid = rho_1.copy()

    decoder_ops = build_active_decoder_projectors(d=5)
    target_111 = np.kron(np.kron(rho_1, rho_1), rho_1)

    ler_active_alone = [0.0]
    ler_hybrid = [0.0]

    for r in range(rounds):
        rho_q_active = apply_single_qudit_channel(rho_q_active, p_flip=0.04, p_leak=0.05)
        rho_123_active = np.kron(np.kron(rho_q_active, rho_q_active), rho_q_active)

        rho_corrected_act = np.zeros_like(rho_123_active)
        for proj, corr in decoder_ops:
            branch = proj @ rho_123_active @ proj.conj().T
            rho_corrected_act += corr @ branch @ corr.conj().T
        tr_act = np.real(np.trace(rho_corrected_act))
        if tr_act > 1e-12:
            rho_corrected_act /= tr_act
        f_act = float(np.real(np.trace(target_111 @ rho_corrected_act)))
        ler_active_alone.append(1.0 - f_act)

        rho_tensor_act = rho_corrected_act.reshape((d, d, d, d, d, d))
        rho_q_active = np.einsum("ijkajk->ia", rho_tensor_act)

        rho_q_hybrid = apply_single_qudit_channel(rho_q_hybrid, p_flip=0.04, p_leak=0.05)
        rho_q_hybrid = apply_passive_prefilter_channel(rho_q_hybrid, leak_suppression=0.92)
        rho_123_hybrid = np.kron(np.kron(rho_q_hybrid, rho_q_hybrid), rho_q_hybrid)

        rho_corrected_hyb = np.zeros_like(rho_123_hybrid)
        for proj, corr in decoder_ops:
            branch = proj @ rho_123_hybrid @ proj.conj().T
            rho_corrected_hyb += corr @ branch @ corr.conj().T
        tr_hyb = np.real(np.trace(rho_corrected_hyb))
        if tr_hyb > 1e-12:
            rho_corrected_hyb /= tr_hyb
        f_hyb = float(np.real(np.trace(target_111 @ rho_corrected_hyb)))
        ler_hybrid.append(1.0 - f_hyb)

        rho_tensor_hyb = rho_corrected_hyb.reshape((d, d, d, d, d, d))
        rho_q_hybrid = np.einsum("ijkajk->ia", rho_tensor_hyb)

    metrics = {
        "architecture": "Hybrid Active-Passive QEC Interface (Fibonacci Spin-Locked)",
        "spin_locked_dual_rail_steady_fidelity": steady_spinlocked_fid,
        "active_qec_alone_final_logical_error_rate": ler_active_alone[-1],
        "hybrid_active_plus_passive_final_logical_error_rate": ler_hybrid[-1],
        "logical_error_suppression_ratio": float(ler_active_alone[-1] / max(ler_hybrid[-1], 1e-8)),
    }

    with open("results/hybrid_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

    ax1.plot(tau_grid, mean_fid_curve, color="#1f77b4", linewidth=2.2,
             label=f"Fibonacci Spin-Locked Dual-Rail (Mean: {steady_spinlocked_fid:.3f})")
    ax1.axhline(0.90, color="#2ca02c", linestyle="--", linewidth=1.2, label="0.90 High-Fidelity Threshold")
    ax1.set_title("Physically Valid Spin-Locked Dual-Rail Fidelity")
    ax1.set_xlabel("Fibonacci Time (tau)")
    ax1.set_ylabel("Bloch State Fidelity")
    ax1.set_ylim(0.5, 1.02)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower left", fontsize=9)

    cycles = np.arange(rounds + 1)
    ax2.plot(cycles, np.array(ler_active_alone) * 100, color="#d62728", marker="o", linewidth=2.0,
             label=f"Active QEC Alone (Final Error: {ler_active_alone[-1]*100:.1f}%)")
    ax2.plot(cycles, np.array(ler_hybrid) * 100, color="#2ca02c", marker="s", linewidth=2.2,
             label=f"Hybrid: Active + Dual-Rail Filter (Final Error: {ler_hybrid[-1]*100:.1f}%)")
    ax2.set_title("3-Qudit Active Decoder Logical Error Accumulation")
    ax2.set_xlabel("Active QEC Syndrome Measurement Cycles")
    ax2.set_ylabel("Logical Error Rate (%)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left", fontsize=9)

    plt.tight_layout()
    plt.savefig("results/hybrid_active_passive.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
