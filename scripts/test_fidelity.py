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


def main():
    os.makedirs("results", exist_ok=True)

    # 1. สร้างสถานะบริสุทธิ์เป้าหมายในแกนกลาง |psi> = (|1> + |3>) / sqrt(2)
    psi_target = np.zeros(5, dtype=complex)
    psi_target[1] = 1.0 / np.sqrt(2.0)
    psi_target[3] = 1.0 / np.sqrt(2.0)
    rho_clean = np.outer(psi_target, psi_target.conj())

    # 2. จำลองการเกิด Error (ข้อมูลรั่วไหลออกไปที่ |0>, |2>, |4> 40%)
    rho_err = np.zeros((5, 5), dtype=complex)
    rho_err[0, 0] = 0.2
    rho_err[2, 2] = 0.1
    rho_err[4, 4] = 0.1
    rho_noisy = 0.6 * rho_clean + rho_err

    # 3. รันจำลองเทียบกันระหว่างสถานะปกติ vs สถานะที่โดน Error
    arch_clean = FermisonArchitecture()
    arch_clean.rho0 = rho_clean
    tau_grid = arch_clean.get_fibonacci_time_grid()
    traj_clean = arch_clean.evolve_trajectory()

    arch_noisy = FermisonArchitecture()
    arch_noisy.rho0 = rho_noisy
    traj_noisy = arch_noisy.evolve_trajectory()

    # 4. คำนวณค่า Fidelity ตลอดช่วงเวลา
    fidelities = [
        state_fidelity(traj_clean[t], traj_noisy[t])
        for t in range(len(traj_clean))
    ]

    # 5. บันทึกค่าตัวเลขลง JSON ในโฟลเดอร์ results/
    fidelity_metrics = {
        "initial_fidelity": float(fidelities[0]),
        "final_fidelity": float(fidelities[-1]),
        "max_fidelity": float(np.max(fidelities)),
    }
    with open("results/fidelity_metrics.json", "w") as f:
        json.dump(fidelity_metrics, f, indent=4)

    # 6. วาดกราฟและบันทึกลง results/fidelity_recovery.png
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.plot(tau_grid, fidelities, color="#2ca02c", linewidth=1.8, label="State Fidelity F(rho_clean, rho_noisy)")
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_title("Passive Autonomous State Fidelity Recovery")
    ax.set_xlabel("Fibonacci Fractal Time (tau)")
    ax.set_ylabel("Fidelity")
    ax.set_ylim(0.5, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig("results/fidelity_recovery.png")
    plt.close(fig)

    # 7. เขียนสรุปผลลงในหน้า GitHub Actions Summary
    summary_md = f"""
### Passive Autonomous QEC — State Fidelity Recovery

| Metric | Value |
| :--- | :--- |
| **Initial Fidelity (After Error)** | `{fidelity_metrics['initial_fidelity']:.6f}` |
| **Final Fidelity (Recovered)** | `{fidelity_metrics['final_fidelity']:.6f}` |
| **Peak Fidelity** | `{fidelity_metrics['max_fidelity']:.6f}` |
"""
    summary_file = os.getenv("GITHUB_STEP_SUMMARY", "results/summary.md")
    with open(summary_file, "a") as f:
        f.write(summary_md)


if __name__ == "__main__":
    main()
