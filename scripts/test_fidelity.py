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


def build_environmental_noise_superoperator(engine, gamma_err):
    """สร้างตัวดำเนินการสัญญาณรบกวนต่อเนื่องจากสภาพแวดล้อม (Amplitude & Phase Leakage)"""
    d = engine.d
    L_noise_super = np.zeros((d**2, d**2), dtype=complex)
    # จำลองการรั่วไหลจากแกนกลาง (|1>, |3>) ออกไปยังสถานะขยะ (|0>, |2>, |4>)
    leak_pairs = [(0, 1), (2, 1), (2, 3), (4, 3)]
    for target, source in leak_pairs:
        L_jump = np.zeros((d, d), dtype=complex)
        L_jump[target, source] = np.sqrt(gamma_err / 2.0)
        L_noise_super += engine._build_lindblad(L_jump)
    return L_noise_super


def evolve_with_noise(arch, rho0, L_noise_super, mode="fibonacci"):
    """จำลองวิวัฒนาการของระบบภายใต้การโจมตีของสัญญาณรบกวนต่อเนื่อง"""
    eng = arch.engine
    steps = arch.steps
    dt_fib = eng.fibonacci_time_steps(steps)
    tau_nodes = np.cumsum(dt_fib) - dt_fib

    if mode == "unprotected":
        # 1. ไม่มีการป้องกัน (มีแค่ Hamiltonian หมุนตามธรรมชาติ + สัญญาณรบกวน)
        dt_uniform = np.full(steps, np.mean(dt_fib))
        L_total = eng.H_super[None, :, :] + L_noise_super[None, :, :]
        propagators = la.expm(L_total * dt_uniform[:, None, None])

    elif mode == "standard":
        # 2. ระบบ QEC แบบมาตรฐาน (เดินเวลาสม่ำเสมอ ไม่มีการมอดูเลตแบบฟีโบนัชชี)
        dt_uniform = np.full(steps, np.mean(dt_fib))
        L_total = (
            eng.H_super[None, :, :]
            + eng.H_twist_super[None, :, :]
            + eng.L_super_base[None, :, :]
            + L_noise_super[None, :, :]
        )
        propagators = la.expm(L_total * dt_uniform[:, None, None])

    elif mode == "fibonacci":
        # 3. ระบบ Fibonacci Passive QEC ของคุณ (เปิดครบทุกกลไก)
        gate_heal = eng.t_fib_total(tau_nodes)[:, None, None]
        gate_drive = (1.0 + eng.t_fib_fold(tau_nodes))[:, None, None]
        gate_mirror = eng.t_fib_sym(tau_nodes)[:, None, None]
        L_total = (
            gate_drive * eng.H_super[None, :, :]
            + gate_mirror * eng.H_twist_super[None, :, :]
            + gate_heal * eng.L_super_base[None, :, :]
            + L_noise_super[None, :, :]
        )
        propagators = la.expm(L_total * dt_fib[:, None, None])

    # คำนวณ Trajectory
    traj = np.empty((steps + 1, eng.d, eng.d), dtype=complex)
    traj[0] = rho0
    vec = rho0.flatten()
    for i in range(steps):
        vec = propagators[i] @ vec
        traj[i + 1] = vec.reshape((eng.d, eng.d))
    return traj


def main():
    os.makedirs("results", exist_ok=True)

    # ตั้งค่าพารามิเตอร์ให้เหมาะสมกับการกู้คืนความเร็วสูง
    arch = FermisonArchitecture(gamma=0.65, dt=0.01, steps=2000, N=32, beta=1.8, sigma=0.08, alpha=0.5)
    tau_grid = arch.get_fibonacci_time_grid()

    # 1. เริ่มต้นด้วยข้อมูลควอนตัมที่สมบูรณ์ 100% (Logical Superposition State)
    psi0 = np.zeros(5, dtype=complex)
    psi0[1] = 1.0 / np.sqrt(2.0)
    psi0[3] = 1.0 / np.sqrt(2.0)
    rho0 = np.outer(psi0, psi0.conj())

    # 2. สร้างวิวัฒนาการในอุดมคติ (Ideal Target Trajectory ที่ไม่มี Noise และมีแค่การหมุนของระบบ)
    eng = arch.engine
    dt_fib = eng.fibonacci_time_steps(arch.steps)
    tau_nodes = np.cumsum(dt_fib) - dt_fib
    gate_drive = (1.0 + eng.t_fib_fold(tau_nodes))[:, None, None]
    gate_mirror = eng.t_fib_sym(tau_nodes)[:, None, None]
    L_ideal = gate_drive * eng.H_super[None, :, :] + gate_mirror * eng.H_twist_super[None, :, :]
    props_ideal = la.expm(L_ideal * dt_fib[:, None, None])

    traj_ideal = np.empty((arch.steps + 1, 5, 5), dtype=complex)
    traj_ideal[0] = rho0
    vec = rho0.flatten()
    for i in range(arch.steps):
        vec = props_ideal[i] @ vec
        traj_ideal[i + 1] = vec.reshape((5, 5))

    # 3. ใส่สัญญาณรบกวนจากสิ่งแวดล้อมอย่างต่อเนื่อง (Continuous Noise Rate)
    gamma_err = 0.08
    L_noise = build_environmental_noise_superoperator(eng, gamma_err)

    traj_unprotected = evolve_with_noise(arch, rho0, L_noise, mode="unprotected")
    traj_standard = evolve_with_noise(arch, rho0, L_noise, mode="standard")
    traj_fibonacci = evolve_with_noise(arch, rho0, L_noise, mode="fibonacci")

    # 4. คำนวณค่า Fidelity เทียบกับอุดมคติตลอดเวลา
    fid_unprotected = [state_fidelity(traj_ideal[t], traj_unprotected[t]) for t in range(len(tau_grid))]
    fid_standard = [state_fidelity(traj_ideal[t], traj_standard[t]) for t in range(len(tau_grid))]
    fid_fibonacci = [state_fidelity(traj_ideal[t], traj_fibonacci[t]) for t in range(len(tau_grid))]

    # คำนวณค่าเฉลี่ย Fidelity ช่วงครึ่งหลัง (Steady-state Survival) และ Break-even Gain
    steady_unprotected = float(np.mean(fid_unprotected[1000:]))
    steady_standard = float(np.mean(fid_standard[1000:]))
    steady_fibonacci = float(np.mean(fid_fibonacci[1000:]))
    protection_gain = steady_fibonacci / max(steady_unprotected, 1e-6)

    metrics = {
        "environmental_noise_rate": gamma_err,
        "steady_fidelity_unprotected": steady_unprotected,
        "steady_fidelity_standard_qec": steady_standard,
        "steady_fidelity_fibonacci_qec": steady_fibonacci,
        "quantum_survival_gain_factor": float(protection_gain),
        "break_even_achieved": bool(steady_fibonacci > steady_standard and steady_fibonacci > steady_unprotected),
    }

    with open("results/fidelity_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    # 5. พล็อตกราฟเปรียบเทียบ 3 เส้นระดับงานวิจัย
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    ax.plot(tau_grid, fid_unprotected, color="#7f7f7f", linestyle="--", linewidth=1.6,
            label=f"Unprotected Free Decay (Mean: {steady_unprotected:.3f})")
    ax.plot(tau_grid, fid_standard, color="#ff7f0e", linewidth=1.8,
            label=f"Standard Uniform QEC (Mean: {steady_standard:.3f})")
    ax.plot(tau_grid, fid_fibonacci, color="#2ca02c", linewidth=2.2,
            label=f"Fibonacci Passive QEC (Mean: {steady_fibonacci:.3f})")

    ax.fill_between(tau_grid, fid_unprotected, fid_fibonacci, color="#2ca02c", alpha=0.12,
                    label=f"Quantum Protection Gain ({protection_gain:.2f}x)")

    ax.set_title("Continuous Noise Stress Test: Fibonacci Passive QEC vs. Baselines")
    ax.set_xlabel("Fibonacci Fractal Time (tau)")
    ax.set_ylabel("Logical State Fidelity")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", framealpha=0.9)

    plt.tight_layout()
    plt.savefig("results/fidelity_recovery.png")
    plt.close(fig)

    # 6. เขียนสรุปลง GitHub Actions Summary
    summary_md = f"""
### Continuous Noise Stress Test — Break-Even Benchmark

| Architecture Mode | Steady-State Fidelity | Protection Gain vs. Unprotected |
| :--- | :--- | :--- |
| **Unprotected (Free Decay)** | `{steady_unprotected:.4f}` | `1.00x (Baseline)` |
| **Standard Uniform QEC** | `{steady_standard:.4f}` | `{steady_standard / max(steady_unprotected, 1e-6):.2f}x` |
| **Fibonacci Passive QEC (Ours)** | **`{steady_fibonacci:.4f}`** | **`{protection_gain:.2f}x`** |
"""
    summary_file = os.getenv("GITHUB_STEP_SUMMARY", "results/summary.md")
    with open(summary_file, "a") as f:
        f.write(summary_md)


if __name__ == "__main__":
    main()
