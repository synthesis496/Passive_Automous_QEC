import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fermison_hardware_compiler import FibonacciHardwareCompiler
from scripts.test_fidelity import get_logical_bloch_states, state_fidelity


def main():
    os.makedirs("results", exist_ok=True)

    duration_ns = 5000.0
    dt_ns = 5.0
    T1_us = 15.0
    T2_us = 10.0

    compiler_unprot = FibonacciHardwareCompiler(
        d=5,
        duration_ns=duration_ns,
        dt_ns=dt_ns,
        anharmonicity_mhz=-250.0,
        drive_mhz=0.0,
        coupling_mhz=0.0,
        pump_mhz=0.0,
        T1_us=T1_us,
        T2_us=T2_us,
        realistic_transmon=True,
    )

    compiler_base = FibonacciHardwareCompiler(
        d=5,
        duration_ns=duration_ns,
        dt_ns=dt_ns,
        anharmonicity_mhz=-250.0,
        drive_mhz=45.0,
        coupling_mhz=35.0,
        pump_mhz=20.0,
        T1_us=T1_us,
        T2_us=T2_us,
        realistic_transmon=False,
    )

    compiler_real = FibonacciHardwareCompiler(
        d=5,
        duration_ns=duration_ns,
        dt_ns=dt_ns,
        anharmonicity_mhz=-250.0,
        drive_mhz=45.0,
        coupling_mhz=35.0,
        pump_mhz=20.0,
        T1_us=T1_us,
        T2_us=T2_us,
        realistic_transmon=True,
    )

    compiler_real.export_pulse_schedule("results/awg_fibonacci_schedule.json")
    wf = compiler_real.compile_awg_waveforms()

    bloch_states = get_logical_bloch_states(d=5)
    fidelities_unprot = []
    fidelities_base = []
    leakages_base = []
    fidelities_real = []
    leakages_real = []
    I_minus_P = compiler_real.I_minus_P

    for label, rho_A0 in bloch_states.items():
        t_ns, traj_unprot_ideal = compiler_unprot.simulate_hardware_evolution(rho_A0, include_hardware_noise=False)
        _, traj_unprot_noisy = compiler_unprot.simulate_hardware_evolution(rho_A0, include_hardware_noise=True)

        _, traj_ideal = compiler_base.simulate_hardware_evolution(rho_A0, include_hardware_noise=False)
        _, traj_noisy_base = compiler_base.simulate_hardware_evolution(rho_A0, include_hardware_noise=True)
        _, traj_noisy_real = compiler_real.simulate_hardware_evolution(rho_A0, include_hardware_noise=True)

        f_unprot = [state_fidelity(traj_unprot_ideal[k], traj_unprot_noisy[k]) for k in range(len(t_ns))]
        fidelities_unprot.append(f_unprot)

        f_base = [state_fidelity(traj_ideal[k], traj_noisy_base[k]) for k in range(len(t_ns))]
        l_base = [float(np.real(np.trace(I_minus_P @ rho))) for rho in traj_noisy_base]
        fidelities_base.append(f_base)
        leakages_base.append(l_base)

        f_real = [state_fidelity(traj_ideal[k], traj_noisy_real[k]) for k in range(len(t_ns))]
        l_real = [float(np.real(np.trace(I_minus_P @ rho))) for rho in traj_noisy_real]
        fidelities_real.append(f_real)
        leakages_real.append(l_real)

    mean_fid_unprot = np.mean(fidelities_unprot, axis=0)
    mean_fid_base = np.mean(fidelities_base, axis=0)
    mean_leak_base = np.mean(leakages_base, axis=0)
    mean_fid_real = np.mean(fidelities_real, axis=0)
    mean_leak_real = np.mean(leakages_real, axis=0)

    mid = len(t_ns) // 2
    summary = {
        "hardware_specs": {
            "anharmonicity_MHz": -250.0,
            "T1_us": T1_us,
            "T2_us": T2_us,
            "sample_rate_GSps": round(1.0 / dt_ns, 4),
            "total_duration_ns": float(t_ns[-1]),
        },
        "unprotected_transmon_fidelity": float(np.mean(mean_fid_unprot[mid:])),
        "mean_transmon_qudit_fidelity": float(np.mean(mean_fid_base[mid:])),
        "steady_leakage_percent": float(np.mean(mean_leak_base[mid:]) * 100.0),
        "realistic_transmon_fidelity": float(np.mean(mean_fid_real[mid:])),
        "realistic_transmon_leakage_percent": float(np.mean(mean_leak_real[mid:]) * 100.0),
    }

    with open("results/hardware_compiler_metrics.json", "w") as f:
        json.dump(summary, f, indent=4)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=150)

    ax1.plot(wf["time_ns"], wf["I_drive_MHz"], color="#1f77b4", linewidth=1.2, label="I-Channel Drive (MHz)")
    ax1.plot(wf["time_ns"], wf["Q_coupler_MHz"], color="#ff7f0e", linewidth=1.2, label="Q-Channel Cross-Coupler (MHz)")
    ax1.set_title("Compiled AWG Microwave Pulse Schedule")
    ax1.set_xlabel("Hardware Time (ns)")
    ax1.set_ylabel("Pulse Amplitude (MHz)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=9)

    ax2.plot(t_ns, mean_fid_unprot * 100.0, color="#7f7f7f", linestyle="-.", linewidth=1.8,
             label=f"Unprotected Transmon ({summary['unprotected_transmon_fidelity']*100:.2f}%)")
    ax2.plot(t_ns, mean_fid_base * 100.0, color="#2ca02c", linewidth=2.0,
             label=f"Baseline QEC Fidelity ({summary['mean_transmon_qudit_fidelity']*100:.2f}%)")
    ax2.plot(t_ns, mean_fid_real * 100.0, color="#1f77b4", linewidth=2.0,
             label=f"Realistic Transmon QEC ({summary['realistic_transmon_fidelity']*100:.2f}%)")
    ax2.plot(t_ns, mean_leak_real * 100.0, color="#d62728", linestyle="--", linewidth=1.6,
             label=f"Realistic Leakage ({summary['realistic_transmon_leakage_percent']:.2f}%)")
    ax2.set_title(f"Harsh Transmon Stress Test (T1={T1_us:.0f}us, T2={T2_us:.0f}us)")
    ax2.set_xlabel("Accumulated Sturmian Evolution Time (ns)")
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0.0, 102.0)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower left", fontsize=8.5)

    plt.tight_layout()
    plt.savefig("results/hardware_pulse_benchmark.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
