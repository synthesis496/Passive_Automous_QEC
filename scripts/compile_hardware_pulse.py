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

    compiler = FibonacciHardwareCompiler(
        d=5,
        duration_ns=400.0,
        dt_ns=0.5,
        anharmonicity_mhz=-250.0,
        drive_mhz=45.0,
        coupling_mhz=35.0,
        pump_mhz=20.0,
        T1_us=80.0,
        T2_us=60.0,
    )

    compiler.export_pulse_schedule("results/awg_fibonacci_schedule.json")
    wf = compiler.compile_awg_waveforms()

    bloch_states = get_logical_bloch_states(d=5)
    fidelities = []
    leakages = []
    I_minus_P = compiler.I_minus_P

    for label, rho_A0 in bloch_states.items():
        t_ns, traj_ideal = compiler.simulate_hardware_evolution(rho_A0, include_hardware_noise=False)
        _, traj_noisy = compiler.simulate_hardware_evolution(rho_A0, include_hardware_noise=True)

        f_t = [state_fidelity(traj_ideal[k], traj_noisy[k]) for k in range(len(t_ns))]
        l_t = [float(np.real(np.trace(I_minus_P @ rho))) for rho in traj_noisy]
        fidelities.append(f_t)
        leakages.append(l_t)

    mean_fid = np.mean(fidelities, axis=0)
    mean_leak = np.mean(leakages, axis=0)

    summary = {
        "hardware_specs": {
            "anharmonicity_MHz": -250.0,
            "T1_us": 80.0,
            "T2_us": 60.0,
            "sample_rate_GSps": 2.0,
            "total_duration_ns": float(t_ns[-1]),
        },
        "mean_transmon_qudit_fidelity": float(np.mean(mean_fid[len(t_ns) // 2 :])),
        "steady_leakage_percent": float(np.mean(mean_leak[len(t_ns) // 2 :]) * 100.0),
    }

    with open("results/hardware_compiler_metrics.json", "w") as f:
        json.dump(summary, f, indent=4)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=150)

    ax1.plot(wf["time_ns"], wf["I_drive_MHz"], color="#1f77b4", linewidth=1.4, label="I-Channel Drive (MHz)")
    ax1.plot(wf["time_ns"], wf["Q_coupler_MHz"], color="#ff7f0e", linewidth=1.4, label="Q-Channel Cross-Coupler (MHz)")
    ax1.set_title("Compiled AWG Microwave Pulse Schedule (2 GSps)")
    ax1.set_xlabel("Hardware Time (ns)")
    ax1.set_ylabel("Pulse Amplitude (MHz)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=9)

    ax2.plot(t_ns, mean_fid * 100.0, color="#2ca02c", linewidth=2.0,
             label=f"Transmon Fidelity ({summary['mean_transmon_qudit_fidelity']*100:.2f}%)")
    ax2.plot(t_ns, mean_leak * 100.0, color="#d62728", linestyle="--", linewidth=1.8,
             label=f"Leaked Population ({summary['steady_leakage_percent']:.2f}%)")
    ax2.set_title("Physical Transmon Qudit Performance (T1=80us, T2=60us)")
    ax2.set_xlabel("Accumulated Sturmian Evolution Time (ns)")
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0.0, 102.0)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="center right", fontsize=9)

    plt.tight_layout()
    plt.savefig("results/hardware_pulse_benchmark.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
