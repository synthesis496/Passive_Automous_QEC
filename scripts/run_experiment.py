import json
import os
import numpy as np
from fermison_architecture import FermisonArchitecture

def main():
    os.makedirs("results", exist_ok=True)

    model = FermisonArchitecture(gamma=0.1, dt=0.01, steps=1000, N=32)
    final_state = model.evolve()

    metrics = {
        "dark_state_valid": bool(model.validate_dark_state()),
        "no_traps_valid": bool(model.validate_no_traps()),
        "convergence_valid": bool(model.validate_convergence()),
        "trace_final_state": float(np.real(np.trace(final_state))),
        "state_populations": np.real(np.diag(final_state)).tolist()
    }

    with open("results/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    summary_md = f"""
### 🔬 Passive QEC Simulation Results

| Metric | Value |
| :--- | :--- |
| **Dark-State Check** | `{metrics['dark_state_valid']}` |
| **No-Traps Check** | `{metrics['no_traps_valid']}` |
| **Convergence Check** | `{metrics['convergence_valid']}` |
| **Trace(ρ_final)** | `{metrics['trace_final_state']:.6f}` |

**Final State Populations (States 0 to 4):**
`{[round(p, 5) for p in metrics['state_populations']]}`
"""
    summary_file = os.getenv("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a") as f:
            f.write(summary_md)
    else:
        print(summary_md)

if __name__ == "__main__":
    main()

