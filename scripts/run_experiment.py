import json
import os
import numpy as np
from fermison_architecture import FermisonArchitecture

def run_architecture_test():
    arch = FermisonArchitecture(gamma=0.1, dt=0.01, steps=1000, N=32)
    results = {
        "Dark_State_Stability": arch.validate_dark_state(),
        "No_Traps": arch.validate_no_traps(),
        "Convergence_Rate": arch.validate_convergence(),
        "Evolved_Density_Matrix": arch.evolve(),
        "Fibonacci_Sequence_10": arch.get_fibonacci_sequence(10),
        "Omni_Mirror_Network_Matrix": arch.build_omni_mirror_network(),
        "Fibonacci_Clock_Frequencies": arch.build_fibonacci_clock()
    }
    return results

def main():
    os.makedirs("results", exist_ok=True)
    raw_results = run_architecture_test()

    serializable_results = {
        "Dark_State_Stability": bool(raw_results["Dark_State_Stability"]),
        "No_Traps": bool(raw_results["No_Traps"]),
        "Convergence_Rate": bool(raw_results["Convergence_Rate"]),
        "Final_Populations": np.real(np.diag(raw_results["Evolved_Density_Matrix"])).tolist(),
        "Fibonacci_Sequence_10": np.asarray(raw_results["Fibonacci_Sequence_10"]).tolist(),
        "Fibonacci_Clock_Frequencies": np.asarray(raw_results["Fibonacci_Clock_Frequencies"]).tolist(),
        "Omni_Mirror_Shape": list(np.asarray(raw_results["Omni_Mirror_Network_Matrix"]).shape)
    }

    with open("results/architecture_results.json", "w") as f:
        json.dump(serializable_results, f, indent=4)

if __name__ == "__main__":
    main()
