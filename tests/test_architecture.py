import numpy as np
from fermison_architecture import FermisonArchitecture

def test_architecture_outputs():
    arch = FermisonArchitecture(gamma=0.1, dt=0.01, steps=1000, N=32)
    
    assert arch.validate_dark_state(), "Dark state validation failed"
    assert arch.validate_no_traps(), "System has traps"
    assert arch.validate_convergence(), "Convergence check failed"

    rho = arch.evolve()
    assert rho.shape == (5, 5)
    assert np.isclose(np.trace(rho), 1.0, atol=1e-5)

    fib = arch.get_fibonacci_sequence(10)
    assert len(fib) == 10
    
    mirror = arch.build_omni_mirror_network()
    assert mirror.shape == (5, 5)
