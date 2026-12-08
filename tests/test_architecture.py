import numpy as np
from fermison_architecture import FermisonArchitecture


def test_architecture_outputs():
    arch = FermisonArchitecture(gamma=0.25, dt=0.01, steps=2000, N=32)

    assert arch.validate_limit_cycle()
    assert arch.validate_no_traps()
    assert arch.validate_convergence()

    rho = arch.evolve()
    assert rho.shape == (5, 5)
    assert not np.isnan(rho).any()
    assert np.isclose(np.trace(rho), 1.0, atol=1e-5)
    assert np.allclose(rho, rho.conj().T, atol=1e-6)
    assert arch.validate_blueprint_symmetries(rho)

    traj = arch.evolve_trajectory()
    tau_grid = arch.get_fibonacci_time_grid()
    assert traj.shape == (2001, 5, 5)
    assert tau_grid.shape == (2001,)
    assert np.all(np.diff(tau_grid) > 0.0)

    fib = arch.get_fibonacci_sequence(10)
    assert len(fib) == 10

    mirror = arch.build_omni_mirror_network()
    assert mirror.shape == (32, 32)
    assert np.allclose(mirror @ mirror, np.eye(32))

    clock = arch.build_fibonacci_clock()
    assert clock.shape == (32,)

    omega = np.linspace(0.1, 10.0, 50)
    psi_omega = arch.get_spectral_density(omega)
    assert psi_omega.shape == (50,)
    assert not np.isnan(psi_omega).any()
