import numpy as np
from fermison_dual_rail import FermisonDualRail


def test_dual_rail_symmetries_and_dimensions():
    dr = FermisonDualRail(steps=50)
    assert dr.dim_total == 25
    assert np.allclose(dr.M_cross @ dr.M_cross, np.eye(25))
    assert np.allclose(dr.U_fold @ dr.U_fold, np.eye(25))


def test_dual_rail_trace_preservation_and_export():
    dr = FermisonDualRail(steps=100)
    rho_A0 = np.zeros((5, 5), dtype=complex)
    rho_A0[1, 1] = 0.5
    rho_A0[3, 3] = 0.5
    rho_A0[1, 3] = 0.5
    rho_A0[3, 1] = 0.5

    traj_A, residuals = dr.evolve_interface(rho_A0, with_noise=True)
    final_rho_A = traj_A[-1]

    assert final_rho_A.shape == (5, 5)
    assert np.isclose(np.real(np.trace(final_rho_A)), 1.0, atol=1e-6)
    assert np.allclose(final_rho_A, final_rho_A.conj().T, atol=1e-6)
    assert residuals[-1] < residuals[0]
