import numpy as np
import scipy.linalg as la
from fermison_architecture import FermisonArchitecture

def state_fidelity(rho1, rho2):
    sqrt_rho1 = la.sqrtm(rho1)
    term = sqrt_rho1 @ rho2 @ sqrt_rho1
    return float(np.real(np.trace(la.sqrtm(term))) ** 2)

# 1. สร้างสถานะบริสุทธิ์เป้าหมายในแกนกลาง (เช่น |psi> = (|1> + |3>) / sqrt(2))
psi_target = np.zeros(5, dtype=complex)
psi_target[1] = 1.0 / np.sqrt(2)
psi_target[3] = 1.0 / np.sqrt(2)
rho_clean = np.outer(psi_target, psi_target.conj())

# 2. จำลองการเกิด Error (เช่น ข้อมูลรั่วไหลไปที่สถานะ |0>, |2>, |4> 40%)
rho_err = np.zeros((5, 5), dtype=complex)
rho_err[0, 0] = 0.2
rho_err[2, 2] = 0.1
rho_err[4, 4] = 0.1
rho_noisy = 0.6 * rho_clean + rho_err

# 3. รันเปรียบเทียบระหว่างสถานะปกติ vs สถานะที่โดน Error
arch_clean = FermisonArchitecture()
arch_clean.rho0 = rho_clean
traj_clean = arch_clean.evolve_trajectory()

arch_noisy = FermisonArchitecture()
arch_noisy.rho0 = rho_noisy
traj_noisy = arch_noisy.evolve_trajectory()

# 4. คำนวณค่า Fidelity เทียบกันตลอดช่วงเวลา
fidelities = [state_fidelity(traj_clean[t], traj_noisy[t]) for t in range(len(traj_clean))]
print(f"Fidelity เริ่มต้น (หลังโดน Error): {fidelities[0]:.4f}")
print(f"Fidelity สุดท้าย (หลังระบบกู้คืน): {fidelities[-1]:.4f}")
