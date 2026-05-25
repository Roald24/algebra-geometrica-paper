import numpy as np
from clifford.g3 import layout, e1, e2, e3
import quaternion
from scipy.spatial.transform import Rotation

# ==================== CONFIGURACIÓN ====================
dt        = 0.01
T         = 2000.0
omega_vec = np.array([0.5, 0.3, 0.8])

print(f"Simulando {T}s | dt = {dt} | ω = {omega_vec}")

# Bivectores
e12 = e1 ^ e2
e23 = e2 ^ e3
e13 = e1 ^ e3

B_omega = omega_vec[0] * e23 - omega_vec[1] * e13 + omega_vec[2] * e12

# Referencia exacta SO(3) — Rodrigues
angle = np.linalg.norm(omega_vec) * dt
axis  = omega_vec / np.linalg.norm(omega_vec)
dM    = Rotation.from_rotvec(axis * angle).as_matrix()

# Inicialización
R    = layout.scalar + 0*e12
q    = np.quaternion(1, 0, 0, 0)
M_so3 = np.eye(3)

# Almacenamiento (cada 100 pasos para no saturar RAM)
sample    = 100
steps     = int(T / dt)
n_samples = steps // sample

error_ag_arr   = np.zeros(n_samples)
error_quat_arr = np.zeros(n_samples)
norm_ag_arr    = np.zeros(n_samples)
norm_quat_arr  = np.zeros(n_samples)
t_arr          = np.zeros(n_samples)

idx = 0

for step in range(steps):

    # Integración Euler
    R    = R + 0.5 * B_omega * R * dt
    q    = q + 0.5 * np.quaternion(0, *omega_vec) * q * dt
    M_so3 = dM @ M_so3

    if (step + 1) % sample == 0:

        # Referencia exacta
        pos_so3 = M_so3 @ np.array([1., 0., 0.])

        # AG — extracción de grado 1
        v_ag_mv = R * e1 * ~R
        pos_ag  = np.array([float(v_ag_mv.value[1]),
                             float(v_ag_mv.value[2]),
                             float(v_ag_mv.value[3])])

        # Cuaternión
        v_quat  = np.quaternion(0, 1, 0, 0)
        v_rot   = q * v_quat * q.conjugate()
        pos_quat = np.array([v_rot.x, v_rot.y, v_rot.z])

        # Error vs referencia exacta SO(3)
        error_ag_arr[idx]   = np.linalg.norm(pos_ag   - pos_so3)
        error_quat_arr[idx] = np.linalg.norm(pos_quat - pos_so3)
        norm_ag_arr[idx]    = float((R * ~R).value[0])
        norm_quat_arr[idx]  = float(abs(q))
        t_arr[idx]          = (step + 1) * dt
        idx += 1

    if (step + 1) % 500000 == 0:
        t_now = (step+1)*dt
        print(f"  t={t_now:7.1f}s | "
              f"err_ag={error_ag_arr[idx-1]:.4f} | "
              f"err_quat={error_quat_arr[idx-1]:.4f} | "
              f"norm_ag={norm_ag_arr[idx-1]:.4f} | "
              f"norm_quat={norm_quat_arr[idx-1]:.4f}")

# ==================== RESULTADOS ====================
print("\n" + "="*65)
print("RESULTADOS FINALES")
print("="*65)
print(f"Error posicional final AG    : {error_ag_arr[-1]:.4f}")
print(f"Error posicional final Quat  : {error_quat_arr[-1]:.4f}")
print(f"Norma final R~R (AG)         : {norm_ag_arr[-1]:.4f}")
print(f"Norma final |q| (Quat)       : {norm_quat_arr[-1]:.4f}")

# Exponente α (último 30%)
def fit_alpha(errors, times):
    idx_start = int(len(errors) * 0.7)
    valid = errors[idx_start:] > 1e-10
    if valid.sum() < 5:
        return np.nan
    return np.polyfit(
        np.log(times[idx_start:][valid]),
        np.log(errors[idx_start:][valid]), 1
    )[0]

alpha_ag   = fit_alpha(error_ag_arr,   t_arr)
alpha_quat = fit_alpha(error_quat_arr, t_arr)
print(f"Exponente α AG   ≈ {alpha_ag:.3f}")
print(f"Exponente α Quat ≈ {alpha_quat:.3f}")

# Ratio err/(norma-1) — últimos 10%
last = int(0.9 * len(error_ag_arr))
ratio_ag   = np.mean(error_ag_arr[last:]   / (norm_ag_arr[last:]   - 1 + 1e-20))
ratio_quat = np.mean(error_quat_arr[last:] / (norm_quat_arr[last:] - 1 + 1e-20))
print(f"Ratio err/(N-1) AG   : {ratio_ag:.4f}  (esperado: ~1)")
print(f"Ratio err/(N-1) Quat : {ratio_quat:.4f}  (esperado: >1, crece con N)")
