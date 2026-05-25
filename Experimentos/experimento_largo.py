"""
Experimento de convergencia a largo plazo (2000s)
Roald Varon — 2026

Pregunta: ¿el error posicional de los rotores AG realmente satura
o sigue creciendo indefinidamente?

Usa SO(3) via Rodrigues como referencia exacta.
"""

import numpy as np
import quaternion
from scipy.spatial.transform import Rotation
from clifford.g3 import layout, e1, e2, e3

e12 = e1 ^ e2
e23 = e2 ^ e3
e13 = e1 ^ e3

# ── Configuración ────────────────────────────────────────────
dt         = 0.01
T          = 2000.0
omega_vec  = np.array([0.5, 0.3, 0.8])
B_omega    = omega_vec[0]*e23 - omega_vec[1]*e13 + omega_vec[2]*e12
steps      = int(T / dt)

print(f"Simulando {T}s | dt={dt} | pasos={steps:,} | ω={omega_vec}")
print(f"Norma angular: {np.linalg.norm(omega_vec):.4f} rad/s")
print()

# ── Inicialización ───────────────────────────────────────────
R    = layout.scalar + 0*e12
q    = np.quaternion(1, 0, 0, 0)
M    = np.eye(3)
axis = omega_vec / np.linalg.norm(omega_vec)
angle_per_step = np.linalg.norm(omega_vec) * dt

# Almacenamiento eficiente: guardar cada 100 pasos
sample = 100
n_samples = steps // sample

err_ag   = np.zeros(n_samples)
err_quat = np.zeros(n_samples)
norm_ag  = np.zeros(n_samples)
norm_quat= np.zeros(n_samples)
t_arr    = np.zeros(n_samples)

# Acumulador de rotación exacta
dM_exact = Rotation.from_rotvec(axis * angle_per_step).as_matrix()

# ── Simulación ───────────────────────────────────────────────
idx = 0
for step in range(steps):

    # Integración AG (Euler primer orden)
    R = R + 0.5 * B_omega * R * dt

    # Integración cuaternión (numpy-quaternion, Euler primer orden)
    omega_q = np.quaternion(0, *omega_vec)
    q = q + 0.5 * omega_q * q * dt

    # Referencia exacta SO(3) — acumulación de Rodrigues
    M = dM_exact @ M

    if (step + 1) % sample == 0:
        # Posición exacta del eje x
        pos_so3 = M @ np.array([1.0, 0.0, 0.0])

        # Posición AG — extracción correcta de grado 1
        v_ag = R * e1 * ~R
        pos_ag = np.array([float(v_ag.value[1]),
                           float(v_ag.value[2]),
                           float(v_ag.value[3])])

        # Posición cuaternión
        v_q   = np.quaternion(0, 1, 0, 0)
        v_rot = q * v_q * q.conjugate()
        pos_quat = np.array([v_rot.x, v_rot.y, v_rot.z])

        err_ag[idx]   = np.linalg.norm(pos_ag   - pos_so3)
        err_quat[idx] = np.linalg.norm(pos_quat - pos_so3)
        norm_ag[idx]  = float((R * ~R).value[0])
        norm_quat[idx]= abs(q)
        t_arr[idx]    = (step + 1) * dt
        idx += 1

    if (step + 1) % 500000 == 0:
        t_now = (step+1)*dt
        print(f"  t={t_now:7.1f}s | "
              f"err_ag={err_ag[idx-1]:.4f} | "
              f"err_quat={err_quat[idx-1]:.4f} | "
              f"norm_ag={norm_ag[idx-1]:.4f} | "
              f"norm_quat={norm_quat[idx-1]:.4f}")

print()
print("Simulación completa.")
np.save('/home/claude/exp_largo_results.npy',
        np.stack([t_arr, err_ag, err_quat, norm_ag, norm_quat]))
print("Resultados guardados.")
