"""
Experimento 4: Integrador Runge-Kutta 4 vs Euler
=================================================
Roald Varon — 2026

Con Euler el drift de norma es O(dt) — error del integrador.
Con RK4 el drift es O(dt^4) — mucho menor.

Hipótesis:
  Si el slope AG → 1 es estructural, debe mantenerse con RK4.
  Si era artefacto de Euler, el slope cambiará significativamente.
  Además: con RK4 el drift es tan pequeño que el error posicional
  también debería ser mucho menor — verificar cuánto mejora.
"""

import numpy as np
import quaternion
from scipy.spatial.transform import Rotation
from clifford.g3 import layout, e1, e2, e3

e12 = e1 ^ e2
e23 = e2 ^ e3
e13 = e1 ^ e3

def f_ag(R, B_omega):
    """Derivada del rotor: dR/dt = (1/2) * Omega * R"""
    return 0.5 * B_omega * R

def f_quat(q, omega_vec):
    """Derivada del cuaternión: dq/dt = (1/2) * omega_q * q"""
    return 0.5 * np.quaternion(0, *omega_vec) * q

def rk4_ag(R, B_omega, dt):
    """Paso RK4 para el rotor AG."""
    k1 = f_ag(R,            B_omega)
    k2 = f_ag(R + k1*dt/2,  B_omega)
    k3 = f_ag(R + k2*dt/2,  B_omega)
    k4 = f_ag(R + k3*dt,    B_omega)
    return R + (k1 + 2*k2 + 2*k3 + k4) * dt / 6

def rk4_quat(q, omega_vec, dt):
    """Paso RK4 para el cuaternión."""
    k1 = f_quat(q,            omega_vec)
    k2 = f_quat(q + k1*dt/2,  omega_vec)
    k3 = f_quat(q + k2*dt/2,  omega_vec)
    k4 = f_quat(q + k3*dt,    omega_vec)
    return q + (k1 + 2*k2 + 2*k3 + k4) * dt / 6

def simular_comparado(omega_vec, T, dt, metodo='euler'):
    """
    Simula con Euler o RK4. Retorna arrays de error y norma.
    """
    B_omega = omega_vec[0]*e23 - omega_vec[1]*e13 + omega_vec[2]*e12
    axis    = omega_vec / np.linalg.norm(omega_vec)
    dM      = Rotation.from_rotvec(axis * np.linalg.norm(omega_vec) * dt).as_matrix()

    R = layout.scalar + 0*e12
    q = np.quaternion(1, 0, 0, 0)
    M = np.eye(3)

    steps  = int(T / dt)
    sample = max(1, steps // 2000)  # ~2000 puntos

    errs_ag, errs_qu, norms_ag, norms_qu, t_arr = [], [], [], [], []

    for step in range(steps):
        # Integración
        if metodo == 'euler':
            R = R + 0.5 * B_omega * R * dt
            q = q + 0.5 * np.quaternion(0,*omega_vec) * q * dt
        else:  # rk4
            R = rk4_ag(R, B_omega, dt)
            q = rk4_quat(q, omega_vec, dt)
        M = dM @ M

        if (step+1) % sample == 0:
            pos_so3  = M @ np.array([1.,0.,0.])
            v_ag     = R * e1 * ~R
            pos_ag   = np.array([float(v_ag.value[k]) for k in [1,2,3]])
            v_q      = np.quaternion(0,1,0,0)
            v_rot    = q * v_q * q.conjugate()
            pos_quat = np.array([v_rot.x, v_rot.y, v_rot.z])

            errs_ag.append(np.linalg.norm(pos_ag   - pos_so3))
            errs_qu.append(np.linalg.norm(pos_quat - pos_so3))
            norms_ag.append(float((R*~R).value[0]))
            norms_qu.append(abs(q))
            t_arr.append((step+1)*dt)

    return (np.array(t_arr),    np.array(errs_ag),
            np.array(errs_qu),  np.array(norms_ag),
            np.array(norms_qu))

omega_ref = np.array([0.5, 0.3, 0.8])
T   = 500.0
dt  = 0.05   # mismo dt, distinto integrador

print("="*70)
print("EXPERIMENTO 4 — Euler vs RK4, mismo dt=0.05, T=500s")
print("="*70)

print("\nSimulando Euler...")
t_e, ea_e, eq_e, na_e, nq_e = simular_comparado(omega_ref, T, dt, 'euler')

print("Simulando RK4...")
t_r, ea_r, eq_r, na_r, nq_r = simular_comparado(omega_ref, T, dt, 'rk4')

print()
print(f"{'':30} {'EULER':>15} {'RK4':>15} {'Mejora':>10}")
print("-"*70)
print(f"{'Norma AG final':<30} {na_e[-1]:>15.6f} {na_r[-1]:>15.6f} "
      f"{na_e[-1]/na_r[-1]:>10.1f}x")
print(f"{'Norma Quat final':<30} {nq_e[-1]:>15.6f} {nq_r[-1]:>15.6f} "
      f"{nq_e[-1]/nq_r[-1]:>10.1f}x")
print(f"{'Error pos AG final':<30} {ea_e[-1]:>15.6f} {ea_r[-1]:>15.6f} "
      f"{ea_e[-1]/(ea_r[-1]+1e-20):>10.1f}x")
print(f"{'Error pos Quat final':<30} {eq_e[-1]:>15.6f} {eq_r[-1]:>15.6f} "
      f"{eq_e[-1]/(eq_r[-1]+1e-20):>10.1f}x")

# Slopes
def slope_and_r2(norms, errs):
    drift = norms - 1
    if np.max(drift) < 1e-8: return np.nan, np.nan
    s = np.polyfit(drift, errs, 1)[0]
    r2 = 1 - np.var(errs - s*drift) / (np.var(errs) + 1e-20)
    return s, r2

s_ag_e,  r2_ag_e  = slope_and_r2(na_e, ea_e)
s_qu_e,  r2_qu_e  = slope_and_r2(nq_e, eq_e)
s_ag_r,  r2_ag_r  = slope_and_r2(na_r, ea_r)
s_qu_r,  r2_qu_r  = slope_and_r2(nq_r, eq_r)

print()
print(f"{'':30} {'EULER':>15} {'RK4':>15}")
print("-"*60)
print(f"{'Slope AG':<30} {s_ag_e:>15.4f} {s_ag_r:>15.4f}")
print(f"{'R² AG':<30} {r2_ag_e:>15.5f} {r2_ag_r:>15.5f}")
print(f"{'Slope Quat':<30} {s_qu_e:>15.4f} {s_qu_r:>15.4f}")
print(f"{'R² Quat':<30} {r2_qu_e:>15.5f} {r2_qu_r:>15.5f}")

# Con RK4, drift es tan pequeño que hay que ir a T largo
print()
print("="*70)
print("RK4 a largo plazo — T=5000s para acumular drift suficiente")
print("="*70)
print("Simulando RK4 T=5000s dt=0.05...")
t_rl, ea_rl, eq_rl, na_rl, nq_rl = simular_comparado(
    omega_ref, 5000.0, 0.05, 'rk4')

s_ag_rl, r2_ag_rl = slope_and_r2(na_rl, ea_rl)
s_qu_rl, r2_qu_rl = slope_and_r2(nq_rl, eq_rl)

print(f"\nNorma AG final (RK4, 5000s): {na_rl[-1]:.6f}")
print(f"Error AG final (RK4, 5000s): {ea_rl[-1]:.6f}")
print(f"Slope AG  (RK4, 5000s): {s_ag_rl:.4f}  R²={r2_ag_rl:.5f}")
print(f"Slope Quat(RK4, 5000s): {s_qu_rl:.4f}  R²={r2_qu_rl:.5f}")

print()
print("="*70)
print("VEREDICTO EXPERIMENTO 4")
print("="*70)
print()
print(f"  Mejora en drift de norma con RK4: {na_e[-1]/na_r[-1]:.0f}x")
print(f"  Slope AG  — Euler: {s_ag_e:.4f}  RK4: {s_ag_rl:.4f}  "
      f"→ {'consistente ✓' if abs(s_ag_e - s_ag_rl) < 0.15 else 'cambia'}")
print(f"  Slope Quat— Euler: {s_qu_e:.4f}  RK4: {s_qu_rl:.4f}  "
      f"→ {'consistente ✓' if abs(s_qu_e - s_qu_rl) < 0.5 else 'cambia'}")
print()
if abs(s_ag_e - s_ag_rl) < 0.15:
    print("  → El slope AG es independiente del integrador.")
    print("    Es una propiedad estructural del formalismo, no de Euler.")
    print("    Esto fortalece la hipótesis de la demostración analítica.")

# Guardar para graficar
np.save('/home/claude/exp4_euler.npy', np.stack([t_e, ea_e, eq_e, na_e, nq_e]))
np.save('/home/claude/exp4_rk4.npy',   np.stack([t_r, ea_r, eq_r, na_r, nq_r]))
np.save('/home/claude/exp4_rk4_long.npy', np.stack([t_rl, ea_rl, eq_rl, na_rl, nq_rl]))
print("\nDatos guardados.")
