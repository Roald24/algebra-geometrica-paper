"""
Verificación Computacional — Experimento 2
==========================================
Roald Varon — 2026

Hipótesis a verificar:
  AG:   error_posicional ≈ (N-1) · 1.0  (lineal, constante)
  Quat: error_posicional ≈ (N-1) · f(N) (superlineal, f crece con N)

Estrategia:
  Para cada omega, corremos simulaciones hasta distintos valores de norma N
  y medimos el slope en ese punto. Si AG es lineal, el slope debe ser ~1
  independientemente de N. Si Quat es superlineal, el slope debe crecer con N.
"""

import numpy as np
import quaternion
from scipy.spatial.transform import Rotation
from clifford.g3 import layout, e1, e2, e3

e12 = e1 ^ e2
e23 = e2 ^ e3
e13 = e1 ^ e3

def simular_hasta_norma(omega_vec, N_target, dt=0.01):
    """
    Simula hasta que la norma del rotor AG alcanza N_target.
    Retorna (error_ag, error_quat, norm_ag, norm_quat) en ese punto.
    """
    B_omega = omega_vec[0]*e23 - omega_vec[1]*e13 + omega_vec[2]*e12
    axis    = omega_vec / np.linalg.norm(omega_vec)
    dM      = Rotation.from_rotvec(axis * np.linalg.norm(omega_vec) * dt).as_matrix()

    R = layout.scalar + 0*e12
    q = np.quaternion(1, 0, 0, 0)
    M = np.eye(3)

    # Recolectar puntos cada 100 pasos para hacer regresión local
    sample = 100
    errs_ag, errs_qu, norms_ag, norms_qu = [], [], [], []

    max_steps = int(5000 / dt)  # máximo 5000s

    for step in range(max_steps):
        R = R + 0.5 * B_omega * R * dt
        q = q + 0.5 * np.quaternion(0,*omega_vec) * q * dt
        M = dM @ M

        if (step+1) % sample == 0:
            norm_ag_now = float((R*~R).value[0])

            if (step+1) % (sample*10) == 0:
                pos_so3  = M @ np.array([1.,0.,0.])
                v_ag     = R * e1 * ~R
                pos_ag   = np.array([float(v_ag.value[k]) for k in [1,2,3]])
                v_q      = np.quaternion(0,1,0,0)
                v_rot    = q * v_q * q.conjugate()
                pos_quat = np.array([v_rot.x, v_rot.y, v_rot.z])

                errs_ag.append(np.linalg.norm(pos_ag   - pos_so3))
                errs_qu.append(np.linalg.norm(pos_quat - pos_so3))
                norms_ag.append(norm_ag_now)
                norms_qu.append(abs(q))

            if norm_ag_now >= N_target:
                break

    if len(errs_ag) < 3:
        return None

    errs_ag  = np.array(errs_ag)
    errs_qu  = np.array(errs_qu)
    norms_ag = np.array(norms_ag)
    norms_qu = np.array(norms_qu)

    # Slope local: pendiente de err vs (norma-1) en este régimen
    slope_ag = np.polyfit(norms_ag - 1, errs_ag, 1)[0]
    slope_qu = np.polyfit(norms_qu - 1, errs_qu, 1)[0]

    return {
        'norm_ag_final':  norms_ag[-1],
        'norm_qu_final':  norms_qu[-1],
        'err_ag_final':   errs_ag[-1],
        'err_qu_final':   errs_qu[-1],
        'slope_ag':       slope_ag,
        'slope_qu':       slope_qu,
        'ratio_ag':       errs_ag[-1] / (norms_ag[-1] - 1 + 1e-20),
        'ratio_qu':       errs_qu[-1] / (norms_qu[-1] - 1 + 1e-20),
    }

# ── Test 1: mismo omega, distintos N_target ──────────────────
print("="*70)
print("TEST 1: mismo omega, distintos regímenes de norma N")
print("Hipótesis AG: slope ≈ 1 para todos los N")
print("Hipótesis Quat: slope crece con N")
print("="*70)

omega_ref = np.array([0.5, 0.3, 0.8])
N_targets = [1.5, 2.0, 3.0, 5.0, 8.0, 12.0]

print(f"\n{'N_target':>9} | {'N_AG':>7} {'slope_AG':>9} {'ratio_AG':>9} | "
      f"{'N_Quat':>7} {'slope_Qu':>9} {'ratio_Qu':>9}")
print("-"*70)

slopes_ag_vs_N = []
slopes_qu_vs_N = []
N_actuals = []

for N_t in N_targets:
    res = simular_hasta_norma(omega_ref, N_t)
    if res is None:
        print(f"{N_t:>9} | Sin datos suficientes")
        continue
    print(f"{N_t:>9.1f} | {res['norm_ag_final']:>7.3f} "
          f"{res['slope_ag']:>9.4f} {res['ratio_ag']:>9.4f} | "
          f"{res['norm_qu_final']:>7.3f} "
          f"{res['slope_qu']:>9.4f} {res['ratio_qu']:>9.4f}")
    slopes_ag_vs_N.append(res['slope_ag'])
    slopes_qu_vs_N.append(res['slope_qu'])
    N_actuals.append(res['norm_ag_final'])

print()
print(f"Variación slope AG:   std = {np.std(slopes_ag_vs_N):.4f}  "
      f"(pequeña → lineal)")
print(f"Variación slope Quat: std = {np.std(slopes_qu_vs_N):.4f}  "
      f"(grande → superlineal)")

# ── Test 2: distintos omega, mismo N_target ──────────────────
print()
print("="*70)
print("TEST 2: distintos omega, mismo N_target = 3.0")
print("Hipótesis AG: slope ≈ constante independiente de omega")
print("="*70)

omegas = [
    ("original",    np.array([0.5,  0.3,  0.8])),
    ("eje x",       np.array([1.0,  0.0,  0.0])),
    ("eje y",       np.array([0.0,  1.0,  0.0])),
    ("eje z",       np.array([0.0,  0.0,  1.0])),
    ("diagonal",    np.array([1.0,  1.0,  1.0])/np.sqrt(3)),
    ("signos mix",  np.array([-0.5, 0.8, -0.3])),
    ("norma 2",     np.array([1.0,  1.0,  0.5])),
]

print(f"\n{'omega':<15} {'|ω|':>5} | {'slope_AG':>9} {'ratio_AG':>9} | "
      f"{'slope_Qu':>9} {'ratio_Qu':>9}")
print("-"*65)

slopes_ag_omega = []
slopes_qu_omega = []

for label, omega_vec in omegas:
    res = simular_hasta_norma(omega_vec, N_target=3.0)
    if res is None:
        print(f"{label:<15} | Sin datos")
        continue
    norma = np.linalg.norm(omega_vec)
    print(f"{label:<15} {norma:>5.3f} | "
          f"{res['slope_ag']:>9.4f} {res['ratio_ag']:>9.4f} | "
          f"{res['slope_qu']:>9.4f} {res['ratio_qu']:>9.4f}")
    slopes_ag_omega.append(res['slope_ag'])
    slopes_qu_omega.append(res['slope_qu'])

print()
print(f"Slope AG  — mean={np.mean(slopes_ag_omega):.4f}  "
      f"std={np.std(slopes_ag_omega):.4f}")
print(f"Slope Quat— mean={np.mean(slopes_qu_omega):.4f}  "
      f"std={np.std(slopes_qu_omega):.4f}")

# ── Veredicto ────────────────────────────────────────────────
print()
print("="*70)
print("VEREDICTO")
print("="*70)

ag_lineal = np.std(slopes_ag_vs_N) < 0.15
qu_superlineal = (slopes_qu_vs_N[-1] > slopes_qu_vs_N[0] * 1.5
                  if len(slopes_qu_vs_N) >= 2 else False)
ag_universal = np.std(slopes_ag_omega) < 0.15

print(f"\n  AG lineal en N:        {'✓ CONFIRMADO' if ag_lineal else '✗ NO CONFIRMADO'}")
print(f"  Quat superlineal en N: {'✓ CONFIRMADO' if qu_superlineal else '✗ NO CONFIRMADO'}")
print(f"  AG universal en ω:     {'✓ CONFIRMADO' if ag_universal else '✗ NO CONFIRMADO'}")
print()
if ag_lineal and ag_universal:
    print("  → El slope AG ≈ 1 es una propiedad estructural del formalismo,")
    print("    independiente de ω y del régimen de norma.")
    print("    Candidato a demostración analítica (Experimento 1).")
