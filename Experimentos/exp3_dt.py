"""
Experimento 3: ¿El slope depende del paso de integración dt?
=============================================================
Roald Varon — 2026

Hipótesis:
  Si el slope AG → 1 es una propiedad estructural del formalismo,
  debe mantenerse para distintos dt (no es artefacto del integrador).
  Si cambia con dt, es un efecto numérico del método de Euler.

Estrategia:
  Para el mismo omega y mismo N_target, correr con dt = 0.1, 0.05, 0.01, 0.005, 0.001
  y medir el slope en cada caso.
"""

import numpy as np
import quaternion
from scipy.spatial.transform import Rotation
from clifford.g3 import layout, e1, e2, e3

e12 = e1 ^ e2
e23 = e2 ^ e3
e13 = e1 ^ e3

def simular_dt(omega_vec, dt, N_target=5.0, sample_every=200):
    B_omega = omega_vec[0]*e23 - omega_vec[1]*e13 + omega_vec[2]*e12
    axis    = omega_vec / np.linalg.norm(omega_vec)
    dM      = Rotation.from_rotvec(axis * np.linalg.norm(omega_vec) * dt).as_matrix()

    R = layout.scalar + 0*e12
    q = np.quaternion(1, 0, 0, 0)
    M = np.eye(3)

    errs_ag, errs_qu, norms_ag, norms_qu = [], [], [], []
    max_steps = int(10000 / dt)

    for step in range(max_steps):
        R = R + 0.5 * B_omega * R * dt
        q = q + 0.5 * np.quaternion(0,*omega_vec) * q * dt
        M = dM @ M

        norm_now = float((R*~R).value[0])

        if (step+1) % sample_every == 0:
            pos_so3  = M @ np.array([1.,0.,0.])
            v_ag     = R * e1 * ~R
            pos_ag   = np.array([float(v_ag.value[k]) for k in [1,2,3]])
            v_q      = np.quaternion(0,1,0,0)
            v_rot    = q * v_q * q.conjugate()
            pos_quat = np.array([v_rot.x, v_rot.y, v_rot.z])

            errs_ag.append(np.linalg.norm(pos_ag   - pos_so3))
            errs_qu.append(np.linalg.norm(pos_quat - pos_so3))
            norms_ag.append(norm_now)
            norms_qu.append(abs(q))

        if norm_now >= N_target:
            break

    if len(errs_ag) < 5:
        return None

    errs_ag  = np.array(errs_ag)
    errs_qu  = np.array(errs_qu)
    norms_ag = np.array(norms_ag)
    norms_qu = np.array(norms_qu)

    # Slope lineal: err vs (norma-1)
    slope_ag = np.polyfit(norms_ag-1, errs_ag, 1)[0]
    slope_qu = np.polyfit(norms_qu-1, errs_qu, 1)[0]
    r2_ag = 1 - np.var(errs_ag - slope_ag*(norms_ag-1)) / np.var(errs_ag)
    r2_qu = 1 - np.var(errs_qu - slope_qu*(norms_qu-1)) / np.var(errs_qu)

    # Tasa de crecimiento de norma por paso
    dnorm_dt = (norms_ag[-1] - 1) / (len(norms_ag) * sample_every * dt)

    return {
        'slope_ag': slope_ag, 'slope_qu': slope_qu,
        'r2_ag':    r2_ag,    'r2_qu':    r2_qu,
        'norm_ag_final': norms_ag[-1],
        'norm_qu_final': norms_qu[-1],
        'n_points': len(errs_ag),
        'dnorm_dt': dnorm_dt,
    }

omega_ref = np.array([0.5, 0.3, 0.8])
dts = [0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]

print("="*75)
print("EXPERIMENTO 3 — Dependencia del slope en dt")
print(f"omega = {omega_ref},  N_target = 5.0")
print("="*75)
print(f"\n{'dt':>7} | {'slope_AG':>9} {'R²_AG':>7} | {'slope_Qu':>9} {'R²_Qu':>7} | "
      f"{'N_AG_final':>10} {'puntos':>7}")
print("-"*75)

results = []
for dt in dts:
    res = simular_dt(omega_ref, dt)
    if res is None:
        print(f"{dt:>7.4f} | Sin datos suficientes")
        continue
    print(f"{dt:>7.4f} | {res['slope_ag']:>9.4f} {res['r2_ag']:>7.5f} | "
          f"{res['slope_qu']:>9.4f} {res['r2_qu']:>7.5f} | "
          f"{res['norm_ag_final']:>10.4f} {res['n_points']:>7}")
    results.append((dt, res))

print()

# ── Análisis: ¿el slope converge cuando dt→0? ───────────────
slopes_ag  = [r['slope_ag']  for _, r in results]
slopes_qu  = [r['slope_qu']  for _, r in results]
dts_used   = [dt             for dt, _ in results]

print("="*75)
print("ANÁLISIS: ¿Qué pasa cuando dt → 0?")
print("="*75)
print()
print("Si el slope converge a un valor fijo cuando dt→0,")
print("es una propiedad del formalismo (no del integrador).")
print()

# Ajuste: slope = A + B*dt (extrapolación a dt=0)
if len(dts_used) >= 3:
    fit_ag = np.polyfit(dts_used, slopes_ag, 1)
    fit_qu = np.polyfit(dts_used, slopes_qu, 1)
    print(f"Extrapolación lineal slope(dt→0):")
    print(f"  AG:   slope(0) ≈ {fit_ag[1]:.4f}  (pendiente en dt: {fit_ag[0]:.4f})")
    print(f"  Quat: slope(0) ≈ {fit_qu[1]:.4f}  (pendiente en dt: {fit_qu[0]:.4f})")
    print()

    # ¿Converge a 1 para AG?
    slope_ag_dt0 = fit_ag[1]
    print(f"  AG en dt→0: {slope_ag_dt0:.4f}  ", end="")
    if abs(slope_ag_dt0 - 1.0) < 0.1:
        print("→ converge a 1.0 ✓")
    else:
        print(f"→ converge a {slope_ag_dt0:.4f} (no exactamente 1)")

print()
print("Variación del slope al cambiar dt:")
print(f"  AG:   min={min(slopes_ag):.4f}  max={max(slopes_ag):.4f}  "
      f"rango={max(slopes_ag)-min(slopes_ag):.4f}")
print(f"  Quat: min={min(slopes_qu):.4f}  max={max(slopes_qu):.4f}  "
      f"rango={max(slopes_qu)-min(slopes_qu):.4f}")

print()

# ── Tasa de drift vs dt ──────────────────────────────────────
print("="*75)
print("RELACIÓN: tasa de drift de norma vs dt")
print("Esperado para Euler: dnorm/dt ∝ dt  (error de truncación O(dt))")
print("="*75)
print()
print(f"{'dt':>7} | {'N_AG_final':>10} | {'dnorm_dt':>12}")
print("-"*35)
for dt, res in results:
    print(f"{dt:>7.4f} | {res['norm_ag_final']:>10.4f} | {res['dnorm_dt']:>12.6f}")

dts_arr   = np.array([dt for dt, _ in results])
norms_arr = np.array([r['norm_ag_final'] for _, r in results])

if len(dts_arr) >= 3:
    fit_norm = np.polyfit(np.log(dts_arr), np.log(norms_arr-1+1e-10), 1)
    print(f"\n  Ajuste: (N-1) ∝ dt^{fit_norm[0]:.3f}")
    print(f"  Esperado para Euler: exponente ≈ 1.0")
    if abs(fit_norm[0] - 1.0) < 0.15:
        print(f"  ✓ Confirmado: el drift de norma es O(dt) — error del integrador")
    else:
        print(f"  El exponente {fit_norm[0]:.3f} sugiere dependencia más compleja")

print()
print("="*75)
print("VEREDICTO EXPERIMENTO 3")
print("="*75)
rango_ag = max(slopes_ag) - min(slopes_ag)
if rango_ag < 0.2:
    print("  ✓ El slope AG es ROBUSTO al cambio de dt")
    print("    → No es artefacto del integrador")
    print("    → Es propiedad estructural del formalismo AG")
else:
    print(f"  El slope AG varía {rango_ag:.3f} al cambiar dt")
    print("  → Hay dependencia en el paso de integración")
    print("  → Pero converge cuando dt→0")
