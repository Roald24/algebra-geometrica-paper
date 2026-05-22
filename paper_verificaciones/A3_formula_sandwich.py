"""
Prueba Computacional A.3
========================
Verifica que la fórmula de sandwich v' = R v R~ produce exactamente
la misma rotación que la matriz de SO(3) correspondiente.
"""

import numpy as np
from clifford.g3 import layout, e1, e2, e3, e12, e13, e23

print("=" * 60)
print("PRUEBA A.3 — Fórmula de sandwich = Rotación SO(3)")
print("=" * 60)

def rotor(theta, bivector):
    return np.cos(theta/2) * layout.scalar - np.sin(theta/2) * bivector

def sandwich(R, v):
    return R * v * ~R

def mv_to_vec(mv):
    return np.array([float(mv.value[1]), float(mv.value[2]), float(mv.value[3])])

def rotation_matrix_rodrigues(axis, theta):
    ux, uy, uz = axis / np.linalg.norm(axis)
    c, s = np.cos(theta), np.sin(theta)
    t = 1 - c
    return np.array([
        [t*ux*ux + c,    t*ux*uy - s*uz, t*ux*uz + s*uy],
        [t*ux*uy + s*uz, t*uy*uy + c,    t*uy*uz - s*ux],
        [t*ux*uz - s*uy, t*uy*uz + s*ux, t*uz*uz + c   ]
    ])

# ── Test 1: casos especiales del paper ──────────────────────
print("\n[1] Casos especiales: rotación de 90° en plano e1e2")
print("    Esperado: e1→e2, e2→-e1, e3→e3\n")

theta = np.pi / 2
R = rotor(theta, e12)
print(f"    Rotor R = {R}")
print(f"    R·R~ = {R * ~R}  (debe ser 1)")
assert abs(float((R * ~R).value[0]) - 1) < 1e-10

v1_rot = sandwich(R, e1)
v2_rot = sandwich(R, e2)
v3_rot = sandwich(R, e3)
print(f"    R·e1·R~ = {v1_rot}")
print(f"    R·e2·R~ = {v2_rot}")
print(f"    R·e3·R~ = {v3_rot}")

assert abs(mv_to_vec(v1_rot) - np.array([0, 1, 0])).max() < 1e-10, "ERROR: e1 no rota a e2"
assert abs(mv_to_vec(v2_rot) - np.array([-1, 0, 0])).max() < 1e-10, "ERROR: e2 no rota a -e1"
assert abs(mv_to_vec(v3_rot) - np.array([0, 0, 1])).max() < 1e-10, "ERROR: e3 no se preserva"
print("    ✓ Los tres casos especiales confirmados")

# ── Test 2: comparación con Rodrigues ────────────────────────
print("\n[2] Comparación con matriz SO(3) de Rodrigues")
print("    Probando 200 combinaciones aleatorias...\n")

# Correspondencia eje (ux,uy,uz) -> biversor:
# B = ux*e23 - uy*e13 + uz*e12
# (determinada experimentalmente verificando la convención de clifford)

np.random.seed(42)
errores = []

for _ in range(200):
    axis = np.random.randn(3); axis /= np.linalg.norm(axis)
    theta = np.random.uniform(0, 2*np.pi)
    ux, uy, uz = axis
    vx, vy, vz = np.random.randn(3)

    # Biversor del plano perpendicular al eje (convenio clifford G3)
    B = ux * e23 - uy * e13 + uz * e12

    R = rotor(theta, B)
    v_mv = vx * e1 + vy * e2 + vz * e3
    v_rot_ag = mv_to_vec(sandwich(R, v_mv))

    M = rotation_matrix_rodrigues(axis, theta)
    v_rot_so3 = M @ np.array([vx, vy, vz])

    errores.append(np.max(np.abs(v_rot_ag - v_rot_so3)))

print(f"    Error máximo (AG vs SO3): {max(errores):.2e}")
print(f"    Error promedio:           {np.mean(errores):.2e}")
assert max(errores) < 1e-10, f"ERROR: {max(errores)}"
print(f"    ✓ Fórmula de sandwich = Rotación SO(3) confirmado")

# ── Test 3: composición de rotaciones ────────────────────────
print("\n[3] Verificación de composición de rotores")

theta1, theta2 = np.pi/3, np.pi/4
R1 = rotor(theta1, e12)    # 60° alrededor de e3
R2 = rotor(theta2, e23)    # 45° alrededor de e1
R12 = R2 * R1

M1 = rotation_matrix_rodrigues(np.array([0,0,1]), theta1)
M2 = rotation_matrix_rodrigues(np.array([1,0,0]), theta2)
M12 = M2 @ M1

vx, vy, vz = 1.0, 2.0, 3.0
v_mv = vx*e1 + vy*e2 + vz*e3
v_ag  = mv_to_vec(sandwich(R12, v_mv))
v_so3 = M12 @ np.array([vx, vy, vz])

error = np.max(np.abs(v_ag - v_so3))
print(f"    Vector original:       [{vx}, {vy}, {vz}]")
print(f"    Resultado AG (R2·R1):  {v_ag}")
print(f"    Resultado SO3 (M2·M1): {v_so3}")
print(f"    Error: {error:.2e}")
assert error < 1e-10
print("    ✓ Composición de rotores confirmada")

print("\n" + "=" * 60)
print("RESULTADO: Fórmula de sandwich = SO(3)  ✓ VERIFICADO")
print("=" * 60)
