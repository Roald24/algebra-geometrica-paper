"""
Prueba Computacional A.2
========================
Verifica que la sub-álgebra de grado par G+(R3) es isomorfa al álgebra
de los cuaterniones H.

Estrategia:
  1. Construir G(R3) y extraer los biversores.
  2. Verificar las relaciones de Hamilton: i²=j²=k²=ijk=-1.
  3. Definir un isomorfismo explícito phi: G+(R3) -> H (usando numpy quaternion).
  4. Verificar preservación del producto para muestras aleatorias.
"""

import numpy as np
import clifford as cf
from clifford.g3 import layout, blades, e1, e2, e3, e12, e13, e23

print("=" * 60)
print("PRUEBA A.2 — Isomorfismo G+(R3) ≅ H (cuaterniones)")
print("=" * 60)

# ── Identificaciones biversor ↔ cuaternión ──────────────────
# Según el paper: i := e2e3, j := e1e3, k := e1e2
I_q = e23   # cuaternión i
J_q = e13   # cuaternión j
K_q = e12   # cuaternión k

print("\n[1] Verificación de las relaciones de Hamilton")
print("    i² = j² = k² = ijk = -1\n")

def escalar(mv):
    """Extrae la parte escalar de un multivector."""
    return float(mv.value[0])

# i² = -1
ii = I_q * I_q
print(f"    i² = (e2e3)² = {ii}  →  escalar = {escalar(ii)}")
assert abs(escalar(ii) - (-1)) < 1e-10, "ERROR: i² ≠ -1"
print("    ✓ i² = -1")

# j² = -1
jj = J_q * J_q
print(f"    j² = (e1e3)² = {jj}  →  escalar = {escalar(jj)}")
assert abs(escalar(jj) - (-1)) < 1e-10, "ERROR: j² ≠ -1"
print("    ✓ j² = -1")

# k² = -1
kk = K_q * K_q
print(f"    k² = (e1e2)² = {kk}  →  escalar = {escalar(kk)}")
assert abs(escalar(kk) - (-1)) < 1e-10, "ERROR: k² ≠ -1"
print("    ✓ k² = -1")

# ijk = -1
ijk = I_q * J_q * K_q
print(f"    ijk = (e2e3)(e1e3)(e1e2) = {ijk}  →  escalar = {escalar(ijk)}")
assert abs(escalar(ijk) - (-1)) < 1e-10, "ERROR: ijk ≠ -1"
print("    ✓ ijk = -1")

print("\n[2] Verificación de productos cruzados")
# ij = k
ij = I_q * J_q
print(f"    ij = (e2e3)(e1e3) = {ij}")
# Debe ser igual a k = e12 (con posible signo)
# Según el paper: ij = k
diff = ij - K_q
assert all(abs(v) < 1e-10 for v in diff.value), f"ERROR: ij ≠ k, diff={diff}"
print(f"    ✓ ij = k = {K_q}")

# jk = i
jk = J_q * K_q
print(f"    jk = (e1e3)(e1e2) = {jk}")
diff = jk - I_q
assert all(abs(v) < 1e-10 for v in diff.value), f"ERROR: jk ≠ i"
print(f"    ✓ jk = i = {I_q}")

# ki = j
ki = K_q * I_q
print(f"    ki = (e1e2)(e2e3) = {ki}")
diff = ki - J_q
assert all(abs(v) < 1e-10 for v in diff.value), f"ERROR: ki ≠ j"
print(f"    ✓ ki = j = {J_q}")

# ── Representación como arrays 4D ────────────────────────────
# Un elemento de G+(R3): q = a + b*e12 + c*e23 + d*e13
# Cuaternión correspondiente: [a, c, d, b] = [w, xi, yj, zk]
# con i=e23, j=e13, k=e12

def ag_to_quat(mv):
    """G+(R3) -> array [w, x, y, z] (cuaternión)."""
    w = float(mv.value[0])   # escalar
    k = float(mv.value[4])   # e12 → k
    j = float(mv.value[5])   # e13 → j
    i = float(mv.value[6])   # e23 → i
    return np.array([w, i, j, k])

def quat_mult(q1, q2):
    """Producto de cuaterniones [w,x,y,z]."""
    w1,x1,y1,z1 = q1
    w2,x2,y2,z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ])

print("\n[3] Verificación del isomorfismo phi: G+(R3) -> H")
print("    Probando con 100 pares aleatorios...\n")

np.random.seed(42)
errores = []

for _ in range(100):
    # Generar elementos aleatorios de G+(R3)
    a1,b1,c1,d1 = np.random.uniform(-3, 3, 4)
    a2,b2,c2,d2 = np.random.uniform(-3, 3, 4)

    mv1 = (a1*layout.scalar + b1*e12 + c1*e23 + d1*e13)
    mv2 = (a2*layout.scalar + b2*e12 + c2*e23 + d2*e13)

    # Producto en AG
    prod_ag = ag_to_quat(mv1 * mv2)

    # Producto en H
    q1 = ag_to_quat(mv1)
    q2 = ag_to_quat(mv2)
    prod_h  = quat_mult(q1, q2)

    errores.append(np.max(np.abs(prod_ag - prod_h)))

print(f"    Error máximo en productos: {max(errores):.2e}")
assert max(errores) < 1e-10, "ERROR: phi no preserva el producto"
print(f"    ✓ Error < 1e-10 — isomorfismo G+(R3) ≅ H confirmado")

# ── Ejemplo explícito ────────────────────────────────────────
print("\n[4] Ejemplo explícito: rotación unitaria")
# Rotor para rotación de 90° alrededor de e3 (en el plano e1e2)
theta = np.pi / 2
R_ag = np.cos(theta/2) * layout.scalar - np.sin(theta/2) * e12
R_q  = ag_to_quat(R_ag)
print(f"    Rotor en AG (θ=90°, plano e1e2): {R_ag}")
print(f"    Como cuaternión [w,i,j,k]:        {R_q}")
print(f"    Norma del cuaternión: {np.linalg.norm(R_q):.6f}  (debe ser 1)")
assert abs(np.linalg.norm(R_q) - 1) < 1e-10
print("    ✓ Normalización confirmada")

print("\n" + "=" * 60)
print("RESULTADO: G+(R3) ≅ H  ✓ VERIFICADO")
print("=" * 60)
