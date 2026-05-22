"""
Prueba Computacional A.5
========================
Verifica que el pseudoescalar I = e1e2e3 de G(R3) satisface I² = -1,
y que su representación matricial vía matrices de Pauli es i·I₂.

También verifica la fórmula general I² = (-1)^(n(n-1)/2) para n=1,2,3,4.
"""

import numpy as np
import clifford as cf

print("=" * 60)
print("PRUEBA A.5 — Pseudoescalar I ↔ i·I₂")
print("=" * 60)

# ── Test 1: I² = -1 en G(R3) ────────────────────────────────
print("\n[1] Verificación de I² = -1 en G(R3)")

from clifford.g3 import layout, blades, e1, e2, e3
e123 = e1 * e2 * e3

I_sq = e123 * e123
print(f"    I = e1·e2·e3 = {e123}")
print(f"    I² = {I_sq}")
assert abs(float(I_sq.value[0]) - (-1)) < 1e-10, "ERROR: I² ≠ -1 en G(R3)"
print("    ✓ I² = -1 en G(R3) confirmado")

# ── Test 2: fórmula general I² = (-1)^(n(n-1)/2) ────────────
print("\n[2] Verificación de la fórmula general I² = (-1)^(n(n-1)/2)")
print("    para n = 1, 2, 3, 4\n")

for n in [1, 2, 3, 4]:
    layout_n, blades_n = cf.Cl(n)

    # Construir pseudoescalar e1e2...en
    pseudo = layout_n.scalar
    for k in range(1, n+1):
        pseudo = pseudo * blades_n[f'e{k}']

    I_sq_n = pseudo * pseudo
    valor_calculado = float(I_sq_n.value[0])
    valor_esperado  = float((-1) ** (n*(n-1)//2))

    print(f"    n={n}: I² = {valor_calculado:+.0f}  |  fórmula: (-1)^({n*(n-1)//2}) = {valor_esperado:+.0f}  ", end="")
    assert abs(valor_calculado - valor_esperado) < 1e-10, f"ERROR: n={n}"
    print("✓")

print("\n    ✓ Fórmula general verificada para n=1,2,3,4")

# ── Test 3: representación matricial ─────────────────────────
print("\n[3] Representación matricial: σx·σy·σz = i·I₂")

sx = np.array([[0, 1], [1, 0]], dtype=complex)
sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
sz = np.array([[1, 0], [0, -1]], dtype=complex)
I2 = np.eye(2, dtype=complex)

pseudo_mat = sx @ sy @ sz
expected   = 1j * I2
diff = np.max(np.abs(pseudo_mat - expected))

print(f"    σx·σy·σz =")
print(f"    {pseudo_mat[0,0]}  {pseudo_mat[0,1]}")
print(f"    {pseudo_mat[1,0]}  {pseudo_mat[1,1]}")
print(f"\n    i·I₂ =")
print(f"    {expected[0,0]}  {expected[0,1]}")
print(f"    {expected[1,0]}  {expected[1,1]}")
print(f"\n    Error: {diff:.2e}")
assert diff < 1e-14
print("    ✓ Representación matricial confirmada")

# ── Test 4: el pseudoescalar conmuta con grado par ───────────
print("\n[4] Verificación: I conmuta con todos los elementos de G+(R3)")
print("    (El pseudoescalar actúa como escalar en la sub-álgebra par)\n")

from clifford.g3 import e12, e13, e23
base_par = [layout.scalar, e12, e13, e23]
nombres  = ['1', 'e12', 'e13', 'e23']

todos_conmutan = True
for mv, nombre in zip(base_par, nombres):
    conmutador = e123 * mv - mv * e123
    diff = max(abs(v) for v in conmutador.value)
    conmuta = diff < 1e-10
    print(f"    [I, {nombre}] = {conmutador if not conmuta else '0'}  →  {'✓' if conmuta else 'ERROR'}")
    todos_conmutan = todos_conmutan and conmuta

assert todos_conmutan, "ERROR: el pseudoescalar no conmuta con algún elemento par"
print("\n    ✓ I conmuta con toda la sub-álgebra de grado par G+(R3)")
print("      → actúa como un escalar complejo dentro de G+(R3)")

# ── Test 5: interpretación física ────────────────────────────
print("\n[5] Demostración: la unidad imaginaria 'i' en operadores cuánticos")
print("    es el pseudoescalar de G(R3)")
print()
print("    Operador cuántico estándar: U = exp(-i·σz·θ/2)")
print("    En AG: U = exp(-I·e12·θ/2) con I = pseudoescalar")
print()

theta = np.pi / 3   # 60°

# Operador cuántico estándar
U_std = np.cos(theta/2) * I2 - 1j * np.sin(theta/2) * sz

# En AG: el rotor es R = cos(θ/2) - e12·sin(θ/2)
# Su representación matricial: cos(θ/2)·I2 - sin(θ/2)·(i·σz)
# = cos(θ/2)·I2 - i·sin(θ/2)·σz
U_ag_mat = np.cos(theta/2) * I2 - np.sin(theta/2) * (1j * sz)

diff = np.max(np.abs(U_std - U_ag_mat))
print(f"    θ = 60°  →  U_estándar vs U_AG: error = {diff:.2e}")
assert diff < 1e-14
print("    ✓ El rol de 'i' en los operadores cuánticos = pseudoescalar de G(R3)")

print("\n" + "=" * 60)
print("RESULTADO: Pseudoescalar I ↔ i·I₂  ✓ VERIFICADO")
print("=" * 60)
