"""
Prueba Computacional A.4
========================
Verifica que las matrices de Pauli satisfacen las relaciones de anticonmutación
del álgebra de Clifford Cl(3,0), y que son una representación matricial fiel
de los generadores de G(R3).
"""

import numpy as np
from clifford.g3 import layout, e1, e2, e3, e12, e13, e23

print("=" * 60)
print("PRUEBA A.4 — Matrices de Pauli como generadores de G(R3)")
print("=" * 60)

I2 = np.eye(2, dtype=complex)
sx = np.array([[0, 1], [1, 0]], dtype=complex)
sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
sz = np.array([[1, 0], [0, -1]], dtype=complex)

# ── Test 1: cuadrados ────────────────────────────────────────
print("\n[1] Verificación de σᵢ² = I")
for nombre, mat in [('σx', sx), ('σy', sy), ('σz', sz)]:
    diff = np.max(np.abs(mat @ mat - I2))
    print(f"    {nombre}² = I  →  error = {diff:.2e}  ✓" if diff < 1e-14 else f"ERROR")
    assert diff < 1e-14
print("    ✓ Todos los cuadrados son la identidad")

# ── Test 2: anticonmutadores ─────────────────────────────────
print("\n[2] Verificación de {σᵢ, σⱼ} = 0 para i ≠ j")
for nombre, A, B in [('σx,σy', sx, sy), ('σy,σz', sy, sz), ('σx,σz', sx, sz)]:
    diff = np.max(np.abs(A @ B + B @ A))
    print(f"    {{{nombre}}} = 0  →  error = {diff:.2e}  ✓" if diff < 1e-14 else f"ERROR")
    assert diff < 1e-14
print("    ✓ Todos los anticonmutadores son cero")

# ── Test 3: productos cruzados ↔ biversores ──────────────────
print("\n[3] Correspondencia productos de Pauli ↔ biversores de G(R3)")

checks = [
    ('σx·σy = i·σz', sx@sy, 1j*sz),
    ('σy·σz = i·σx', sy@sz, 1j*sx),
    ('σx·σz = -i·σy', sx@sz, -1j*sy),
    ('σx·σy·σz = i·I₂', sx@sy@sz, 1j*I2),
]
for desc, got, expected in checks:
    diff = np.max(np.abs(got - expected))
    print(f"    {desc}  →  error = {diff:.2e}  {'✓' if diff < 1e-14 else 'ERROR'}")
    assert diff < 1e-14

# ── Test 4: tabla de multiplicación completa ─────────────────
print("\n[4] Tabla de multiplicación completa (8×8)")
print("    Verificando que el álgebra matricial ≅ G(R3)...\n")

# Mapeo base AG -> base matricial (orden de índices clifford):
# index 0: scalar -> I2
# index 1: e1     -> sx
# index 2: e2     -> sy
# index 3: e3     -> sz
# index 4: e12    -> i*sz   (sx@sy)
# index 5: e13    -> -i*sy  (sx@sz)
# index 6: e23    -> i*sx   (sy@sz)
# index 7: e123   -> i*I2   (sx@sy@sz)

base_ag  = [layout.scalar, e1, e2, e3, e12, e13, e23, e1*e2*e3]
base_mat = [I2, sx, sy, sz, 1j*sz, -1j*sy, 1j*sx, 1j*I2]

errores = []
for i in range(8):
    for j in range(8):
        prod_ag  = base_ag[i] * base_ag[j]
        prod_mat = base_mat[i] @ base_mat[j]
        # Reconstruir matriz esperada desde coeficientes de prod_ag
        expected_mat = sum(float(prod_ag.value[k]) * base_mat[k] for k in range(8))
        diff = np.max(np.abs(prod_mat - expected_mat))
        errores.append(diff)

print(f"    Productos verificados: {8*8} (tabla 8×8 completa)")
print(f"    Error máximo en toda la tabla: {max(errores):.2e}")
assert max(errores) < 1e-12
print("    ✓ Tabla de multiplicación completa verificada")

print("\n" + "=" * 60)
print("RESULTADO: Matrices de Pauli ≅ generadores G(R3)  ✓ VERIFICADO")
print("=" * 60)
