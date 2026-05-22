"""
Prueba Computacional A.6
========================
Verifica que un qubit normalizado es algebraicamente un rotor de G+(R3),
y que la evolución unitaria bajo compuertas cuánticas corresponde exactamente
a la composición de rotores.
"""

import numpy as np
from clifford.g3 import layout, e1, e2, e3, e12, e13, e23

print("=" * 60)
print("PRUEBA A.6 — Qubit como Rotor: Evolución Unitaria")
print("=" * 60)

I2 = np.eye(2, dtype=complex)
sx = np.array([[0, 1], [1, 0]], dtype=complex)
sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
sz = np.array([[1, 0], [0, -1]], dtype=complex)

# ── Conversiones ─────────────────────────────────────────────
# Para |ψ⟩ = [α, β] con α=a0-ia3, β=a2-ia1:
# Rotor: R = a0 + a1*e23 + a2*e13 + a3*e12

def qubit_to_rotor(psi):
    """|ψ⟩ = [α, β]  →  rotor de G+(R3)"""
    alpha, beta = psi[0], psi[1]
    a0 =  alpha.real
    a3 = -alpha.imag
    a2 =  beta.real
    a1 = -beta.imag
    return a0 * layout.scalar + a1 * e23 + a2 * e13 + a3 * e12

def rotor_to_qubit(R):
    """Rotor de G+(R3)  →  |ψ⟩ = [α, β]"""
    a0 = float(R.value[0])
    a3 = float(R.value[4])   # e12
    a2 = float(R.value[5])   # e13
    a1 = float(R.value[6])   # e23
    return np.array([complex(a0, -a3), complex(a2, -a1)])

def gate_to_rotor(U):
    """
    Compuerta SU(2)  →  rotor de G+(R3).
    Usa la misma parametrización que qubit_to_rotor para asegurar
    consistencia interna: U|ψ⟩ ↔ R_U · R_ψ.
    """
    a0 =  U[0, 0].real
    a3 = -U[0, 0].imag
    a2 = -U[0, 1].real
    a1 = -U[0, 1].imag
    return a0 * layout.scalar + a1 * e23 + a2 * e13 + a3 * e12

def rotor_norm(R):
    return float((R * ~R).value[0]) ** 0.5

# ── Test 1: correspondencia qubit ↔ rotor ───────────────────
print("\n[1] Correspondencia qubit ↔ rotor para estados aleatorios")

np.random.seed(42)
errores_vuelta = []
errores_norma  = []

for _ in range(200):
    psi = np.random.randn(2) + 1j * np.random.randn(2)
    psi /= np.linalg.norm(psi)
    R = qubit_to_rotor(psi)
    errores_norma.append(abs(rotor_norm(R) - 1))
    psi_rec = rotor_to_qubit(R)
    diff = min(np.max(np.abs(psi - psi_rec)), np.max(np.abs(psi + psi_rec)))
    errores_vuelta.append(diff)

print(f"    Error máximo en ida-vuelta:  {max(errores_vuelta):.2e}")
print(f"    Error máximo en norma rotor: {max(errores_norma):.2e}")
assert max(errores_vuelta) < 1e-10
assert max(errores_norma)  < 1e-10
print("    ✓ Correspondencia qubit ↔ rotor verificada (200 estados)")

# ── Test 2: compuertas como rotores ─────────────────────────
print("\n[2] Compuertas cuánticas como rotores en G+(R3)")
print("    Verificación: la compuerta U actúa sobre |ψ⟩ de forma")
print("    idéntica a R_U·R_ψ en AG (módulo fase global).\n")

# Compuertas de prueba con sus ejes geométricos correspondientes
theta = np.pi / 3

gates = [
    ("Rz(60°) — eje z", np.cos(theta/2)*I2 - 1j*np.sin(theta/2)*sz),
    ("Rx(60°) — eje x", np.cos(theta/2)*I2 - 1j*np.sin(theta/2)*sx),
    ("Ry(60°) — eje y", np.cos(theta/2)*I2 - 1j*np.sin(theta/2)*sy),
    ("Rz(120°) — eje z", np.cos(np.pi/3)*I2 - 1j*np.sin(np.pi/3)*sz),
]

psi_test = np.array([1/np.sqrt(2), 1j/np.sqrt(2)], dtype=complex)

for nombre, U in gates:
    psi_std = U @ psi_test
    R_U     = gate_to_rotor(U)
    R_psi   = qubit_to_rotor(psi_test)
    psi_ag  = rotor_to_qubit(R_U * R_psi)
    diff = min(
        np.max(np.abs(psi_std - psi_ag)),
        np.max(np.abs(psi_std + psi_ag))
    )
    print(f"    {nombre:<22}: error = {diff:.2e}  →  {'✓' if diff < 1e-10 else 'ERROR'}")
    assert diff < 1e-10, f"Fallo en {nombre}: {diff}"

print("\n    ✓ Todas las compuertas verificadas como rotores de AG")

# ── Test 3: evolución U|ψ⟩ ↔ R_U · R_ψ ─────────────────────
print("\n[3] Evolución unitaria general: U|ψ⟩  ↔  R_U · R_ψ")
print("    Verificando con 200 pares aleatorios...\n")

np.random.seed(0)
errores_evolucion = []

for _ in range(200):
    psi = np.random.randn(2) + 1j * np.random.randn(2)
    psi /= np.linalg.norm(psi)

    axis = np.random.randn(3); axis /= np.linalg.norm(axis)
    t = np.random.uniform(0, 2*np.pi)
    ux, uy, uz = axis
    U = np.cos(t/2)*I2 - 1j*np.sin(t/2)*(ux*sx + uy*sy + uz*sz)

    psi_std = U @ psi
    R_U   = gate_to_rotor(U)
    R_psi = qubit_to_rotor(psi)
    psi_ag = rotor_to_qubit(R_U * R_psi)

    diff = min(
        np.max(np.abs(psi_std - psi_ag)),
        np.max(np.abs(psi_std + psi_ag))
    )
    errores_evolucion.append(diff)

print(f"    Error máximo en evolución: {max(errores_evolucion):.2e}")
print(f"    Error promedio:            {np.mean(errores_evolucion):.2e}")
assert max(errores_evolucion) < 1e-10
print("    ✓ U|ψ⟩ = R_U·R_ψ verificado (200 casos)")

# ── Test 4: circuito de k compuertas = un único rotor ────────
print("\n[4] Circuito de k compuertas = un único rotor compuesto")

k = 8
np.random.seed(7)
compuertas_mat = []
compuertas_rot = []

for _ in range(k):
    axis = np.random.randn(3); axis /= np.linalg.norm(axis)
    t = np.random.uniform(0, 2*np.pi)
    ux, uy, uz = axis
    U_i = np.cos(t/2)*I2 - 1j*np.sin(t/2)*(ux*sx + uy*sy + uz*sz)
    compuertas_mat.append(U_i)
    compuertas_rot.append(gate_to_rotor(U_i))

U_total = I2.copy()
for U_i in compuertas_mat:
    U_total = U_i @ U_total

R_total = layout.scalar + 0*layout.scalar
for R_i in compuertas_rot:
    R_total = R_i * R_total

psi_test = np.array([1, 0], dtype=complex)
psi_final_std = U_total @ psi_test
psi_final_ag  = rotor_to_qubit(R_total * qubit_to_rotor(psi_test))

diff = min(
    np.max(np.abs(psi_final_std - psi_final_ag)),
    np.max(np.abs(psi_final_std + psi_final_ag))
)

print(f"    Circuito de {k} compuertas sobre |0⟩:")
print(f"    Resultado estándar: {psi_final_std}")
print(f"    Resultado AG:       {psi_final_ag}")
print(f"    Error: {diff:.2e}  →  {'✓' if diff < 1e-10 else 'ERROR'}")
assert diff < 1e-10
print(f"\n    ✓ Circuito completo de {k} compuertas = un único rotor")

# ── Test 5: verificación de isomorfismo SU(2) ↔ G+(R3) ──────
print("\n[5] Verificación del isomorfismo de grupos SU(2) ↔ G+(R3)")
print("    phi(U1·U2) = phi(U1)·phi(U2)\n")

np.random.seed(99)
errores_iso = []

for _ in range(100):
    axis1 = np.random.randn(3); axis1 /= np.linalg.norm(axis1)
    axis2 = np.random.randn(3); axis2 /= np.linalg.norm(axis2)
    t1, t2 = np.random.uniform(0, 2*np.pi, 2)

    U1 = np.cos(t1/2)*I2 - 1j*np.sin(t1/2)*(axis1[0]*sx + axis1[1]*sy + axis1[2]*sz)
    U2 = np.cos(t2/2)*I2 - 1j*np.sin(t2/2)*(axis2[0]*sx + axis2[1]*sy + axis2[2]*sz)

    R12_directo  = gate_to_rotor(U1 @ U2)
    R12_compuesto = gate_to_rotor(U1) * gate_to_rotor(U2)

    diff = min(
        max(abs(v) for v in (R12_directo - R12_compuesto).value),
        max(abs(v) for v in (R12_directo + R12_compuesto).value)
    )
    errores_iso.append(diff)

print(f"    Error máximo en phi(U1·U2) = phi(U1)·phi(U2): {max(errores_iso):.2e}")
assert max(errores_iso) < 1e-10
print("    ✓ Isomorfismo de grupos SU(2) ↔ G+(R3) confirmado")

print("\n" + "=" * 60)
print("RESULTADO: Qubit ↔ Rotor, Evolución Unitaria  ✓ VERIFICADO")
print("=" * 60)
