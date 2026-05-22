"""
Prueba Computacional A.1
========================
Verifica que la sub-álgebra de grado par G+(R2) es isomorfa a los números complejos C.

Estrategia:
  1. Construir G(R2) con la biblioteca clifford.
  2. Verificar que (e1e2)^2 = -1.
  3. Definir un isomorfismo explícito phi: G+(R2) -> C.
  4. Verificar que phi preserva suma y producto para muestras aleatorias.
"""

import numpy as np
import clifford as cf

print("=" * 60)
print("PRUEBA A.1 — Isomorfismo G+(R2) ≅ C")
print("=" * 60)

# ── Construir G(R2) ──────────────────────────────────────────
layout, blades = cf.Cl(2)
e1 = blades['e1']
e2 = blades['e2']
e12 = blades['e12']   # biversor del plano = "i" geométrico

print("\n[1] Verificación de (e1e2)^2 = -1")
resultado = e12 * e12
print(f"    (e1e2)^2 = {resultado}")
assert float((e12 * e12).value[0]) == -1.0, "ERROR: (e1e2)^2 ≠ -1"
print("    ✓ Confirmado: (e1e2)^2 = -1")

# ── Isomorfismo phi: G+(R2) -> C ─────────────────────────────
# Un elemento de G+(R2) es: z = a*1 + b*e12
# phi(z) = a + b*i  (número complejo)

def to_complex(mv):
    """Proyecta un multivector de grado par de G(R2) a C."""
    a = float(mv.value[0])   # componente escalar (grado 0)
    b = float(mv.value[3])   # componente e12 (grado 2, índice 3 en G(R2))
    return complex(a, b)

def from_complex(z):
    """Lleva un número complejo a G+(R2)."""
    return z.real * layout.scalar + z.imag * e12

print("\n[2] Verificación de que phi es homomorfismo de anillos")
print("    Probando con 100 pares aleatorios (a + b*e12)...\n")

np.random.seed(42)
errores_suma  = []
errores_prod  = []

for _ in range(100):
    a1, b1 = np.random.uniform(-5, 5, 2)
    a2, b2 = np.random.uniform(-5, 5, 2)

    # Elementos en G+(R2)
    z1_ag = a1 * layout.scalar + b1 * e12
    z2_ag = a2 * layout.scalar + b2 * e12

    # Elementos en C
    z1_c = complex(a1, b1)
    z2_c = complex(a2, b2)

    # Verificar phi(z1 + z2) = phi(z1) + phi(z2)
    suma_ag = to_complex(z1_ag + z2_ag)
    suma_c  = z1_c + z2_c
    errores_suma.append(abs(suma_ag - suma_c))

    # Verificar phi(z1 * z2) = phi(z1) * phi(z2)
    prod_ag = to_complex(z1_ag * z2_ag)
    prod_c  = z1_c * z2_c
    errores_prod.append(abs(prod_ag - prod_c))

print(f"    Error máximo en sumas:     {max(errores_suma):.2e}")
print(f"    Error máximo en productos: {max(errores_prod):.2e}")

tol = 1e-10
assert max(errores_suma) < tol,  "ERROR: phi no preserva la suma"
assert max(errores_prod) < tol,  "ERROR: phi no preserva el producto"
print(f"    ✓ Ambos errores < {tol:.0e} — isomorfismo confirmado numéricamente")

# ── Ejemplo explícito ────────────────────────────────────────
print("\n[3] Ejemplo explícito")
z1_ag = 3 * layout.scalar + 4 * e12
z2_ag = 1 * layout.scalar + (-2) * e12
prod  = z1_ag * z2_ag

print(f"    z1 = 3 + 4·e12  ↔  3 + 4i")
print(f"    z2 = 1 - 2·e12  ↔  1 - 2i")
print(f"    z1·z2 en AG = {prod}")
print(f"    z1·z2 en C  = {complex(3,4) * complex(1,-2)}")
print(f"    ↔  {to_complex(prod)}")

print("\n" + "=" * 60)
print("RESULTADO: G+(R2) ≅ C  ✓ VERIFICADO")
print("=" * 60)
