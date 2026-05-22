"""
Script Maestro — Pruebas Computacionales
=========================================
Álgebra Geométrica como Marco Unificador:
De las Rotaciones Clásicas a los Operadores Cuánticos

Ejecuta todas las verificaciones numéricas del paper en orden.
Cada prueba corresponde a una demostración del Apéndice A.

Uso:
    python verificaciones.py

Requisitos:
    pip install clifford numpy scipy
"""

import subprocess
import sys
import os
import time

PRUEBAS = [
    ("A.1", "A1_isomorfismo_complejos.py",    "Isomorfismo G⁺(R²) ≅ ℂ"),
    ("A.2", "A2_isomorfismo_cuaterniones.py",  "Isomorfismo G⁺(R³) ≅ ℍ (cuaterniones)"),
    ("A.3", "A3_formula_sandwich.py",          "Fórmula de sandwich = Rotación SO(3)"),
    ("A.4", "A4_matrices_pauli.py",            "Matrices de Pauli como generadores de G(R³)"),
    ("A.5", "A5_pseudoescalar.py",             "Pseudoescalar I ↔ i·I₂ (conexión cuántica)"),
    ("A.6", "A6_qubit_rotor.py",               "Qubit como Rotor: Evolución Unitaria"),
]

def separador(char="═", ancho=62):
    return char * ancho

def encabezado():
    print()
    print(separador())
    print("  VERIFICACIONES COMPUTACIONALES DEL PAPER")
    print("  Álgebra Geométrica como Marco Unificador")
    print(separador())
    print()

def correr_prueba(codigo, archivo):
    """Ejecuta un script Python y captura su salida."""
    ruta = os.path.join(os.path.dirname(__file__), archivo)
    resultado = subprocess.run(
        [sys.executable, ruta],
        capture_output=True,
        text=True
    )
    return resultado

def main():
    encabezado()

    resultados = {}
    tiempos    = {}

    for codigo, archivo, descripcion in PRUEBAS:
        print(f"  Ejecutando {codigo}: {descripcion}")
        print(f"  {'─' * 56}")

        t0 = time.time()
        res = correr_prueba(codigo, archivo)
        elapsed = time.time() - t0

        tiempos[codigo] = elapsed

        if res.returncode == 0:
            # Imprimir salida indentada
            for linea in res.stdout.strip().split('\n'):
                print(f"  {linea}")
            resultados[codigo] = True
        else:
            print(f"  ✗ ERROR en {codigo}")
            print(f"  {'─' * 56}")
            for linea in res.stderr.strip().split('\n')[-10:]:
                print(f"  {linea}")
            resultados[codigo] = False

        print()

    # ── Resumen final ──────────────────────────────────────────
    print(separador())
    print("  RESUMEN DE VERIFICACIONES")
    print(separador())
    print()

    total  = len(PRUEBAS)
    ok     = sum(resultados.values())
    fallos = total - ok

    for codigo, archivo, descripcion in PRUEBAS:
        estado = "✓ PASÓ" if resultados.get(codigo) else "✗ FALLÓ"
        t = tiempos.get(codigo, 0)
        print(f"  {estado}  {codigo}  {descripcion:<42}  ({t:.2f}s)")

    print()
    print(separador("─"))
    print(f"  Total: {ok}/{total} pruebas pasaron  |  Tiempo total: {sum(tiempos.values()):.2f}s")
    print(separador("─"))
    print()

    if fallos == 0:
        print("  ✓ TODAS LAS DEMOSTRACIONES VERIFICADAS COMPUTACIONALMENTE")
        print()
        print("  Los isomorfismos algebraicos del paper son numéricamente")
        print("  correctos con errores < 1e-10 en todos los casos probados.")
    else:
        print(f"  ✗ {fallos} PRUEBA(S) FALLARON — revisar los scripts individuales")

    print()
    print(separador())
    print()

    return 0 if fallos == 0 else 1

if __name__ == "__main__":
    sys.exit(main())
