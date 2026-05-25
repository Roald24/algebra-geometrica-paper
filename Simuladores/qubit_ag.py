"""
Simulador de Qubit basado en Álgebra Geométrica
================================================
Roald Varon — 2026

Implementa un simulador de circuitos de un qubit usando rotores de G+(R3)
como representación del estado, con visualización en la esfera de Bloch.

El estado |psi> se representa como un rotor R en G+(R3):
    alpha = a0 - i*a3,  beta = a2 - i*a1
    R = a0 + a1*e23 + a2*e13 + a3*e12

La evolución bajo una compuerta U corresponde a R' = R_U * R.

Uso:
    python qubit_ag.py

Requisitos:
    pip install numpy clifford matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from clifford.g3 import layout, e1, e2, e3, e12, e13, e23

# ─────────────────────────────────────────────────────────────
# NÚCLEO AG: conversiones y operaciones
# ─────────────────────────────────────────────────────────────

def qubit_to_rotor(psi):
    """Estado cuántico |psi> = [alpha, beta] -> rotor de G+(R3)."""
    a, b = psi[0], psi[1]
    return a.real*layout.scalar + (-b.imag)*e23 + b.real*e13 + (-a.imag)*e12

def rotor_to_qubit(R):
    """Rotor de G+(R3) -> estado cuántico [alpha, beta]."""
    a0 = float(R.value[0])
    a3 = float(R.value[4])   # e12
    a2 = float(R.value[5])   # e13
    a1 = float(R.value[6])   # e23
    return np.array([complex(a0, -a3), complex(a2, -a1)])

def gate_to_rotor(U):
    """Compuerta SU(2) (matriz 2x2) -> rotor de G+(R3)."""
    a0 =  U[0,0].real
    a3 = -U[0,0].imag
    a2 = -U[0,1].real
    a1 = -U[0,1].imag
    return a0*layout.scalar + a1*e23 + a2*e13 + a3*e12

def rotor_norm(R):
    """Norma del rotor (debe ser 1 para rotores unitarios)."""
    return float((R * ~R).value[0]) ** 0.5

def bloch_vector(psi):
    """
    Calcula el vector de Bloch (x,y,z) de un estado cuántico.
    Relación con |psi> = [alpha, beta]:
        x = 2*Re(alpha*conj(beta))
        y = 2*Im(alpha*conj(beta))
        z = |alpha|^2 - |beta|^2
    """
    alpha, beta = psi[0], psi[1]
    x = 2 * (alpha * np.conj(beta)).real
    y = 2 * (alpha * np.conj(beta)).imag
    z = abs(alpha)**2 - abs(beta)**2
    return np.array([x, y, z])

# ─────────────────────────────────────────────────────────────
# COMPUERTAS ESTÁNDAR (matrices SU(2))
# ─────────────────────────────────────────────────────────────

I2 = np.eye(2, dtype=complex)
sx = np.array([[0,1],[1,0]], dtype=complex)
sy = np.array([[0,-1j],[1j,0]], dtype=complex)
sz = np.array([[1,0],[0,-1]], dtype=complex)

def Rx(theta):
    """Rotación de theta alrededor del eje x."""
    return np.cos(theta/2)*I2 - 1j*np.sin(theta/2)*sx

def Ry(theta):
    """Rotación de theta alrededor del eje y."""
    return np.cos(theta/2)*I2 - 1j*np.sin(theta/2)*sy

def Rz(theta):
    """Rotación de theta alrededor del eje z."""
    return np.cos(theta/2)*I2 - 1j*np.sin(theta/2)*sz

# Compuertas discretas estándar
GATES = {
    'H':  1j*(sx + sz) / np.sqrt(2),                        # Hadamard
    'X':  sx,                                             # Pauli X (NOT)
    'Y':  sy,                                             # Pauli Y
    'Z':  sz,                                             # Pauli Z
    'S':  np.array([[1,0],[0,1j]], dtype=complex) / np.sqrt(1j),   # Phase S (SU2)
    'T':  np.array([[1,0],[0,np.exp(1j*np.pi/4)]], dtype=complex) / np.sqrt(np.exp(1j*np.pi/4)),  # T (SU2)
    'Rx90':  Rx(np.pi/2),
    'Ry90':  Ry(np.pi/2),
    'Rz90':  Rz(np.pi/2),
}

# ─────────────────────────────────────────────────────────────
# SIMULADOR
# ─────────────────────────────────────────────────────────────

class QubitSimulator:
    """
    Simulador de un qubit que mantiene dos representaciones en paralelo:
    - Representación AG: rotor R en G+(R3)
    - Representación estándar: vector [alpha, beta] en C^2

    Permite comparar ambas en cada paso y verificar que coinciden.
    """

    def __init__(self, state='0'):
        """
        Inicializa el qubit.
        state: '0' -> |0>, '1' -> |1>, '+' -> |+>, '-' -> |->,
               'i' -> |i>, array numpy para estado arbitrario
        """
        estados_base = {
            '0': np.array([1, 0], dtype=complex),
            '1': np.array([0, 1], dtype=complex),
            '+': np.array([1, 1], dtype=complex) / np.sqrt(2),
            '-': np.array([1, -1], dtype=complex) / np.sqrt(2),
            'i': np.array([1, 1j], dtype=complex) / np.sqrt(2),
        }

        if isinstance(state, str):
            psi0 = estados_base.get(state, estados_base['0'])
        else:
            psi0 = np.array(state, dtype=complex)
            psi0 /= np.linalg.norm(psi0)

        self.psi     = psi0.copy()             # estado estándar
        self.rotor   = qubit_to_rotor(psi0)    # estado AG
        self.history = [bloch_vector(psi0)]    # trayectoria en esfera de Bloch
        self.circuit = []                       # log del circuito

        print(f"\n{'='*55}")
        print(f"  Simulador de Qubit — Álgebra Geométrica")
        print(f"{'='*55}")
        print(f"  Estado inicial: |{state}>")
        print(f"  Bloch: {bloch_vector(psi0)}")
        print(f"  Rotor: {self.rotor}")
        print(f"  Norma del rotor: {rotor_norm(self.rotor):.10f}")

    def apply(self, gate_name, theta=None):
        """
        Aplica una compuerta al qubit.

        gate_name: nombre de la compuerta ('H', 'X', 'Rx', etc.)
        theta: ángulo para compuertas paramétricas (Rx, Ry, Rz)
        """
        # Obtener la matriz de la compuerta
        if gate_name in ['Rx', 'Ry', 'Rz']:
            if theta is None:
                raise ValueError(f"La compuerta {gate_name} requiere un ángulo theta")
            funcs = {'Rx': Rx, 'Ry': Ry, 'Rz': Rz}
            U = funcs[gate_name](theta)
            label = f"{gate_name}({theta:.3f})"
        elif gate_name in GATES:
            U = GATES[gate_name]
            label = gate_name
        else:
            raise ValueError(f"Compuerta desconocida: {gate_name}")

        # ── Evolución en AG ──────────────────────────────────
        R_U = gate_to_rotor(U)
        self.rotor = R_U * self.rotor

        # ── Evolución estándar ───────────────────────────────
        self.psi = U @ self.psi

        # ── Verificación cruzada ─────────────────────────────
        psi_from_rotor = rotor_to_qubit(self.rotor)
        diff = min(
            np.max(np.abs(self.psi - psi_from_rotor)),
            np.max(np.abs(self.psi + psi_from_rotor))
        )

        # Registrar
        bv = bloch_vector(self.psi)
        self.history.append(bv)
        self.circuit.append(label)

        print(f"\n  [{len(self.circuit)}] Compuerta: {label}")
        print(f"      Bloch:          {bv}")
        print(f"      |psi| estándar: {self.psi}")
        print(f"      Rotor AG:       {self.rotor}")
        print(f"      Norma rotor:    {rotor_norm(self.rotor):.10f}")
        print(f"      Error AG vs std:{diff:.2e}  {'✓' if diff < 1e-10 else '⚠ DIVERGENCIA'}")

        return self

    def measure_probs(self):
        """Calcula las probabilidades de medir |0> y |1>."""
        p0 = abs(self.psi[0])**2
        p1 = abs(self.psi[1])**2
        print(f"\n  Probabilidades:")
        print(f"    P(|0>) = {p0:.6f}")
        print(f"    P(|1>) = {p1:.6f}")
        return p0, p1

    def plot_bloch(self, titulo="Trayectoria en la Esfera de Bloch"):
        """Visualiza la trayectoria del estado sobre la esfera de Bloch."""
        fig = plt.figure(figsize=(10, 8))
        ax  = fig.add_subplot(111, projection='3d')

        # ── Esfera de Bloch ──────────────────────────────────
        u = np.linspace(0, 2*np.pi, 40)
        v = np.linspace(0, np.pi, 40)
        xs = np.outer(np.cos(u), np.sin(v))
        ys = np.outer(np.sin(u), np.sin(v))
        zs = np.outer(np.ones(np.size(u)), np.cos(v))
        ax.plot_surface(xs, ys, zs, alpha=0.05, color='royalblue')
        ax.plot_wireframe(xs, ys, zs, alpha=0.08, color='royalblue', linewidth=0.5)

        # Ejes cardinales
        for vec, lbl in [([1.3,0,0],'x'), ([0,1.3,0],'y'), ([0,0,1.3],'z')]:
            ax.quiver(0,0,0, *vec, color='gray', alpha=0.5,
                      arrow_length_ratio=0.1, linewidth=1)
            ax.text(*[c*1.15 for c in vec], f'${lbl}$',
                    color='gray', fontsize=11)

        # Polos
        ax.text(0, 0,  1.15, '$|0\\rangle$', ha='center', fontsize=11,
                color='navy', fontweight='bold')
        ax.text(0, 0, -1.15, '$|1\\rangle$', ha='center', fontsize=11,
                color='darkred', fontweight='bold')

        # ── Trayectoria ──────────────────────────────────────
        historia = np.array(self.history)
        n = len(historia)

        # Línea de trayectoria con gradiente de color
        for i in range(n - 1):
            t = i / max(n - 2, 1)
            color = plt.cm.plasma(t)
            ax.plot(historia[i:i+2, 0],
                    historia[i:i+2, 1],
                    historia[i:i+2, 2],
                    color=color, linewidth=2.5, alpha=0.9)

        # Puntos de cada estado
        for i, (punto, label) in enumerate(
            zip(historia, ['inicio'] + self.circuit)
        ):
            t = i / max(n - 1, 1)
            color = plt.cm.plasma(t)
            ax.scatter(*punto, color=color, s=60, zorder=5)
            ax.text(punto[0]*1.08, punto[1]*1.08, punto[2]*1.08,
                    f' {i}: {label}', fontsize=8, color=color)

        # Vector al estado final
        final = historia[-1]
        ax.quiver(0, 0, 0, *final,
                  color='crimson', alpha=0.9,
                  arrow_length_ratio=0.12, linewidth=2)

        # ── Anotación del circuito ───────────────────────────
        circuito_str = " → ".join(['|ψ₀⟩'] + self.circuit)
        fig.text(0.5, 0.02, f'Circuito: {circuito_str}',
                 ha='center', fontsize=9,
                 style='italic', color='dimgray')

        # ── Info AG ──────────────────────────────────────────
        rotor_str = str(self.rotor)[:60]
        fig.text(0.02, 0.95,
                 f'Representación AG\nRotor final: {rotor_str}\nNorma: {rotor_norm(self.rotor):.8f}',
                 fontsize=7.5, color='darkgreen',
                 verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='honeydew', alpha=0.6))

        ax.set_xlim([-1.2, 1.2])
        ax.set_ylim([-1.2, 1.2])
        ax.set_zlim([-1.2, 1.2])
        ax.set_box_aspect([1, 1, 1])
        ax.set_title(titulo, fontsize=13, fontweight='bold', pad=15)
        ax.set_xlabel('X', labelpad=8)
        ax.set_ylabel('Y', labelpad=8)
        ax.set_zlabel('Z', labelpad=8)

        plt.tight_layout()
        nombre_archivo = titulo.lower().replace(' ', '_').replace(':', '') + '.png'
        plt.savefig(nombre_archivo, dpi=150, bbox_inches='tight')
        print(f"\n  Gráfico guardado: {nombre_archivo}")
        plt.show()


# ─────────────────────────────────────────────────────────────
# DEMO: tres circuitos de ejemplo
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":

    print("\n" + "="*55)
    print("  DEMO 1: Circuito de Bell prep (H → Rz)")
    print("="*55)

    q = QubitSimulator('0')
    q.apply('H')
    q.apply('Rz', theta=np.pi/3)
    q.apply('Ry', theta=np.pi/4)
    q.measure_probs()
    q.plot_bloch("Demo 1: H → Rz(60°) → Ry(45°)")

    print("\n" + "="*55)
    print("  DEMO 2: Rotación completa alrededor del eje X")
    print("="*55)

    q2 = QubitSimulator('0')
    for i in range(8):
        q2.apply('Rx', theta=np.pi/4)
    q2.measure_probs()
    q2.plot_bloch("Demo 2: 8 × Rx(45°) = rotación completa")

    print("\n" + "="*55)
    print("  DEMO 3: Circuito QFT-like")
    print("="*55)

    q3 = QubitSimulator('+')
    q3.apply('T')
    q3.apply('H')
    q3.apply('S')
    q3.apply('T')
    q3.apply('H')
    q3.measure_probs()
    q3.plot_bloch("Demo 3: T → H → S → T → H")
