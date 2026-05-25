"""
Simulador de Cuerpo Rígido — Comparación de Representaciones
=============================================================
Roald Varon — 2026

Simula la rotación de un cuerpo rígido bajo velocidad angular constante
usando tres representaciones en paralelo.
Modificado para simulación de tiempo prolongado (1000s).
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from clifford.g3 import layout, e1, e2, e3, e12, e23, e13, e123

# Inicializar Álgebra Geométrica G(R^3)
blades = layout

def skew(w):
    """Matriz antisimétrica para el producto vectorial."""
    return np.array([
        [0, -w[2], w[1]],
        [w[2], 0, -w[0]],
        [-w[1], w[0], 0]
    ])

def quat_mul(q1, q2):
    """Multiplicación de cuaterniones [w, x, y, z]."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ])

def simular(omega, t_total=1000.0, dt=0.01, renorm_interval=None):
    """Ejecuta la simulación numérica en paralelo para las tres representaciones."""
    pasos = int(t_total / dt)
    tiempo = np.linspace(0, t_total, pasos)
    
    omega_vec = np.array(omega)
    w_norm = np.linalg.norm(omega_vec)
    
    # 1. Inicialización SO(3)
    M = np.eye(3)
    
    # 2. Inicialización Cuaterniones
    q = np.array([1.0, 0.0, 0.0, 0.0])
    
    # 3. Inicialización Álgebra Geométrica (Rotor)
    R = 1.0 + 0.0*e12
    # Bivector de velocidad angular: B = omega_x*e23 + omega_y*e13 + omega_z*e12
    B = omega_vec[0]*e23 + omega_vec[1]*e13 + omega_vec[2]*e12
    
    # Historiales de métricas
    drift_so3 = []
    drift_quat = []
    drift_ag = []
    
    err_pos_quat = []
    err_pos_ag = []
    
    # Vector de prueba inicial en el espacio del cuerpo (eje x)
    v0 = np.array([1.0, 0.0, 0.0])
    
    traj_so3 = []
    traj_quat = []
    traj_ag = []
    
    for i in range(pasos):
        t = tiempo[i]
        
        # --- Solución Exacta SO(3) para velocidad angular constante ---
        if w_norm > 1e-10:
            axis = omega_vec / w_norm
            theta = w_norm * t
            K = skew(axis)
            R_exact = np.eye(3) + np.sin(theta)*K + (1-np.cos(theta))*np.dot(K, K)
        else:
            R_exact = np.eye(3)
        
        v_exact = np.dot(R_exact, v0)
        
        # --- 1. Evolución SO(3) Numérica ---
        if w_norm > 1e-10:
            K_dt = skew(omega_vec / w_norm)
            theta_dt = w_norm * dt
            R_step = np.eye(3) + np.sin(theta_dt)*K_dt + (1-np.cos(theta_dt))*np.dot(K_dt, K_dt)
            M = np.dot(R_step, M)
        
        v_so3 = np.dot(M, v0)
        traj_so3.append(v_so3)
        
        # --- 2. Evolución Cuaternión (Euler hacia adelante) ---
        w_q = np.array([0.0, omega_vec[0], omega_vec[1], omega_vec[2]])
        dq = 0.5 * quat_mul(w_q, q)
        q = q + dq * dt
        
        if renorm_interval and (i % renorm_interval == 0):
            q = q / np.linalg.norm(q)
            
        # Extracción: v' = q * v * q*
        q_conj = np.array([q[0], -q[1], -q[2], -q[3]])
        v_q_pure = np.array([0.0, v0[0], v0[1], v0[2]])
        v_rot_q = quat_mul(quat_mul(q, v_q_pure), q_conj)
        v_quat = v_rot_q[1:]
        traj_quat.append(v_quat)
        
        # --- 3. Evolución Álgebra Geométrica (Euler hacia adelante) ---
        dR = 0.5 * R * B
        R = R + dR * dt
        
        if renorm_interval and (i % renorm_interval == 0):
            # Corregido: Uso de [0] para extraer la parte escalar en clifford
            R_rev = ~R
            norm_ag = float((R * R_rev)[0])
            if norm_ag > 0:
                R = R / np.sqrt(norm_ag)
                
        # Extracción: v' = R * v * ~R
        v_multivec = v0[0]*e1 + v0[1]*e2 + v0[2]*e3
        v_rot_ag = R * v_multivec * ~R
        v_ag = np.array([float(v_rot_ag[e1]), float(v_rot_ag[e2]), float(v_rot_ag[e3])])
        traj_ag.append(v_ag)
        
        # --- Cálculo de Métricas ---
        d_so3 = np.linalg.norm(np.dot(M.T, M) - np.eye(3))
        d_quat = np.abs(np.linalg.norm(q) - 1.0)
        
        # Corregido: Uso de [0] para extraer la parte escalar en el cálculo de drift
        R_rev = ~R
        d_ag = np.abs(float((R * R_rev)[0]) - 1.0)
        
        drift_so3.append(d_so3)
        drift_quat.append(d_quat)
        drift_ag.append(d_ag)
        
        err_pos_quat.append(np.linalg.norm(v_quat - v_exact))
        err_pos_ag.append(np.linalg.norm(v_ag - v_exact))
        
    return {
        'tiempo': tiempo,
        'drift_so3': np.array(drift_so3),
        'drift_quat': np.array(drift_quat),
        'drift_ag': np.array(drift_ag),
        'err_quat': np.array(err_pos_quat),
        'err_ag': np.array(err_pos_ag),
        'traj_so3': np.array(traj_so3),
        'traj_quat': np.array(traj_quat),
        'traj_ag': np.array(traj_ag)
    }

def plot_drift(resultados, etiquetas, titulo):
    plt.figure(figsize=(10, 5))
    for res, etiq in zip(resultados, etiquetas):
        plt.plot(res['tiempo'], res['drift_so3'] + 1e-16, label=f'{etiq} - SO(3)', linestyle=':')
        plt.plot(res['tiempo'], res['drift_quat'] + 1e-16, label=f'{etiq} - Cuat')
        plt.plot(res['tiempo'], res['drift_ag'] + 1e-16, label=f'{etiq} - AG', linestyle='--')
    plt.yscale('log')
    plt.xlabel('Tiempo (s)')
    plt.ylabel('Drift de Normalización (escala log)')
    plt.title(titulo)
    plt.grid(True, which="both", ls="-")
    plt.legend()
    filename = f"drift_{titulo.replace(' ', '_').lower()}.png"
    plt.savefig(filename)
    plt.close()
    return filename

def plot_trayectoria(res, titulo):
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    stride = max(1, len(res['tiempo']) // 2000)
    
    ax.plot(res['traj_so3'][::stride, 0], res['traj_so3'][::stride, 1], res['traj_so3'][::stride, 2], label='SO(3) Exacto', color='black', lw=2)
    ax.plot(res['traj_quat'][::stride, 0], res['traj_quat'][::stride, 1], res['traj_quat'][::stride, 2], label='Cuaterniones', color='blue', alpha=0.7)
    ax.plot(res['traj_ag'][::stride, 0], res['traj_ag'][::stride, 1], res['traj_ag'][::stride, 2], label='Rotores AG', color='orange', alpha=0.7)
    
    u, v = np.mgrid[0:2*np.pi:50j, 0:np.pi:25j]
    x = np.cos(u)*np.sin(v)
    y = np.sin(u)*np.sin(v)
    z = np.cos(v)
    ax.plot_wireframe(x, y, z, color="gray", alpha=0.1, lw=0.5)
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(titulo)
    ax.legend()
    filename = f"trayectoria_{titulo.replace(' ', '_').lower()}.png"
    plt.savefig(filename)
    plt.close()
    return filename

def plot_divergencia_posicion(res, titulo):
    plt.figure(figsize=(10, 5))
    plt.plot(res['tiempo'], res['err_quat'], label='Cuaternión sin renorm.', color='blue')
    plt.plot(res['tiempo'], res['err_ag'], label='Rotor AG sin renorm.', color='orange')
    plt.xlabel('Tiempo (s)')
    plt.ylabel('Divergencia Posicional ||v_aprox - v_exacto||')
    plt.title(titulo)
    plt.grid(True)
    plt.legend()
    filename = f"divergencia_{titulo.replace(' ', '_').lower()}.png"
    plt.savefig(filename)
    plt.close()
    return filename

if __name__ == "__main__":
    print("Iniciando simulaciones de muy larga duración (10000s)...")
    
    # Experimento 1: Lo dejamos igual para mantener la referencia inicial corta
    res1 = simular(omega=[0.5, 0.3, 0.8], t_total=20.0, dt=0.05, renorm_interval=None)
    
    # !!! CAMBIO 1: Cambiar t_total a 10000.0 en el Experimento 2 y Experimento 3
    res2 = simular(omega=[0.5, 0.3, 0.8], t_total=10000.0, dt=0.01, renorm_interval=None)
    res3 = simular(omega=[0.5, 0.3, 0.8], t_total=10000.0, dt=0.05, renorm_interval=10)
    
    # !!! CAMBIO 2: Ajustar la máscara para evaluar el tramo asintótico final (Últimos 5000 segundos)
    mask_estable = res2['tiempo'] > 5000.0
    t_fase_estable = res2['tiempo'][mask_estable]
    
    log_t = np.log(t_fase_estable)
    log_err_quat = np.log(res2['err_quat'][mask_estable] + 1e-16)
    alpha_quat, _ = np.polyfit(log_t, log_err_quat, 1)
    
    log_err_ag = np.log(res2['err_ag'][mask_estable] + 1e-16)
    alpha_ag, _ = np.polyfit(log_t, log_err_ag, 1)
    
    print("\n" + "="*60)
    print("  ANÁLISIS DE LEY DE POTENCIA (t > 5000s)")
    print("="*60)
    print(f"  Exponente alpha - Cuaterniones: {alpha_quat:.2f} (Esperado ~1.00)")
    print(f"  Exponente alpha - Rotores AG:   {alpha_ag:.2f} (Esperado ~0.00)")
    print("="*60)
    
    # !!! CAMBIO 3: Actualizar los títulos de las etiquetas para que digan (t=10000s)
    archivos = []
    archivos += [plot_drift(
        [res1, res2, res3],
        [
            'Exp 1: paso dt=0.05s, sin renorm (t=20s)',
            'Exp 2: paso dt=0.01s, sin renorm (t=10000s)',
            'Exp 3: paso dt=0.05s, renorm c/10 pasos (t=10000s)',
        ],
        "Drift de normalización: SO(3) vs Cuaterniones vs Rotores AG (10000s)"
    )]
    
    archivos += [plot_trayectoria(
        res2,
        "Trayectoria del eje x — 10000s sin renormalización"
    )]
    
    archivos += [plot_divergencia_posicion(
        res2,
        "Divergencia posicional respecto a SO(3) analítico — 10000s"
    )]
    
    # El resto del código para el resumen final se mantiene igual...
    
    print("\n" + "="*60)
    print("  RESUMEN FINAL DE DRIFT")
    print("="*60)
    print(f"  {'Representación':<20} {'Drift exp1':>12} {'Drift exp2':>12} {'Drift exp3':>12}")
    print(f"  {'-'*58}")
    print(f"  {'SO(3) matrices':<20} {res1['drift_so3'][-1]:>12.3e} {res2['drift_so3'][-1]:>12.3e} {res3['drift_so3'][-1]:>12.3e}")
    print(f"  {'Cuaterniones':<20} {res1['drift_quat'][-1]:>12.3e} {res2['drift_quat'][-1]:>12.3e} {res3['drift_quat'][-1]:>12.3e}")
    print(f"  {'Rotores AG':<20} {res1['drift_ag'][-1]:>12.3e} {res2['drift_ag'][-1]:>12.3e} {res3['drift_ag'][-1]:>12.3e}")
    print("="*60)
    print(f"\nGráficos guardados exitosamente: {', '.join(archivos)}")