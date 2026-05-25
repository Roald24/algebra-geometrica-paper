import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'figure.facecolor': '#1a1a2e',
    'axes.facecolor':   '#16213e',
    'axes.edgecolor':   '#e0e0e0',
    'text.color':       '#e0e0e0',
    'axes.labelcolor':  '#e0e0e0',
    'xtick.color':      '#e0e0e0',
    'ytick.color':      '#e0e0e0',
    'grid.color':       '#333',
    'legend.facecolor': '#1a1a2e',
    'legend.edgecolor': '#555',
})

# ── Figura A: err vs (norma-1) ────────────────────────────────
data = np.load('/home/claude/exp_largo_results.npy')
t, err_ag, err_quat, norm_ag, norm_quat = data

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
drift_ag   = norm_ag   - 1
drift_quat = norm_quat - 1
slope_ag,   intercept_ag   = np.polyfit(drift_ag,   err_ag,   1)
slope_quat, intercept_quat = np.polyfit(drift_quat, err_quat, 1)

for ax, drift, err, slope, intercept, color, label in [
    (axes[0], drift_ag,   err_ag,   slope_ag,   intercept_ag,   '#f4a261', 'Rotores AG'),
    (axes[1], drift_quat, err_quat, slope_quat, intercept_quat, '#2a9d8f', 'Cuaterniones'),
]:
    sc = ax.scatter(drift, err, c=t, cmap='plasma', s=3, alpha=0.5, zorder=3)
    cb = plt.colorbar(sc, ax=ax, pad=0.01)
    cb.set_label('Tiempo (s)', color='#e0e0e0')
    cb.ax.yaxis.set_tick_params(color='#e0e0e0')
    plt.setp(cb.ax.yaxis.get_ticklabels(), color='#e0e0e0')
    x_line = np.linspace(drift.min(), drift.max(), 200)
    r2 = 1 - np.var(err-(slope*drift+intercept))/np.var(err)
    ax.plot(x_line, slope*x_line + intercept, color='white',
            linewidth=2, linestyle='--',
            label=f'pendiente = {slope:.3f}  R²={r2:.4f}')
    ax.plot(x_line, x_line, color='gray', linewidth=1,
            linestyle=':', alpha=0.5, label='pendiente = 1 (ref.)')
    ax.set_xlabel('Drift de norma  (N − 1)', fontsize=10)
    ax.set_ylabel('Error posicional', fontsize=10)
    ax.set_title(label, fontsize=12, fontweight='bold', color=color)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)

fig.suptitle('Error posicional vs Drift de norma  (T=2000s)',
             fontsize=13, fontweight='bold', color='#e0e0e0', y=1.01)
plt.tight_layout()
plt.savefig('/home/claude/figA_err_vs_drift.png', dpi=150,
            bbox_inches='tight', facecolor='#1a1a2e')
plt.close()
print('Figura A guardada')

# ── Figura B: slope vs N_target (experimento 2) ──────────────
N_vals    = [1.5,  2.0,  3.0,  5.0,  8.0,  12.0]
slope_ag  = [0.51, 0.55, 0.93, 0.94, 0.97,  0.97]
slope_qu  = [2.23, 2.41, 2.71, 3.17, 3.70,  4.28]

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(N_vals, slope_ag, 'o-', color='#f4a261', linewidth=2,
        markersize=7, label='Rotores AG')
ax.plot(N_vals, slope_qu, 's-', color='#2a9d8f', linewidth=2,
        markersize=7, label='Cuaterniones')
ax.axhline(1, color='white', linestyle='--', alpha=0.4,
           linewidth=1, label='slope = 1')
ax.axhline(2, color='gray', linestyle=':', alpha=0.4,
           linewidth=1, label='slope = 2 (predicción teórica)')
ax.set_xlabel('Norma N del elemento no unitario', fontsize=11)
ax.set_ylabel('Slope  err / (N−1)', fontsize=11)
ax.set_title('Slope en función de N — Experimento 2\n'
             'AG converge a 1  |  Quat diverge',
             fontsize=12, fontweight='bold', color='#e0e0e0')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.2)
ax.set_facecolor('#16213e')
fig.patch.set_facecolor('#1a1a2e')
plt.tight_layout()
plt.savefig('/home/claude/figB_slope_vs_N.png', dpi=150,
            bbox_inches='tight', facecolor='#1a1a2e')
plt.close()
print('Figura B guardada')

# ── Figura C: slope vs dt (experimento 3) ────────────────────
dts_vals   = [0.05,  0.02,  0.01,   0.005,  0.002,  0.001]
slope_ag_dt= [0.846, 0.929, 0.934,  0.936,  0.936,  0.936]
slope_qu_dt= [3.248, 3.184, 3.172,  3.171,  3.171,  3.171]

fig, ax = plt.subplots(figsize=(9, 5))
ax.semilogx(dts_vals, slope_ag_dt, 'o-', color='#f4a261',
            linewidth=2, markersize=7, label='Rotores AG')
ax.semilogx(dts_vals, slope_qu_dt, 's-', color='#2a9d8f',
            linewidth=2, markersize=7, label='Cuaterniones')
ax.axhline(0.936, color='#f4a261', linestyle='--', alpha=0.4, linewidth=1)
ax.axhline(3.171, color='#2a9d8f', linestyle='--', alpha=0.4, linewidth=1)
ax.set_xlabel('Paso de integración dt (escala log)', fontsize=11)
ax.set_ylabel('Slope  err / (N−1)', fontsize=11)
ax.set_title('Slope en función de dt — Experimento 3\n'
             'Ambos slopes convergen cuando dt→0',
             fontsize=12, fontweight='bold', color='#e0e0e0')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.2)
ax.set_facecolor('#16213e')
fig.patch.set_facecolor('#1a1a2e')
plt.tight_layout()
plt.savefig('/home/claude/figC_slope_vs_dt.png', dpi=150,
            bbox_inches='tight', facecolor='#1a1a2e')
plt.close()
print('Figura C guardada')

# ── Figura D: separación de fuentes de error (experimento 4) ─
# Error total Euler vs Error de fase RK4 vs Error de norma (diferencia)
data_e = np.load('/home/claude/exp4_euler.npy')
data_r = np.load('/home/claude/exp4_rk4.npy')
t_e, ea_e, eq_e, na_e, nq_e = data_e
t_r, ea_r, eq_r, na_r, nq_r = data_r

# Interpolar RK4 en los mismos tiempos que Euler
ea_r_interp = np.interp(t_e, t_r, ea_r)

err_norma_ag = ea_e - ea_r_interp  # error debido al drift de norma

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Panel izquierdo: descomposición del error AG
ax = axes[0]
ax.semilogy(t_e, ea_e + 1e-20, color='#f4a261', linewidth=1.5,
            label='Error total (Euler)', alpha=0.9)
ax.semilogy(t_r, ea_r + 1e-20, color='white', linewidth=1.5,
            linestyle='--', label='Error de fase (RK4)', alpha=0.9)
ax.semilogy(t_e, np.abs(err_norma_ag) + 1e-20, color='#e63946',
            linewidth=1.5, linestyle=':', label='Error de norma (diferencia)')
ax.set_xlabel('Tiempo (s)', fontsize=10)
ax.set_ylabel('Error posicional (log)', fontsize=10)
ax.set_title('Rotores AG — Descomposición del error',
             fontsize=11, fontweight='bold', color='#f4a261')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.2)

# Panel derecho: norma en función del tiempo
ax = axes[1]
ax.plot(t_e, na_e, color='#f4a261', linewidth=1.5,
        label='AG — Euler', alpha=0.9)
ax.plot(t_r, na_r, color='white', linewidth=1.5,
        linestyle='--', label='AG — RK4', alpha=0.9)
ax.plot(t_e, nq_e, color='#2a9d8f', linewidth=1.5,
        linestyle='-.', label='Quat — Euler', alpha=0.9)
ax.axhline(1, color='gray', linestyle=':', alpha=0.5)
ax.set_xlabel('Tiempo (s)', fontsize=10)
ax.set_ylabel('Norma del elemento', fontsize=10)
ax.set_title('Drift de norma: Euler vs RK4',
             fontsize=11, fontweight='bold', color='#e0e0e0')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.2)

for ax in axes:
    ax.set_facecolor('#16213e')
fig.patch.set_facecolor('#1a1a2e')
fig.suptitle('Experimento 4 — Separación de fuentes de error',
             fontsize=13, fontweight='bold', color='#e0e0e0')
plt.tight_layout()
plt.savefig('/home/claude/figD_rk4_vs_euler.png', dpi=150,
            bbox_inches='tight', facecolor='#1a1a2e')
plt.close()
print('Figura D guardada')

print('\nTodas las figuras generadas.')
