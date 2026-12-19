import numpy as np
import matplotlib.pyplot as plt
import qutip as qt

# Publication-grade styling
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9.5,
    "figure.dpi": 150
})

# Operators on (Computation C, Ancilla A)
I2 = qt.qeye(2)
sz = qt.sigmaz()
sy = qt.sigmay()
P1 = qt.ket2dm(qt.basis(2, 1))

# Initial state: |+, 0>
ket_plus = (qt.basis(2, 0) + qt.basis(2, 1)).unit()
rho0 = qt.ket2dm(qt.tensor(ket_plus, qt.basis(2, 0)))

# Interaction Hamiltonian during asynchronous halting window (g = 1.0)
g = 1.0
H_int = 0.5 * g * qt.tensor(P1, sy)

# Collapse base operators
op_C_dephase = qt.tensor(sz, I2)
op_A_dephase = qt.tensor(I2, sz)

def solve_point(dt: float, gamma: float):
    """Solve Lindblad master equation for halting delay dt and dephasing rate gamma."""
    if dt < 1e-9:
        rho_final = rho0
    else:
        c_ops = []
        if gamma > 0:
            c_ops = [np.sqrt(gamma) * op_C_dephase, np.sqrt(0.5 * gamma) * op_A_dephase]
        tlist = np.linspace(0.0, dt, 25)
        res = qt.mesolve(H_int, rho0, tlist, c_ops=c_ops)
        rho_final = res.states[-1]

    rho_C = rho_final.ptrace(0)
    # Interferometric visibility V = 2 * |rho_01|
    visibility = float(2.0 * np.abs(rho_C.full()[0, 1]))
    entropy = max(0.0, float(qt.entropy_vn(rho_C, base=2)))
    return visibility, entropy

# --- 2D Grid Sweep: dt in [0, 2*pi], gamma in [0, 0.5] ---
n_dt = 45
n_gamma = 40
dt_vals = np.linspace(0.0, 2.0 * np.pi, n_dt)
gamma_vals = np.linspace(0.0, 0.5, n_gamma)

V_grid = np.zeros((n_gamma, n_dt))
S_grid = np.zeros((n_gamma, n_dt))

print(f"Running {n_dt * n_gamma} Lindblad master equation simulations...")
for i, gam in enumerate(gamma_vals):
    for j, dt in enumerate(dt_vals):
        V_grid[i, j], S_grid[i, j] = solve_point(dt, gam)
print("Done!")

# --- 1D Slices for Panel (c): Revival Suppression ---
slice_gammas = [0.0, 0.03, 0.10, 0.30]
slice_colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
dt_fine = np.linspace(0.0, 2.0 * np.pi, 100)
slices = {gam: [solve_point(dt, gam)[0] for dt in dt_fine] for gam in slice_gammas}

# --- Plotting ---
fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
DT, GAM = np.meshgrid(dt_vals, gamma_vals)

# Panel (a): 2D Visibility Phase Diagram
ax = axes[0]
im1 = ax.pcolormesh(DT, GAM, V_grid, shading="auto", cmap="inferno", vmin=0, vmax=1)
cs1 = ax.contour(DT, GAM, V_grid, levels=[0.2, 0.5, 0.8], colors="white", linewidths=1.1, linestyles="--")
ax.clabel(cs1, inline=True, fontsize=8.5, fmt="V=%.1f")
cb1 = fig.colorbar(im1, ax=ax, pad=0.02)
cb1.set_label(r"Interference Visibility $V$")
ax.set_xticks([0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi])
ax.set_xticklabels(["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
ax.set_xlabel(r"Asynchronous Halting Delay $g\Delta t$")
ax.set_ylabel(r"Dephasing Rate $\gamma / g$")
ax.set_title("(a) Quantum Visibility Phase Diagram")

# Panel (b): 2D von Neumann Entropy Phase Diagram
ax = axes[1]
im2 = ax.pcolormesh(DT, GAM, S_grid, shading="auto", cmap="viridis", vmin=0, vmax=1)
cs2 = ax.contour(DT, GAM, S_grid, levels=[0.2, 0.5, 0.8], colors="white", linewidths=1.1, linestyles="--")
ax.clabel(cs2, inline=True, fontsize=8.5, fmt="S=%.1f")
cb2 = fig.colorbar(im2, ax=ax, pad=0.02)
cb2.set_label(r"von Neumann Entropy $S(\rho_C)$ [bits]")
ax.set_xticks([0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi])
ax.set_xticklabels(["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
ax.set_xlabel(r"Asynchronous Halting Delay $g\Delta t$")
ax.set_ylabel(r"Dephasing Rate $\gamma / g$")
ax.set_title("(b) Entanglement Entropy Landscape")

# Panel (c): 1D Cross-Sections (Closed-System Revival vs Open-System Collapse)
ax = axes[2]
for gam, col in zip(slice_gammas, slice_colors):
    lbl = r"$\gamma = 0$ (Closed Revival)" if gam == 0 else rf"$\gamma/g = {gam:.2f}$"
    ax.plot(dt_fine, slices[gam], lw=2.0, color=col, label=lbl)

ax.axvline(np.pi, color="gray", ls=":", lw=1.2)
ax.text(np.pi + 0.12, 0.88, "Max LP\nTagging", fontsize=8.5, color="dimgray")
ax.set_xticks([0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi])
ax.set_xticklabels(["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
ax.set_xlabel(r"Asynchronous Halting Delay $g\Delta t$")
ax.set_ylabel(r"Interference Visibility $V$")
ax.set_ylim(-0.03, 1.05)
ax.set_title("(c) Suppression of Quantum Revival")
ax.grid(True, ls="--", alpha=0.35)
ax.legend(frameon=True, loc="lower left")

plt.tight_layout()
plt.savefig("fig2_lindblad_phase_diagram.png", dpi=300, bbox_inches="tight")
plt.savefig("fig2_lindblad_phase_diagram.pdf", bbox_inches="tight")
plt.show()