import numpy as np
import matplotlib.pyplot as plt
import qutip as qt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9.0,
    "figure.dpi": 150
})

# Operators on (Computation C, Ancilla A)
I2 = qt.qeye(2)
sx, sy, sz = qt.sigmax(), qt.sigmay(), qt.sigmaz()
sm = qt.destroy(2)  # Relaxation |1> -> |0>
P1 = qt.ket2dm(qt.basis(2, 1))

# Initial state: |+, 0>
ket_plus = (qt.basis(2, 0) + qt.basis(2, 1)).unit()
psi0 = qt.tensor(ket_plus, qt.basis(2, 0))
rho0 = qt.ket2dm(psi0)
rho0_C = rho0.ptrace(0)

# --- Experiment A: 3D Bloch Trajectories of Computation Qubit C ---
omega = 2.5   # Free Larmor precession frequency on C
g = 1.0       # Ancilla halting-coupling strength
H_total = 0.5 * omega * qt.tensor(sz, I2) + 0.5 * g * qt.tensor(P1, sy)
tlist = np.linspace(0.0, 2.0 * np.pi, 300)

def get_bloch_trajectory(gamma_phi: float, gamma_1: float):
    c_ops = []
    if gamma_phi > 0:
        c_ops.append(np.sqrt(gamma_phi) * qt.tensor(sz, I2))
    if gamma_1 > 0:
        c_ops.append(np.sqrt(gamma_1) * qt.tensor(sm, I2))
    res = qt.mesolve(H_total, rho0, tlist, c_ops=c_ops)
    x = np.array([qt.expect(sx, s.ptrace(0)) for s in res.states])
    y = np.array([qt.expect(sy, s.ptrace(0)) for s in res.states])
    z = np.array([qt.expect(sz, s.ptrace(0)) for s in res.states])
    return x, y, z, res.states

x_closed, y_closed, z_closed, _ = get_bloch_trajectory(0.0, 0.0)
x_deph, y_deph, z_deph, _       = get_bloch_trajectory(0.15, 0.0)
x_therm, y_therm, z_therm, _    = get_bloch_trajectory(0.12, 0.18)

# --- Experiment B & C: Mandelstam-Tamm Quantum Speed Limit (QSL) ---
# Pure halting-tagging interaction H_tag = (g/2) |1><1|_C x sigma_y^(A)
g_vals = np.linspace(0.25, 3.0, 40)
delta_E_vals = []
tau_qsl_vals = []
tau_actual_vals = []

for g_i in g_vals:
    H_tag = 0.5 * g_i * qt.tensor(P1, sy)
    # Energy variance Delta E = sqrt(<H^2> - <H>^2) on initial state
    dE = np.sqrt(max(0.0, float(qt.expect(H_tag**2, psi0) - qt.expect(H_tag, psi0)**2)))
    delta_E_vals.append(dE)
    # Mandelstam-Tamm bound to reach orthogonal ancilla tagging (Bures angle = pi/4 for global state)
    # Global state |psi(t)> = (1/sqrt(2))(|0,0> + |1>(cos(gt/2)|0> + sin(gt/2)|1>))
    # Overlap |<psi(0)|psi(t)>| = (1 + cos(gt/2))/2 -> at gt = pi, overlap = 1/2 -> angle = pi/3
    target_angle = np.arccos(0.5)  # pi/3 rad at full LP tagging (gt = pi)
    tau_qsl_vals.append(target_angle / dE)
    tau_actual_vals.append(np.pi / g_i)  # Exact time when ancilla becomes orthogonal (gt = pi)

# Time evolution of Bures angle vs Mandelstam-Tamm ceiling for g = 1.0
t_qsl = np.linspace(0.0, np.pi, 120)
H_tag_1 = 0.5 * 1.0 * qt.tensor(P1, sy)
dE_1 = np.sqrt(float(qt.expect(H_tag_1**2, psi0) - qt.expect(H_tag_1, psi0)**2))

res_closed = qt.mesolve(H_tag_1, rho0, t_qsl, c_ops=[])
res_noisy  = qt.mesolve(H_tag_1, rho0, t_qsl, c_ops=[np.sqrt(0.2) * qt.tensor(sz, I2)])

bures_closed = [np.arccos(np.clip(qt.fidelity(rho0, s), 0.0, 1.0)) for s in res_closed.states]
bures_noisy  = [np.arccos(np.clip(qt.fidelity(rho0, s), 0.0, 1.0)) for s in res_noisy.states]
mt_ceiling   = np.minimum(np.pi / 2.0, dE_1 * t_qsl)

# --- Plotting ---
fig = plt.figure(figsize=(18.0, 5.4), constrained_layout=True)

# Panel (a): 3D Bloch Sphere
ax1 = fig.add_subplot(1, 3, 1, projection="3d")

# Wireframe unit sphere
u = np.linspace(0, 2 * np.pi, 36)
v = np.linspace(0, np.pi, 18)
xs = np.outer(np.cos(u), np.sin(v))
ys = np.outer(np.sin(u), np.sin(v))
zs = np.outer(np.ones_like(u), np.cos(v))
ax1.plot_wireframe(xs, ys, zs, color="lightgray", alpha=0.35, linewidth=0.6)

# Axes lines
ax1.plot([-1.1, 1.1], [0, 0], [0, 0], "k-", lw=0.6, alpha=0.4)
ax1.plot([0, 0], [-1.1, 1.1], [0, 0], "k-", lw=0.6, alpha=0.4)
ax1.plot([0, 0], [0, 0], [-1.1, 1.1], "k-", lw=0.6, alpha=0.4)
ax1.text(0, 0, 1.18, r"$|0\rangle$", ha="center", fontsize=10)
ax1.text(0, 0, -1.25, r"$|1\rangle$", ha="center", fontsize=10)
ax1.text(1.18, 0, 0, r"$|+\rangle$", ha="center", fontsize=10)

ax1.plot(x_closed, y_closed, z_closed, color="#1f77b4", lw=2.0, label=r"Closed ($\gamma=0$)")
ax1.plot(x_deph, y_deph, z_deph, color="#ff7f0e", lw=2.0, label=r"Dephasing ($\gamma_\phi=0.15$)")
ax1.plot(x_therm, y_therm, z_therm, color="#d62728", lw=2.2, label=r"Thermal ($T_1+T_2$)")
ax1.scatter([1], [0], [0], color="black", s=45, zorder=5, label=r"Start $|+\rangle$")

ax1.set_xlim(-1.05, 1.05)
ax1.set_ylim(-1.05, 1.05)
ax1.set_zlim(-1.05, 1.05)
ax1.set_box_aspect([1, 1, 1])
ax1.set_xlabel(r"$\langle\sigma_x\rangle$")
ax1.set_ylabel(r"$\langle\sigma_y\rangle$")
ax1.set_zlabel(r"$\langle\sigma_z\rangle$")
ax1.set_title("(a) 3D Bloch Collapse Trajectory")
ax1.view_init(elev=22, azim=35)
ax1.legend(loc="upper left", fontsize=8.5, frameon=True)

# Panel (b): Energy-Time QSL Scaling
ax2 = fig.add_subplot(1, 3, 2)
ax2.plot(delta_E_vals, tau_actual_vals, color="#1f77b4", lw=2.2, label=r"Actual Halting-Tag Time $\tau_{\mathrm{LP}} = \pi/g$")
ax2.plot(delta_E_vals, tau_qsl_vals, color="#d62728", lw=2.0, ls="--", label=r"Mandelstam–Tamm Bound $\tau_{\mathrm{QSL}} = \mathcal{L}/\Delta E$")
ax2.fill_between(delta_E_vals, 0, tau_qsl_vals, color="#d62728", alpha=0.12, label="Physically Forbidden Region")

ax2.set_xlabel(r"Interaction Energy Spread $\Delta E$ ($\hbar=1$)")
ax2.set_ylabel(r"Minimum Time to Orthogonalize $\tau$")
ax2.set_title("(b) Quantum Speed Limit of Halting Detection")
ax2.set_ylim(0, min(14, max(tau_actual_vals) * 1.05))
ax2.grid(True, ls="--", alpha=0.35)
ax2.legend(frameon=True, loc="upper right")

# Panel (c): Bures Angle vs QSL Bound
ax3 = fig.add_subplot(1, 3, 3)
ax3.plot(t_qsl, mt_ceiling, "k--", lw=1.8, label=r"MT Speed Ceiling $\Delta E \cdot t$")
ax3.plot(t_qsl, bures_closed, color="#1f77b4", lw=2.2, label=r"Closed LP Evolution ($\gamma=0$)")
ax3.plot(t_qsl, bures_noisy, color="#2ca02c", lw=2.2, ls="-.", label=r"Open LP Evolution ($\gamma_\phi=0.2$)")
ax3.axhline(np.pi / 3.0, color="gray", ls=":", lw=1.2)
ax3.text(0.15, np.pi / 3.0 + 0.04, r"Full LP Tagging ($\mathcal{L}=\pi/3$)", fontsize=8.5, color="dimgray")

ax3.set_xticks([0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi])
ax3.set_xticklabels(["0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"])
ax3.set_xlabel(r"Evolution Time $gt$")
ax3.set_ylabel(r"Bures Angle $\mathcal{L}(\rho_0, \rho_t)$ [rad]")
ax3.set_title("(c) Evolution Speed vs. Mandelstam–Tamm Bound")
ax3.set_ylim(0, 1.35)
ax3.grid(True, ls="--", alpha=0.35)
ax3.legend(frameon=True, loc="upper left")

plt.savefig("fig3_bloch_qsl.png", dpi=300, bbox_inches="tight")
plt.savefig("fig3_bloch_qsl.pdf", bbox_inches="tight")
plt.show()