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

# Computation-to-Halt transition Hamiltonian: |0> (Running) -> |1> (Halted)
Omega = 1.0
T_halt = np.pi / Omega  # Unperturbed halting time: P_halt(T_halt) = 1
H_comp = 0.5 * Omega * qt.sigmax()

ket_run = qt.basis(2, 0)
ket_halt = qt.basis(2, 1)
rho0 = qt.ket2dm(ket_run)
P_halt_op = qt.ket2dm(ket_halt)

# --- Panel (a): Discrete Projective Halting Checks (K measurements in [0, T_halt]) ---
K_vals = np.arange(1, 51)
# Probability that the computer NEVER halts (stays frozen in |0> across all K checks)
P_frozen_discrete = np.cos(np.pi / (2.0 * K_vals)) ** (2.0 * K_vals)
# Probability that it halts at least once during [0, T_halt]
P_halted_discrete = 1.0 - P_frozen_discrete

# --- Panel (b): Continuous Monitoring Dynamics (Lindblad Zeno Effect) ---
tlist = np.linspace(0.0, 2.0 * T_halt, 250)
gamma_slices = [0.0, 0.25, 1.0, 4.0, 12.0]
slice_colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]
traj_halt = {}

for gm in gamma_slices:
    c_ops = [np.sqrt(gm) * qt.sigmaz()] if gm > 0 else []
    res = qt.mesolve(H_comp, rho0, tlist, c_ops=c_ops, e_ops=[P_halt_op])
    traj_halt[gm] = res.expect[0]

# --- Panel (c): Halting Probability at t = T_halt vs Monitoring Rate gamma_m ---
gamma_sweep = np.logspace(-2, 2, 70)
P_halt_at_T = []
t_short = np.linspace(0.0, T_halt, 80)

for gm in gamma_sweep:
    c_ops = [np.sqrt(gm) * qt.sigmaz()]
    res = qt.mesolve(H_comp, rho0, t_short, c_ops=c_ops, e_ops=[P_halt_op])
    P_halt_at_T.append(res.expect[0][-1])

P_halt_at_T = np.array(P_halt_at_T)
# Analytical strong-Zeno asymptote: P_halt(T) ~ 0.5 * (1 - exp(-Omega^2 * T / (2 * gamma_m)))
P_zeno_asymp = 0.5 * (1.0 - np.exp(-(Omega**2 * T_halt) / (2.0 * gamma_sweep)))

# --- Plotting ---
fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.0), constrained_layout=True)

# Panel (a)
ax = axes[0]
ax.plot(K_vals, P_frozen_discrete, "o-", ms=4, lw=2.0, color="#d62728",
        label=r"Frozen in Running $|0\rangle$ ($P_{\mathrm{frozen}}$)")
ax.plot(K_vals, P_halted_discrete, "s--", ms=3.5, lw=1.8, color="#1f77b4",
        label=r"Halted at Least Once ($1 - P_{\mathrm{frozen}}$)")
ax.axhline(1.0, color="gray", ls=":", lw=1.0)
ax.set_xlabel(r"Number of Halting Checks $K$ in $[0, T_{\mathrm{halt}}]$")
ax.set_ylabel("Probability")
ax.set_title("(a) Discrete Quantum Zeno Freezing")
ax.set_ylim(-0.04, 1.06)
ax.grid(True, ls="--", alpha=0.35)
ax.legend(frameon=True, loc="center right")

# Panel (b)
ax = axes[1]
for gm, col in zip(gamma_slices, slice_colors):
    lbl = r"$\gamma_m/\Omega = 0$ (Unmonitored)" if gm == 0 else rf"$\gamma_m/\Omega = {gm:g}$"
    ax.plot(tlist / T_halt, traj_halt[gm], lw=2.0, color=col, label=lbl)

ax.axvline(1.0, color="black", ls=":", lw=1.2)
ax.text(1.03, 0.90, r"$t = T_{\mathrm{halt}}$", fontsize=9, color="black")
ax.set_xlabel(r"Normalized Time $t / T_{\mathrm{halt}}$")
ax.set_ylabel(r"Halting Probability $P_{\mathrm{halt}}(t)$")
ax.set_title("(b) Continuous Monitoring Trajectories")
ax.set_ylim(-0.04, 1.06)
ax.grid(True, ls="--", alpha=0.35)
ax.legend(frameon=True, loc="upper right", fontsize=8.5)

# Panel (c)
ax = axes[2]
ax.semilogx(gamma_sweep, P_halt_at_T, lw=2.4, color="#1f77b4",
            label=r"Exact Lindblad $P_{\mathrm{halt}}(T_{\mathrm{halt}})$")
ax.semilogx(gamma_sweep, P_zeno_asymp, "k--", lw=1.6,
            label=r"Strong-Zeno Asymptote ($\Gamma_{\mathrm{eff}} \propto \Omega^2/\gamma_m$)")
ax.axvspan(2.0, 100.0, color="#d62728", alpha=0.08, label="Zeno-Frozen Regime")
ax.axhline(0.5, color="gray", ls=":", lw=1.1)
ax.text(0.015, 0.53, "Classical Mixed Limit (0.5)", fontsize=8.5, color="dimgray")

ax.set_xlabel(r"Continuous Monitoring Rate $\gamma_m / \Omega$ (log scale)")
ax.set_ylabel(r"Halting Probability at $t = T_{\mathrm{halt}}$")
ax.set_title("(c) Coherent-to-Zeno Halting Transition")
ax.set_ylim(-0.04, 1.06)
ax.grid(True, which="both", ls="--", alpha=0.3)
ax.legend(frameon=True, loc="lower left", fontsize=8.5)

plt.savefig("fig4_zeno_halting.png", dpi=300, bbox_inches="tight")
plt.savefig("fig4_zeno_halting.pdf", bbox_inches="tight")
plt.show()