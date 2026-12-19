import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 8.8,
    "figure.dpi": 150
})

def compute_thermo(rho: np.ndarray, H: np.ndarray):
    """Exact Internal Energy U, Passive Energy U_p, Ergotropy W, and von Neumann Entropy S (bits)."""
    U = float(np.real(np.trace(rho @ H)))
    # Eigenvalues of rho (descending) and H (ascending) for passive state
    r_eigs = np.sort(np.clip(np.real(np.linalg.eigvalsh(rho)), 0.0, 1.0))[::-1]
    h_eigs = np.sort(np.real(np.linalg.eigvalsh(H)))
    U_passive = float(np.dot(r_eigs, h_eigs))
    ergotropy = max(0.0, U - U_passive)
    nonzero = r_eigs[r_eigs > 1e-15]
    entropy = float(-np.sum(nonzero * np.log2(nonzero)))
    return U, U_passive, ergotropy, entropy

# --- Panel (a): Single-Qubit LP Transition (|+>, H = |1><1|) ---
H1 = np.array([[0.0, 0.0], [0.0, 1.0]])
thetas = np.linspace(0.0, np.pi, 100)
U_list, Up_list, W_list = [], [], []

for th in thetas:
    c = 0.5 * np.cos(th / 2.0)
    rho = np.array([[0.5, c], [c, 0.5]])
    u, up, w, _ = compute_thermo(rho, H1)
    U_list.append(u)
    Up_list.append(up)
    W_list.append(w)

# --- Panel (b): Multi-Branch (N = 8, 3-Qubit Register) vs Distinct Halting Times M ---
n_qubits = 3
N = 2**n_qubits
# Additive 3-qubit Hamiltonian: energy = Hamming weight (number of |1>s)
hamming_energies = np.array([bin(i).count("1") for i in range(N)], dtype=float)
H3 = np.diag(hamming_energies)

M_vals = np.arange(1, N + 1)
W_multi, F_multi, S_multi = [], [], []
T_eff = 0.4  # Effective bath temperature (k_B = 1) for Helmholtz Free Energy F = U - T*S

for M in M_vals:
    q, r = divmod(N, M)
    sizes = [q + 1] * r + [q] * (M - r)
    rho_N = np.zeros((N, N), dtype=float)
    idx = 0
    for sz in sizes:
        v = np.zeros(N)
        v[idx:idx + sz] = 1.0 / np.sqrt(sz)
        rho_N += (sz / N) * np.outer(v, v)
        idx += sz
    u, _, w, s = compute_thermo(rho_N, H3)
    W_multi.append(w)
    S_multi.append(s)
    F_multi.append(u - T_eff * s)

# --- Panel (c): Coherent vs Incoherent Ergotropy Trade-off across Polarizations p1 ---
p1_vals = [0.50, 0.70, 0.90]
p1_colors = ["#1f77b4", "#2ca02c", "#d62728"]
tradeoff_data = {}

for p1 in p1_vals:
    p0 = 1.0 - p1
    s_arr, w_arr = [], []
    for th in thetas:
        off_diag = np.sqrt(p0 * p1) * np.cos(th / 2.0)
        rho = np.array([[p0, off_diag], [off_diag, p1]])
        _, _, w, s = compute_thermo(rho, H1)
        s_arr.append(s)
        w_arr.append(w)
    tradeoff_data[p1] = (np.array(s_arr), np.array(w_arr))

# --- Plotting ---
fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.1), constrained_layout=True)

# Panel (a)
ax = axes[0]
ax.plot(thetas, U_list, "k--", lw=1.8, label=r"Internal Energy $U = \mathrm{Tr}(\rho_C H)$")
ax.plot(thetas, W_list, color="#1f77b4", lw=2.3, label=r"Extractable Work (Ergotropy $\mathcal{W}$)")
ax.plot(thetas, Up_list, color="#d62728", lw=2.3, label=r"Locked Passive Energy $U_{\mathrm{passive}}$")
ax.fill_between(thetas, 0, W_list, color="#1f77b4", alpha=0.10)
ax.set_xticks([0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi])
ax.set_xticklabels(["0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"])
ax.set_xlabel(r"Ancilla Coupling Angle $\theta$ (rad)")
ax.set_ylabel(r"Energy / Work ($\hbar\omega = 1$)")
ax.set_title(r"(a) Work Locking Under Halting Decoherence")
ax.set_ylim(-0.02, 0.60)
ax.grid(True, ls="--", alpha=0.35)
ax.legend(frameon=True, loc="center right")

# Panel (b)
ax = axes[1]
ax.plot(M_vals, W_multi, "o-", ms=5, lw=2.2, color="#1f77b4", label=r"Ergotropy $\mathcal{W}(\rho_C)$")
ax.plot(M_vals, F_multi, "s--", ms=5, lw=2.0, color="#ff7f0e",
        label=rf"Helmholtz Free Energy $F = U - TS$ ($T={T_eff}$)")
ax.axhline(0.0, color="gray", ls=":", lw=1.0)
ax.set_xticks(M_vals)
ax.set_xlabel(r"Distinct Halting Times ($M$) for $N=8$ Branches")
ax.set_ylabel(r"Thermodynamic Potential ($\hbar\omega = 1$)")
ax.set_title(r"(b) Multi-Branch Ergotropy & Free Energy Decay")
ax.grid(True, ls="--", alpha=0.35)
ax.legend(frameon=True, loc="upper right")

# Panel (c)
ax = axes[2]
for p1, col in zip(p1_vals, p1_colors):
    s_arr, w_arr = tradeoff_data[p1]
    incoh = max(0.0, 2.0 * p1 - 1.0)
    lbl = rf"$p_1 = {p1:.1f}$ (Incoh. floor = {incoh:.1f})"
    ax.plot(s_arr, w_arr, lw=2.3, color=col, label=lbl)
    # Mark endpoints theta=0 (S=0) and theta=pi (max S)
    ax.scatter([s_arr[0], s_arr[-1]], [w_arr[0], w_arr[-1]], color=col, s=35, zorder=5)

ax.set_xlabel(r"von Neumann Entropy $S(\rho_C)$ [bits]")
ax.set_ylabel(r"Extractable Work $\mathcal{W}$ ($\hbar\omega = 1$)")
ax.set_title(r"(c) Coherent vs. Incoherent Ergotropy")
ax.set_xlim(-0.03, 1.05)
ax.set_ylim(-0.03, 0.98)
ax.grid(True, ls="--", alpha=0.35)
ax.legend(frameon=True, loc="upper right")

plt.savefig("fig6_ergotropy_thermodynamics.png", dpi=300, bbox_inches="tight")
plt.savefig("fig6_ergotropy_thermodynamics.pdf", bbox_inches="tight")
plt.show()