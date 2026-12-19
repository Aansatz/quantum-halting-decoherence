import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9.0,
    "figure.dpi": 150
})

def grover_async_halting(N: int, theta: float, n_steps: int):
    """
    Exact 2D invariant-subspace {|w>, |s_perp>} density-matrix evolution
    of Grover's algorithm under Linden-Popescu asynchronous halting.
    Each oracle query damps off-diagonal coherence between |w> and |s_perp>
    by eta = cos(theta / 2).
    """
    sin_phi = 1.0 / np.sqrt(N)
    cos_phi = np.sqrt(1.0 - 1.0 / N)

    # Initial uniform superposition |s> = sin(phi)|w> + cos(phi)|s_perp>
    s_vec = np.array([sin_phi, cos_phi], dtype=float)
    rho = np.outer(s_vec, s_vec)

    # Oracle O = diag(-1, 1) and Diffusion D = 2|s><s| - I
    O = np.array([[-1.0, 0.0], [0.0, 1.0]])
    D = 2.0 * np.outer(s_vec, s_vec) - np.eye(2)

    eta = np.cos(theta / 2.0)
    probs = [rho[0, 0]]

    for _ in range(n_steps):
        # 1. Oracle phase flip
        rho = O @ rho @ O.T
        # 2. Linden-Popescu halting-time ancilla dephasing between |w> and |s_perp>
        rho[0, 1] *= eta
        rho[1, 0] *= eta
        # 3. Grover diffusion
        rho = D @ rho @ D.T
        probs.append(float(np.real(rho[0, 0])))

    return np.array(probs)

# --- Panel (a): Grover Trajectories for N = 64 ---
N_demo = 64
k_max = 14
thetas_demo = [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi]
labels_demo = [
    r"$\theta = 0$ (Ideal Grover)",
    r"$\theta = \pi/4$",
    r"$\theta = \pi/2$",
    r"$\theta = 3\pi/4$",
    r"$\theta = \pi$ (Full LP Tagging)"
]
colors_demo = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]
trajs_demo = [grover_async_halting(N_demo, th, k_max) for th in thetas_demo]

# --- Panel (b): 2D Phase Diagram of Peak Success Probability P_max(N, theta) ---
n_bits_grid = np.arange(3, 13)  # N = 8 .. 4096
theta_grid = np.linspace(0.0, np.pi, 50)
Pmax_grid = np.zeros((len(theta_grid), len(n_bits_grid)))

for j, nb in enumerate(n_bits_grid):
    N = 2**nb
    r_opt = max(2, int(np.ceil(0.85 * np.pi / 4.0 * np.sqrt(N))) + 2)
    for i, th in enumerate(theta_grid):
        p_curve = grover_async_halting(N, th, r_opt)
        Pmax_grid[i, j] = np.max(p_curve)

# --- Panel (c): Query Complexity Scaling Q_exp = min_k (k / P(k)) vs N ---
n_bits_scale = np.arange(3, 15)  # N = 8 .. 16384
N_scale = 2**n_bits_scale
thetas_scale = [0.0, 0.25, 0.60, np.pi]
labels_scale = [
    r"$\theta = 0$ (Quantum $O(\sqrt{N})$)",
    r"$\theta = 0.25$ rad (Weak Tagging)",
    r"$\theta = 0.60$ rad (Moderate)",
    r"$\theta = \pi$ (Classical $O(N)$)"
]
colors_scale = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
markers_scale = ["o", "^", "s", "D"]
Q_expected = {th: [] for th in thetas_scale}

for N in N_scale:
    # Optimal restart query count occurs within ~2*sqrt(N) steps
    max_k = int(max(10, min(600, np.ceil(2.5 * np.sqrt(N)))))
    for th in thetas_scale:
        p_curve = grover_async_halting(N, th, max_k)
        k_arr = np.arange(1, max_k + 1)
        expected_queries = np.min(k_arr / np.maximum(p_curve[1:], 1e-12))
        Q_expected[th].append(expected_queries)

# --- Plotting ---
fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.2), constrained_layout=True)

# Panel (a)
ax = axes[0]
k_axis = np.arange(0, k_max + 1)
for tr, lbl, col in zip(trajs_demo, labels_demo, colors_demo):
    ax.plot(k_axis, tr, "o-", ms=4, lw=2.0, color=col, label=lbl)
ax.axvline(6, color="gray", ls=":", lw=1.2)
ax.text(6.2, 0.08, r"$R_{\mathrm{opt}} = 6$", fontsize=9, color="dimgray")
ax.set_xlabel("Grover Iterations $k$")
ax.set_ylabel(r"Success Probability $P_{\mathrm{success}}(k)$")
ax.set_title(r"(a) Collapse of Grover Amplification ($N=64$)")
ax.set_ylim(-0.03, 1.05)
ax.grid(True, ls="--", alpha=0.35)
ax.legend(frameon=True, loc="upper right", fontsize=8.5)

# Panel (b)
ax = axes[1]
NB, TH = np.meshgrid(n_bits_grid, theta_grid)
im = ax.pcolormesh(NB, TH, Pmax_grid, shading="auto", cmap="magma", vmin=0, vmax=1)
cs = ax.contour(NB, TH, Pmax_grid, levels=[0.2, 0.5, 0.8], colors="white", linewidths=1.1, linestyles="--")
ax.clabel(cs, inline=True, fontsize=8.5, fmt="%.1f")
cb = fig.colorbar(im, ax=ax, pad=0.02)
cb.set_label(r"Peak Success Probability $P_{\max}$")
ax.set_yticks([0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi])
ax.set_yticklabels(["0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"])
ax.set_xlabel(r"Search Space Size $n = \log_2 N$ (qubits)")
ax.set_ylabel(r"Halting-Tag Coupling $\theta$ (rad)")
ax.set_title("(b) Quantum Advantage Survival Map")

# Panel (c)
ax = axes[2]
for th, lbl, col, mk in zip(thetas_scale, labels_scale, colors_scale, markers_scale):
    ax.loglog(N_scale, Q_expected[th], marker=mk, ms=4.5, lw=2.0, color=col, label=lbl)

# Reference slopes O(sqrt(N)) and O(N)
ax.loglog(N_scale, (np.pi / 4.0) * np.sqrt(N_scale), "k--", lw=1.2, alpha=0.7, label=r"Ref: $\frac{\pi}{4}\sqrt{N}$")
ax.loglog(N_scale, 0.25 * N_scale, "k:", lw=1.3, alpha=0.7, label=r"Ref: $N/4$ (Linear)")

ax.set_xlabel(r"Database Size $N = 2^n$ (log scale)")
ax.set_ylabel(r"Expected Queries $\min_k [k / P(k)]$ (log scale)")
ax.set_title(r"(c) Transition from $O(\sqrt{N})$ to $O(N)$")
ax.grid(True, which="both", ls="--", alpha=0.3)
ax.legend(frameon=True, loc="upper left", fontsize=8.0)

plt.savefig("fig5_grover_halting.png", dpi=300, bbox_inches="tight")
plt.savefig("fig5_grover_halting.pdf", bbox_inches="tight")
plt.show()