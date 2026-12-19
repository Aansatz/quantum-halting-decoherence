import numpy as np
import matplotlib.pyplot as plt

# Publication-grade Matplotlib styling
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9.5,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 150
})

rng = np.random.default_rng(42)

def halting_metrics(times: np.ndarray):
    """Exact Purity, von Neumann Entropy (bits), and Normalized l1-Coherence."""
    N = len(times)
    _, counts = np.unique(times, return_counts=True)
    p = counts / N
    purity = np.sum(p**2)
    entropy = -np.sum(p * np.log2(p))
    norm_coherence = (N * purity - 1.0) / (N - 1.0)
    return purity, entropy, norm_coherence

def sample_halting_times(dist_name: str, N: int, param: float):
    """Generate discrete halting steps t >= 1 for N parallel quantum branches."""
    if dist_name == "Gaussian":
        # Rounded normal around mean=50 with std=param
        return np.maximum(1, np.round(rng.normal(loc=50.0, scale=param, size=N))).astype(int)
    elif dist_name == "Geometric (Exp)":
        # Memoryless halting with per-step halt probability p=param
        return rng.geometric(p=param, size=N)
    elif dist_name == "Power-Law (Zipf)":
        # Heavy-tailed runtime P(t) ~ t^(-alpha), alpha=param > 1
        return rng.zipf(a=param, size=N)
    elif dist_name == "Uniform":
        # Uniform halting over [1, param]
        return rng.integers(1, int(param) + 1, size=N)
    else:
        raise ValueError(f"Unknown distribution: {dist_name}")

# --- Experiment A & B: Scaling with N = 2^n (n = 2..10) ---
n_qubits_list = np.arange(2, 11)
N_values = 2**n_qubits_list
n_trials = 500  # Increase to 2000+ for ultra-smooth bands

configs = {
    "Gaussian ($\\sigma=3$)":       ("Gaussian", 3.0, "#1f77b4", "o"),
    "Geometric ($p=0.15$)":        ("Geometric (Exp)", 0.15, "#ff7f0e", "s"),
    "Power-Law ($\\alpha=1.8$)":    ("Power-Law (Zipf)", 1.8, "#2ca02c", "^"),
    "Uniform ($T_{\\max}=16$)":     ("Uniform", 16, "#d62728", "D"),
}

results = {label: {"coh_mean": [], "coh_std": [], "ent_mean": [], "ent_std": []}
           for label in configs}

for label, (dname, param, _, _) in configs.items():
    for N in N_values:
        cohs, ents = [], []
        for _ in range(n_trials):
            t = sample_halting_times(dname, N, param)
            _, ent, coh = halting_metrics(t)
            cohs.append(coh)
            ents.append(ent)
        results[label]["coh_mean"].append(np.mean(cohs))
        results[label]["coh_std"].append(np.std(cohs))
        results[label]["ent_mean"].append(np.mean(ents))
        results[label]["ent_std"].append(np.std(ents))

# --- Experiment C: Power-Law Tail Exponent Sweep (alpha in [1.15, 4.0]) ---
N_fixed = 256
alphas = np.linspace(1.15, 4.0, 35)
alpha_coh_mean, alpha_coh_std = [], []
alpha_ent_mean, alpha_ent_std = [], []

for a in alphas:
    cohs, ents = [], []
    for _ in range(n_trials):
        t = sample_halting_times("Power-Law (Zipf)", N_fixed, a)
        _, ent, coh = halting_metrics(t)
        cohs.append(coh)
        ents.append(ent)
    alpha_coh_mean.append(np.mean(cohs))
    alpha_coh_std.append(np.std(cohs))
    alpha_ent_mean.append(np.mean(ents))
    alpha_ent_std.append(np.std(ents))

# --- Plotting ---
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

# Panel (a): Normalized l1-Coherence vs N
ax = axes[0]
for label, (_, _, color, marker) in configs.items():
    m = np.array(results[label]["coh_mean"])
    s = np.array(results[label]["coh_std"])
    ax.plot(N_values, m, marker=marker, ms=5, lw=1.8, color=color, label=label)
    ax.fill_between(N_values, np.clip(m - s, 0, 1), np.clip(m + s, 0, 1), color=color, alpha=0.15)

ax.set_xscale("log", base=2)
ax.set_xticks(N_values)
ax.set_xticklabels([f"$2^{{{n}}}$" for n in n_qubits_list])
ax.set_xlabel("Number of Parallel Branches $N = 2^n$")
ax.set_ylabel(r"Normalized $l_1$-Coherence $\tilde{C}_{l_1}(\rho_C)$")
ax.set_title("(a) Coherence Survival Across Distributions")
ax.set_ylim(-0.02, 1.02)
ax.grid(True, ls="--", alpha=0.35)
ax.legend(frameon=True, loc="best")

# Panel (b): von Neumann Entropy vs N
ax = axes[1]
for label, (_, _, color, marker) in configs.items():
    m = np.array(results[label]["ent_mean"])
    s = np.array(results[label]["ent_std"])
    ax.plot(N_values, m, marker=marker, ms=5, lw=1.8, color=color, label=label)
    ax.fill_between(N_values, np.maximum(0, m - s), m + s, color=color, alpha=0.15)

ax.plot(N_values, np.log2(N_values), "k--", lw=1.4, label=r"Max Decoherence ($\log_2 N$)")
ax.set_xscale("log", base=2)
ax.set_xticks(N_values)
ax.set_xticklabels([f"$2^{{{n}}}$" for n in n_qubits_list])
ax.set_xlabel("Number of Parallel Branches $N = 2^n$")
ax.set_ylabel(r"von Neumann Entropy $S(\rho_C)$ [bits]")
ax.set_title("(b) Entanglement Entropy Scaling")
ax.grid(True, ls="--", alpha=0.35)
ax.legend(frameon=True, loc="upper left")

# Panel (c): Power-Law Exponent Transition (N = 256)
ax = axes[2]
ax2 = ax.twinx()

m_c, s_c = np.array(alpha_coh_mean), np.array(alpha_coh_std)
m_e, s_e = np.array(alpha_ent_mean), np.array(alpha_ent_std)

l1 = ax.plot(alphas, m_c, color="#2ca02c", lw=2.2, label=r"$\tilde{C}_{l_1}(\rho_C)$")
ax.fill_between(alphas, np.clip(m_c - s_c, 0, 1), np.clip(m_c + s_c, 0, 1), color="#2ca02c", alpha=0.15)

l2 = ax2.plot(alphas, m_e, color="#9467bd", lw=2.2, ls="-.", label=r"$S(\rho_C)$ [bits]")
ax2.fill_between(alphas, np.maximum(0, m_e - s_e), m_e + s_e, color="#9467bd", alpha=0.15)

ax.set_xlabel(r"Power-Law Tail Exponent $\alpha$ ($P(t) \propto t^{-\alpha}$)")
ax.set_ylabel(r"Normalized $l_1$-Coherence $\tilde{C}_{l_1}$", color="#2ca02c")
ax2.set_ylabel(r"von Neumann Entropy $S(\rho_C)$ [bits]", color="#9467bd")
ax.set_title(f"(c) Heavy-Tail Coherence Transition ($N={N_fixed}$)")
ax.set_ylim(-0.02, 1.02)
ax.grid(True, ls="--", alpha=0.35)

lines = l1 + l2
labels = [l.get_label() for l in lines]
ax.legend(lines, labels, loc="center right", frameon=True)

plt.tight_layout()
plt.savefig("fig1_statistical_halting.png", dpi=300, bbox_inches="tight")
plt.savefig("fig1_statistical_halting.pdf", bbox_inches="tight")
plt.show()