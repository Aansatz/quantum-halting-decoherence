# Quantum Decoherence in Asynchronous Halting Problems

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![QuTiP](https://img.shields.io/badge/QuTiP-Open%20Quantum%20Systems-orange.svg)](https://qutip.org/)
[![Wolfram](https://img.shields.io/badge/Wolfram-Mathematica%20Notebook-red.svg)](https://www.wolfram.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A computational and theoretical physics research suite investigating how **asynchronous halting** across superposed computational branches destroys quantum coherence, suppresses algorithmic speedups, induces Quantum Zeno freezing, and locks extractable thermodynamic work (ergotropy).

Building upon the foundational results of **Turing (1936)**, **Myers (1997)**, and **Linden & Popescu (1998)**, this repository combines a symbolic **Wolfram Language** analytical baseline with a 6-module **Python (`QuTiP`)** numerical laboratory covering large-$`N`$ statistical runtime distributions, open-system Lindblad dynamics, Mandelstam–Tamm Quantum Speed Limits, Quantum Zeno monitoring, Grover's search algorithm, and quantum thermodynamics.

---

## Repository Structure

```text
quantum_halting/
├── wolfram/
│   └── The Halting Problem for Quantum Computers.nb  # Symbolic & analytical baseline (V^2+D^2=1, N=8, Turing X-gate)
├── scripts/
│   ├── mod1_statistical_halting.py                   # Large-N Monte Carlo halting distributions
│   ├── mod2_lindblad_phase_diagram.py                # 2D open-system visibility & entropy maps
│   ├── mod3_bloch_qsl.py                             # 3D Bloch collapse & Mandelstam-Tamm QSL
│   ├── mod4_zeno_halting.py                          # Discrete & continuous Quantum Zeno freezing
│   ├── mod5_grover_halting.py                        # Grover O(sqrt(N)) -> O(N) complexity collapse
│   └── mod6_ergotropy_thermodynamics.py              # Ergotropy locking & Helmholtz free energy
├── figures/
│   ├── fig1_statistical_halting.png                  # (.pdf vector versions also included)
│   ├── fig2_lindblad_phase_diagram.png
│   ├── fig3_bloch_qsl.png
│   ├── fig4_zeno_halting.png
│   ├── fig5_grover_halting.png
│   └── fig6_ergotropy_thermodynamics.png
├── .gitattributes
├── LICENSE
├── requirements.txt
└── README.md
```

---

## Foundational Analytical Baseline (Wolfram Language)
Before scaling to open-system dynamics and Monte Carlo ensembles in Python (`QuTiP`), the core analytical identities are verified symbolically in `wolfram/The Halting Problem for Quantum Computers.nb`:
* **Wave–Particle Complementarity:** Continuous ancilla coupling $`\theta \in [0, \pi]`$ satisfying $`V^2 + D^2 = 1`$.
* **Block-Diagonal Fragmentation:** Exact reduced density matrix $`\rho_C`$ for $`N = 8`$ branches across $`M \in \{1, 2, 4, 8\}`$ distinct halting times.
* **Turing Negation Fixed Point:** Dynamical contrast between classical self-referential oscillation ($`X^k|0\rangle`$) and the quantum eigenstate ($`X|+\rangle = |+\rangle`$) prior to observer collapse.

---

## Research Modules & Key Findings

### Module 1: Statistical Halting Distributions ($`N = 2^2 \dots 2^{10}`$)
We evaluate the exact block-diagonal reduced density matrix $`\rho_C = \mathrm{Tr}_{H,A}(\rho_{CHA})`$ across 500 Monte Carlo realizations for Gaussian, Geometric, Uniform, and heavy-tailed Power-Law (Zipf, $`P(t) \propto t^{-\alpha}`$) halting-time distributions.
* **Heavy-Tail Coherence Survival:** Counterintuitively, Zipfian runtimes ($`\alpha = 1.8`$) preserve higher normalized $`l_1`$-coherence ($`\tilde{C}_{l_1} \approx 0.31`$) than Uniform or Gaussian distributions because a macroscopic fraction of branches ($`p_1 = 1/\zeta(\alpha)`$) halt simultaneously at $`t = 1`$.
* **Shannon Entropy Saturation:** Entanglement entropy $`S(\rho_C)`$ does not grow to the maximal decoherence ceiling $`\log_2 N`$; instead, it saturates at the Shannon entropy $`H(T)`$ of the halting-time distribution.

![Statistical Halting](figures/fig1_statistical_halting.png)

---

### Module 2: Open-System Lindblad Phase Diagrams
Solving the Lindblad master equation under the halting-tagging Hamiltonian $`H_{\mathrm{int}} = \frac{g}{2}|1\rangle\langle 1|_C \otimes \sigma_y^{(A)}`$ with Markovian dephasing ($`\gamma`$), we map the survival of interferometric visibility $`V = 2|\rho_{01}|`$ and entanglement entropy $`S(\rho_C)`$.
* **Revival Suppression:** While a closed system ($`\gamma = 0`$) exhibits full quantum revival at $`g\Delta t = 2\pi`$, even weak environmental dephasing ($`\gamma/g \gtrsim 0.1`$) exponentially crushes the revival island, rendering halting decoherence irreversible.

![Lindblad Phase Diagram](figures/fig2_lindblad_phase_diagram.png)

---

### Module 3: 3D Bloch Trajectories & Mandelstam–Tamm Quantum Speed Limit
We track the 3D Bloch vector collapse of the computation qubit under Larmor precession, ancilla tagging, and thermal ($`T_1 + T_2`$) noise, alongside the **Mandelstam–Tamm Quantum Speed Limit (QSL)** $`\tau_{\mathrm{QSL}} = \mathcal{L} / \Delta E`$.
* **Near-Optimal Tagging:** Unitary Linden–Popescu tagging operates close to the fundamental energy–time QSL ceiling ($`\tau_{\mathrm{LP}} = \pi/g`$).
* **Open-System Speedup:** Under dephasing ($`\gamma_\phi = 0.2`$), the Bures angle $`\mathcal{L}(\rho_0, \rho_t)`$ surpasses the unitary Mandelstam–Tamm ceiling $`\Delta E \cdot t`$, demonstrating environment-assisted departure from the initial coherent state (Deffner–Lutz open-system QSL).

![Bloch and QSL](figures/fig3_bloch_qsl.png)

---

### Module 4: Quantum Zeno Halting Paradox
Modeling the running-to-halted transition via $`H_{\mathrm{comp}} = \frac{\Omega}{2}\sigma_x`$, we investigate both discrete projective checks ($`K`$ measurements) and continuous Lindblad monitoring ($`\gamma_m`$).
* **Computation Freezing:** Frequent halting checks suppress the transition probability as $`P_{\mathrm{frozen}}(K) = \cos^{2K}(\pi / 2K) \to 1`$. Under continuous monitoring, the effective halting rate collapses as $`\Gamma_{\mathrm{eff}} \propto \Omega^2 / \gamma_m`$, locking the quantum computer permanently in the running state $`|0\rangle`$.

![Quantum Zeno Halting](figures/fig4_zeno_halting.png)

---

### Module 5: Collapse of Grover's Quantum Speedup ($`O(\sqrt{N}) \to O(N)`$)
We embed Linden–Popescu asynchronous halting dephasing ($`\eta = \cos(\theta/2)`$ per oracle query) into the exact 2D invariant subspace $`\{|w\rangle, |s_\perp\rangle\}`$ of Grover's search algorithm up to $`N = 2^{14} = 16{,}384`$.
* **Complexity Transition:** As halting-tag coupling $`\theta`$ increases from $`0`$ to $`\pi`$, expected query complexity $`\min_k [k / P(k)]`$ transitions continuously from quadratic quantum scaling $`\frac{\pi}{4}\sqrt{N}`$ to linear classical scaling $`O(N)`$.

![Grover Halting](figures/fig5_grover_halting.png)

---

### Module 6: Thermodynamic Cost — Ergotropy Locking & Free Energy
Using $`H_C = \omega |1\rangle\langle 1|`$ and a 3-qubit Hamming-weight register, we quantify the thermodynamic penalty of halting-time information leakage via **ergotropy** ($`\mathcal{W} = U - U_{\mathrm{passive}}`$) and nonequilibrium **Helmholtz free energy** ($`F = U - TS`$).
* **Work Locking:** Internal energy $`U = \mathrm{Tr}(\rho_C H_C)`$ remains strictly conserved during dephasing, yet extractable work $`\mathcal{W}`$ drops to zero at $`\theta = \pi`$ (for $`p_1 = 0.5`$) as coherent energy is locked into passive states. For population-inverted states ($`p_1 > 0.5`$), an incoherent work floor $`\mathcal{W}_{\mathrm{incoh}} = 2p_1 - 1`$ survives complete decoherence.

![Ergotropy Thermodynamics](figures/fig6_ergotropy_thermodynamics.png)

---

## Installation & Usage

```bash
git clone [https://github.com/Aansatz/quantum-halting-decoherence.git](https://github.com/Aansatz/quantum-halting-decoherence.git)
cd quantum-halting-decoherence
pip install -r requirements.txt
```

Run any module independently to reproduce the high-resolution PNG and vector PDF figures:

```bash
python3 scripts/mod1_statistical_halting.py
python3 scripts/mod2_lindblad_phase_diagram.py
python3 scripts/mod3_bloch_qsl.py
python3 scripts/mod4_zeno_halting.py
python3 scripts/mod5_grover_halting.py
python3 scripts/mod6_ergotropy_thermodynamics.py
```

---

## References
1. A. M. Turing, *On Computable Numbers, with an Application to the Entscheidungsproblem*, Proc. London Math. Soc. **s2-42**, 230 (1936).
2. J. M. Myers, *Can a Universal Quantum Computer Be Fully Quantum?*, Phys. Rev. Lett. **78**, 1823 (1997).
3. N. Linden and S. Popescu, *The Halting Problem for Quantum Computers*, arXiv:quant-ph/9806054 (1998).
4. T. Baumgratz, M. Cramer, and M. B. Plenio, *Quantifying Coherence*, Phys. Rev. Lett. **113**, 140401 (2014).
5. S. Deffner and E. Lutz, *Quantum Speed Limit for Non-Markovian Dynamics*, Phys. Rev. Lett. **111**, 010402 (2013).
6. A. E. Allahverdyan, R. Balian, and Th. M. Nieuwenhuizen, *Maximal Work Extraction from Finite Quantum Systems*, Europhys. Lett. **67**, 565 (2004).

---

## Author
**Mehmet Cem Ateş**  
Department of High Energy and Plasma Physics, Eskişehir Technical University  
ORCID: [0009-0008-0413-4838](https://orcid.org/0009-0008-0413-4838) | GitHub: [@Aansatz](https://github.com/Aansatz)