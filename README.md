# Econometric Analysis of a Regime-Switching Economy using Quantum Reinforcement Learning

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PennyLane](https://img.shields.io/badge/Quantum-PennyLane-blueviolet)
![Econometrics](https://img.shields.io/badge/Domain-Macro%20Econometrics%20%26%20RL-green)

A comparative study combining **Markov-switching macro-econometrics**, **nonparametric Stochastic Discount Factor (SDF) estimation**, and **Quantum Reinforcement Learning (QRL)** for closed-loop central bank monetary policy control.

This project compares two full end-to-end paradigms on 10 years of real U.S. market data (**2015–2024**):
- **Track A (Quantum-Inspired Classical):** 4-site Matrix Product State (MPS) tensor network + Classical Neural Actor-Critic RL (`1,281` weights).
- **Track B (True Gate-Based Quantum Circuit — PennyLane):** 4-Qubit Variational Quantum Eigensolver (VQE) + 5-Qubit Variational Quantum Circuit RL (`30` quantum gate angles) trained with exact quantum gradients and the Fubini–Study metric tensor.

---

## Key Highlights & Results

| Metric | Linear / Taylor Baseline | Track A: Classical MPS-RL | Track B: PennyLane VQE / VQC-RL |
| :--- | :---: | :---: | :---: |
| **SDF Pricing Error (HJ Distance)** | `0.0072` (Linear CAPM) | **`0.0053`** (`-26.5%`) | **`0.0055`** (`-24.5%`) |
| **Hamiltonian Ground Energy ($E_0$)** | $> 10^{-2}$ | $8.38 \times 10^{-5}$ | **$3.49 \times 10^{-5}$ (2.4x lower)** |
| **No-Arbitrage Positivity ($M > 0$)** | Violated / Fails HJ Bound | Guaranteed (Born Rule) | Guaranteed (Born Rule) |
| **Crisis Entanglement Signal** | N/A | Fixed Bond Dim $D=4$ | **$0.75 \to 1.36$ bits** (von Neumann) |
| **RL Policy Parameters** | Fixed Rule | `1,281` neural weights | **`30` gate angles (-97.6%)** |
| **RL Convergence Speed** | N/A | ~`85` episodes | **~`45` episodes (1.9x faster)** |
| **Mean Welfare Loss (80 Episodes)** | `30.05` (Classic Taylor)<br>`30.03` (Inertial Taylor) | `27.56` (2nd Place) | **`27.06` (1st Place)** |
| **Output Gap Volatility ($\sigma_y$)** | `0.89–0.91` | `0.7812` | **`0.7649` (Lowest)** |

---

## System Architecture

![System Architecture](results_comparison/Half_Page_Architecture_Clean_BW.png)

The system works like a **closed-loop control pipeline** with four stages:

1. **Market Data & Feature Engineering (`data_pipeline.py`):** Downloads 120 monthly observations (Jan 2015 – Dec 2024) for 6 risky ETFs (`SPY`, `QQQ`, `IWM`, `TLT`, `LQD`, `GLD`), risk-free T-Bills (`BIL`), volatility (`^VIX`), and yield curve spread (`^TNX - ^IRX`).
2. **Bayesian Regime Observer (`data_pipeline.py`):** Runs a 2-state **Hamilton (1989) Forward Filter + Kim (1994) Backward Smoother** via Expectation-Maximization (EM) to detect hidden **Expansion (Regime 0)** vs. **Crisis (Regime 1)** states in real time.
3. **Quantum SDF Estimator (`quantum_mps_sdf.py` & `quantum_vqc_rl.py`):** Solves 30 conditional no-arbitrage asset pricing equations as a quantum ground-state energy problem, guaranteeing strictly positive pricing kernels via Born's rule.
4. **Closed-Loop Monetary Policy Controller (`macro_rl_agent.py` & `quantum_vqc_rl.py`):** Feeds the estimated crisis probability and Quantum SDF into a Regime-Switching New Keynesian DSGE economy where an RL central bank sets the nominal interest rate $i_t$ to stabilize inflation and output.

---

## Core Mathematics (Essential Equations Only)

### 1. Regime-Switching State Detection
A composite financial stress index $y_t$ switches between two hidden economic regimes $S_t \in \{0\text{ (Expansion)}, 1\text{ (Crisis)}\}$ governed by a Markov transition matrix $\mathbf{P}$:

$$P(S_t = j \mid S_{t-1} = i) = p_{ij}, \qquad y_t \mid (S_t = j) \sim \mathcal{N}(\mu_j, \sigma_j^2)$$

From real U.S. data (2015–2024), the filter identifies:
- **Regime 0 (Expansion):** $\mu_0 = -0.2545,\ \sigma_0 = 0.2235,\ p_{00} = 0.950$ (~20.0 months avg. duration)
- **Regime 1 (Crisis):** $\mu_1 = +0.6033,\ \sigma_1 = 0.5481,\ p_{11} = 0.653$ (~2.9 months avg. duration)

### 2. Quantum SDF via Born's Rule & Euler Hamiltonian
No-arbitrage requires a strictly positive Stochastic Discount Factor $M_{t+1} > 0$ satisfying 30 conditional Euler pricing equations ($N=6$ assets $\times\ K=5$ macro instruments $\mathbf{z}_t$):

$$\mathbf{g}(\Theta) = \frac{1}{T}\sum_{t=1}^{T}\left[\left(M_{t+1}(\Theta)\mathbf{R}_{t+1} - \mathbf{1}\right) \otimes \mathbf{z}_t\right] = \mathbf{0}$$

By representing the SDF through a quantum state $\psi(\mathbf{s}_{t+1}; \Theta)$ and applying **Born's rule**, strict no-arbitrage positivity is guaranteed automatically:

$$M_{t+1}(\Theta) \propto |\psi(\mathbf{s}_{t+1}; \Theta)|^2 + \varepsilon > 0$$

We find $\Theta$ by minimizing the quadratic pricing Hamiltonian $\hat{H}(\Theta) = \mathbf{g}(\Theta)^\top \mathbf{W} \mathbf{g}(\Theta)$ toward its ground state ($E_0 \to 0$). In the 4-qubit PennyLane VQE circuit, we also track bipartite **von Neumann entanglement entropy** $S(\rho_A) = -\text{Tr}(\rho_A \log_2 \rho_A)$, which spikes from `0.75` to `1.36` bits during financial crises.

### 3. Central Bank Welfare Objective (DSGE Plant)
At each quarter, the RL controller observes the 5D state $\mathbf{s}_t = [y_t,\, \pi_t - 2\%,\, i_{t-1} - 3.5\%,\, P(\text{Crisis}_t),\, M_t - 1]^\top$ and chooses the nominal interest rate $i_t$ to minimize the 4-term Woodford–Euler welfare loss:

$$\mathcal{L}_t = (\pi_{t+1} - 2\%)^2 + 0.5\,y_{t+1}^2 + 0.1\,(i_t - i_{t-1})^2 + 0.2\,(M_{t+1} - 1)^2$$

### 4. Exact Quantum Natural Policy Gradient (5-Qubit VQC-RL)
The 5-qubit PennyLane actor (`30` rotation angles $\boldsymbol{\theta}$) reads out its policy action from the Pauli-$Z$ expectation value on Qubit 0, $\langle \hat{Z}_0 \rangle$, differentiates via the **exact Parameter-Shift Rule**:

$$\frac{\partial \langle \hat{Z}_0 \rangle}{\partial \theta_k} = \frac{1}{2}\left[\langle \hat{Z}_0 \rangle_{\theta_k + \frac{\pi}{2}} - \langle \hat{Z}_0 \rangle_{\theta_k - \frac{\pi}{2}}\right]$$

and preconditions updates with the exact $30 \times 30$ **Fubini–Study Quantum Metric Tensor** $g_{ij}(\boldsymbol{\theta})$:

$$\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} + \eta\,\delta_t\left(\mathbf{G}(\boldsymbol{\theta}) + \lambda_G \mathbf{I}\right)^{-1}\nabla_{\boldsymbol{\theta}} \ln \pi_{\boldsymbol{\theta}}(i_t \mid \mathbf{s}_t)$$

---

## Executive Comparison Dashboard

![Master Executive Comparison Dashboard](results_comparison/04_MASTER_DASHBOARD_Classical_vs_Quantum_Circuit.png)

---

## Project Structure

```text
quantum_rl_sdf/
├── data_pipeline.py          # Yahoo Finance ingestion + Hamilton-Kim Markov regime observer
├── quantum_mps_sdf.py        # Track A: 4-site Matrix Product State (MPS) nonparametric SDF solver
├── macro_rl_agent.py         # Track A: Regime-switching DSGE plant + Classical Actor-Critic RL
├── quantum_vqc_rl.py         # Track B: True PennyLane 4-qubit VQE SDF + 5-qubit VQC-RL controller
├── data/                     # Saved processed market panels & estimated SDF (.npz)
├── results/                  # Individual diagnostic & tournament plots (classical & Q_ quantum)
└── results_comparison/       # Side-by-side comparisons, architecture diagram & master dashboard
```

---

## How to Run

### 1. Set Up Environment
```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install numpy scipy pandas==2.2.3 matplotlib yfinance pennylane
```

### 2. Run the Full Pipeline (In Order)
```bash
# Step 1: Fetch 2015-2024 market data & identify expansion/crisis regimes
python data_pipeline.py

# Step 2: Estimate Track A (Classical Quantum-Inspired MPS SDF)
python quantum_mps_sdf.py

# Step 3: Train & evaluate Track A (Classical Neural Actor-Critic RL vs. Taylor Rules)
python macro_rl_agent.py

# Step 4: Run Track B (True PennyLane 4-Qubit VQE SDF + 5-Qubit VQC-RL 4-Way Tournament)
python quantum_vqc_rl.py
```

All generated charts are saved automatically to `results/` (with `Q_` prefixes for the PennyLane quantum circuit outputs) and `results_comparison/`.

---

## Author
**Raghav Deshpande**  
Department of Instrumentation and Control Engineering, Vishwakarma Institute of Technology (VIT), Pune
