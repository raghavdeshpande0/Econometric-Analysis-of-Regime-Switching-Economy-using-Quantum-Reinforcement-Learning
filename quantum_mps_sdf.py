"""
quantum_mps_sdf.py
==================
File 2 of 3: Integrated Quantum-RL Project
Quantum-Inspired Matrix Product State (MPS) Nonparametric SDF Ground-State Estimator

Author: Final Year Project Team
Supervisors: Committee Review Panel
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# Set device & reproducibility
torch.manual_seed(42)
np.random.seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ---------------------------------------------------------------------------
# 1. Quantum Feature Map (Local Qubit State Embedding)
# ---------------------------------------------------------------------------
class QuantumFeatureMap(nn.Module):
    """
    Maps continuous macro-financial features s_j in [0, 1] into a 2D local
    Hilbert space (qubit representation):
    |phi(s_j)> = cos(pi/2 * s_j) |0> + sin(pi/2 * s_j) |1>
    Norm is identically 1: <phi|phi> = cos^2 + sin^2 = 1.
    """
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x shape: (batch_size, num_features)
        angle = (np.pi / 2.0) * x
        phi_0 = torch.cos(angle).unsqueeze(-1)  # (batch, d, 1)
        phi_1 = torch.sin(angle).unsqueeze(-1)  # (batch, d, 1)
        return torch.cat([phi_0, phi_1], dim=-1)  # (batch, d, 2)


# ---------------------------------------------------------------------------
# 2. Matrix Product State (Tensor Train) Wavefunction
# ---------------------------------------------------------------------------
class MPSWavefunction(nn.Module):
    """
    Matrix Product State (MPS) representation of the joint multi-body state amplitude.
    Captures high-dimensional cross-sectional non-linear correlations with polynomial
    parameter scaling O(d * D^2 * d_phys).
    
    A^{(1)}: (1, 2, D)
    A^{(j)}: (D, 2, D) for 1 < j < d
    A^{(d)}: (D, 2, 1)
    """
    def __init__(self, num_features=4, bond_dim=4, phys_dim=2):
        super().__init__()
        self.d = num_features
        self.D = bond_dim
        self.phys_dim = phys_dim
        self.feature_map = QuantumFeatureMap()
        
        # Initialize core tensors with orthogonal/Gaussian scale
        self.cores = nn.ParameterList()
        for j in range(num_features):
            dim_in = 1 if j == 0 else bond_dim
            dim_out = 1 if j == num_features - 1 else bond_dim
            core = nn.Parameter(torch.randn(dim_in, phys_dim, dim_out) * 0.1)
            self.cores.append(core)
            
        # Initialize identity-like paths to avoid vanishing initial state
        with torch.no_grad():
            for core in self.cores:
                core[0, 0, 0] = 1.0

    def forward(self, x):
        """
        Contracts MPS cores with local qubit feature maps for a batch of states.
        Input x: (T, d) in [0, 1]
        Output psi: (T,) state amplitude
        """
        T = x.shape[0]
        phi = self.feature_map(x)  # (T, d, 2)
        
        # Batch contraction
        # Step 1: contract core 0 with phi[:, 0, :]
        # core 0 shape: (1, 2, D). phi[:, 0, :] shape: (T, 2)
        # res shape: (T, 1, D)
        state = torch.einsum('t p, i p j -> t i j', phi[:, 0, :], self.cores[0])
        
        # Sequential contraction through bond dimensions
        for j in range(1, self.d):
            # core j shape: (D, 2, D_out)
            # phi[:, j, :] shape: (T, 2)
            # current state shape: (T, 1, D)
            next_core = torch.einsum('t p, i p j -> t i j', phi[:, j, :], self.cores[j])
            state = torch.bmm(state, next_core)  # (T, 1, D_out)
            
        psi = state.squeeze(1).squeeze(1)  # (T,)
        return psi


# ---------------------------------------------------------------------------
# 3. Quantum-MPS Stochastic Discount Factor (SDF) Model
# ---------------------------------------------------------------------------
class QuantumMPSSDF(nn.Module):
    """
    Constructs the Nonparametric Stochastic Discount Factor M_{t+1}(A):
    
    1. Born's Rule Positivity:
       M_{t+1} = (|psi(s_{t+1})|^2 + eps) / (mean(|psi|^2 + eps) * R_f)
       Ensures M_{t+1} > 0 (Strict Harrison-Kreps No-Arbitrage).
       
    2. Scale Pinning:
       E[M_{t+1} * R_{f, t+1}] = 1 (Exact risk-free Euler equation).
    """
    def __init__(self, num_features=4, bond_dim=4, eps=1e-4):
        super().__init__()
        self.mps = MPSWavefunction(num_features=num_features, bond_dim=bond_dim)
        self.eps = eps

    def forward(self, state, R_f):
        """
        Calculates the normalized strictly positive SDF vector M.
        state: (T, d)
        R_f: (T,)
        """
        psi = self.mps(state)
        # Quantum Born probability density
        prob = psi ** 2 + self.eps
        # Scale pinning for risk-free asset
        mean_denom = torch.mean(prob * R_f) + 1e-8
        M = prob / mean_denom
        return M


# ---------------------------------------------------------------------------
# 4. Quantum Hamiltonian Ground-State Estimator
# ---------------------------------------------------------------------------
class QuantumGroundStateEstimator:
    """
    Solves for the ground state of the Asset Pricing Hamiltonian:
    H(A) = g(A)' W g(A)
    where g(A) = (1/T) sum_t (M_{t+1}(A) R_{t+1} - 1) (x) z_t
    
    Ground state: E_0 = min_A <psi| H |psi> >= 0.
    Zero energy corresponds to zero conditional pricing errors.
    """
    def __init__(self, num_features=4, bond_dim=4, lr=0.01, lambda_reg=1e-4):
        self.model = QuantumMPSSDF(num_features=num_features, bond_dim=bond_dim).to(device)
        self.lr = lr
        self.lambda_reg = lambda_reg
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=lambda_reg)

    def compute_hamiltonian(self, state, R_mat, R_f, Z_mat, W=None):
        """
        Evaluates the expectation value of the Hamiltonian energy operator.
        """
        T, N = R_mat.shape
        K = Z_mat.shape[1]
        
        M = self.model(state, R_f)  # (T,)
        
        # Moment conditions: g_ik = (1/T) sum_t (M_t * R_{i,t} - 1) * z_{k, t}
        # Vectorized outer product
        pricing_error_mat = M.unsqueeze(1) * R_mat - 1.0  # (T, N)
        # g matrix: (N, K)
        g_mat = torch.matmul(pricing_error_mat.T, Z_mat) / float(T)
        g_vec = g_mat.reshape(-1)  # (N * K,)
        
        if W is None:
            # Identity weighting matrix (Hansen-Jagannathan distance metric)
            energy = torch.dot(g_vec, g_vec)
        else:
            energy = torch.matmul(g_vec, torch.matmul(W, g_vec))
            
        return energy, M, g_vec

    def fit(self, state, R_mat, R_f, Z_mat, epochs=250):
        print("=" * 70)
        print("STEP 4: Finding Ground State of the Euler Hamiltonian via MPS")
        print("=" * 70)
        
        # Convert to PyTorch tensors
        state_t = torch.tensor(state, dtype=torch.float32, device=device)
        R_mat_t = torch.tensor(R_mat, dtype=torch.float32, device=device)
        R_f_t   = torch.tensor(R_f, dtype=torch.float32, device=device)
        Z_mat_t = torch.tensor(Z_mat, dtype=torch.float32, device=device)
        
        # Precompute Hansen-Jagannathan first-stage optimal weighting matrix W
        T, N = R_mat.shape
        K = Z_mat.shape[1]
        
        # S_moment matrix
        moments_sample = []
        for i in range(N):
            for k in range(K):
                moments_sample.append((R_mat[:, i] - 1.0) * Z_mat[:, k])
        S_emp = np.cov(np.array(moments_sample)) + 1e-4 * np.eye(N * K)
        try:
            W_mat = np.linalg.inv(S_emp)
            # Scale to prevent numerical explosion
            W_mat = W_mat / np.trace(W_mat) * (N * K)
        except Exception:
            W_mat = np.eye(N * K)
            
        W_t = torch.tensor(W_mat, dtype=torch.float32, device=device)
        
        energy_history = []
        best_energy = float('inf')
        best_state_dict = None
        
        for epoch in range(1, epochs + 1):
            self.optimizer.zero_grad()
            energy, M, g_vec = self.compute_hamiltonian(state_t, R_mat_t, R_f_t, Z_mat_t, W=W_t)
            
            # Regularization to keep tensor norms balanced (isometric MPS regularization)
            reg_loss = sum(torch.sum(core ** 2) for core in self.model.mps.cores)
            total_loss = energy + self.lambda_reg * reg_loss
            
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            e_val = energy.item()
            energy_history.append(e_val)
            
            if e_val < best_energy:
                best_energy = e_val
                best_state_dict = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                
            if epoch % 50 == 0 or epoch == 1:
                print(f"  Epoch [{epoch:3d}/{epochs:3d}] | Hamiltonian Energy (Pricing Error): {e_val:.6f} | Reg: {reg_loss.item():.4f}")
                
        # Restore best ground state
        if best_state_dict is not None:
            self.model.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})
            
        print(f"\n[OK] Ground state found with minimum Hamiltonian Energy: E_0 = {best_energy:.6e}")
        
        with torch.no_grad():
            _, M_opt, g_opt = self.compute_hamiltonian(state_t, R_mat_t, R_f_t, Z_mat_t, W=W_t)
            
        return energy_history, M_opt.cpu().numpy(), g_opt.cpu().numpy()


# ---------------------------------------------------------------------------
# 5. Comparative Econometric Evaluation & Diagnostics
# ---------------------------------------------------------------------------
def evaluate_and_plot(data_path='data/macro_panel_processed.npz'):
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Missing {data_path}. Run data_pipeline.py first.")
        
    data = np.load(data_path)
    R_matrix = data['R_matrix']
    R_f = data['R_f']
    R_m = data['R_m']
    Z_matrix = data['Z_matrix']
    state_norm = data['state_norm']
    asset_names = data['asset_names']
    p_crisis_smooth = data['p_crisis_smooth']
    T, N = R_matrix.shape
    
    # Train Quantum MPS SDF Ground State
    estimator = QuantumGroundStateEstimator(num_features=state_norm.shape[1], bond_dim=4, lr=0.015)
    energy_history, M_mps, g_mps = estimator.fit(state_norm, R_matrix, R_f, Z_matrix, epochs=250)
    
    # Baseline 1: Standard Linear CAPM SDF: M_t = a - b * (R_m - R_f)
    excess_m = R_m - R_f
    X = np.column_stack([np.ones(T), excess_m])
    # Solve for mean pricing: E[M * R_i] = 1
    # Hansen-Jagannathan OLS projection:
    Y = np.mean(R_matrix, axis=1)
    b_capm = np.linalg.pinv(X.T @ X) @ X.T @ (1.0 / Y)
    M_linear = X @ b_capm
    M_linear = np.maximum(M_linear, 0.01)  # Clip to positive
    M_linear = M_linear / (np.mean(M_linear * R_f))  # Pin scale
    
    # Baseline 2: Unconditional Risk-Neutral Benchmark
    M_rn = 1.0 / R_f
    
    # Compute Cross-Sectional Pricing Errors: alpha_i = (1/T) sum_t M_t * R_i - 1
    alpha_mps    = np.mean(M_mps[:, None] * R_matrix - 1.0, axis=0)
    alpha_linear = np.mean(M_linear[:, None] * R_matrix - 1.0, axis=0)
    alpha_rn     = np.mean(M_rn[:, None] * R_matrix - 1.0, axis=0)
    
    # Hansen-Jagannathan Volatility Bound
    # sigma(M) / E[M] >= max_i |E[R_i - R_f]| / sigma(R_i - R_f) (Max Sharpe Ratio)
    sharpe_ratios = np.abs(np.mean(R_matrix - R_f[:, None], axis=0)) / (np.std(R_matrix - R_f[:, None], axis=0) + 1e-6)
    hj_lower_bound = np.max(sharpe_ratios)
    
    vol_mps    = np.std(M_mps) / np.mean(M_mps)
    vol_linear = np.std(M_linear) / np.mean(M_linear)
    
    # Hansen-Jagannathan Distance
    hj_dist_mps    = np.sqrt(np.mean(alpha_mps ** 2))
    hj_dist_linear = np.sqrt(np.mean(alpha_linear ** 2))
    hj_dist_rn     = np.sqrt(np.mean(alpha_rn ** 2))
    
    print("\n" + "=" * 70)
    print("STEP 5: Econometric Results for Mid-Term Review Committee")
    print("=" * 70)
    print(f"{'Asset':<8} | {'Quantum MPS Pricing Error':<25} | {'Linear CAPM Error':<20} | {'Unconditional Error':<20}")
    print("-" * 75)
    for i, name in enumerate(asset_names):
        print(f"{name:<8} | {alpha_mps[i]:+12.6f}             | {alpha_linear[i]:+12.6f}       | {alpha_rn[i]:+12.6f}")
    print("-" * 75)
    print(f"Hansen-Jagannathan Distance (Overall RMS Pricing Error):")
    print(f"  Quantum-MPS Ground State: {hj_dist_mps:.6f}  (Improvement: {(1 - hj_dist_mps/hj_dist_linear)*100:.1f}% vs Linear)")
    print(f"  Linear CAPM Benchmark:    {hj_dist_linear:.6f}")
    print(f"  Risk-Neutral Benchmark:   {hj_dist_rn:.6f}")
    print(f"\nHansen-Jagannathan Volatility Bound Requirement: >= {hj_lower_bound:.4f}")
    print(f"  Quantum-MPS Volatility: {vol_mps:.4f} [{'SATISFIED' if vol_mps >= hj_lower_bound else 'BORDERLINE'}]")
    print(f"  Linear SDF Volatility:  {vol_linear:.4f}")
    
    # Save estimated SDF for RL Macro agent
    out_sdf_path = os.path.join('data', 'estimated_quantum_sdf.npz')
    np.savez(
        out_sdf_path,
        M_mps=M_mps,
        M_linear=M_linear,
        alpha_mps=alpha_mps,
        alpha_linear=alpha_linear,
        hj_dist_mps=hj_dist_mps,
        hj_dist_linear=hj_dist_linear
    )
    print(f"\n[OK] Estimated Quantum SDF exported to: {out_sdf_path}")
    
    # Generate Visualizations for Thesis Presentation
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Panel 1: Hamiltonian Energy Convergence
    axes[0, 0].plot(energy_history, color='#2ca02c', lw=2)
    axes[0, 0].set_yscale('log')
    axes[0, 0].set_title('(A) Euler Hamiltonian Energy Ground-State Convergence', fontweight='bold')
    axes[0, 0].set_xlabel('Epochs')
    axes[0, 0].set_ylabel('Energy <psi| H |psi> (Log Scale)')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Panel 2: Cross-Sectional Pricing Errors Comparison
    x_idx = np.arange(N)
    width = 0.35
    axes[0, 1].bar(x_idx - width/2, np.abs(alpha_mps), width=width, label='Quantum MPS Ground State', color='#1f77b4')
    axes[0, 1].bar(x_idx + width/2, np.abs(alpha_linear), width=width, label='Linear Factor SDF', color='#ff7f0e')
    axes[0, 1].set_xticks(x_idx)
    axes[0, 1].set_xticklabels(asset_names)
    axes[0, 1].set_title('(B) Absolute Cross-Sectional Pricing Errors (|alpha_i|)', fontweight='bold')
    axes[0, 1].set_ylabel('Pricing Error Residual')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Panel 3: Estimated Quantum SDF vs Crisis Regime
    axes[1, 0].plot(M_mps, label='Estimated Quantum MPS SDF (M_{t+1})', color='#9467bd', lw=2)
    axes[1, 0].plot(M_linear, label='Linear SDF Benchmark', color='#8c564b', lw=1.2, linestyle='--')
    axes[1, 0].set_title('(C) Realized Nonparametric SDF Trajectory', fontweight='bold')
    axes[1, 0].set_xlabel('Time (Months)')
    axes[1, 0].set_ylabel('SDF Value M_{t+1}')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Panel 4: SDF vs Smoothed Crisis Probability (Regime Interaction)
    scatter = axes[1, 1].scatter(p_crisis_smooth, M_mps, c=vol_mps * p_crisis_smooth, cmap='coolwarm', alpha=0.8, edgecolors='k')
    axes[1, 1].set_title('(D) Nonparametric SDF vs Crisis Regime Probability', fontweight='bold')
    axes[1, 1].set_xlabel('Smoothed Crisis Probability P(S_t=1 | F_T)')
    axes[1, 1].set_ylabel('Quantum MPS SDF M_{t+1}')
    cbar = plt.colorbar(scatter, ax=axes[1, 1])
    cbar.set_label('Regime Stress Metric')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    diag_fig_path = os.path.join('results', 'quantum_sdf_diagnostics.png')
    plt.savefig(diag_fig_path, dpi=200)
    plt.close()
    print(f"[OK] Ground-state diagnostics figure saved to: {diag_fig_path}")
    print("=" * 70)


if __name__ == '__main__':
    evaluate_and_plot()
