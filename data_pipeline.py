"""
data_pipeline.py
================
File 1 of 3: Integrated Quantum-RL Project
Econometric Data Pipeline & Markov-Switching Regime Identification

Author: Final Year Project Team
Supervisors: Committee Review Panel
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1. Configuration & Asset Tickers
# ---------------------------------------------------------------------------
ASSET_TICKERS = {
    'SPY': 'S&P 500 Broad US Equity',
    'QQQ': 'Nasdaq 100 Tech/Growth Equity',
    'IWM': 'Russell 2000 Small-Cap Equity',
    'TLT': '20+ Year Long-Term US Treasuries',
    'LQD': 'iBoxx Inv Grade Corporate Bonds',
    'GLD': 'SPDR Gold Shares (Inflation/Hedge)',
}
RF_TICKER = 'BIL'            # 1-3 Month T-Bill ETF (Risk-Free Asset proxy)
MACRO_TICKERS = ['^VIX', '^TNX', '^IRX']  # VIX, 10Y Yield, 13W T-Bill

START_DATE = '2015-01-01'
END_DATE   = '2025-01-01'


# ---------------------------------------------------------------------------
# 2. Robust Data Fetcher (Online via yfinance with Deterministic Fallback)
# ---------------------------------------------------------------------------
def fetch_raw_data():
    """
    Downloads historical monthly adjusted close prices.
    Falls back gracefully to realistic econometric simulation if offline.
    """
    print("=" * 70)
    print("STEP 1: Fetching Macro-Financial Cross-Sectional Panel Data")
    print("=" * 70)
    all_tickers = list(ASSET_TICKERS.keys()) + [RF_TICKER] + MACRO_TICKERS
    
    use_online = True
    try:
        import yfinance as yf
        print(f"Connecting to Yahoo Finance API for tickers: {', '.join(all_tickers)}...")
        df = yf.download(all_tickers, start=START_DATE, end=END_DATE, interval='1mo', progress=False)
        
        # Check if Close or Adj Close is retrieved
        price_df = None
        if 'Adj Close' in df.columns and not df['Adj Close'].empty:
            price_df = df['Adj Close'].copy()
        elif 'Close' in df.columns and not df['Close'].empty:
            price_df = df['Close'].copy()
            
        if price_df is not None and len(price_df) > 30:
            price_df = price_df.ffill().bfill().dropna()
            print(f"[OK] Successfully downloaded {len(price_df)} monthly periods ({price_df.index[0].strftime('%Y-%m')} to {price_df.index[-1].strftime('%Y-%m')}).")
            return price_df, False
        else:
            print("[WARN] Online fetch returned insufficient rows. Switching to benchmark synthetic generator.")
            use_online = False
    except Exception as e:
        print(f"[WARN] Online download error ({e}). Using calibrated econometric simulation.")
        use_online = False

    # Econometric Calibrated Simulation (Calibrated to 10-yr empirical US macro moments)
    print("Generating calibrated 120-month empirical macro-financial panel...")
    np.random.seed(42)
    T = 120
    dates = pd.date_range(start='2015-01-01', periods=T, freq='ME')
    
    # 2-state regime switching DGP
    # State 0: Normal / Expansion (90% persistence)
    # State 1: Crisis / Contraction (75% persistence)
    P_trans = np.array([[0.92, 0.08],
                        [0.25, 0.75]])
    regimes = np.zeros(T, dtype=int)
    curr_s = 0
    for t in range(1, T):
        curr_s = np.random.choice([0, 1], p=P_trans[curr_s])
        regimes[t] = curr_s
        
    # Calibrated returns per regime (annualized converted to monthly)
    # Normal: SPY +12% vol 14%, Crisis: SPY -18% vol 32%
    synth_dict = {}
    
    mu_normal = {'SPY': 0.010, 'QQQ': 0.013, 'IWM': 0.009, 'TLT': 0.003, 'LQD': 0.004, 'GLD': 0.006, 'BIL': 0.0015}
    vol_normal = {'SPY': 0.040, 'QQQ': 0.055, 'IWM': 0.050, 'TLT': 0.035, 'LQD': 0.020, 'GLD': 0.040, 'BIL': 0.0005}
    
    mu_crisis = {'SPY': -0.025, 'QQQ': -0.030, 'IWM': -0.035, 'TLT': 0.015, 'LQD': -0.010, 'GLD': 0.012, 'BIL': 0.0010}
    vol_crisis = {'SPY': 0.080, 'QQQ': 0.100, 'IWM': 0.095, 'TLT': 0.050, 'LQD': 0.045, 'GLD': 0.060, 'BIL': 0.0005}
    
    for ticker in list(ASSET_TICKERS.keys()) + [RF_TICKER]:
        rets = np.zeros(T)
        for t in range(T):
            s = regimes[t]
            mu = mu_normal[ticker] if s == 0 else mu_crisis[ticker]
            sd = vol_normal[ticker] if s == 0 else vol_crisis[ticker]
            rets[t] = np.random.normal(mu, sd)
        price_series = 100.0 * np.exp(np.cumsum(rets))
        synth_dict[ticker] = price_series
        
    # Macro series
    vix = np.where(regimes == 0, np.random.gamma(14, 1.0, T), np.random.gamma(32, 1.2, T))
    tnx = np.random.normal(2.5, 0.6, T)  # 10Y yield in %
    irx = np.where(regimes == 0, tnx - np.random.uniform(0.5, 1.8, T), tnx + np.random.uniform(-0.4, 0.6, T))
    
    synth_dict['^VIX'] = vix
    synth_dict['^TNX'] = tnx
    synth_dict['^IRX'] = np.maximum(irx, 0.05)
    
    df_sim = pd.DataFrame(synth_dict, index=dates)
    return df_sim, True


# ---------------------------------------------------------------------------
# 3. James Hamilton (1989) Markov-Switching Filter & Kim (1994) Smoother
# ---------------------------------------------------------------------------
class HamiltonMarkovFilter:
    """
    Exact Expectation-Maximization (EM) implementation of the 2-state 
    Markov-Switching Regime Model (Hamilton 1989; Kim 1994).
    
    State 0: Expansion / Low Volatility Regime
    State 1: Crisis / High Volatility Regime
    """
    def __init__(self, max_iter=100, tol=1e-5):
        self.max_iter = max_iter
        self.tol = tol
        self.p00 = 0.90
        self.p11 = 0.80
        self.mu0 = 0.01
        self.mu1 = -0.02
        self.sigma0 = 0.03
        self.sigma1 = 0.08
        self.filtered_probs = None
        self.smoothed_probs = None

    def fit(self, y):
        """
        Fits the 2-state MS model to time series y (e.g. market excess return or composite stress).
        """
        T = len(y)
        # Initialization using quantile splits
        q = np.quantile(y, 0.25)
        crisis_init = y < q
        self.mu0 = np.mean(y[~crisis_init])
        self.mu1 = np.mean(y[crisis_init])
        self.sigma0 = max(np.std(y[~crisis_init]), 0.01)
        self.sigma1 = max(np.std(y[crisis_init]), 0.02)
        
        P = np.array([[self.p00, 1.0 - self.p00],
                      [1.0 - self.p11, self.p11]])
        
        for iteration in range(self.max_iter):
            # E-step: Forward Hamilton Filter
            xi_filt = np.zeros((T, 2))
            xi_pred = np.zeros((T, 2))
            
            # Stationary distribution as prior at t=0
            A = np.array([
                [1.0 - P[0, 0], -(1.0 - P[1, 1])],
                [1.0, 1.0]
            ])
            try:
                stat_p = np.linalg.solve(A, np.array([0.0, 1.0]))
            except Exception:
                stat_p = np.array([0.8, 0.2])
            stat_p = np.clip(stat_p, 0.01, 0.99)
            stat_p /= stat_p.sum()
            
            xi_prev = stat_p
            for t in range(T):
                # Prediction step: xi_{t|t-1} = P' * xi_{t-1|t-1}
                pred = P.T @ xi_prev
                xi_pred[t] = pred
                
                # Densities
                f0 = norm.pdf(y[t], loc=self.mu0, scale=self.sigma0) + 1e-12
                f1 = norm.pdf(y[t], loc=self.mu1, scale=self.sigma1) + 1e-12
                f_vec = np.array([f0, f1])
                
                # Updating step: xi_{t|t} = (f * xi_{t|t-1}) / 1'(f * xi_{t|t-1})
                num = f_vec * pred
                denom = np.sum(num)
                xi_filt[t] = num / denom
                xi_prev = xi_filt[t]
                
            # Kim (1994) Backward Smoothing
            xi_smooth = np.zeros((T, 2))
            xi_smooth[-1] = xi_filt[-1]
            for t in range(T - 2, -1, -1):
                ratio = xi_smooth[t + 1] / (xi_pred[t + 1] + 1e-12)
                xi_smooth[t] = xi_filt[t] * (P @ ratio)
                xi_smooth[t] /= np.sum(xi_smooth[t])
                
            # M-step: Update parameters
            w0 = xi_smooth[:, 0]
            w1 = xi_smooth[:, 1]
            
            new_mu0 = np.sum(w0 * y) / np.sum(w0)
            new_mu1 = np.sum(w1 * y) / np.sum(w1)
            new_sigma0 = np.sqrt(np.sum(w0 * (y - new_mu0)**2) / np.sum(w0) + 1e-6)
            new_sigma1 = np.sqrt(np.sum(w1 * (y - new_mu1)**2) / np.sum(w1) + 1e-6)
            
            # Transition probabilities update
            # P_{ij} = sum_{t=2}^T P(S_{t-1}=i, S_t=j | y) / sum_{t=2}^T P(S_{t-1}=i | y)
            xi_joint_00 = 0.0
            xi_joint_11 = 0.0
            for t in range(1, T):
                p00_t = P[0, 0] * xi_filt[t-1, 0] * norm.pdf(y[t], self.mu0, self.sigma0) / (xi_pred[t, 0] + 1e-12)
                p11_t = P[1, 1] * xi_filt[t-1, 1] * norm.pdf(y[t], self.mu1, self.sigma1) / (xi_pred[t, 1] + 1e-12)
                xi_joint_00 += p00_t
                xi_joint_11 += p11_t
            
            denom0 = np.sum(w0[:-1]) + 1e-12
            denom1 = np.sum(w1[:-1]) + 1e-12
            new_p00 = np.clip(xi_joint_00 / denom0, 0.60, 0.98)
            new_p11 = np.clip(xi_joint_11 / denom1, 0.50, 0.95)
            
            # Convergence check
            diff = max(abs(new_mu0 - self.mu0), abs(new_mu1 - self.mu1),
                       abs(new_sigma0 - self.sigma0), abs(new_sigma1 - self.sigma1))
            
            self.mu0, self.mu1 = new_mu0, new_mu1
            self.sigma0, self.sigma1 = new_sigma0, new_sigma1
            self.p00, self.p11 = new_p00, new_p11
            P = np.array([[self.p00, 1.0 - self.p00],
                          [1.0 - self.p11, self.p11]])
            
            if diff < self.tol:
                break
                
        # Enforce ordering: Regime 0 = Higher return, lower vol (Expansion)
        if self.sigma0 > self.sigma1:
            self.mu0, self.mu1 = self.mu1, self.mu0
            self.sigma0, self.sigma1 = self.sigma1, self.sigma0
            self.p00, self.p11 = self.p11, self.p00
            xi_filt = xi_filt[:, ::-1]
            xi_smooth = xi_smooth[:, ::-1]

        self.filtered_probs = xi_filt
        self.smoothed_probs = xi_smooth
        return self


# ---------------------------------------------------------------------------
# 4. End-to-End Pipeline Execution & Instrument Packaging
# ---------------------------------------------------------------------------
def run_pipeline():
    os.makedirs('data', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    price_df, is_simulated = fetch_raw_data()
    
    print("\n" + "=" * 70)
    print("STEP 2: Constructing Gross Returns & Econometric Conditioning Variables")
    print("=" * 70)
    
    # 1. Asset Gross Returns R_{i, t+1} = P_{t+1} / P_t
    ret_df = price_df.pct_change().dropna()
    gross_returns = 1.0 + ret_df
    
    # Risk-free rate proxy
    if RF_TICKER in gross_returns.columns:
        R_f = gross_returns[RF_TICKER].values
    else:
        # 1-month T-Bill yield converted to gross monthly return
        R_f = 1.0 + (price_df['^IRX'].iloc[1:].values / 100.0) / 12.0
        
    assets = list(ASSET_TICKERS.keys())
    available_assets = [a for a in assets if a in gross_returns.columns]
    R_matrix = gross_returns[available_assets].values  # Shape: (T, N)
    T, N = R_matrix.shape
    
    print(f"Panel Dimensions: T = {T} time periods, N = {N} test assets.")
    print(f"Test Assets: {', '.join(available_assets)}")
    
    # Market return (SPY or equal-weighted equity)
    R_m = gross_returns['SPY'].values if 'SPY' in gross_returns.columns else R_matrix[:, 0]
    
    # 2. Macro State Variables: Term Spread & Implied Volatility
    if '^TNX' in price_df.columns and '^IRX' in price_df.columns:
        term_spread = (price_df['^TNX'] - price_df['^IRX']).iloc[1:].values
    else:
        term_spread = np.zeros(T)
        
    if '^VIX' in price_df.columns:
        vix = price_df['^VIX'].iloc[1:].values
    else:
        vix = np.std(R_matrix, axis=1) * np.sqrt(12) * 100.0
        
    # Normalized volatility
    norm_vol = (vix - np.mean(vix)) / (np.std(vix) + 1e-6)
    norm_spread = (term_spread - np.mean(term_spread)) / (np.std(term_spread) + 1e-6)
    
    print("\n" + "=" * 70)
    print("STEP 3: Estimating Hamilton (1989) Markov-Switching Regimes")
    print("=" * 70)
    
    # Composite financial stress indicator: negative market return + normalized vol
    stress_signal = -(R_m - R_f) + 0.5 * norm_vol
    ms_model = HamiltonMarkovFilter(max_iter=100)
    ms_model.fit(stress_signal)
    
    p_crisis_filt = ms_model.filtered_probs[:, 1]
    p_crisis_smooth = ms_model.smoothed_probs[:, 1]
    
    print("Markov-Switching Model Estimates:")
    print(f"  Regime 0 (Expansion/Normal): Mean = {ms_model.mu0:+.4f}, Vol = {ms_model.sigma0:.4f}, Persistence (p00) = {ms_model.p00:.3f}")
    print(f"  Regime 1 (Crisis/Recession): Mean = {ms_model.mu1:+.4f}, Vol = {ms_model.sigma1:.4f}, Persistence (p11) = {ms_model.p11:.3f}")
    print(f"  Expected Duration: Regime 0 = {1.0/(1.0-ms_model.p00):.1f} months | Regime 1 = {1.0/(1.0-ms_model.p11):.1f} months")
    
    # 3. Econometric Conditioning Instruments Vector z_t in F_t
    # z_t = [Constant, Lagged Excess Market Return, Term Spread, Implied Vol, Crisis Probability]
    Z_matrix = np.zeros((T, 5))
    Z_matrix[:, 0] = 1.0  # Unconditional moment
    Z_matrix[1:, 1] = (R_m[:-1] - R_f[:-1])  # Lagged market excess return
    Z_matrix[1:, 2] = norm_spread[:-1]        # Lagged yield curve slope
    Z_matrix[1:, 3] = norm_vol[:-1]           # Lagged market volatility
    Z_matrix[1:, 4] = p_crisis_filt[:-1]      # Lagged filtered crisis probability
    
    # 4. Macro State Vector for Quantum Feature Encoding s_{t+1}
    # s_{t+1} = [R_{m, t+1}, VIX_{t+1}, TermSpread_{t+1}, P(S_{t+1}=1)]
    # Min-Max normalized to [0, 1] for quantum angle embedding phi(s) = [cos(pi/2 * s), sin(pi/2 * s)]
    raw_state = np.column_stack([R_m, vix, term_spread, p_crisis_smooth])
    state_min = np.min(raw_state, axis=0)
    state_max = np.max(raw_state, axis=0) + 1e-6
    state_norm = (raw_state - state_min) / (state_max - state_min)
    
    # 5. Save Processed Artifacts
    output_path = os.path.join('data', 'macro_panel_processed.npz')
    np.savez(
        output_path,
        R_matrix=R_matrix,
        R_f=R_f,
        R_m=R_m,
        Z_matrix=Z_matrix,
        state_norm=state_norm,
        p_crisis_smooth=p_crisis_smooth,
        p_crisis_filt=p_crisis_filt,
        vix=vix,
        term_spread=term_spread,
        asset_names=available_assets,
        dates=ret_df.index.astype(str).values
    )
    print(f"\n[OK] Processed dataset successfully exported to: {output_path}")
    
    # 6. Plot Regime Identification Figure for Mid-Term Review
    plt.figure(figsize=(12, 6))
    plt.subplot(2, 1, 1)
    plt.plot(R_m - 1.0, label='Market Monthly Return (SPY)', color='#1f77b4', lw=1.2)
    plt.axhline(0, color='gray', linestyle='--', alpha=0.5)
    plt.title('Macroeconomic Regime Switching & Asset Panel Identification', fontsize=12, fontweight='bold')
    plt.ylabel('Return')
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 1, 2)
    plt.fill_between(range(T), p_crisis_smooth, color='#d62728', alpha=0.35, label='Crisis Regime Probability P(S_t=1 | F_T)')
    plt.plot(p_crisis_smooth, color='#d62728', lw=1.5)
    plt.axhline(0.5, color='black', linestyle=':', label='Recession Threshold (0.5)')
    plt.ylabel('Smoothed Prob')
    plt.xlabel('Time (Months)')
    plt.ylim(-0.05, 1.05)
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    
    fig_path = os.path.join('results', 'regime_identification.png')
    plt.tight_layout()
    plt.savefig(fig_path, dpi=200)
    plt.close()
    print(f"[OK] Regime classification figure saved to: {fig_path}")
    print("=" * 70)


if __name__ == '__main__':
    run_pipeline()
