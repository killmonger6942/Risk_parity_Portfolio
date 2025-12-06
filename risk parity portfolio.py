import numpy as np
import pandas as pd
import scipy.optimize as optimize
import matplotlib.pyplot as plt
import yfinance as yf

class RealWorldRiskParity:
    def __init__(self, tickers, start_date, end_date, initial_capital=100000):
        self.tickers = tickers
        self.start_date = start_date
        self.end_date = end_date
        self.initial_capital = initial_capital
        self.data = None
        self.returns = None
        
    def load_data(self):
        """
        Fetches real data using yfinance with robust error handling.
        """
        print(f"Downloading data for {self.tickers}...")
        
        try:
            raw_data = yf.download(
                self.tickers, 
                start=self.start_date, 
                end=self.end_date, 
                auto_adjust=True, 
                progress=False
            )
        except Exception as e:
            print(f"Download failed: {e}")
            return

        # Handle yfinance structure differences
        if 'Close' in raw_data.columns:
            self.data = raw_data['Close']
        elif 'Adj Close' in raw_data.columns:
            self.data = raw_data['Adj Close']
        else:
            self.data = raw_data

        self.data = self.data.dropna()
        self.returns = self.data.pct_change().dropna()
        
        print("Data loaded successfully.")
        print(f"Columns found: {self.data.columns.tolist()}")
        print(f"Total Trading Days: {len(self.returns)}")

    def calculate_risk_contribution(self, weights, cov_matrix):
        port_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        mrc = np.dot(cov_matrix, weights) / port_vol
        return weights * mrc

    def risk_parity_objective(self, weights, cov_matrix):
        rc = self.calculate_risk_contribution(weights, cov_matrix)
        target = np.mean(rc)
        return np.sum(np.square(rc - target)) * 1000

    def optimize_weights(self, current_returns):
        cov_matrix = current_returns.cov().values
        n_assets = len(self.tickers)
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0, 1) for _ in range(n_assets))
        initial_guess = [1./n_assets] * n_assets
        
        result = optimize.minimize(
            self.risk_parity_objective, initial_guess, args=(cov_matrix),
            method='SLSQP', bounds=bounds, constraints=constraints, tol=1e-9
        )
        return result.x

    def run_backtest(self, leverage=1.0, borrowing_cost_annual=0.02, lookback=60):
        if self.returns is None: 
            raise ValueError("Data not loaded. Please check your internet connection or ticker names.")
        
        portfolio_values = pd.Series(index=self.returns.index, dtype=float)
        portfolio_values.iloc[0] = self.initial_capital
        
        weights_record = []
        current_weights = np.array([1.0/len(self.tickers)] * len(self.tickers))
        current_capital = self.initial_capital
        daily_borrow_cost = borrowing_cost_annual / 252
        
        print(f"Starting Backtest | Leverage: {leverage}x...")

        for i in range(1, len(self.returns)):
            current_date = self.returns.index[i]
            
            raw_daily_return = np.dot(current_weights, self.returns.iloc[i].values)
            levered_daily_return = (raw_daily_return * leverage) - (daily_borrow_cost * (leverage - 1))
            
            current_capital *= (1 + levered_daily_return)
            portfolio_values.iloc[i] = current_capital
            
            if self.returns.index[i].month != self.returns.index[i-1].month:
                start_window = i - lookback
                if start_window >= 0:
                    recent_data = self.returns.iloc[start_window:i]
                    current_weights = self.optimize_weights(recent_data)
            
            weights_record.append({
                'Date': current_date,
                **{k: v for k, v in zip(self.tickers, current_weights)}
            })
            
        return portfolio_values, pd.DataFrame(weights_record).set_index('Date')

def get_metrics(series, label):
    if series.empty: return {}
    total_ret = (series.iloc[-1] / series.iloc[0]) - 1
    daily_ret = series.pct_change().dropna()
    ann_ret = (1 + total_ret) ** (252/len(series)) - 1
    ann_vol = daily_ret.std() * np.sqrt(252)
    sharpe = (ann_ret - 0.02) / ann_vol
    
    cum_ret = (1 + daily_ret).cumprod()
    peak = cum_ret.cummax()
    dd = (cum_ret - peak) / peak
    max_dd = dd.min()
    
    return {
        'Strategy': label,
        'Return': f"{total_ret*100:.1f}%",
        'Sharpe': f"{sharpe:.2f}",
        'Max DD': f"{max_dd*100:.1f}%"
    }

if __name__ == "__main__":
    tickers = ['SPY', 'TLT', 'GLD']
    start_date = '2018-01-01'
    end_date = '2023-12-31'
    
    rp = RealWorldRiskParity(tickers, start_date, end_date)
    rp.load_data()
    
    if rp.data is not None and not rp.data.empty:
        bench_series = rp.data['SPY'] / rp.data['SPY'].iloc[0] * rp.initial_capital
        unlevered_series, weights_df = rp.run_backtest(leverage=1.0)
        levered_series, _ = rp.run_backtest(leverage=1.5)
        
        stats = []
        stats.append(get_metrics(bench_series, "S&P 500 (SPY)"))
        stats.append(get_metrics(unlevered_series, "Risk Parity (1x)"))
        stats.append(get_metrics(levered_series, "Risk Parity (1.5x)"))
        
        print("\n--- Real World Performance ---")
        print(pd.DataFrame(stats).to_string(index=False))
        
        # Plotting
        plt.figure(figsize=(12, 10))
        
        plt.subplot(2, 1, 1)
        plt.plot(bench_series, label='S&P 500', color='gray', linestyle='--')
        plt.plot(unlevered_series, label='Risk Parity (1x)', color='blue')
        plt.plot(levered_series, label='Risk Parity (1.5x)', color='green')
        plt.title('Real World Backtest: SPY vs TLT vs GLD')
        plt.ylabel('Portfolio Value ($)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(2, 1, 2)
        plt.stackplot(weights_df.index, 
                      [weights_df[col] for col in tickers], 
                      labels=tickers, alpha=0.8)
        plt.title('Dynamic Asset Allocation (Risk Parity)')
        plt.ylabel('Weight')
        plt.legend(loc='upper left')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # CHANGED: Show plot instead of saving
        print("\nDisplaying plot...")
        plt.show()

    else:
        print("Failed to run backtest due to data loading error.")
