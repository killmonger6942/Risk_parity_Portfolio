# Risk Parity Portfolio Optimization Engine

## Project Overview
This project implements a **Risk Parity investment strategy** and backtests it against the S&P 500 benchmark (**SPY**).

The core objective is to move away from traditional capital allocation (e.g., 60/40) to allocate capital based on **equalized risk contribution** across uncorrelated assets (Equities, Long Bonds, Gold).

The backtest confirms that Risk Parity is highly effective in controlling downside risk, demonstrated by the significant reduction in Max Drawdown achieved by the unlevered portfolio.

---

##  Performance Analysis (2018.01.01 - 2023.12.31)

| Strategy | Total Return | Sharpe Ratio (RFR 2%) | Max Drawdown |
| :--- | :--- | :--- | :--- |
| **S&P 500 (SPY) - Benchmark** | 95.5% | 0.48 | -33.7% |
| **Risk Parity (1x Unlevered)** | 42.2% | 0.40 | **-22.7%** |
| **Risk Parity (1.5x Levered)** | 56.1% | 0.38 | -33.0% |

##  Visual Output
The chart below illustrates the portfolio performance. Note the significant divergence during the 2020 crash, where the Risk Parity portfolio successfully minimized losses.
![Risk Parity Returns](risk_parity_returns.png)



---

##  Key Takeaways

* **Successful Risk Control (1x Portfolio)**: The unlevered Risk Parity portfolio successfully reduced the **maximum drawdown by over 10 percentage points** (-22.7% vs -33.7% for SPY). This validates the core principle of using diversification to survive crashes.
* **Drawdown Resilience**: During the 2020 crash, the Risk Parity strategy suffered a far shallower dip than the S&P 500, due to the high allocation to counter-cyclical Treasuries (**TLT**).
* **Leverage Calibration is Crucial**: The 1.5x leveraged portfolio, while achieving a higher Total Return (56.1%) than the 1x portfolio (42.2%), also saw its volatility increase disproportionately, resulting in a **lower Sharpe Ratio (0.38)** and a **Max Drawdown (-33.0%)** that nearly matched the high-risk benchmark. This indicates that the optimal leverage factor is below 1.5x and requires further dynamic optimization.

---

##  The Math: Risk Parity Objective
The optimization engine solves for the weights ($\mathbf{w}$) that ensure the **Risk Contribution** ($RC_i$) of every asset is equal, thereby maximizing diversification benefits.

The **Risk Contribution** ($RC_i$) for asset $i$ is defined as:
$$RC_i = w_i \cdot \frac{\partial \sigma_p}{\partial w_i}$$

The **Objective Function (Minimization)**: We minimize the variance of individual risk contributions using the **SLSQP (Sequential Least Squares Programming)** method from `scipy.optimize`:
$$\min_{\mathbf{w}} \sum_{i=1}^{N} \left(RC_i - \frac{\sigma_p}{N}\right)^2$$

---

##  Technologies Used

* Python 3.10+
* **NumPy** (Vectorized calculations)
* **Pandas** (Data processing and cleaning)
* **SciPy** (Convex Optimization: SLSQP)
* **Matplotlib** (Visual analytics)
* **yFinance** (Market data API)

---

##  How to Run the Project

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
2.  **Execute the Script**:
    ```bash
    python risk_parity_engine.py
    ```
