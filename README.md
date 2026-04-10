# Options Pricing and Risk Engine

A production-grade derivatives analytics system built from first principles. The engine covers vectorized Black-Scholes-Merton pricing, a two-stage implied volatility solver with guaranteed convergence, and an institutional-style interactive risk dashboard for portfolio Greeks management.

**Target instrument:** NIFTY 50 / BANKNIFTY (NSE India)  
**Stack:** Python, NumPy, SciPy, Pandas, Plotly, Dash

---

## Dashboard

\![Iron Condor](screenshots/ironcondor.png)
*Iron Condor — short Gamma, positive Theta across the body, Delta/Gamma scenario ladders on the right*

\![Straddle](screenshots/straddle.png)
*Long Straddle — long Gamma and Vega, negative Theta, symmetric P&L profile*

\![Strangle](screenshots/strangle.png)
*Short Strangle — high Theta decay, negative Vega, wider breakeven range than the straddle*

---

## Repository Structure

```
.
├── bsm_pricer.ipynb         Phase 1  Vectorized BSM pricing engine and Greeks
├── iv_solver.ipynb          Phase 2  Implied volatility solver and surface
├── portfolio_engine.py      Phase 3  Multi-leg portfolio Greeks engine
├── app.py                   Phase 3  Interactive risk dashboard (Dash)
└── README.md
```

---

## Phase 1: Core Pricing Engine

`bsm_pricer.ipynb` implements a fully vectorized `BSMPricer` class. A single call prices an entire options chain across thousands of strikes using NumPy broadcasting, with no Python-level loops.

**Greeks implemented**

| Greek | Definition | Order |
|-------|-----------|-------|
| Delta | Rate of change of option price with respect to spot | First |
| Vega  | Sensitivity to implied volatility | First |
| Theta | Time decay per calendar day | First |
| Rho   | Sensitivity to the risk-free rate | First |
| Gamma | Convexity of option price with respect to spot | Second |
| Vanna | Cross-sensitivity of Delta to volatility | Second |
| Charm | Rate of change of Delta with respect to time | Second |

---

## Phase 2: Implied Volatility Solver and Volatility Surface

`iv_solver.ipynb` back-solves for implied volatility from observed market prices using a two-stage hybrid algorithm.

**Stage 1: Newton-Raphson**

Given a market price $P^{\text{mkt}}$, the solver iterates on the root of $f(\sigma) = P^{\text{BSM}}(\sigma) - P^{\text{mkt}} = 0$:

$$\sigma_{n+1} = \sigma_n - \frac{P^{\text{BSM}}(\sigma_n) - P^{\text{mkt}}}{\mathcal{V}(\sigma_n)}$$

The initial guess uses the Brenner-Subrahmanyam approximation:

$$\sigma_0 \approx \sqrt{\frac{2\pi}{T}} \cdot \frac{P^{\text{mkt}}}{S}$$

**Why Newton-Raphson fails for deep OTM options**

BSM Vega is $\mathcal{V} = S e^{-qT} N'(d_1) \sqrt{T}$, where the normal PDF $N'(d_1) = \frac{1}{\sqrt{2\pi}} e^{-d_1^2/2}$. For deep OTM options $d_1 \to -\infty$, causing Vega to decay exponentially toward zero. The update step $\Delta\sigma = f(\sigma) / \mathcal{V}$ then diverges, overshooting into non-physical negative volatility.

**Stage 2: Brent's Method (fallback)**

When Vega falls below a floor threshold, the solver falls back to `scipy.optimize.brentq` bracketed on $[\sigma_\text{lo}, \sigma_\text{hi}]$. Brent's method combines bisection, secant, and inverse quadratic interpolation. It requires no derivative and guarantees convergence given a sign change on the bracket.

**Output:** Single-expiry volatility smile and full 3D volatility surface across five NIFTY expiries.

---

## Phase 3: Portfolio Risk Dashboard

`portfolio_engine.py` and `app.py` form the portfolio risk layer.

**Architecture**

```
portfolio_engine.py
    BSMPricer          Vectorized single-option pricer (no scipy dependency at runtime)
    OptionLeg          Dataclass: strike, expiry, type, signed quantity, sigma
    BSMPortfolio       Aggregates legs, computes all Greeks over an arbitrary spot grid
    build_iron_condor  Strategy factory: short Iron Condor on NIFTY
    build_straddle     Strategy factory: long ATM straddle
    build_strangle     Strategy factory: short OTM strangle

app.py
    Dash layout        Dark-theme institutional UI using Bootstrap DARKLY
    Callback chain     Strategy, spot, sigma, DTE controls recompute all Greeks reactively
    Greeks panel       2x3 subplot: Delta, Gamma, Vega, Theta, Vanna, Charm vs spot
    P&L diagram        Current value and expiry payoff profile
    Scenario ladder    Delta and Gamma at spot shocks of 1, 3, 5, 7, and 10 percent
    Sidebar stats      Live Greeks at the current spot level
```

**Running the dashboard**

```bash
pip install numpy scipy pandas plotly dash dash-bootstrap-components

python app.py
```

Open `http://127.0.0.1:8050` in a browser.

---

## Mathematical Foundation

**Black-Scholes-Merton PDE**

Under the risk-neutral measure $\mathbb{Q}$, the underlying follows geometric Brownian motion:

$$dS_t = (r - q)\, S_t\, dt + \sigma S_t\, dW_t^{\mathbb{Q}}$$

The no-arbitrage price of a European option satisfies the BSM PDE:

$$\frac{\partial V}{\partial t} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} + (r - q)S\frac{\partial V}{\partial S} - rV = 0$$

The closed-form solution with continuous dividend yield $q$:

$$C = S e^{-qT} N(d_1) - K e^{-rT} N(d_2)$$

$$P = K e^{-rT} N(-d_2) - S e^{-qT} N(-d_1)$$

where:

$$d_1 = \frac{\ln(S/K) + \left(r - q + \frac{1}{2}\sigma^2\right)T}{\sigma\sqrt{T}}, \qquad d_2 = d_1 - \sigma\sqrt{T}$$

**Model assumptions and real-world violations**

| Assumption | Market Reality |
|-----------|---------------|
| Constant volatility | Volatility is stochastic and mean-reverting (Heston, SABR) |
| Log-normal returns | Equity index returns exhibit excess kurtosis and negative skew |
| Continuous trading | Overnight gaps, circuit breakers, and liquidity crises cause discrete jumps |
| No transaction costs | Bid-ask spreads and market impact are material in illiquid strikes |
| Constant risk-free rate | Rate regime shifts, such as RBI policy surprises, change the term structure |

These violations are the structural cause of the implied volatility smile. The market prices OTM options at a premium over the BSM flat-vol price, embedding a risk premium for tail events.

**Put-Call Parity**

$$C - P = S e^{-qT} - K e^{-rT}$$

Any deviation from this identity in live market data constitutes a model-free, no-arbitrage signal. The engine uses this relation as a validation check when loading NSE options chain data.

---

## Design Notes

**Vectorization.** All Greeks are computed over the full spot grid in a single NumPy call. A 600-point grid evaluates in under two milliseconds.

**Scipy-free runtime.** The dashboard uses Python's built-in `math.erf` via `numpy.vectorize` to compute $N(x)$ and $N'(x)$, eliminating the SciPy dependency from the Dash server process.

**Smile correction in strategy factories.** OTM wing legs are assigned a two-percentage-point vol premium over ATM as a first-order smile proxy. In production, this is replaced by a direct lookup on the fitted surface from Phase 2.

---

## Author

Yatharth Bhatt  
ybhatt.research@gmail.com  
Quantitative Researcher | Systematic Trader
