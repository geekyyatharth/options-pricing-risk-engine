"""
portfolio_engine.py
====================
Phase 3 — Institutional Risk Dashboard
Core Greeks engine for a multi-leg options portfolio.

Architecture
------------
BSMPricer  : vectorized single-option pricing + Greeks
OptionLeg  : dataclass representing one leg (strike, expiry, type, qty)
BSMPortfolio : aggregates legs → portfolio-level Greeks across a spot grid

All Greek formulas derived from first principles (see inline LaTeX comments).
Vectorized over spot_grid using numpy broadcasting — no Python loops at runtime.
"""

import numpy as np
from math import erf as _erf
from dataclasses import dataclass, field
from typing import List, Literal

# ── Normal distribution helpers (no scipy dependency) ──────────────────────
# N(x)  = standard normal CDF  = (1 + erf(x/√2)) / 2
# N'(x) = standard normal PDF  = exp(-x²/2) / √(2π)
#
# math.erf is scalar-only; we vectorize it with numpy so the functions
# accept and return numpy arrays — identical API to scipy.stats.norm.cdf/pdf

_sqrt2    = np.sqrt(2.0)
_sqrt2pi  = np.sqrt(2.0 * np.pi)

def _ncdf(x):
    """Vectorized standard normal CDF using math.erf."""
    x = np.asarray(x, dtype=float)
    return (1.0 + np.vectorize(_erf)(x / _sqrt2)) / 2.0

def _npdf(x):
    """Vectorized standard normal PDF."""
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * x**2) / _sqrt2pi

# Alias to match scipy.stats.norm usage in the rest of this file
class norm:                        # noqa: N801  (intentional scipy-compat shim)
    cdf = staticmethod(_ncdf)
    pdf = staticmethod(_npdf)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  SINGLE-OPTION PRICER  (vectorized over spot_grid)
# ─────────────────────────────────────────────────────────────────────────────

class BSMPricer:
    """
    Vectorized Black-Scholes-Merton pricer.

    All methods accept scalar OR numpy array inputs for S so that a single
    call prices the full spot grid simultaneously.

    Notation
    --------
    S  : spot price (or array of spot prices)
    K  : strike price
    T  : time to expiry in years
    r  : continuously compounded risk-free rate
    q  : continuous dividend / carry yield  (use 0 for pure equity index)
    σ  : implied / model volatility
    """

    @staticmethod
    def _d1_d2(S, K, T, r, q, sigma):
        """
        d₁ = [ln(S/K) + (r - q + σ²/2)·T] / (σ√T)
        d₂ = d₁ - σ√T

        d₁ is the risk-adjusted log-moneyness; N(d₁) gives the delta of a call.
        d₂ drives the risk-neutral probability of expiring in-the-money.
        """
        sigma = np.maximum(sigma, 1e-8)          # guard against σ=0
        sqrt_T = np.sqrt(np.maximum(T, 1e-8))    # guard against T=0
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
        d2 = d1 - sigma * sqrt_T
        return d1, d2

    # ── Price ──────────────────────────────────────────────────────────────

    @staticmethod
    def price(S, K, T, r, q, sigma, opt: Literal['call', 'put']) -> np.ndarray:
        """
        BSM price:
          Call = S·e^{-qT}·N(d₁) − K·e^{-rT}·N(d₂)
          Put  = K·e^{-rT}·N(−d₂) − S·e^{-qT}·N(−d₁)
        """
        d1, d2 = BSMPricer._d1_d2(S, K, T, r, q, sigma)
        df_r = np.exp(-r * T)
        df_q = np.exp(-q * T)
        if opt == 'call':
            return S * df_q * norm.cdf(d1) - K * df_r * norm.cdf(d2)
        else:
            return K * df_r * norm.cdf(-d2) - S * df_q * norm.cdf(-d1)

    # ── First-order Greeks ──────────────────────────────────────────────────

    @staticmethod
    def delta(S, K, T, r, q, sigma, opt: Literal['call', 'put']) -> np.ndarray:
        """
        ∂V/∂S

        Call delta =  e^{-qT}·N(d₁)    ∈ (0, 1)
        Put  delta = −e^{-qT}·N(−d₁)   ∈ (−1, 0)

        Interpretation: $ change in option value per $1 move in spot.
        """
        d1, _ = BSMPricer._d1_d2(S, K, T, r, q, sigma)
        df_q = np.exp(-q * T)
        if opt == 'call':
            return df_q * norm.cdf(d1)
        else:
            return -df_q * norm.cdf(-d1)

    @staticmethod
    def vega(S, K, T, r, q, sigma) -> np.ndarray:
        """
        ∂V/∂σ  (same formula for calls and puts — put-call symmetry)

        Vega = S·e^{-qT}·N'(d₁)·√T

        where N'(x) = (1/√2π)·e^{−x²/2}  (standard normal PDF)

        Returned in price-per-1-vol-point (divide by 100 for per-1%).
        """
        d1, _ = BSMPricer._d1_d2(S, K, T, r, q, sigma)
        df_q = np.exp(-q * T)
        return S * df_q * norm.pdf(d1) * np.sqrt(np.maximum(T, 1e-8))

    @staticmethod
    def theta(S, K, T, r, q, sigma, opt: Literal['call', 'put']) -> np.ndarray:
        """
        ∂V/∂t  (calendar decay — note: ∂t is positive, so theta is negative)

        Call θ = −[S·e^{-qT}·N'(d₁)·σ / (2√T)]
                 − r·K·e^{-rT}·N(d₂)
                 + q·S·e^{-qT}·N(d₁)

        Divide by 365 to get per-calendar-day decay.
        """
        d1, d2 = BSMPricer._d1_d2(S, K, T, r, q, sigma)
        sqrt_T  = np.sqrt(np.maximum(T, 1e-8))
        df_r    = np.exp(-r * T)
        df_q    = np.exp(-q * T)
        common  = -(S * df_q * norm.pdf(d1) * sigma) / (2 * sqrt_T)
        if opt == 'call':
            return (common
                    - r * K * df_r * norm.cdf(d2)
                    + q * S * df_q * norm.cdf(d1)) / 365.0
        else:
            return (common
                    + r * K * df_r * norm.cdf(-d2)
                    - q * S * df_q * norm.cdf(-d1)) / 365.0

    @staticmethod
    def rho(S, K, T, r, q, sigma, opt: Literal['call', 'put']) -> np.ndarray:
        """
        ∂V/∂r

        Call ρ =  K·T·e^{-rT}·N(d₂)
        Put  ρ = −K·T·e^{-rT}·N(−d₂)

        Scaled per 1% rate move (divide by 100 in display).
        """
        _, d2 = BSMPricer._d1_d2(S, K, T, r, q, sigma)
        df_r = np.exp(-r * T)
        if opt == 'call':
            return K * T * df_r * norm.cdf(d2) / 100.0
        else:
            return -K * T * df_r * norm.cdf(-d2) / 100.0

    # ── Second-order Greeks ─────────────────────────────────────────────────

    @staticmethod
    def gamma(S, K, T, r, q, sigma) -> np.ndarray:
        """
        ∂²V/∂S²  (same for calls and puts)

        Γ = [e^{-qT}·N'(d₁)] / [S·σ·√T]

        Gamma is the convexity of the P&L w.r.t. spot — the reason options
        traders delta-hedge dynamically rather than once.
        """
        d1, _ = BSMPricer._d1_d2(S, K, T, r, q, sigma)
        df_q   = np.exp(-q * T)
        sqrt_T = np.sqrt(np.maximum(T, 1e-8))
        sigma  = np.maximum(sigma, 1e-8)
        return df_q * norm.pdf(d1) / (S * sigma * sqrt_T)

    @staticmethod
    def vanna(S, K, T, r, q, sigma) -> np.ndarray:
        """
        ∂²V / (∂S ∂σ)  — sensitivity of Delta to vol (and Vega to spot)

        Vanna = −e^{-qT}·N'(d₁)·d₂ / σ

        Critical for vol-of-vol hedging and understanding how delta
        exposure shifts when implied vol moves.
        """
        d1, d2 = BSMPricer._d1_d2(S, K, T, r, q, sigma)
        df_q   = np.exp(-q * T)
        sigma  = np.maximum(sigma, 1e-8)
        return -df_q * norm.pdf(d1) * d2 / sigma

    @staticmethod
    def charm(S, K, T, r, q, sigma, opt: Literal['call', 'put']) -> np.ndarray:
        """
        ∂²V / (∂S ∂t)  — rate of change of Delta with respect to time

        Charm = e^{-qT} · N'(d₁) · [2(r−q)T − d₂·σ·√T] / (2T·σ·√T)
                [± q·e^{-qT}·N(±d₁)  sign depends on call/put]

        Used to re-hedge delta as time passes — important near expiry.
        Returned per calendar day.
        """
        d1, d2  = BSMPricer._d1_d2(S, K, T, r, q, sigma)
        df_q    = np.exp(-q * T)
        sqrt_T  = np.sqrt(np.maximum(T, 1e-8))
        sigma_  = np.maximum(sigma, 1e-8)
        T_      = np.maximum(T, 1e-8)

        numerator = 2 * (r - q) * T_ - d2 * sigma_ * sqrt_T
        decay_term = df_q * norm.pdf(d1) * numerator / (2 * T_ * sigma_ * sqrt_T)

        if opt == 'call':
            return -(decay_term - q * df_q * norm.cdf(d1)) / 365.0
        else:
            return -(decay_term + q * df_q * norm.cdf(-d1)) / 365.0


# ─────────────────────────────────────────────────────────────────────────────
# 2.  OPTION LEG  (dataclass)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class OptionLeg:
    """
    One leg of a multi-leg options strategy.

    Parameters
    ----------
    strike  : float  — strike price in index points
    expiry  : float  — time to expiry in years (e.g. 30/365)
    opt     : 'call' or 'put'
    qty     : int    — signed position size
                       +1 = long 1 lot, −1 = short 1 lot
    sigma   : float  — volatility used for this leg (from IV solver)
    r       : float  — risk-free rate (default 6.5% for India)
    q       : float  — dividend yield (default 1.5% for NIFTY)
    label   : str    — display name in charts
    """
    strike : float
    expiry : float
    opt    : Literal['call', 'put']
    qty    : int
    sigma  : float
    r      : float = 0.065
    q      : float = 0.015
    label  : str   = ""

    def __post_init__(self):
        if not self.label:
            side = "Long" if self.qty > 0 else "Short"
            self.label = f"{side} {abs(self.qty)} {self.opt.title()} {int(self.strike)}"


# ─────────────────────────────────────────────────────────────────────────────
# 3.  PORTFOLIO ENGINE
# ─────────────────────────────────────────────────────────────────────────────

class BSMPortfolio:
    """
    Aggregates a list of OptionLeg objects and computes portfolio-level
    P&L and Greeks across an arbitrary spot grid.

    All output arrays have shape (len(spot_grid),) — ready for Plotly traces.

    Usage
    -----
    >>> legs  = build_iron_condor(S=24000)
    >>> port  = BSMPortfolio(legs)
    >>> grid  = np.linspace(21000, 27000, 500)
    >>> greeks = port.compute(grid)
    >>> greeks['delta']   # array of portfolio delta at each spot level
    """

    def __init__(self, legs: List[OptionLeg]):
        self.legs = legs

    def compute(self, spot_grid: np.ndarray) -> dict:
        """
        Compute portfolio-level price and Greeks across spot_grid.

        Returns a dict with keys:
          price, delta, gamma, vega, theta, rho, vanna, charm

        Each value is a numpy array of shape (len(spot_grid),).
        """
        S = spot_grid.astype(float)

        # Accumulators — start at zero, sum over legs
        keys = ['price', 'delta', 'gamma', 'vega',
                'theta', 'rho',   'vanna', 'charm']
        totals = {k: np.zeros_like(S) for k in keys}

        for leg in self.legs:
            K, T, r, q, σ, n = (leg.strike, leg.expiry,
                                  leg.r, leg.q, leg.sigma, leg.qty)
            opt = leg.opt

            # Scale each Greek by signed lot size
            totals['price'] += n * BSMPricer.price(S, K, T, r, q, σ, opt)
            totals['delta'] += n * BSMPricer.delta(S, K, T, r, q, σ, opt)
            totals['gamma'] += n * BSMPricer.gamma(S, K, T, r, q, σ)
            totals['vega']  += n * BSMPricer.vega (S, K, T, r, q, σ)
            totals['theta'] += n * BSMPricer.theta(S, K, T, r, q, σ, opt)
            totals['rho']   += n * BSMPricer.rho  (S, K, T, r, q, σ, opt)
            totals['vanna'] += n * BSMPricer.vanna(S, K, T, r, q, σ)
            totals['charm'] += n * BSMPricer.charm(S, K, T, r, q, σ, opt)

        return totals

    def pnl_at_expiry(self, spot_grid: np.ndarray) -> np.ndarray:
        """
        Intrinsic P&L at expiry (T=0) for payoff diagram.
        No time value — each leg pays max(S−K, 0) or max(K−S, 0).
        """
        S   = spot_grid.astype(float)
        pnl = np.zeros_like(S)
        for leg in self.legs:
            if leg.opt == 'call':
                intrinsic = np.maximum(S - leg.strike, 0.0)
            else:
                intrinsic = np.maximum(leg.strike - S, 0.0)
            pnl += leg.qty * intrinsic
        return pnl

    def net_premium(self, S0: float) -> float:
        """Net premium received/paid at current spot S0 (T = leg expiry)."""
        total = 0.0
        for leg in self.legs:
            px = BSMPricer.price(S0, leg.strike, leg.expiry,
                                  leg.r, leg.q, leg.sigma, leg.opt)
            total += leg.qty * px
        return total


# ─────────────────────────────────────────────────────────────────────────────
# 4.  STRATEGY FACTORIES
# ─────────────────────────────────────────────────────────────────────────────

def build_iron_condor(S: float, T: float = 30/365,
                      wing_width: float = 500, body_width: float = 300,
                      sigma_atm: float = 0.16, r: float = 0.065,
                      q: float = 0.015) -> List[OptionLeg]:
    """
    Build a standard Iron Condor on NIFTY.

    Structure (all short-premium, range-bound view):
      Short Put   @ S − body_width/2
      Long  Put   @ S − body_width/2 − wing_width
      Short Call  @ S + body_width/2
      Long  Call  @ S + body_width/2 + wing_width

    Volatility smile approximation: OTM wings carry +2pp vol premium
    over ATM (simple smile proxy — replace with IV surface lookup in prod).
    """
    K_sc = round(S + body_width / 2, -2)   # short call strike
    K_lc = K_sc + wing_width                # long  call (hedge)
    K_sp = round(S - body_width / 2, -2)   # short put  strike
    K_lp = K_sp - wing_width                # long  put  (hedge)

    smile_adj = 0.02   # OTM vol premium (simple proxy)

    return [
        OptionLeg(K_sc, T, 'call', -1, sigma_atm + smile_adj * 0.5, r, q, f"Short Call {int(K_sc)}"),
        OptionLeg(K_lc, T, 'call', +1, sigma_atm + smile_adj,       r, q, f"Long  Call {int(K_lc)}"),
        OptionLeg(K_sp, T, 'put',  -1, sigma_atm + smile_adj * 0.5, r, q, f"Short Put  {int(K_sp)}"),
        OptionLeg(K_lp, T, 'put',  +1, sigma_atm + smile_adj,       r, q, f"Long  Put  {int(K_lp)}"),
    ]


def build_straddle(S: float, T: float = 30/365,
                   sigma: float = 0.16, r: float = 0.065,
                   q: float = 0.015) -> List[OptionLeg]:
    """
    Long ATM Straddle: buy call + buy put at the same strike.
    Net-long vega and gamma; benefits from large moves or vol expansion.

    Delta ≈ 0 at inception (ATM call delta + ATM put delta ≈ 0.5 − 0.5).
    """
    K = round(S, -2)   # round to nearest 100 (NIFTY lot convention)
    return [
        OptionLeg(K, T, 'call', +1, sigma, r, q, f"Long Call {int(K)}"),
        OptionLeg(K, T, 'put',  +1, sigma, r, q, f"Long Put  {int(K)}"),
    ]


def build_strangle(S: float, T: float = 30/365,
                   otm_width: float = 300, sigma_atm: float = 0.16,
                   r: float = 0.065, q: float = 0.015) -> List[OptionLeg]:
    """
    Short OTM Strangle: sell OTM call + sell OTM put.
    Collect premium; profit if spot stays within the sold strikes.
    Higher max-profit than condor but unlimited loss on both wings.
    """
    K_c = round(S + otm_width, -2)
    K_p = round(S - otm_width, -2)
    smile_adj = 0.025
    return [
        OptionLeg(K_c, T, 'call', -1, sigma_atm + smile_adj, r, q, f"Short Call {int(K_c)}"),
        OptionLeg(K_p, T, 'put',  -1, sigma_atm + smile_adj, r, q, f"Short Put  {int(K_p)}"),
    ]



# ---------------------------------------------------------------------------
# 5.  SMOKE TEST
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    S0   = 24000.0
    grid = np.linspace(20000, 28000, 800)

    print("=" * 55)
    print("  BSMPortfolio -- Smoke Test")
    print("=" * 55)

    for name, legs in [("Iron Condor", build_iron_condor(S0)),
                       ("Straddle",    build_straddle(S0)),
                       ("Strangle",    build_strangle(S0))]:
        port     = BSMPortfolio(legs)
        greeks   = port.compute(grid)
        net_prem = port.net_premium(S0)

        # index of current spot in the grid
        idx = np.argmin(np.abs(grid - S0))

        print(f"\n  Strategy   : {name}")
        print(f"  Legs       : {[l.label for l in legs]}")
        print(f"  Net Premium: {net_prem:+.2f}")
        print(f"  @ S={S0:.0f}  "
              f"Delta={greeks['delta'][idx]:+.4f}  "
              f"Gamma={greeks['gamma'][idx]:+.6f}  "
              f"Vega={greeks['vega'][idx]:+.2f}  "
              f"Theta={greeks['theta'][idx]:+.4f}")

    print("\n  All strategies computed. Engine ready for dashboard.")
