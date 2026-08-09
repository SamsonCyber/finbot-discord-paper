"""
Gamma Exposure (GEX) — Market Maker Hedging Pressure

For each strike in the options chain:
    GEX_strike = gamma × open_interest × 100 × spot² × 0.01

Calls contribute POSITIVE gamma (MMs are short calls → long gamma hedge)
Puts contribute NEGATIVE gamma (MMs are short puts → short gamma hedge)

Positive GEX regime: MMs buy dips and sell rallies → price is "sticky"
Negative GEX regime: MMs sell into drops and buy into rallies → volatile

The FLIP POINT (where net GEX crosses zero) is the critical level.
Above flip → mean-reverting. Below flip → trending/volatile.

This is what SpotGamma charges $50/mo for.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class StrikeGEX:
    strike: float
    call_gex: float
    put_gex: float
    net_gex: float
    call_oi: int
    put_oi: int
    call_gamma: float
    put_gamma: float
    expiration: str  # for heatmap grouping


@dataclass
class GEXProfile:
    strikes: List[float]
    gex_values: List[float]         # net GEX per strike
    flip_strike: Optional[float]    # where GEX crosses zero
    total_gex: float                # sum of all GEX
    regime: str                     # "POSITIVE" or "NEGATIVE"
    spot_price: float
    max_gamma_strike: float         # strike with highest absolute GEX
    # For heatmap: per-expiry breakdown
    heatmap_data: List[StrikeGEX] = field(default_factory=list)


def compute_gex(
    spot: float,
    options_chain: List[dict],
) -> GEXProfile:
    """
    Compute GEX profile from an options chain.

    Args:
        spot: current underlying price
        options_chain: list of dicts with keys:
            strike, expiration, option_type ("call"/"put"),
            gamma, open_interest

    Returns:
        GEXProfile with per-strike GEX and flip point
    """
    # Aggregate GEX per strike
    strike_map = {}
    heatmap_data = []

    for opt in options_chain:
        strike = opt['strike']
        gamma = opt.get('gamma', 0) or 0
        oi = opt.get('open_interest', 0) or 0
        opt_type = opt.get('option_type', 'call')
        expiration = opt.get('expiration', 'unknown')

        # GEX formula: gamma × OI × 100 × spot² × 0.01
        gex = gamma * oi * 100 * spot * spot * 0.01

        if opt_type == 'call':
            call_gex = gex
            put_gex = 0
        else:
            call_gex = 0
            put_gex = -gex  # puts contribute negative gamma

        if strike not in strike_map:
            strike_map[strike] = {'call_gex': 0, 'put_gex': 0,
                                  'call_oi': 0, 'put_oi': 0,
                                  'call_gamma': 0, 'put_gamma': 0}

        strike_map[strike]['call_gex'] += call_gex
        strike_map[strike]['put_gex'] += put_gex

        if opt_type == 'call':
            strike_map[strike]['call_oi'] += oi
            strike_map[strike]['call_gamma'] += gamma
        else:
            strike_map[strike]['put_oi'] += oi
            strike_map[strike]['put_gamma'] += gamma

        heatmap_data.append(StrikeGEX(
            strike=strike,
            call_gex=call_gex,
            put_gex=put_gex,
            net_gex=call_gex + put_gex,
            call_oi=oi if opt_type == 'call' else 0,
            put_oi=oi if opt_type == 'put' else 0,
            call_gamma=gamma if opt_type == 'call' else 0,
            put_gamma=gamma if opt_type == 'put' else 0,
            expiration=expiration,
        ))

    # Sort by strike
    sorted_strikes = sorted(strike_map.keys())
    gex_values = []
    for s in sorted_strikes:
        net = strike_map[s]['call_gex'] + strike_map[s]['put_gex']
        gex_values.append(net)

    # Find flip point (where GEX crosses zero) — search near-the-money only.
    # Deep OTM options create spurious zero crossings. Restrict to +/- 20% of spot.
    flip_strike = None
    lo_bound = spot * 0.80
    hi_bound = spot * 1.20
    for i in range(len(gex_values) - 1):
        s_lo, s_hi = sorted_strikes[i], sorted_strikes[i + 1]
        if s_lo < lo_bound or s_hi > hi_bound:
            continue
        if gex_values[i] * gex_values[i + 1] < 0:
            denom = abs(gex_values[i]) + abs(gex_values[i + 1])
            if denom < 1e-12:
                continue
            w = abs(gex_values[i]) / denom
            flip_strike = s_lo + w * (s_hi - s_lo)
            break

    total_gex = sum(gex_values)

    # Current regime: is spot above or below flip?
    if flip_strike is not None:
        regime = "POSITIVE" if spot > flip_strike else "NEGATIVE"
    else:
        regime = "POSITIVE" if total_gex > 0 else "NEGATIVE"

    max_idx = int(np.argmax(np.abs(gex_values))) if gex_values else 0
    max_strike = sorted_strikes[max_idx] if sorted_strikes else spot

    return GEXProfile(
        strikes=sorted_strikes,
        gex_values=gex_values,
        flip_strike=flip_strike,
        total_gex=total_gex,
        regime=regime,
        spot_price=spot,
        max_gamma_strike=max_strike,
        heatmap_data=heatmap_data,
    )


def generate_synthetic_chain(
    spot: float,
    n_strikes: int = 50,
    n_expirations: int = 4,
    seed: Optional[int] = None,
) -> List[dict]:
    """Generate a synthetic options chain for simulation mode."""
    rng = np.random.RandomState(seed)
    chain = []

    strike_range = spot * 0.3  # ±30% around spot (wider range = more strikes visible)
    strikes = np.linspace(spot - strike_range, spot + strike_range, n_strikes)
    expirations = [f"2026-0{i+4}-18" for i in range(n_expirations)]

    for exp_idx, exp in enumerate(expirations):
        dte = (exp_idx + 1) * 30  # days to expiry
        for strike in strikes:
            moneyness = abs(strike - spot) / spot
            # Gamma peaks near ATM, decays with distance
            base_gamma = np.exp(-moneyness * 10) * 0.05 / max(np.sqrt(dte / 365), 0.1)
            # OI peaks near ATM too
            base_oi = int(np.exp(-moneyness * 5) * rng.uniform(500, 5000))

            for opt_type in ['call', 'put']:
                gamma = base_gamma * rng.uniform(0.5, 1.5)

                # Realistic OI: calls dominate above spot, puts below
                # This creates the classic GEX profile:
                #   positive GEX above spot (calls >> puts)
                #   negative GEX below spot (puts >> calls)
                #   flip point near or slightly below ATM
                if opt_type == 'call':
                    if strike >= spot:
                        oi_mult = 2.0 + ((strike - spot) / max(spot, 0.01)) * 5
                    else:
                        oi_mult = 0.3
                    oi = max(1, int(base_oi * oi_mult * rng.uniform(0.7, 1.3)))
                else:
                    if strike <= spot:
                        oi_mult = 2.0 + ((spot - strike) / max(spot, 0.01)) * 5
                    else:
                        oi_mult = 0.3
                    oi = max(1, int(base_oi * oi_mult * rng.uniform(0.7, 1.3)))

                chain.append({
                    'strike': round(strike, 2),
                    'expiration': exp,
                    'option_type': opt_type,
                    'gamma': gamma,
                    'open_interest': oi,
                })

    return chain
