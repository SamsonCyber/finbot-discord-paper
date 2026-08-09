"""Casual pack quant line + code-calculated ratio tags.

Pure helpers. No network. Used by dossier_quick and fund packs.
"""

from __future__ import annotations

from typing import Any


def _f(x: Any) -> float | None:
    try:
        if x is None or x == "":
            return None
        return float(x)
    except (TypeError, ValueError):
        return None


def _si_pct(raw: Any) -> float | None:
    v = _f(raw)
    if v is None:
        return None
    if 0 < v <= 1.0:
        v *= 100.0
    return v


def compute_ratio_fields(ratios: dict[str, Any] | None) -> dict[str, Any]:
    """Code-calculated ratios with source honesty tags.

    Inputs are numeric fundamentals already in the pack. Output values are
    never free-text LLM invention — source is always ``compute`` when derived,
    or ``input`` when passed through from the pack.
    """
    r = ratios if isinstance(ratios, dict) else {}
    revenue = _f(r.get("revenue") or r.get("totalRevenue"))
    gross_profit = _f(r.get("gross_profit") or r.get("grossProfits"))
    ebitda = _f(r.get("ebitda"))
    fcf = _f(r.get("free_cash_flow") or r.get("freeCashflow"))
    total_debt = _f(r.get("total_debt") or r.get("totalDebt"))
    cash = _f(r.get("cash") or r.get("totalCash"))
    equity = _f(r.get("stockholders_equity") or r.get("equity"))
    current_assets = _f(r.get("current_assets"))
    current_liab = _f(r.get("current_liabilities") or r.get("current_liab"))

    def tag(value: float | None, *, derived: bool, formula: str = "") -> dict[str, Any]:
        if value is None:
            return {
                "value": None,
                "source": "missing",
                "epistemic": "UNSURE",
                "formula": formula,
            }
        return {
            "value": round(value, 6) if isinstance(value, float) else value,
            "source": "compute" if derived else "input",
            "epistemic": "PROBABLE",
            "formula": formula,
        }

    gross_margin = _f(r.get("gross_margin") or r.get("grossMargins"))
    gm_derived = False
    if gross_margin is None and revenue and gross_profit is not None and revenue != 0:
        gross_margin = gross_profit / revenue
        gm_derived = True

    fcf_margin = _f(r.get("fcf_margin"))
    fm_derived = False
    if fcf_margin is None and revenue and fcf is not None and revenue != 0:
        fcf_margin = fcf / revenue
        fm_derived = True

    net_debt = _f(r.get("net_debt"))
    nd_derived = False
    if net_debt is None and total_debt is not None and cash is not None:
        net_debt = total_debt - cash
        nd_derived = True

    dte = _f(r.get("debt_to_equity_ratio"))
    dte_derived = False
    if dte is None and total_debt is not None and equity and equity != 0:
        dte = total_debt / equity
        dte_derived = True

    nd_ebitda = _f(r.get("net_debt_to_ebitda"))
    nde_derived = False
    if nd_ebitda is None and net_debt is not None and ebitda and ebitda != 0:
        nd_ebitda = net_debt / ebitda
        nde_derived = True

    current_ratio = _f(r.get("current_ratio") or r.get("currentRatio"))
    cr_derived = False
    if current_ratio is None and current_assets is not None and current_liab and current_liab != 0:
        current_ratio = current_assets / current_liab
        cr_derived = True

    out = {
        "gross_margin": tag(
            gross_margin,
            derived=gm_derived,
            formula="gross_profit/revenue" if gm_derived else "pack",
        ),
        "fcf_margin": tag(
            fcf_margin,
            derived=fm_derived,
            formula="fcf/revenue" if fm_derived else "pack",
        ),
        "net_debt": tag(
            net_debt,
            derived=nd_derived,
            formula="total_debt-cash" if nd_derived else "pack",
        ),
        "debt_to_equity_ratio": tag(
            dte,
            derived=dte_derived,
            formula="total_debt/equity" if dte_derived else "pack",
        ),
        "net_debt_to_ebitda": tag(
            nd_ebitda,
            derived=nde_derived,
            formula="net_debt/ebitda" if nde_derived else "pack",
        ),
        "current_ratio": tag(
            current_ratio,
            derived=cr_derived,
            formula="current_assets/current_liabilities" if cr_derived else "pack",
        ),
        "source_policy": "code-calculated where inputs exist; PROBABLE not VERIFIED",
    }
    return out


def build_casual_quant_signals(pack: dict[str, Any] | None) -> dict[str, Any]:
    """Extract at least one SI / GEX-style / chase-extension signal when present."""
    p = pack if isinstance(pack, dict) else {}
    signals: list[dict[str, Any]] = []

    si = p.get("short_interest") if isinstance(p.get("short_interest"), dict) else {}
    sp = _si_pct(
        si.get("short_pct_float")
        or si.get("shortPercentOfFloat")
        or si.get("short_percent_of_float")
    )
    if sp is not None:
        signals.append(
            {
                "kind": "short_interest",
                "label": f"SI ~{sp:.1f}% float",
                "value": sp,
                "source": "pack",
                "epistemic": "PROBABLE",
            }
        )

    # GEX / options bias from options summary or explicit gex fields
    opts = p.get("options") if isinstance(p.get("options"), dict) else {}
    gex = p.get("gex") if isinstance(p.get("gex"), dict) else {}
    gex_profile = p.get("gex_profile") if isinstance(p.get("gex_profile"), dict) else {}
    gex_val = (
        _f(gex.get("gex"))
        or _f(gex.get("net_gex"))
        or _f(gex_profile.get("gex"))
        or _f(gex_profile.get("net_gex"))
        or _f(opts.get("gex"))
        or _f(opts.get("net_gex"))
    )
    pc = _f(opts.get("put_call_ratio") or opts.get("putCallRatio") or opts.get("pc_ratio"))
    if gex_val is not None:
        signals.append(
            {
                "kind": "gex",
                "label": f"GEX ~{gex_val:,.0f}",
                "value": gex_val,
                "source": "pack",
                "epistemic": "PROBABLE",
            }
        )
    elif pc is not None:
        signals.append(
            {
                "kind": "put_call",
                "label": f"P/C ~{pc:.2f}",
                "value": pc,
                "source": "pack",
                "epistemic": "PROBABLE",
            }
        )

    chase = p.get("chase") if isinstance(p.get("chase"), dict) else {}
    if not chase and isinstance(p.get("chase_guard"), dict):
        chase = p["chase_guard"]
    flags = chase.get("flags") if isinstance(chase.get("flags"), list) else []
    ohlcv = p.get("ohlcv") if isinstance(p.get("ohlcv"), dict) else {}
    chg = _f(chase.get("change_pct"))
    if chg is None:
        chg = _f(ohlcv.get("change_pct"))
    if flags:
        signals.append(
            {
                "kind": "chase",
                "label": "chase flags: " + ",".join(str(f) for f in flags[:4]),
                "value": flags,
                "source": "pack",
                "epistemic": "PROBABLE",
            }
        )
    elif chg is not None and abs(chg) >= 5:
        signals.append(
            {
                "kind": "extension",
                "label": f"day move {chg:+.1f}%",
                "value": chg,
                "source": "pack",
                "epistemic": "VERIFIED" if isinstance(p.get("ohlcv"), dict) else "PROBABLE",
            }
        )

    # RSI extension from technicals when nothing else
    tech = p.get("technicals") if isinstance(p.get("technicals"), dict) else {}
    rsi = _f(tech.get("rsi") or tech.get("RSI"))
    if rsi is not None and (rsi >= 70 or rsi <= 30) and not any(
        s.get("kind") in ("chase", "extension") for s in signals
    ):
        signals.append(
            {
                "kind": "rsi_stress",
                "label": f"RSI {rsi:.0f}",
                "value": rsi,
                "source": "pack",
                "epistemic": "PROBABLE",
            }
        )

    # Last / next earnings (always surface when pack carries them)
    earn = p.get("earnings") if isinstance(p.get("earnings"), dict) else {}
    earn_lean: dict[str, Any] = {}
    if earn:
        try:
            from src.analysis.earnings_pack import earnings_lean_for_consensus

            earn_lean = earnings_lean_for_consensus(earn)
        except Exception:
            earn_lean = {}
        for lab in earn_lean.get("labels") or []:
            signals.append(
                {
                    "kind": "earnings",
                    "label": str(lab),
                    "value": lab,
                    "source": "earnings_pack",
                    "epistemic": "PROBABLE",
                }
            )

    line_parts = [str(s.get("label") or "") for s in signals if s.get("label")]
    # Prefer one earnings label in the first three slots when present
    quant_line = " · ".join(line_parts[:4]) if line_parts else ""

    tech_cons = str(tech.get("consensus") or tech.get("signal") or tech.get("trend") or "").lower()
    consensus = _blend_consensus(tech_cons, earn_lean)

    return {
        "quant_signals": signals,
        "quant_line": quant_line,
        "has_signal": bool(signals),
        "source": "compute_from_pack",
        "earnings_lean": earn_lean or None,
        "consensus": consensus,
    }


def _blend_consensus(tech_cons: str, earn_lean: dict[str, Any] | None) -> dict[str, Any]:
    """Blend TA consensus string with earnings lean into one stock consensus."""
    el = earn_lean if isinstance(earn_lean, dict) else {}
    e_lean = str(el.get("lean") or "neutral").lower()
    drivers: list[str] = list(el.get("drivers") or [])

    t_bull = "bull" in tech_cons
    t_bear = "bear" in tech_cons
    e_bull = e_lean == "bullish"
    e_bear = e_lean == "bearish"
    e_mixed = e_lean == "mixed"

    if t_bull and not t_bear:
        tech_lean = "bullish"
    elif t_bear and not t_bull:
        tech_lean = "bearish"
    elif tech_cons:
        tech_lean = "mixed"
        drivers.append(f"TA {tech_cons}")
    else:
        tech_lean = "neutral"

    if tech_lean == e_lean and tech_lean != "neutral":
        lean = tech_lean
    elif e_mixed or (tech_lean != "neutral" and e_lean != "neutral" and tech_lean != e_lean):
        lean = "mixed"
        if tech_lean != "neutral" and e_lean != "neutral" and tech_lean != e_lean:
            drivers.append(f"TA {tech_lean} vs earnings {e_lean}")
    elif e_bull or e_bear:
        lean = e_lean
    else:
        lean = tech_lean

    return {
        "lean": lean,
        "tech": tech_lean,
        "earnings": e_lean,
        "drivers": drivers[:6],
        "epistemic": "INFERRED",
        "source": "tech+earnings",
    }
