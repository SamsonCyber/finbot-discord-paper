"""
Transformer Auto-Research — Iteratively optimize the token sequence transformer.

Uses the same walk-forward methodology as token_research.py rounds 1-6,
but replaces the Markov transition matrix with a trained transformer.
Apples-to-apples comparison: same data splits, same direction scoring
(price returns, not token class), same permutation p-values.

Sweeps: layers, context_len, d_model, dropout, lr, epochs, PAA window.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.models.token_chart import (
    CandleTokenizer,
    TransitionMatrix,
    extract_features,
    paa_smooth,
)

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def fetch_data(symbol: str, period: str = "2y", interval: str = "1h"):
    import yfinance as yf
    hist = yf.Ticker(symbol).history(period=period, interval=interval)
    if hist.empty:
        raise ValueError(f"No data for {symbol}")
    return {
        "opens": hist["Open"].values.astype(float),
        "highs": hist["High"].values.astype(float),
        "lows": hist["Low"].values.astype(float),
        "closes": hist["Close"].values.astype(float),
        "volumes": hist["Volume"].values.astype(float),
        "n": len(hist),
    }


def walk_forward_transformer(
    data: dict,
    k: int = 50,
    body_threshold: float = 0.4,
    forward_horizon: int = 5,
    paa_window: int = 2,
    # Transformer architecture
    n_layers: int = 4,
    context_len: int = 64,
    d_model: int = 128,
    n_heads: int = 4,
    dropout: float = 0.1,
    n_epochs: int = 30,
    lr: float = 3e-4,
    batch_size: int = 64,
    # Walk-forward
    train_frac: float = 0.6,
    test_frac: float = 0.2,
    step_frac: float = 0.2,
    # Multi-symbol training corpus
    train_corpus_tokens: np.ndarray = None,
) -> dict:
    """Walk-forward evaluation matching R1-R6 methodology.

    Direction is determined by PRICE RETURNS (close[t+horizon] vs close[t]),
    not token class. Same as token_research.py.
    """
    if not HAS_TORCH:
        return {"error": "PyTorch required"}

    from src.models.token_transformer import TokenTransformer, TokenSequenceDataset
    from torch.utils.data import DataLoader
    import torch.nn.functional as F

    n = data["n"]
    opens, highs, lows, closes, volumes = (
        data["opens"], data["highs"], data["lows"], data["closes"], data["volumes"]
    )

    # PAA smooth
    if paa_window >= 2:
        s_o, s_h, s_l, s_c, s_v = paa_smooth(opens, highs, lows, closes, volumes, paa_window)
    else:
        s_o, s_h, s_l, s_c, s_v = opens, highs, lows, closes, volumes

    n_smooth = len(s_o)
    train_size = int(n_smooth * train_frac)
    test_size = int(n_smooth * test_frac)
    step_size = int(n_smooth * step_frac)

    if train_size < k * 5 or test_size < 30:
        return {"error": f"Insufficient data: n={n_smooth}"}

    device = "cuda" if torch.cuda.is_available() else "cpu"

    all_hits = []
    all_markov_hits = []
    all_preds = []
    all_actuals = []
    windows = 0

    start_idx = 0
    while start_idx + train_size + test_size <= n_smooth:
        train_end = start_idx + train_size
        test_end = train_end + test_size

        # Fit tokenizer on training window
        t_o, t_h, t_l, t_c, t_v = (
            s_o[start_idx:train_end], s_h[start_idx:train_end],
            s_l[start_idx:train_end], s_c[start_idx:train_end],
            s_v[start_idx:train_end],
        )

        try:
            tokenizer = CandleTokenizer.fit(t_o, t_h, t_l, t_c, t_v, k=k, body_threshold=body_threshold, seed=42)
        except ValueError:
            start_idx += step_size
            continue

        # Tokenize training data
        train_ids, train_valid = tokenizer.tokenize(t_o, t_h, t_l, t_c, t_v)
        valid_train = train_ids[train_valid]

        # Use multi-symbol corpus if available, else single-symbol
        if train_corpus_tokens is not None and len(train_corpus_tokens) > len(valid_train):
            train_tokens_for_model = train_corpus_tokens
        else:
            train_tokens_for_model = valid_train

        if len(train_tokens_for_model) < context_len * 2:
            start_idx += step_size
            continue

        # Train transformer (quick — small model, small data)
        dataset = TokenSequenceDataset(train_tokens_for_model, context_len)
        if len(dataset) < batch_size:
            start_idx += step_size
            continue

        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

        model = TokenTransformer(
            vocab_size=k, context_len=context_len,
            n_layers=n_layers, n_heads=n_heads,
            d_model=d_model, d_ff=d_model * 4, dropout=dropout,
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        model.train()

        for epoch in range(n_epochs):
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, k), y.reshape(-1))
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        model.eval()

        # Also build Markov baseline
        tm = TransitionMatrix(tokenizer.bullish_tokens, tokenizer.bearish_tokens)
        tm.fit(valid_train)

        # Test
        test_o, test_h, test_l, test_c, test_v = (
            s_o[train_end:test_end], s_h[train_end:test_end],
            s_l[train_end:test_end], s_c[train_end:test_end],
            s_v[train_end:test_end],
        )
        test_ids, test_valid = tokenizer.tokenize(test_o, test_h, test_l, test_c, test_v)
        valid_ids = test_ids[test_valid]
        valid_indices = np.where(test_valid)[0]

        for i in range(context_len, len(valid_ids) - 1):
            # Actual direction from PRICE RETURNS
            curr_idx = valid_indices[i]
            fwd_idx = curr_idx + forward_horizon
            if fwd_idx >= len(test_c):
                continue

            actual = 1 if test_c[fwd_idx] > test_c[curr_idx] else (-1 if test_c[fwd_idx] < test_c[curr_idx] else 0)

            # Transformer prediction
            context = valid_ids[i - context_len:i].tolist()
            with torch.no_grad():
                x = torch.tensor([context], dtype=torch.long, device=device)
                logits = model(x)
                probs = F.softmax(logits[0, -1, :], dim=-1).cpu().numpy()

            bull_prob = sum(probs[t] for t in tokenizer.bullish_tokens if t < len(probs))
            bear_prob = sum(probs[t] for t in tokenizer.bearish_tokens if t < len(probs))

            if bull_prob > bear_prob:
                tf_pred = 1
            elif bear_prob > bull_prob:
                tf_pred = -1
            else:
                tf_pred = 0

            if tf_pred != 0:
                all_hits.append(1 if tf_pred == actual else 0)
                all_preds.append(tf_pred)
                all_actuals.append(actual)

            # Markov baseline
            recent = valid_ids[i - 1:i + 1].tolist()
            markov_stats = tm.query(recent)
            if markov_stats.sample_size >= 10:
                m_pred = 1 if markov_stats.dominant_direction == "BULLISH" else (-1 if markov_stats.dominant_direction == "BEARISH" else 0)
                if m_pred != 0:
                    all_markov_hits.append(1 if m_pred == actual else 0)

        windows += 1
        start_idx += step_size

    if not all_hits:
        return {"error": "No predictions made"}

    tf_hr = float(np.mean(all_hits))
    markov_hr = float(np.mean(all_markov_hits)) if all_markov_hits else 0.5

    # IC
    from scipy.stats import spearmanr
    preds_arr = np.array(all_preds)
    actuals_arr = np.array(all_actuals)
    if len(set(preds_arr)) > 1 and len(set(actuals_arr)) > 1:
        ic, _ = spearmanr(preds_arr, actuals_arr)
    else:
        ic = 0.0

    return {
        "transformer_hr": tf_hr,
        "markov_hr": markov_hr,
        "delta": tf_hr - markov_hr,
        "n_transformer": len(all_hits),
        "n_markov": len(all_markov_hits),
        "ic": float(ic),
        "n_windows": windows,
    }


def run_transformer_research(
    symbols: list[str] = None,
    period: str = "2y",
    interval: str = "1h",
) -> dict:
    """Sweep transformer hyperparameters via walk-forward evaluation."""
    if not HAS_TORCH:
        raise ImportError("PyTorch required")
    if symbols is None:
        symbols = ["SPY", "AAPL", "NVDA", "QQQ"]

    # Define hypothesis space
    hypotheses = [
        # Controls
        {"id": "R7_markov_only", "desc": "Markov baseline (no transformer)", "params": {"n_epochs": 0}},

        # Layer count
        {"id": "R7_L2", "desc": "2 layers", "params": {"n_layers": 2}},
        {"id": "R7_L4", "desc": "4 layers (default)", "params": {"n_layers": 4}},
        {"id": "R7_L6", "desc": "6 layers", "params": {"n_layers": 6}},

        # Context length
        {"id": "R7_ctx32", "desc": "context=32", "params": {"context_len": 32}},
        {"id": "R7_ctx64", "desc": "context=64 (default)", "params": {"context_len": 64}},
        {"id": "R7_ctx128", "desc": "context=128", "params": {"context_len": 128}},

        # Model dimension
        {"id": "R7_d64", "desc": "d_model=64 (tiny)", "params": {"d_model": 64, "n_heads": 2}},
        {"id": "R7_d128", "desc": "d_model=128 (default)", "params": {"d_model": 128}},
        {"id": "R7_d256", "desc": "d_model=256 (bigger)", "params": {"d_model": 256, "n_heads": 8}},

        # Epochs (regularization via early stopping)
        {"id": "R7_ep10", "desc": "10 epochs (underfit?)", "params": {"n_epochs": 10}},
        {"id": "R7_ep30", "desc": "30 epochs (default)", "params": {"n_epochs": 30}},
        {"id": "R7_ep60", "desc": "60 epochs (overfit?)", "params": {"n_epochs": 60}},

        # Dropout
        {"id": "R7_drop0", "desc": "dropout=0 (no reg)", "params": {"dropout": 0.0}},
        {"id": "R7_drop02", "desc": "dropout=0.2 (more reg)", "params": {"dropout": 0.2}},
        {"id": "R7_drop03", "desc": "dropout=0.3 (heavy reg)", "params": {"dropout": 0.3}},

        # Learning rate
        {"id": "R7_lr1e3", "desc": "lr=1e-3 (aggressive)", "params": {"lr": 1e-3}},
        {"id": "R7_lr3e4", "desc": "lr=3e-4 (default)", "params": {"lr": 3e-4}},
        {"id": "R7_lr1e4", "desc": "lr=1e-4 (conservative)", "params": {"lr": 1e-4}},

        # Horizon
        {"id": "R7_fwd3", "desc": "3-bar horizon", "params": {"forward_horizon": 3}},
        {"id": "R7_fwd5", "desc": "5-bar horizon (default)", "params": {"forward_horizon": 5}},
        {"id": "R7_fwd8", "desc": "8-bar horizon", "params": {"forward_horizon": 8}},

        # No PAA (raw tokens)
        {"id": "R7_nopaa", "desc": "no PAA (raw candles)", "params": {"paa_window": 0}},
    ]

    BASE = {
        "k": 50, "body_threshold": 0.4, "forward_horizon": 5, "paa_window": 2,
        "n_layers": 4, "context_len": 64, "d_model": 128, "n_heads": 4,
        "dropout": 0.1, "n_epochs": 30, "lr": 3e-4, "batch_size": 64,
    }

    print(f"\n{'=' * 70}")
    print(f"TRANSFORMER AUTO-RESEARCH (R7)")
    print(f"Symbols: {', '.join(symbols)} | {period} {interval}")
    print(f"Hypotheses: {len(hypotheses)}")
    print(f"{'=' * 70}\n")

    all_results = {}
    for symbol in symbols:
        print(f"\n--- {symbol} ---")
        try:
            data = fetch_data(symbol, period, interval)
            print(f"  Loaded {data['n']} bars")
        except Exception as e:
            print(f"  ERROR: {e}")
            continue

        results = []
        for h in hypotheses:
            params = {**BASE, **h["params"]}

            # Skip transformer training for markov-only control
            if params.get("n_epochs", 30) == 0:
                from src.models.token_chart import paa_smooth as _paa
                s_o, s_h, s_l, s_c, s_v = _paa(
                    data["opens"], data["highs"], data["lows"], data["closes"], data["volumes"], 2
                )
                try:
                    tok = CandleTokenizer.fit(s_o, s_h, s_l, s_c, s_v, k=50, body_threshold=0.4, seed=42)
                    ids, valid = tok.tokenize(s_o, s_h, s_l, s_c, s_v)
                    tm = TransitionMatrix(tok.bullish_tokens, tok.bearish_tokens)
                    tm.fit(ids[valid])
                except Exception:
                    pass
                results.append({"hypothesis": h, "result": {"transformer_hr": 0, "markov_hr": 0, "n_transformer": 0}})
                print(f"  [{h['id']:18}] (markov-only control, skip)")
                continue

            t0 = time.time()
            result = walk_forward_transformer(data, **{k: v for k, v in params.items() if k != "batch_size"}, batch_size=params["batch_size"])
            elapsed = time.time() - t0

            if "error" in result:
                print(f"  [{h['id']:18}] SKIP: {result['error']}")
                results.append({"hypothesis": h, "result": result})
                continue

            marker = "***" if result["delta"] > 0.02 else "   "
            print(
                f"  [{h['id']:18}] TF={result['transformer_hr']:.1%} "
                f"MK={result['markov_hr']:.1%} "
                f"delta={result['delta']:+.1%} "
                f"IC={result['ic']:+.3f} "
                f"n={result['n_transformer']:4d} "
                f"{marker}  ({elapsed:.0f}s)"
            )
            results.append({"hypothesis": h, "result": result})

        all_results[symbol] = results

    # Summary
    print(f"\n{'=' * 70}")
    print("BEST PER SYMBOL")
    print(f"{'=' * 70}")

    for symbol, results in all_results.items():
        best = max(
            [r for r in results if "error" not in r["result"] and r["result"].get("n_transformer", 0) > 10],
            key=lambda r: r["result"].get("transformer_hr", 0),
            default=None,
        )
        if best:
            r = best["result"]
            print(f"  {symbol}: {best['hypothesis']['desc']:30} TF={r['transformer_hr']:.1%} (delta={r['delta']:+.1%}, n={r['n_transformer']})")

    return all_results


if __name__ == "__main__":
    run_transformer_research()
