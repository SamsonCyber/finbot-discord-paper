"""
R9: Continuous-embedding transformer — bypass tokenization bottleneck.

Instead of discretizing candles into ~50 K-Means tokens (destroying within-cluster
variance), feed raw OHLCV feature vectors directly into the transformer. The model
learns its own representation from continuous features.

Architecture:
    - Input: 7D feature vector per bar (body_ratio, upper_wick, lower_wick,
      atr_norm_range, log_rel_volume, gap_ratio, close_position)
    - Linear projection to d_model (replaces nn.Embedding)
    - Same GPT-style decoder with causal attention
    - Multi-horizon direction heads (1, 3, 5, 8 bar)

Benchmark against:
    - R8 token ensemble (55.4% best)
    - R7 single token transformer (58.1% best)
    - Markov baseline (~50% walk-forward)
"""

import logging
import os

log = logging.getLogger(__name__)

# Audit HIGH #5: flag accidental prod import of heavy research modules.
if __name__ != "__main__" and os.environ.get("FINBOT_RESEARCH", "0") != "1":
    log.warning(
        "Backtesting research module loaded without FINBOT_RESEARCH=1 (%s). "
        "Prefer a separate process for research runs.",
        __name__,
    )


from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from src.models.token_chart import (
    CandleTokenizer, TransitionMatrix, extract_features, extract_features_extended,
    paa_smooth,
)
from src.models.token_transformer import TransformerBlock


# ── Model ──────────────────────────────────────────────────────────

class ContinuousTransformer(nn.Module):
    """Transformer that operates on continuous feature vectors, not discrete tokens.

    The key difference: instead of nn.Embedding(vocab_size, d_model), we use
    nn.Linear(n_features, d_model). This preserves the full continuous information
    in each candle instead of quantizing it into one of 50 buckets.
    """

    def __init__(
        self,
        n_features: int = 7,
        context_len: int = 64,
        n_layers: int = 4,
        n_heads: int = 4,
        d_model: int = 128,
        d_ff: int = 512,
        dropout: float = 0.1,
        horizons: tuple = (1, 3, 5, 8),
    ):
        super().__init__()
        self.n_features = n_features
        self.context_len = context_len
        self.d_model = d_model
        self.horizons = horizons

        # Continuous input projection (replaces token embedding)
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_emb = nn.Embedding(context_len, d_model)
        self.drop = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        self.ln_f = nn.LayerNorm(d_model)

        # Per-horizon direction heads (3-class: bear/neutral/bull)
        self.horizon_heads = nn.ModuleDict({
            f"h{h}": nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 3),
            )
            for h in horizons
        })

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor):
        """x: (B, T, n_features) -> horizon_logits dict"""
        B, T, _ = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)

        h = self.input_proj(x) + self.pos_emb(pos)
        h = self.drop(h)

        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        for layer in self.layers:
            h = layer(h, mask)
        h = self.ln_f(h)

        # Direction predictions from last position
        horizon_logits = {
            name: head(h[:, -1, :]) for name, head in self.horizon_heads.items()
        }

        return horizon_logits

    def param_count(self):
        return sum(p.numel() for p in self.parameters())


# ── Dataset ────────────────────────────────────────────────────────

class ContinuousDataset(Dataset):
    """Dataset of continuous feature windows with direction labels."""

    def __init__(
        self,
        features: np.ndarray,   # (n, n_features)
        closes: np.ndarray,     # (n,) raw close prices for direction labels
        context_len: int = 64,
        horizons: tuple = (1, 3, 5, 8),
    ):
        # Drop NaN rows from warmup
        valid_mask = ~np.any(np.isnan(features), axis=1)
        valid_indices = np.where(valid_mask)[0]

        self.features = torch.tensor(features[valid_mask], dtype=torch.float32)
        self.closes = closes  # keep full array for price-based labels
        self.valid_indices = valid_indices  # map back to original indices
        self.context_len = context_len
        self.horizons = horizons
        self.max_horizon = max(horizons)

    def __len__(self):
        return max(0, len(self.features) - self.context_len - self.max_horizon)

    def __getitem__(self, idx):
        x = self.features[idx:idx + self.context_len]

        # Direction labels from actual price returns
        curr_orig_idx = self.valid_indices[idx + self.context_len - 1]
        labels = {}
        for h in self.horizons:
            fwd_idx = curr_orig_idx + h
            if fwd_idx >= len(self.closes):
                labels[f"h{h}"] = torch.tensor(1, dtype=torch.long)  # neutral
                continue
            ret = self.closes[fwd_idx] - self.closes[curr_orig_idx]
            if ret > 0:
                labels[f"h{h}"] = torch.tensor(2, dtype=torch.long)  # bull
            elif ret < 0:
                labels[f"h{h}"] = torch.tensor(0, dtype=torch.long)  # bear
            else:
                labels[f"h{h}"] = torch.tensor(1, dtype=torch.long)  # neutral

        return x, labels


# ── Training ───────────────────────────────────────────────────────

def train_continuous(
    features: np.ndarray,
    closes: np.ndarray,
    n_features: int = 7,
    context_len: int = 64,
    n_epochs: int = 40,
    lr: float = 3e-4,
    dropout: float = 0.1,
    n_layers: int = 4,
    d_model: int = 128,
    batch_size: int = 64,
    device: str = "auto",
    horizons: tuple = (1, 3, 5, 8),
) -> ContinuousTransformer:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = ContinuousDataset(features, closes, context_len, horizons)
    if len(dataset) < batch_size:
        raise ValueError(f"Too few samples: {len(dataset)}")

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    model = ContinuousTransformer(
        n_features=n_features, context_len=context_len,
        n_layers=n_layers, d_model=d_model, d_ff=d_model * 4,
        dropout=dropout, horizons=horizons,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    model.train()
    for epoch in range(n_epochs):
        total_loss = 0
        n_b = 0
        for x, h_labels in loader:
            x = x.to(device)
            horizon_logits = model(x)

            loss = torch.tensor(0.0, device=device)
            for hname, hlogits in horizon_logits.items():
                hlabel = h_labels[hname].to(device)
                loss = loss + F.cross_entropy(hlogits, hlabel)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            n_b += 1

        scheduler.step()

    model.eval()
    return model


def train_continuous_ensemble(
    features: np.ndarray,
    closes: np.ndarray,
    n_models: int = 5,
    **kwargs,
) -> list:
    models = []
    for i in range(n_models):
        torch.manual_seed(42 + i * 7)
        np.random.seed(42 + i * 7)
        model = train_continuous(features, closes, **kwargs)
        models.append(model)
        log.info(f"  Model {i+1}/{n_models} trained")
    return models


# ── Prediction ─────────────────────────────────────────────────────

def continuous_predict(models: list, feature_window: np.ndarray, horizon: str, device: str = "cuda") -> dict:
    """Ensemble prediction from continuous feature window."""
    all_probs = []

    x = torch.tensor(feature_window, dtype=torch.float32).unsqueeze(0).to(device)

    for model in models:
        with torch.no_grad():
            horizon_logits = model(x)
            if horizon in horizon_logits:
                probs = F.softmax(horizon_logits[horizon], dim=-1).cpu().numpy()[0]
                all_probs.append(probs)

    if not all_probs:
        return {"direction": "NEUTRAL", "confidence": 0.0}

    avg_probs = np.mean(all_probs, axis=0)
    pred_class = int(np.argmax(avg_probs))
    direction = {0: "BEARISH", 1: "NEUTRAL", 2: "BULLISH"}[pred_class]

    return {
        "direction": direction,
        "confidence": float(avg_probs[pred_class] - 0.333),
        "probs": avg_probs.tolist(),
    }


# ── Walk-Forward Benchmark ─────────────────────────────────────────

def run_benchmark(
    symbols: list[str] = None,
    period: str = "2y",
    interval: str = "1h",
    n_ensemble: int = 5,
    paa_window: int = 2,
    horizons: tuple = (1, 3, 5, 8),
    n_epochs: int = 40,
    dropout: float = 0.1,
    n_layers: int = 4,
    d_model: int = 128,
    context_len: int = 64,
    train_frac: float = 0.7,
) -> dict:
    """R9 benchmark: continuous transformer vs token transformer vs Markov."""
    if symbols is None:
        symbols = ["SPY", "QQQ", "NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META"]

    import yfinance as yf

    log.info(f"\n{'=' * 80}")
    log.info(f"R9: CONTINUOUS TRANSFORMER BENCHMARK")
    log.info(f"Symbols: {', '.join(symbols)} | {period} {interval}")
    log.info(f"Ensemble: {n_ensemble} models | Horizons: {horizons}")
    log.info(f"Architecture: {n_layers}L x {d_model}d, ctx={context_len}, drop={dropout}")
    log.info(f"{'=' * 80}\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── Fetch data ────────────────────────────────────────────────
    all_data = {}
    for sym in symbols:
        try:
            hist = yf.Ticker(sym).history(period=period, interval=interval)
            if not hist.empty and len(hist) > 100:
                all_data[sym] = {
                    "opens": hist["Open"].values.astype(float),
                    "highs": hist["High"].values.astype(float),
                    "lows": hist["Low"].values.astype(float),
                    "closes": hist["Close"].values.astype(float),
                    "volumes": hist["Volume"].values.astype(float),
                    "n": len(hist),
                }
                log.info(f"  {sym}: {len(hist)} bars")
        except Exception as e:
            log.warning(f"  {sym}: SKIP ({e})")

    # ── PAA smooth ────────────────────────────────────────────────
    if paa_window >= 2:
        for sym, d in all_data.items():
            d["opens"], d["highs"], d["lows"], d["closes"], d["volumes"] = paa_smooth(
                d["opens"], d["highs"], d["lows"], d["closes"], d["volumes"], paa_window
            )
            d["n"] = len(d["opens"])

    # ── Extract features per symbol ───────────────────────────────
    for sym, d in all_data.items():
        d["features"] = extract_features_extended(
            d["opens"], d["highs"], d["lows"], d["closes"], d["volumes"]
        )

    # ── Normalize features (fit on train only) ────────────────────
    # Collect training features for standardization
    train_feats_list = []
    for sym, d in all_data.items():
        split = int(d["n"] * train_frac)
        f = d["features"][:split]
        valid = ~np.any(np.isnan(f), axis=1)
        train_feats_list.append(f[valid])

    all_train_feats = np.concatenate(train_feats_list)
    feat_mean = np.mean(all_train_feats, axis=0)
    feat_std = np.std(all_train_feats, axis=0) + 1e-8

    # Apply normalization to all data
    for sym, d in all_data.items():
        d["features_norm"] = (d["features"] - feat_mean) / feat_std

    # ── Also fit tokenizer for Markov baseline ────────────────────
    train_arrays = {k: [] for k in ["opens", "highs", "lows", "closes", "volumes"]}
    for sym, d in all_data.items():
        split = int(d["n"] * train_frac)
        for k in train_arrays:
            train_arrays[k].append(d[k][:split])

    tokenizer = CandleTokenizer.fit(
        np.concatenate(train_arrays["opens"]),
        np.concatenate(train_arrays["highs"]),
        np.concatenate(train_arrays["lows"]),
        np.concatenate(train_arrays["closes"]),
        np.concatenate(train_arrays["volumes"]),
        k=50, body_threshold=0.4,
    )

    # ── Train continuous ensemble on combined data ─────────────────
    combined_feats = []
    combined_closes = []
    for sym, d in all_data.items():
        split = int(d["n"] * train_frac)
        combined_feats.append(d["features_norm"][:split])
        combined_closes.append(d["closes"][:split])

    cat_feats = np.concatenate(combined_feats)
    cat_closes = np.concatenate(combined_closes)

    n_valid = int(np.sum(~np.any(np.isnan(cat_feats), axis=1)))
    log.info(f"\nTraining data: {n_valid} valid bars from {len(all_data)} symbols (7D features)")

    log.info(f"Training {n_ensemble}-model continuous ensemble...")
    t0 = time.time()
    cont_models = train_continuous_ensemble(
        cat_feats, cat_closes, n_models=n_ensemble,
        n_features=7, context_len=context_len, n_epochs=n_epochs,
        dropout=dropout, n_layers=n_layers, d_model=d_model,
        device=device, horizons=horizons,
    )
    cont_time = time.time() - t0
    log.info(f"Continuous ensemble trained in {cont_time:.0f}s ({cont_time/n_ensemble:.0f}s per model)")
    log.info(f"Params per model: {cont_models[0].param_count():,}")

    # ── Train token ensemble for head-to-head comparison ──────────
    from src.backtesting.transformer_ceiling import train_ensemble as train_token_ensemble

    all_train_tokens = []
    for sym, d in all_data.items():
        split = int(d["n"] * train_frac)
        ids, valid = tokenizer.tokenize(d["opens"][:split], d["highs"][:split],
                                         d["lows"][:split], d["closes"][:split],
                                         d["volumes"][:split])
        valid_ids = ids[valid]
        if len(valid_ids) > context_len:
            all_train_tokens.append(valid_ids)

    combined_tokens = np.concatenate(all_train_tokens)
    log.info(f"\nTraining {n_ensemble}-model token ensemble ({len(combined_tokens)} tokens)...")
    t0 = time.time()
    tok_models = train_token_ensemble(
        combined_tokens, tokenizer.bullish_tokens, tokenizer.bearish_tokens,
        n_models=n_ensemble, vocab_size=50, context_len=context_len,
        n_epochs=n_epochs, dropout=0.0, n_layers=n_layers,
        d_model=d_model, device=device, horizons=horizons,
    )
    tok_time = time.time() - t0
    log.info(f"Token ensemble trained in {tok_time:.0f}s ({tok_time/n_ensemble:.0f}s per model)")

    # ── Markov baseline ───────────────────────────────────────────
    tm = TransitionMatrix(tokenizer.bullish_tokens, tokenizer.bearish_tokens)
    tm.fit(combined_tokens)

    # ── Walk-forward evaluation ───────────────────────────────────
    log.info(f"\n{'=' * 80}")
    log.info("WALK-FORWARD RESULTS: CONTINUOUS vs TOKEN vs MARKOV")
    log.info(f"{'=' * 80}")

    results = {}
    for sym in symbols:
        if sym not in all_data:
            continue

        d = all_data[sym]
        split = int(d["n"] * train_frac)
        feats_norm = d["features_norm"]
        closes = d["closes"]

        # Token IDs for token-based models
        ids, valid = tokenizer.tokenize(d["opens"], d["highs"], d["lows"], d["closes"], d["volumes"])
        valid_ids = ids[valid]
        valid_indices = np.where(valid)[0]
        tok_split = int(len(valid_ids) * train_frac)
        test_ids = valid_ids[tok_split:]
        test_tok_indices = valid_indices[tok_split:]

        # Continuous: find valid test windows
        valid_feat_mask = ~np.any(np.isnan(feats_norm), axis=1)
        valid_feat_indices = np.where(valid_feat_mask)[0]
        # Only test on bars after the train split
        test_feat_indices = valid_feat_indices[valid_feat_indices >= split]

        sym_results = {}

        for horizon in horizons:
            h_key = f"h{horizon}"
            cont_hits = []
            tok_hits = []
            markov_hits = []

            # ── Continuous eval ───────────────────────────────────
            for i, orig_idx in enumerate(test_feat_indices):
                if orig_idx + horizon >= len(closes):
                    continue

                # Build context window from valid features before this point
                preceding = valid_feat_indices[valid_feat_indices <= orig_idx]
                if len(preceding) < context_len:
                    continue

                window_indices = preceding[-context_len:]
                window = feats_norm[window_indices]

                if np.any(np.isnan(window)):
                    continue

                actual_return = closes[orig_idx + horizon] - closes[orig_idx]
                actual = 1 if actual_return > 0 else (-1 if actual_return < 0 else 0)

                pred = continuous_predict(cont_models, window, h_key, device)
                if pred["direction"] == "BULLISH":
                    p = 1
                elif pred["direction"] == "BEARISH":
                    p = -1
                else:
                    p = 0

                if p != 0:
                    cont_hits.append(1 if p == actual else 0)

            # ── Token eval + Markov ───────────────────────────────
            from src.backtesting.transformer_ceiling import ensemble_predict

            for i in range(context_len, len(test_ids) - horizon):
                curr_abs = test_tok_indices[i]
                fwd_abs = curr_abs + horizon
                if fwd_abs >= len(closes):
                    continue

                actual_return = closes[fwd_abs] - closes[curr_abs]
                actual = 1 if actual_return > 0 else (-1 if actual_return < 0 else 0)

                context = test_ids[i - context_len:i].tolist()

                # Token ensemble
                ens = ensemble_predict(tok_models, context, h_key, device)
                if ens["direction"] == "BULLISH":
                    tp = 1
                elif ens["direction"] == "BEARISH":
                    tp = -1
                else:
                    tp = 0
                if tp != 0:
                    tok_hits.append(1 if tp == actual else 0)

                # Markov
                recent = test_ids[i - 1:i + 1].tolist()
                mk = tm.query(recent)
                mk_pred = 1 if mk.dominant_direction == "BULLISH" else (-1 if mk.dominant_direction == "BEARISH" else 0)
                if mk_pred != 0 and mk.sample_size >= 10:
                    markov_hits.append(1 if mk_pred == actual else 0)

            cont_hr = float(np.mean(cont_hits)) if cont_hits else 0
            tok_hr = float(np.mean(tok_hits)) if tok_hits else 0
            mk_hr = float(np.mean(markov_hits)) if markov_hits else 0

            sym_results[horizon] = {
                "continuous_hr": cont_hr,
                "token_hr": tok_hr,
                "markov_hr": mk_hr,
                "n_continuous": len(cont_hits),
                "n_token": len(tok_hits),
                "n_markov": len(markov_hits),
            }

        results[sym] = sym_results

        # Print per-symbol
        log.info(f"\n  {sym}:")
        log.info(f"    {'Horizon':>8} | {'Continuous':>11} | {'Token Ens':>10} | {'Markov':>8} | {'Cont-Tok':>9} | {'Cont-MK':>8} | {'n_c':>5} {'n_t':>5}")
        log.info(f"    {'-' * 80}")
        for h in horizons:
            r = sym_results[h]
            delta_tok = r["continuous_hr"] - r["token_hr"]
            delta_mk = r["continuous_hr"] - r["markov_hr"]
            marker = "***" if delta_tok > 0.02 else ""
            log.info(
                f"    {h:>5}-bar | {r['continuous_hr']:>10.1%} | {r['token_hr']:>9.1%} | "
                f"{r['markov_hr']:>7.1%} | {delta_tok:>+8.1%} | {delta_mk:>+7.1%} | "
                f"{r['n_continuous']:>5} {r['n_token']:>5} {marker}"
            )

    # ── Cross-symbol summary ──────────────────────────────────────
    log.info(f"\n{'=' * 80}")
    log.info("CROSS-SYMBOL SUMMARY")
    log.info(f"{'=' * 80}")

    for h in horizons:
        syms_with_h = [s for s in results if h in results[s]]
        if not syms_with_h:
            continue

        cont_avg = np.mean([results[s][h]["continuous_hr"] for s in syms_with_h])
        tok_avg = np.mean([results[s][h]["token_hr"] for s in syms_with_h])
        mk_avg = np.mean([results[s][h]["markov_hr"] for s in syms_with_h])

        best_cont_sym = max(syms_with_h, key=lambda s: results[s][h]["continuous_hr"])
        best_cont = results[best_cont_sym][h]["continuous_hr"]

        log.info(f"  {h}-bar avg: Continuous={cont_avg:.1%}  Token={tok_avg:.1%}  Markov={mk_avg:.1%}  | Best: {best_cont_sym} {best_cont:.1%}")

    # Overall best across all methods
    log.info(f"\n  {'Method':<14} | {'Best HR':>8} | {'Symbol':>6} | {'Horizon':>8}")
    log.info(f"  {'-' * 50}")
    for method, key in [("Continuous", "continuous_hr"), ("Token Ens", "token_hr"), ("Markov", "markov_hr")]:
        best_hr = 0
        best_cfg = ""
        for sym in results:
            for h in horizons:
                r = results[sym][h]
                n_key = f"n_{'continuous' if 'continuous' in key else 'token' if 'token' in key else 'markov'}"
                if r[key] > best_hr and r[n_key] > 50:
                    best_hr = r[key]
                    best_cfg = f"{sym:>6} | {h:>5}-bar"
        log.info(f"  {method:<14} | {best_hr:>7.1%} | {best_cfg}")

    log.info(f"\n{'=' * 80}")
    log.info(f"Train time: Continuous={cont_time:.0f}s  Token={tok_time:.0f}s")
    log.info(f"{'=' * 80}")

    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run_benchmark()
