"""
R10 Extensions — Six parallel research tracks run overnight.

Track 1: Selective Prediction (confidence filtering)
Track 2: Profit-Weighted Loss
Track 3: Multi-Resolution Context (daily + hourly)
Track 4: Cross-Asset Attention
Track 5: Integration (separate file — signal_transformer.py)
Track 6: Attention Forensics

Each track is self-contained with its own train/eval loop.
Master runner at bottom sequences them with checkpointing.
"""

from __future__ import annotations

import sys
import time
import json
import logging
import os
from pathlib import Path
from datetime import datetime

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from src.models.token_chart import paa_smooth, extract_features_extended
from src.models.token_transformer import TransformerBlock

log = logging.getLogger("r10x")

# Audit HIGH #5: flag accidental prod import of heavy research modules.
if __name__ != "__main__" and os.environ.get("FINBOT_RESEARCH", "0") != "1":
    log.warning(
        "Backtesting research module loaded without FINBOT_RESEARCH=1 (%s). "
        "Prefer a separate process for research runs.",
        __name__,
    )


RESULTS_DIR = ROOT / "data" / "research" / "extensions"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ══════════════════════════════════════════════════════════════════
# SHARED UTILITIES
# ══════════════════════════════════════════════════════════════════

def fetch_data(symbols, period="2y", interval="1h", paa_window=2):
    import yfinance as yf
    data = {}
    for sym in symbols:
        try:
            hist = yf.Ticker(sym).history(period=period, interval=interval)
            if hist.empty or len(hist) < 100:
                continue
            d = {k: hist[col].values.astype(float)
                 for k, col in [("opens", "Open"), ("highs", "High"),
                                ("lows", "Low"), ("closes", "Close"),
                                ("volumes", "Volume")]}
            d["n"] = len(hist)
            if paa_window >= 2:
                d["opens"], d["highs"], d["lows"], d["closes"], d["volumes"] = paa_smooth(
                    d["opens"], d["highs"], d["lows"], d["closes"], d["volumes"], paa_window)
                d["n"] = len(d["opens"])
            d["features"] = extract_features_extended(
                d["opens"], d["highs"], d["lows"], d["closes"], d["volumes"])
            data[sym] = d
        except Exception as e:
            log.warning(f"  {sym}: SKIP ({e})")
    return data


def prepare_features(data, train_frac=0.7):
    """Prepare normalized train/test splits for one symbol."""
    feats = data["features"]
    valid_mask = ~np.any(np.isnan(feats), axis=1)
    valid_idx = np.where(valid_mask)[0]
    valid_feats = feats[valid_mask]

    split = int(len(valid_feats) * train_frac)
    train_f, test_f = valid_feats[:split], valid_feats[split:]
    train_vi, test_vi = valid_idx[:split], valid_idx[split:]

    mu, std = np.mean(train_f, axis=0), np.std(train_f, axis=0) + 1e-8
    train_f = (train_f - mu) / std
    test_f = (test_f - mu) / std

    return train_f, test_f, train_vi, test_vi, mu, std


class DirectionDataset(Dataset):
    def __init__(self, features, closes, valid_indices, context_len=64, horizon=5):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.closes = closes
        self.valid_indices = valid_indices
        self.context_len = context_len
        self.horizon = horizon

    def __len__(self):
        return max(0, len(self.features) - self.context_len - self.horizon)

    def __getitem__(self, idx):
        x = self.features[idx:idx + self.context_len]
        orig_idx = self.valid_indices[idx + self.context_len - 1]
        fwd_idx = orig_idx + self.horizon
        if fwd_idx >= len(self.closes):
            label = 1
            ret = 0.0
        else:
            ret = self.closes[fwd_idx] - self.closes[orig_idx]
            label = 2 if ret > 0 else (0 if ret < 0 else 1)
        return x, torch.tensor(label, dtype=torch.long), torch.tensor(ret, dtype=torch.float32)


class BaseTransformer(nn.Module):
    def __init__(self, n_features=7, context_len=64, n_layers=4, n_heads=4,
                 d_model=128, d_ff=512, dropout=0.1):
        super().__init__()
        self.context_len = context_len
        self.d_model = d_model
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_emb = nn.Embedding(context_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 3))
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.02)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0, 0.02)

    def forward(self, x, return_attention=False):
        B, T, _ = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.input_proj(x) + self.pos_emb(pos)
        h = self.drop(h)
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()

        attentions = []
        for layer in self.layers:
            if return_attention:
                h, attn = layer(h, mask, return_attention=True)
                attentions.append(attn)
            else:
                h = layer(h, mask)

        h = self.ln_f(h)
        logits = self.head(h[:, -1, :])

        if return_attention:
            return logits, attentions
        return logits


def train_base_model(train_f, closes, train_vi, horizon=5, n_epochs=30, device=DEVICE):
    dataset = DirectionDataset(train_f, closes, train_vi, 64, horizon)
    if len(dataset) < 64:
        return None
    loader = DataLoader(dataset, batch_size=64, shuffle=True, drop_last=True)

    model = BaseTransformer(n_features=train_f.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

    model.train()
    for ep in range(n_epochs):
        for x, labels, _ in loader:
            x, labels = x.to(device), labels.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    return model


# ══════════════════════════════════════════════════════════════════
# TRACK 1: SELECTIVE PREDICTION
# ══════════════════════════════════════════════════════════════════

def track1_selective_prediction(data, symbols, horizons=(1, 3, 5, 8)):
    """Test confidence thresholds: only predict when model is sure."""
    log.info(f"\n{'=' * 80}")
    log.info("TRACK 1: SELECTIVE PREDICTION (confidence filtering)")
    log.info(f"{'=' * 80}")

    thresholds = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40]
    results = {}

    for horizon in horizons:
        log.info(f"\n  Horizon: {horizon}-bar")
        horizon_results = {}

        for sym in symbols:
            if sym not in data:
                continue
            d = data[sym]
            train_f, test_f, train_vi, test_vi, _, _ = prepare_features(d)

            torch.manual_seed(42)
            model = train_base_model(train_f, d["closes"], train_vi, horizon)
            if model is None:
                continue

            # Evaluate at each confidence threshold
            all_preds = []
            for i in range(64, len(test_f)):
                orig_idx = test_vi[i]
                fwd_idx = orig_idx + horizon
                if fwd_idx >= len(d["closes"]):
                    continue

                actual_ret = d["closes"][fwd_idx] - d["closes"][orig_idx]
                actual = 1 if actual_ret > 0 else (-1 if actual_ret < 0 else 0)

                window = test_f[i - 64:i]
                if np.any(np.isnan(window)):
                    continue

                x = torch.tensor(window, dtype=torch.float32).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    logits = model(x)
                    probs = F.softmax(logits, dim=-1).cpu().numpy()[0]

                pred_class = int(np.argmax(probs))
                confidence = float(probs[pred_class] - 1/3)  # excess over uniform
                pred = 1 if pred_class == 2 else (-1 if pred_class == 0 else 0)

                all_preds.append({"pred": pred, "actual": actual, "conf": confidence,
                                  "ret": float(actual_ret)})

            sym_results = {}
            for thresh in thresholds:
                filtered = [p for p in all_preds if p["conf"] >= thresh and p["pred"] != 0]
                if len(filtered) < 10:
                    sym_results[thresh] = {"hr": 0, "n": 0, "coverage": 0}
                    continue
                hits = [1 if p["pred"] == p["actual"] else 0 for p in filtered]
                avg_abs_ret = np.mean([abs(p["ret"]) for p in filtered])
                sym_results[thresh] = {
                    "hr": float(np.mean(hits)),
                    "n": len(filtered),
                    "coverage": len(filtered) / len(all_preds),
                    "avg_return": float(avg_abs_ret),
                }

            horizon_results[sym] = sym_results

        # Print summary table
        log.info(f"    {'Threshold':>10} | {'Avg HR':>8} | {'Avg Coverage':>12} | {'Best Sym':>10}")
        log.info(f"    {'-' * 55}")
        for thresh in thresholds:
            hrs = [horizon_results[s][thresh]["hr"] for s in horizon_results
                   if horizon_results[s][thresh]["n"] > 10]
            covs = [horizon_results[s][thresh]["coverage"] for s in horizon_results
                    if horizon_results[s][thresh]["n"] > 10]
            if hrs:
                best_sym = max(horizon_results.keys(),
                               key=lambda s: horizon_results[s][thresh]["hr"]
                               if horizon_results[s][thresh]["n"] > 10 else 0)
                best_hr = horizon_results[best_sym][thresh]["hr"]
                log.info(f"    {thresh:>10.2f} | {np.mean(hrs):>7.1%} | {np.mean(covs):>11.1%} | {best_sym}={best_hr:.1%}")

        results[horizon] = horizon_results

    return results


# ══════════════════════════════════════════════════════════════════
# TRACK 2: PROFIT-WEIGHTED LOSS
# ══════════════════════════════════════════════════════════════════

def track2_profit_weighted(data, symbols, horizons=(1, 3, 5, 8)):
    """Train with loss weighted by return magnitude."""
    log.info(f"\n{'=' * 80}")
    log.info("TRACK 2: PROFIT-WEIGHTED LOSS")
    log.info(f"{'=' * 80}")

    results = {}

    for horizon in horizons:
        log.info(f"\n  Horizon: {horizon}-bar")
        standard_hrs = {}
        weighted_hrs = {}

        for sym in symbols:
            if sym not in data:
                continue
            d = data[sym]
            train_f, test_f, train_vi, test_vi, _, _ = prepare_features(d)
            n_feat = train_f.shape[1]

            # Standard CE training (baseline)
            torch.manual_seed(42)
            std_model = train_base_model(train_f, d["closes"], train_vi, horizon)

            # Profit-weighted training
            torch.manual_seed(42)
            dataset = DirectionDataset(train_f, d["closes"], train_vi, 64, horizon)
            if len(dataset) < 64:
                continue
            loader = DataLoader(dataset, batch_size=64, shuffle=True, drop_last=True)

            pw_model = BaseTransformer(n_features=n_feat).to(DEVICE)
            opt = torch.optim.AdamW(pw_model.parameters(), lr=3e-4, weight_decay=0.01)

            pw_model.train()
            for ep in range(30):
                for x, labels, returns in loader:
                    x, labels, returns = x.to(DEVICE), labels.to(DEVICE), returns.to(DEVICE)
                    logits = pw_model(x)

                    # Weight each sample by abs(return), normalized
                    weights = torch.abs(returns)
                    weights = weights / (weights.mean() + 1e-8)
                    weights = torch.clamp(weights, 0.1, 10.0)

                    ce = F.cross_entropy(logits, labels, reduction='none')
                    loss = (ce * weights).mean()

                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(pw_model.parameters(), 1.0)
                    opt.step()
            pw_model.eval()

            # Evaluate both
            for model, dest in [(std_model, standard_hrs), (pw_model, weighted_hrs)]:
                if model is None:
                    continue
                hits = []
                for i in range(64, len(test_f)):
                    orig_idx = test_vi[i]
                    fwd_idx = orig_idx + horizon
                    if fwd_idx >= len(d["closes"]):
                        continue
                    actual = 1 if d["closes"][fwd_idx] > d["closes"][orig_idx] else -1
                    window = test_f[i - 64:i]
                    if np.any(np.isnan(window)):
                        continue
                    x = torch.tensor(window, dtype=torch.float32).unsqueeze(0).to(DEVICE)
                    with torch.no_grad():
                        logits = model(x)
                        pred = int(torch.argmax(logits, dim=-1).item())
                    p = 1 if pred == 2 else (-1 if pred == 0 else 0)
                    if p != 0:
                        hits.append(1 if p == actual else 0)
                dest[sym] = float(np.mean(hits)) if hits else 0.0

        std_avg = np.mean(list(standard_hrs.values())) if standard_hrs else 0
        pw_avg = np.mean(list(weighted_hrs.values())) if weighted_hrs else 0
        delta = pw_avg - std_avg

        log.info(f"    Standard CE avg: {std_avg:.1%}")
        log.info(f"    Profit-weighted avg: {pw_avg:.1%} ({delta:+.1%})")
        for sym in symbols:
            if sym in standard_hrs and sym in weighted_hrs:
                d = weighted_hrs[sym] - standard_hrs[sym]
                marker = "***" if d > 0.02 else ""
                log.info(f"      {sym}: std={standard_hrs[sym]:.1%} pw={weighted_hrs[sym]:.1%} ({d:+.1%}) {marker}")

        results[horizon] = {"standard": standard_hrs, "weighted": weighted_hrs, "delta": delta}

    return results


# ══════════════════════════════════════════════════════════════════
# TRACK 3: MULTI-RESOLUTION (Daily + Hourly)
# ══════════════════════════════════════════════════════════════════

class DualResolutionTransformer(nn.Module):
    """Two encoders (daily + hourly) with cross-attention."""

    def __init__(self, n_features=7, hourly_ctx=64, daily_ctx=20,
                 n_layers=3, n_heads=4, d_model=128, dropout=0.1):
        super().__init__()
        self.d_model = d_model

        # Hourly encoder
        self.hourly_proj = nn.Linear(n_features, d_model)
        self.hourly_pos = nn.Embedding(hourly_ctx, d_model)
        self.hourly_layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_model * 4, dropout) for _ in range(n_layers)])

        # Daily encoder
        self.daily_proj = nn.Linear(n_features, d_model)
        self.daily_pos = nn.Embedding(daily_ctx, d_model)
        self.daily_layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_model * 4, dropout) for _ in range(n_layers)])

        # Cross-attention: hourly attends to daily
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.cross_ln = nn.LayerNorm(d_model)

        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Linear(d_model, 3))

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.02)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0, 0.02)

    def forward(self, hourly, daily):
        B = hourly.shape[0]

        # Hourly stream
        h_pos = torch.arange(hourly.shape[1], device=hourly.device).unsqueeze(0)
        h = self.hourly_proj(hourly) + self.hourly_pos(h_pos)
        mask_h = torch.triu(torch.ones(hourly.shape[1], hourly.shape[1], device=hourly.device), diagonal=1).bool()
        for layer in self.hourly_layers:
            h = layer(h, mask_h)

        # Daily stream
        d_pos = torch.arange(daily.shape[1], device=daily.device).unsqueeze(0)
        d = self.daily_proj(daily) + self.daily_pos(d_pos)
        mask_d = torch.triu(torch.ones(daily.shape[1], daily.shape[1], device=daily.device), diagonal=1).bool()
        for layer in self.daily_layers:
            d = layer(d, mask_d)

        # Cross-attention: hourly queries, daily keys/values
        h_cross, _ = self.cross_attn(h[:, -1:, :], d, d)
        h_cross = self.cross_ln(h_cross.squeeze(1))

        # Combine
        h_last = self.ln_f(h[:, -1, :])
        combined = torch.cat([h_last, h_cross], dim=-1)
        return self.head(combined)


def track3_multi_resolution(symbols, horizons=(1, 3, 5, 8)):
    """Train dual-resolution model with daily + hourly data."""
    log.info(f"\n{'=' * 80}")
    log.info("TRACK 3: MULTI-RESOLUTION (Daily + Hourly)")
    log.info(f"{'=' * 80}")

    import yfinance as yf

    results = {}

    for horizon in horizons:
        log.info(f"\n  Horizon: {horizon}-bar")
        single_hrs = {}
        dual_hrs = {}

        for sym in symbols:
            try:
                # Fetch hourly
                hist_h = yf.Ticker(sym).history(period="2y", interval="1h")
                if hist_h.empty or len(hist_h) < 200:
                    continue

                # Fetch daily
                hist_d = yf.Ticker(sym).history(period="2y", interval="1d")
                if hist_d.empty or len(hist_d) < 100:
                    continue

                # Process hourly
                h_data = {k: hist_h[col].values.astype(float)
                          for k, col in [("opens", "Open"), ("highs", "High"),
                                         ("lows", "Low"), ("closes", "Close"),
                                         ("volumes", "Volume")]}
                h_data["opens"], h_data["highs"], h_data["lows"], h_data["closes"], h_data["volumes"] = paa_smooth(
                    h_data["opens"], h_data["highs"], h_data["lows"], h_data["closes"], h_data["volumes"], 2)

                h_feats = extract_features_extended(
                    h_data["opens"], h_data["highs"], h_data["lows"], h_data["closes"], h_data["volumes"])

                # Process daily
                d_data = {k: hist_d[col].values.astype(float)
                          for k, col in [("opens", "Open"), ("highs", "High"),
                                         ("lows", "Low"), ("closes", "Close"),
                                         ("volumes", "Volume")]}
                d_feats = extract_features_extended(
                    d_data["opens"], d_data["highs"], d_data["lows"], d_data["closes"], d_data["volumes"])

                # Map hourly bars to daily bars (by date)
                h_dates = hist_h.index[:len(h_data["closes"])]
                d_dates = hist_d.index[:len(d_data["closes"])]

                # Valid mask
                h_valid = ~np.any(np.isnan(h_feats), axis=1)
                d_valid = ~np.any(np.isnan(d_feats), axis=1)

                h_valid_idx = np.where(h_valid)[0]
                h_valid_feats = h_feats[h_valid]

                d_valid_idx = np.where(d_valid)[0]
                d_valid_feats = d_feats[d_valid]

                if len(h_valid_feats) < 200 or len(d_valid_feats) < 50:
                    continue

                # Normalize
                h_split = int(len(h_valid_feats) * 0.7)
                h_mu, h_std = np.mean(h_valid_feats[:h_split], axis=0), np.std(h_valid_feats[:h_split], axis=0) + 1e-8
                h_valid_feats = (h_valid_feats - h_mu) / h_std

                d_split = int(len(d_valid_feats) * 0.7)
                d_mu, d_std = np.mean(d_valid_feats[:d_split], axis=0), np.std(d_valid_feats[:d_split], axis=0) + 1e-8
                d_valid_feats = (d_valid_feats - d_mu) / d_std

                # Train single-res baseline
                torch.manual_seed(42)
                base_model = train_base_model(h_valid_feats[:h_split], h_data["closes"],
                                              h_valid_idx[:h_split], horizon)

                # Train dual-res model
                torch.manual_seed(42)
                dual_model = DualResolutionTransformer(n_features=7).to(DEVICE)
                opt = torch.optim.AdamW(dual_model.parameters(), lr=3e-4, weight_decay=0.01)

                dual_model.train()
                hourly_ctx, daily_ctx = 64, 20

                for ep in range(30):
                    # Sample random training windows
                    indices = np.random.permutation(range(hourly_ctx, h_split - horizon))[:256]
                    for batch_start in range(0, len(indices), 32):
                        batch_idx = indices[batch_start:batch_start + 32]
                        if len(batch_idx) < 8:
                            continue

                        h_windows = []
                        d_windows = []
                        labels = []

                        for idx in batch_idx:
                            h_win = h_valid_feats[idx - hourly_ctx:idx]
                            if h_win.shape[0] != hourly_ctx:
                                continue

                            # Find corresponding daily context
                            orig_h_idx = h_valid_idx[idx]
                            # Use the most recent daily_ctx daily bars before this hourly bar
                            d_before = d_valid_idx[d_valid_idx < orig_h_idx]
                            if len(d_before) < daily_ctx:
                                continue
                            d_win_idx = d_before[-daily_ctx:]
                            d_positions = np.searchsorted(d_valid_idx, d_win_idx)
                            d_win = d_valid_feats[d_positions]

                            fwd = orig_h_idx + horizon
                            if fwd >= len(h_data["closes"]):
                                continue
                            ret = h_data["closes"][fwd] - h_data["closes"][orig_h_idx]
                            label = 2 if ret > 0 else (0 if ret < 0 else 1)

                            h_windows.append(h_win)
                            d_windows.append(d_win)
                            labels.append(label)

                        if len(h_windows) < 4:
                            continue

                        h_batch = torch.tensor(np.array(h_windows), dtype=torch.float32).to(DEVICE)
                        d_batch = torch.tensor(np.array(d_windows), dtype=torch.float32).to(DEVICE)
                        l_batch = torch.tensor(labels, dtype=torch.long).to(DEVICE)

                        logits = dual_model(h_batch, d_batch)
                        loss = F.cross_entropy(logits, l_batch)
                        opt.zero_grad(); loss.backward()
                        torch.nn.utils.clip_grad_norm_(dual_model.parameters(), 1.0)
                        opt.step()

                dual_model.eval()

                # Evaluate both models
                for model_name, model, dest in [("single", base_model, single_hrs),
                                                 ("dual", dual_model, dual_hrs)]:
                    hits = []
                    for i in range(max(hourly_ctx, h_split), len(h_valid_feats)):
                        orig_idx = h_valid_idx[i]
                        fwd_idx = orig_idx + horizon
                        if fwd_idx >= len(h_data["closes"]):
                            continue

                        actual = 1 if h_data["closes"][fwd_idx] > h_data["closes"][orig_idx] else -1
                        h_win = h_valid_feats[i - hourly_ctx:i]
                        if np.any(np.isnan(h_win)):
                            continue

                        with torch.no_grad():
                            if model_name == "single" and model is not None:
                                x = torch.tensor(h_win, dtype=torch.float32).unsqueeze(0).to(DEVICE)
                                logits = model(x)
                            elif model_name == "dual":
                                x_h = torch.tensor(h_win, dtype=torch.float32).unsqueeze(0).to(DEVICE)
                                d_before = d_valid_idx[d_valid_idx < orig_idx]
                                if len(d_before) < daily_ctx:
                                    continue
                                d_win_idx = d_before[-daily_ctx:]
                                d_positions = np.searchsorted(d_valid_idx, d_win_idx)
                                d_win = d_valid_feats[d_positions]
                                x_d = torch.tensor(d_win, dtype=torch.float32).unsqueeze(0).to(DEVICE)
                                logits = dual_model(x_h, x_d)
                            else:
                                continue

                            pred = int(torch.argmax(logits, dim=-1).item())

                        p = 1 if pred == 2 else (-1 if pred == 0 else 0)
                        if p != 0:
                            hits.append(1 if p == actual else 0)

                    dest[sym] = float(np.mean(hits)) if hits else 0.0

            except Exception as e:
                log.error(f"    {sym}: ERROR ({e})")
                continue

        s_avg = np.mean(list(single_hrs.values())) if single_hrs else 0
        d_avg = np.mean(list(dual_hrs.values())) if dual_hrs else 0
        log.info(f"    Single-res avg: {s_avg:.1%}")
        log.info(f"    Dual-res avg: {d_avg:.1%} ({d_avg - s_avg:+.1%})")
        for sym in symbols:
            if sym in single_hrs and sym in dual_hrs:
                d = dual_hrs[sym] - single_hrs[sym]
                log.info(f"      {sym}: single={single_hrs[sym]:.1%} dual={dual_hrs[sym]:.1%} ({d:+.1%})")

        results[horizon] = {"single": single_hrs, "dual": dual_hrs}

    return results


# ══════════════════════════════════════════════════════════════════
# TRACK 4: CROSS-ASSET ATTENTION
# ══════════════════════════════════════════════════════════════════

class CrossAssetTransformer(nn.Module):
    """Transformer that conditions on other symbols' recent history."""

    def __init__(self, n_features=7, context_len=64, n_symbols=4,
                 n_layers=3, n_heads=4, d_model=128, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_symbols = n_symbols

        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_emb = nn.Embedding(context_len, d_model)
        self.sym_emb = nn.Embedding(n_symbols, d_model)

        self.self_layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_model * 4, dropout) for _ in range(n_layers)])

        # Cross-asset attention
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.cross_ln = nn.LayerNorm(d_model)

        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Linear(d_model, 3))

        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.02)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0, 0.02)

    def forward(self, target, others, target_sym_id=0):
        """target: (B, T, F), others: (B, n_other_syms, T, F)"""
        B, T, _ = target.shape

        # Encode target
        pos = torch.arange(T, device=target.device).unsqueeze(0)
        h = self.input_proj(target) + self.pos_emb(pos) + self.sym_emb(
            torch.full((B, 1), target_sym_id, device=target.device, dtype=torch.long))
        mask = torch.triu(torch.ones(T, T, device=target.device), diagonal=1).bool()
        for layer in self.self_layers:
            h = layer(h, mask)

        # Encode others (last position summary)
        other_summaries = []
        for s in range(others.shape[1]):
            o = self.input_proj(others[:, s]) + self.pos_emb(pos) + self.sym_emb(
                torch.full((B, 1), s + 1, device=target.device, dtype=torch.long))
            for layer in self.self_layers:
                o = layer(o, mask)
            other_summaries.append(o[:, -1:, :])

        if other_summaries:
            other_ctx = torch.cat(other_summaries, dim=1)  # (B, n_other, d_model)
            cross, _ = self.cross_attn(h[:, -1:, :], other_ctx, other_ctx)
            cross = self.cross_ln(cross.squeeze(1))
        else:
            cross = torch.zeros(B, self.d_model, device=target.device)

        h_last = self.ln_f(h[:, -1, :])
        return self.head(torch.cat([h_last, cross], dim=-1))


def track4_cross_asset(data, symbols, horizons=(5,)):
    """Cross-asset conditioning: SPY context when predicting NVDA."""
    log.info(f"\n{'=' * 80}")
    log.info("TRACK 4: CROSS-ASSET ATTENTION")
    log.info(f"{'=' * 80}")

    results = {}
    context_len = 32  # shorter context for cross-asset (memory)

    for horizon in horizons:
        log.info(f"\n  Horizon: {horizon}-bar")
        solo_hrs = {}
        cross_hrs = {}

        # Prepare aligned features (all symbols same length via truncation)
        prepped = {}
        min_len = float('inf')
        for sym in symbols:
            if sym not in data:
                continue
            train_f, test_f, train_vi, test_vi, _, _ = prepare_features(data[sym])
            prepped[sym] = {"train": train_f, "test": test_f,
                            "train_vi": train_vi, "test_vi": test_vi}
            min_len = min(min_len, len(test_f))

        if len(prepped) < 2:
            continue

        sym_list = list(prepped.keys())

        for target_sym in sym_list:
            d = data[target_sym]
            p = prepped[target_sym]

            # Solo baseline
            torch.manual_seed(42)
            solo_model = train_base_model(p["train"], d["closes"], p["train_vi"], horizon)

            # Cross-asset model
            other_syms = [s for s in sym_list if s != target_sym][:3]
            n_feat = p["train"].shape[1]

            torch.manual_seed(42)
            cross_model = CrossAssetTransformer(
                n_features=n_feat, context_len=context_len,
                n_symbols=len(other_syms) + 1).to(DEVICE)
            opt = torch.optim.AdamW(cross_model.parameters(), lr=3e-4, weight_decay=0.01)

            cross_model.train()
            train_len = len(p["train"])

            for ep in range(20):
                indices = np.random.permutation(range(context_len, train_len - horizon))[:256]
                for batch_start in range(0, len(indices), 32):
                    batch_idx = indices[batch_start:batch_start + 32]
                    if len(batch_idx) < 4:
                        continue

                    targets, others_list, labels = [], [], []
                    for idx in batch_idx:
                        t_win = p["train"][idx - context_len:idx]
                        if t_win.shape[0] != context_len:
                            continue

                        o_wins = []
                        valid = True
                        for os_name in other_syms:
                            op = prepped[os_name]
                            if idx >= len(op["train"]):
                                valid = False
                                break
                            ow = op["train"][max(0, idx - context_len):idx]
                            if ow.shape[0] != context_len:
                                valid = False
                                break
                            o_wins.append(ow)
                        if not valid:
                            continue

                        orig_idx = p["train_vi"][idx]
                        fwd = orig_idx + horizon
                        if fwd >= len(d["closes"]):
                            continue

                        ret = d["closes"][fwd] - d["closes"][orig_idx]
                        label = 2 if ret > 0 else (0 if ret < 0 else 1)

                        targets.append(t_win)
                        others_list.append(np.stack(o_wins))
                        labels.append(label)

                    if len(targets) < 4:
                        continue

                    t_batch = torch.tensor(np.array(targets), dtype=torch.float32).to(DEVICE)
                    o_batch = torch.tensor(np.array(others_list), dtype=torch.float32).to(DEVICE)
                    l_batch = torch.tensor(labels, dtype=torch.long).to(DEVICE)

                    logits = cross_model(t_batch, o_batch)
                    loss = F.cross_entropy(logits, l_batch)
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(cross_model.parameters(), 1.0)
                    opt.step()

            cross_model.eval()

            # Evaluate
            test_start = len(p["train"])
            for model_name, dest in [("solo", solo_hrs), ("cross", cross_hrs)]:
                hits = []
                test_len = len(p["test"])
                for i in range(context_len, test_len):
                    orig_idx = p["test_vi"][i]
                    fwd_idx = orig_idx + horizon
                    if fwd_idx >= len(d["closes"]):
                        continue

                    actual = 1 if d["closes"][fwd_idx] > d["closes"][orig_idx] else -1
                    t_win = p["test"][i - context_len:i]
                    if t_win.shape[0] != context_len or np.any(np.isnan(t_win)):
                        continue

                    with torch.no_grad():
                        if model_name == "solo" and solo_model is not None:
                            x = torch.tensor(t_win, dtype=torch.float32).unsqueeze(0).to(DEVICE)
                            logits = solo_model(x)
                        else:
                            o_wins = []
                            valid = True
                            for os_name in other_syms:
                                op = prepped[os_name]
                                global_i = test_start + i
                                if global_i >= len(op["test"]) + len(op["train"]):
                                    valid = False
                                    break
                                # Use test features at same time index
                                if i >= len(op["test"]):
                                    valid = False
                                    break
                                ow = op["test"][max(0, i - context_len):i]
                                if ow.shape[0] != context_len:
                                    valid = False
                                    break
                                o_wins.append(ow)
                            if not valid:
                                continue

                            t_b = torch.tensor(t_win, dtype=torch.float32).unsqueeze(0).to(DEVICE)
                            o_b = torch.tensor(np.stack(o_wins), dtype=torch.float32).unsqueeze(0).to(DEVICE)
                            logits = cross_model(t_b, o_b)

                        pred = int(torch.argmax(logits, dim=-1).item())
                    p_dir = 1 if pred == 2 else (-1 if pred == 0 else 0)
                    if p_dir != 0:
                        hits.append(1 if p_dir == actual else 0)

                dest[target_sym] = float(np.mean(hits)) if hits else 0.0

        s_avg = np.mean(list(solo_hrs.values())) if solo_hrs else 0
        c_avg = np.mean(list(cross_hrs.values())) if cross_hrs else 0
        log.info(f"    Solo avg: {s_avg:.1%}")
        log.info(f"    Cross-asset avg: {c_avg:.1%} ({c_avg - s_avg:+.1%})")
        for sym in sym_list:
            if sym in solo_hrs and sym in cross_hrs:
                d = cross_hrs[sym] - solo_hrs[sym]
                log.info(f"      {sym}: solo={solo_hrs[sym]:.1%} cross={cross_hrs[sym]:.1%} ({d:+.1%})")

        results[horizon] = {"solo": solo_hrs, "cross": cross_hrs}

    return results


# ══════════════════════════════════════════════════════════════════
# TRACK 6: ATTENTION FORENSICS
# ══════════════════════════════════════════════════════════════════

def track6_attention_forensics(data, symbols, horizon=5):
    """Analyze what the transformer attends to."""
    log.info(f"\n{'=' * 80}")
    log.info("TRACK 6: ATTENTION FORENSICS")
    log.info(f"{'=' * 80}")

    # We need to patch TransformerBlock to return attention weights
    # Train a model, then extract attention patterns on test data

    results = {}

    for sym in symbols[:4]:  # top 4 only
        if sym not in data:
            continue
        d = data[sym]
        train_f, test_f, train_vi, test_vi, _, _ = prepare_features(d)

        # Train model
        torch.manual_seed(42)
        model = BaseTransformer(n_features=train_f.shape[1]).to(DEVICE)
        dataset = DirectionDataset(train_f, d["closes"], train_vi, 64, horizon)
        if len(dataset) < 64:
            continue
        loader = DataLoader(dataset, batch_size=64, shuffle=True, drop_last=True)

        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
        model.train()
        for ep in range(30):
            for x, labels, _ in loader:
                x, labels = x.to(device=DEVICE), labels.to(device=DEVICE)
                logits = model(x)
                loss = F.cross_entropy(logits, labels)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        model.eval()

        # Extract attention patterns
        # Since TransformerBlock may not support return_attention natively,
        # we'll hook into the attention layer
        attention_maps = {f"layer_{i}": [] for i in range(len(model.layers))}
        hooks = []

        def make_hook(layer_name):
            def hook_fn(module, input, output):
                # MultiheadAttention returns (output, weights) when need_weights=True
                # But we can't control that from outside. Instead, compute attention manually.
                pass
            return hook_fn

        # Alternative: compute attention weights manually from Q, K
        # For simplicity, analyze which positions the model relies on
        # by doing input occlusion (zero out position i, measure prediction change)

        log.info(f"\n  {sym}: Occlusion-based attention analysis")
        occlusion_importance = np.zeros(64)
        n_samples = 0

        for i in range(64, min(len(test_f), 64 + 200)):
            window = test_f[i - 64:i]
            if np.any(np.isnan(window)):
                continue

            x = torch.tensor(window, dtype=torch.float32).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                base_logits = model(x)
                base_probs = F.softmax(base_logits, dim=-1).cpu().numpy()[0]

                for pos in range(64):
                    x_masked = x.clone()
                    x_masked[0, pos, :] = 0  # zero out position
                    masked_logits = model(x_masked)
                    masked_probs = F.softmax(masked_logits, dim=-1).cpu().numpy()[0]

                    # KL divergence as importance
                    kl = np.sum(base_probs * np.log((base_probs + 1e-10) / (masked_probs + 1e-10)))
                    occlusion_importance[pos] += kl

            n_samples += 1

        if n_samples > 0:
            occlusion_importance /= n_samples

        # Analyze patterns
        top_positions = np.argsort(occlusion_importance)[::-1][:10]
        recent_importance = np.mean(occlusion_importance[-10:])
        distant_importance = np.mean(occlusion_importance[:10])
        mid_importance = np.mean(occlusion_importance[27:37])

        log.info(f"    Recent 10 bars (pos 54-63): avg importance = {recent_importance:.4f}")
        log.info(f"    Middle 10 bars (pos 27-36): avg importance = {mid_importance:.4f}")
        log.info(f"    Distant 10 bars (pos 0-9):  avg importance = {distant_importance:.4f}")
        log.info(f"    Top 10 positions: {list(top_positions)}")
        log.info(f"    Ratio recent/distant: {recent_importance / (distant_importance + 1e-10):.1f}x")

        results[sym] = {
            "occlusion_importance": occlusion_importance.tolist(),
            "top_positions": top_positions.tolist(),
            "recent_avg": float(recent_importance),
            "distant_avg": float(distant_importance),
            "mid_avg": float(mid_importance),
            "ratio_recent_distant": float(recent_importance / (distant_importance + 1e-10)),
        }

    # Cross-symbol summary
    log.info(f"\n  CROSS-SYMBOL ATTENTION PATTERNS:")
    for sym, r in results.items():
        ratio = r["ratio_recent_distant"]
        verdict = "RECENCY BIAS" if ratio > 3 else ("LONG-RANGE" if ratio < 1.5 else "BALANCED")
        log.info(f"    {sym}: {verdict} (recent/distant = {ratio:.1f}x)")

    return results


# ══════════════════════════════════════════════════════════════════
# MASTER RUNNER
# ══════════════════════════════════════════════════════════════════

def run_all_tracks(symbols=None):
    if symbols is None:
        symbols = ["SPY", "QQQ", "NVDA", "AMZN", "AAPL", "MSFT", "GOOGL", "META"]

    log.info(f"\n{'#' * 80}")
    log.info("R10 EXTENSIONS — 6 RESEARCH TRACKS")
    log.info(f"Started: {datetime.now().isoformat()}")
    log.info(f"Symbols: {', '.join(symbols)}")
    log.info(f"{'#' * 80}")

    checkpoint_file = RESULTS_DIR / "extensions_checkpoint.json"
    results_file = RESULTS_DIR / "extensions_results.json"

    # Load checkpoint
    if checkpoint_file.exists():
        with open(checkpoint_file) as f:
            checkpoint = json.load(f)
    else:
        checkpoint = {"completed_tracks": []}

    all_results = {}
    if results_file.exists():
        with open(results_file) as f:
            all_results = json.load(f)

    completed = set(checkpoint["completed_tracks"])

    # Load data once (shared across tracks)
    log.info("\nLoading data...")
    data = fetch_data(symbols)
    log.info(f"Loaded {len(data)} symbols\n")

    tracks = [
        ("track1_selective", lambda: track1_selective_prediction(data, list(data.keys()))),
        ("track2_profit_weighted", lambda: track2_profit_weighted(data, list(data.keys()))),
        ("track3_multi_resolution", lambda: track3_multi_resolution(list(data.keys()), horizons=(5, 8))),
        ("track4_cross_asset", lambda: track4_cross_asset(data, list(data.keys()), horizons=(5,))),
        ("track6_attention", lambda: track6_attention_forensics(data, list(data.keys()))),
    ]

    for track_name, track_fn in tracks:
        if track_name in completed:
            log.warning(f"\n  SKIP {track_name} (already completed)")
            continue

        t0 = time.time()
        try:
            result = track_fn()
            elapsed = time.time() - t0

            all_results[track_name] = {
                "data": result,
                "elapsed_s": round(elapsed, 1),
                "completed_at": datetime.now().isoformat(),
            }

            # Save results
            with open(results_file, "w") as f:
                json.dump(all_results, f, indent=2, default=str)

            # Update checkpoint
            completed.add(track_name)
            checkpoint["completed_tracks"] = list(completed)
            with open(checkpoint_file, "w") as f:
                json.dump(checkpoint, f, indent=2)

            log.info(f"\n  {track_name} completed in {elapsed:.0f}s")

        except Exception as e:
            log.warning(f"\n  {track_name} FAILED: {e}")
            import traceback
            traceback.print_exc()
            # Continue to next track

    # Final summary
    log.info(f"\n{'#' * 80}")
    log.info("ALL TRACKS COMPLETE")
    log.info(f"Results: {results_file}")
    log.info(f"{'#' * 80}")

    return all_results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run_all_tracks()
