"""
R8: Push token transformer to theoretical ceiling.

Three attack vectors:
1. MAX DATA — 8 symbols, 2y hourly (~28K tokens), also test daily (~60K tokens)
2. ENSEMBLE — 5 transformers with different seeds, majority vote
3. MULTI-TASK HORIZON — predict 1/3/5/8-bar directions simultaneously

Plus re-sweep of R7 winners with the larger dataset to see if more data
changes the optimal architecture.
"""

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
    CandleTokenizer, TransitionMatrix, extract_features, paa_smooth,
)
from src.models.token_transformer import (
    TokenTransformer, TokenSequenceDataset, save_transformer,
)


# ── Multi-Horizon Transformer ──────────────────────────────────────

class MultiHorizonTransformer(nn.Module):
    """Transformer with separate prediction heads for multiple horizons.

    Instead of predicting just the next token, predicts directional
    probability (bull/bear/neutral) at 1, 3, 5, and 8 bars ahead
    simultaneously. Shared backbone, separate linear heads.

    Multi-task learning gives better gradients (each horizon provides
    a different learning signal) and implicit regularization.
    """

    def __init__(
        self,
        vocab_size: int = 50,
        context_len: int = 64,
        n_layers: int = 4,
        n_heads: int = 4,
        d_model: int = 128,
        d_ff: int = 512,
        dropout: float = 0.0,
        horizons: tuple = (1, 3, 5, 8),
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_len = context_len
        self.d_model = d_model
        self.horizons = horizons

        self.tok_emb = nn.Embedding(vocab_size + 1, d_model)
        self.pos_emb = nn.Embedding(context_len, d_model)
        self.drop = nn.Dropout(dropout)

        from src.models.token_transformer import TransformerBlock
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        self.ln_f = nn.LayerNorm(d_model)

        # Next-token prediction head (standard)
        self.token_head = nn.Linear(d_model, vocab_size, bias=False)

        # Per-horizon direction heads (3-class: bull/bear/neutral)
        self.horizon_heads = nn.ModuleDict({
            f"h{h}": nn.Linear(d_model, 3) for h in horizons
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
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)

        tok = self.tok_emb(x)
        p = self.pos_emb(pos)
        h = self.drop(tok + p)

        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        for layer in self.layers:
            h = layer(h, mask)
        h = self.ln_f(h)

        # Token logits (for next-token loss)
        token_logits = self.token_head(h)

        # Horizon direction logits (from last position only during inference)
        horizon_logits = {
            name: head(h[:, -1, :]) for name, head in self.horizon_heads.items()
        }

        return token_logits, horizon_logits

    def param_count(self):
        return sum(p.numel() for p in self.parameters())


class MultiHorizonDataset(Dataset):
    """Dataset with direction labels at multiple horizons."""

    def __init__(
        self,
        token_ids: np.ndarray,
        bullish_set: set,
        bearish_set: set,
        context_len: int = 64,
        horizons: tuple = (1, 3, 5, 8),
    ):
        self.data = torch.tensor(token_ids, dtype=torch.long)
        self.context_len = context_len
        self.horizons = horizons
        self.bullish = bullish_set
        self.bearish = bearish_set
        self.max_horizon = max(horizons)

    def __len__(self):
        return max(0, len(self.data) - self.context_len - self.max_horizon)

    def __getitem__(self, idx):
        x = self.data[idx:idx + self.context_len]
        y_next = self.data[idx + 1:idx + self.context_len + 1]

        # Direction labels per horizon
        # 0=bear, 1=neutral, 2=bull
        horizon_labels = {}
        for h in self.horizons:
            future = self.data[idx + self.context_len:idx + self.context_len + h]
            if len(future) < h:
                horizon_labels[f"h{h}"] = torch.tensor(1, dtype=torch.long)  # neutral
                continue
            bull_count = sum(1 for t in future.tolist() if t in self.bullish)
            bear_count = sum(1 for t in future.tolist() if t in self.bearish)
            if bull_count > bear_count:
                horizon_labels[f"h{h}"] = torch.tensor(2, dtype=torch.long)
            elif bear_count > bull_count:
                horizon_labels[f"h{h}"] = torch.tensor(0, dtype=torch.long)
            else:
                horizon_labels[f"h{h}"] = torch.tensor(1, dtype=torch.long)

        return x, y_next, horizon_labels


# ── Training ────────────────────────────────────────────────────────

def train_multi_horizon(
    token_ids: np.ndarray,
    bullish: set,
    bearish: set,
    vocab_size: int = 50,
    context_len: int = 64,
    n_epochs: int = 30,
    lr: float = 3e-4,
    dropout: float = 0.0,
    n_layers: int = 4,
    d_model: int = 128,
    batch_size: int = 64,
    device: str = "auto",
    horizons: tuple = (1, 3, 5, 8),
) -> MultiHorizonTransformer:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = MultiHorizonDataset(token_ids, bullish, bearish, context_len, horizons)
    if len(dataset) < batch_size:
        raise ValueError(f"Too few samples: {len(dataset)}")

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    model = MultiHorizonTransformer(
        vocab_size=vocab_size, context_len=context_len,
        n_layers=n_layers, d_model=d_model, d_ff=d_model * 4,
        dropout=dropout, horizons=horizons,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    model.train()
    for epoch in range(n_epochs):
        total_loss = 0
        n_b = 0
        for x, y_next, h_labels in loader:
            x = x.to(device)
            y_next = y_next.to(device)

            token_logits, horizon_logits = model(x)

            # Next-token loss
            loss = F.cross_entropy(token_logits.reshape(-1, vocab_size), y_next.reshape(-1))

            # Horizon direction losses (weighted 2x — this is what we care about)
            for hname, hlogits in horizon_logits.items():
                hlabel = h_labels[hname].to(device)
                loss += 2.0 * F.cross_entropy(hlogits, hlabel)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            n_b += 1

    model.eval()
    return model


# ── Ensemble ────────────────────────────────────────────────────────

def train_ensemble(
    token_ids: np.ndarray,
    bullish: set,
    bearish: set,
    n_models: int = 5,
    **kwargs,
) -> list:
    """Train N models with different random seeds."""
    models = []
    for i in range(n_models):
        torch.manual_seed(42 + i * 7)
        np.random.seed(42 + i * 7)
        model = train_multi_horizon(token_ids, bullish, bearish, **kwargs)
        models.append(model)
    return models


def ensemble_predict(models: list, context: list[int], horizon: str, device: str = "cuda") -> dict:
    """Majority vote across ensemble models."""
    votes = []
    all_probs = []

    for model in models:
        x = torch.tensor([context[-model.context_len:]], dtype=torch.long, device=device)
        with torch.no_grad():
            _, horizon_logits = model(x)
            if horizon in horizon_logits:
                probs = F.softmax(horizon_logits[horizon], dim=-1).cpu().numpy()[0]
                all_probs.append(probs)
                votes.append(int(np.argmax(probs)))  # 0=bear, 1=neut, 2=bull

    if not votes:
        return {"direction": "NEUTRAL", "confidence": 0.0}

    # Average probabilities across ensemble
    avg_probs = np.mean(all_probs, axis=0)
    pred_class = int(np.argmax(avg_probs))

    direction = {0: "BEARISH", 1: "NEUTRAL", 2: "BULLISH"}[pred_class]
    confidence = float(avg_probs[pred_class] - 0.333)

    # Agreement ratio
    agreement = votes.count(pred_class) / len(votes)

    return {
        "direction": direction,
        "confidence": confidence,
        "agreement": agreement,
        "probs": avg_probs.tolist(),
        "votes": votes,
    }


# ── Walk-Forward Ceiling Test ───────────────────────────────────────

def run_ceiling_test(
    symbols: list[str] = None,
    period: str = "2y",
    interval: str = "1h",
    n_ensemble: int = 5,
    paa_window: int = 2,
    horizons: tuple = (1, 3, 5, 8),
    n_epochs: int = 40,
    dropout: float = 0.0,
    n_layers: int = 4,
    d_model: int = 128,
    context_len: int = 64,
    train_frac: float = 0.7,
) -> dict:
    """The full ceiling test: multi-horizon ensemble with max data."""
    if symbols is None:
        symbols = ["SPY", "QQQ", "NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META"]

    import yfinance as yf

    print(f"\n{'=' * 70}")
    print(f"R8: CEILING TEST — Multi-Horizon Ensemble")
    print(f"Symbols: {', '.join(symbols)} | {period} {interval}")
    print(f"Ensemble: {n_ensemble} models | Horizons: {horizons}")
    print(f"Architecture: {n_layers}L x {d_model}d, ctx={context_len}, drop={dropout}")
    print(f"{'=' * 70}\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Fetch all data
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
                print(f"  {sym}: {len(hist)} bars")
        except Exception as e:
            print(f"  {sym}: SKIP ({e})")

    # PAA smooth
    if paa_window >= 2:
        for sym, d in all_data.items():
            d["opens"], d["highs"], d["lows"], d["closes"], d["volumes"] = paa_smooth(
                d["opens"], d["highs"], d["lows"], d["closes"], d["volumes"], paa_window
            )
            d["n"] = len(d["opens"])

    # Fit tokenizer on ALL training data combined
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

    # Tokenize all training data
    all_train_tokens = []
    for sym, d in all_data.items():
        split = int(d["n"] * train_frac)
        ids, valid = tokenizer.tokenize(d["opens"][:split], d["highs"][:split],
                                         d["lows"][:split], d["closes"][:split],
                                         d["volumes"][:split])
        valid_ids = ids[valid]
        if len(valid_ids) > context_len:
            all_train_tokens.append(valid_ids)

    combined_train = np.concatenate(all_train_tokens)
    print(f"\nTraining corpus: {len(combined_train)} tokens from {len(all_train_tokens)} symbols")

    # Train ensemble
    print(f"Training {n_ensemble}-model ensemble...")
    t0 = time.time()
    models = train_ensemble(
        combined_train, tokenizer.bullish_tokens, tokenizer.bearish_tokens,
        n_models=n_ensemble, vocab_size=50, context_len=context_len,
        n_epochs=n_epochs, dropout=dropout, n_layers=n_layers,
        d_model=d_model, device=device, horizons=horizons,
    )
    train_time = time.time() - t0
    print(f"Ensemble trained in {train_time:.0f}s ({train_time/n_ensemble:.0f}s per model)")
    print(f"Params per model: {models[0].param_count():,}")

    # Also build Markov baseline
    tm = TransitionMatrix(tokenizer.bullish_tokens, tokenizer.bearish_tokens)
    tm.fit(combined_train)

    # Evaluate per-symbol on test set
    print(f"\n{'=' * 70}")
    print("RESULTS BY SYMBOL AND HORIZON")
    print(f"{'=' * 70}")

    results = {}
    for sym in symbols:
        if sym not in all_data:
            continue

        d = all_data[sym]
        ids, valid = tokenizer.tokenize(d["opens"], d["highs"], d["lows"], d["closes"], d["volumes"])
        valid_ids = ids[valid]
        valid_indices = np.where(valid)[0]
        split = int(len(valid_ids) * train_frac)
        test_ids = valid_ids[split:]
        test_indices = valid_indices[split:]

        sym_results = {}

        for horizon in horizons:
            h_key = f"h{horizon}"
            ensemble_hits = []
            single_hits = []
            markov_hits = []

            for i in range(context_len, len(test_ids) - horizon):
                # Actual direction from PRICE returns
                curr_abs = test_indices[i]
                fwd_abs = curr_abs + horizon
                if fwd_abs >= len(d["closes"]):
                    continue

                actual_return = d["closes"][fwd_abs] - d["closes"][curr_abs]
                actual = 1 if actual_return > 0 else (-1 if actual_return < 0 else 0)

                context = test_ids[i - context_len:i].tolist()

                # Ensemble prediction
                ens = ensemble_predict(models, context, h_key, device)
                if ens["direction"] == "BULLISH":
                    ens_pred = 1
                elif ens["direction"] == "BEARISH":
                    ens_pred = -1
                else:
                    ens_pred = 0

                # Single model (first model only — for comparison)
                single = ensemble_predict([models[0]], context, h_key, device)
                if single["direction"] == "BULLISH":
                    s_pred = 1
                elif single["direction"] == "BEARISH":
                    s_pred = -1
                else:
                    s_pred = 0

                # Markov baseline
                recent = test_ids[i - 1:i + 1].tolist()
                mk = tm.query(recent)
                mk_pred = 1 if mk.dominant_direction == "BULLISH" else (-1 if mk.dominant_direction == "BEARISH" else 0)

                if ens_pred != 0:
                    ensemble_hits.append(1 if ens_pred == actual else 0)
                if s_pred != 0:
                    single_hits.append(1 if s_pred == actual else 0)
                if mk_pred != 0 and mk.sample_size >= 10:
                    markov_hits.append(1 if mk_pred == actual else 0)

            ens_hr = float(np.mean(ensemble_hits)) if ensemble_hits else 0
            single_hr = float(np.mean(single_hits)) if single_hits else 0
            mk_hr = float(np.mean(markov_hits)) if markov_hits else 0

            sym_results[horizon] = {
                "ensemble_hr": ens_hr,
                "single_hr": single_hr,
                "markov_hr": mk_hr,
                "n_ensemble": len(ensemble_hits),
                "n_markov": len(markov_hits),
            }

        results[sym] = sym_results

        # Print per-symbol
        print(f"\n  {sym}:")
        print(f"    {'Horizon':>8} | {'Ensemble':>10} | {'Single TF':>10} | {'Markov':>10} | {'Ens-MK':>8} | {'n':>5}")
        print(f"    {'-'*60}")
        for h in horizons:
            r = sym_results[h]
            delta = r["ensemble_hr"] - r["markov_hr"]
            marker = "***" if delta > 0.03 else ""
            print(
                f"    {h:>5}-bar | {r['ensemble_hr']:>9.1%} | {r['single_hr']:>9.1%} | "
                f"{r['markov_hr']:>9.1%} | {delta:>+7.1%} | {r['n_ensemble']:>5} {marker}"
            )

    # Cross-symbol summary
    print(f"\n{'=' * 70}")
    print("CROSS-SYMBOL BEST")
    print(f"{'=' * 70}")

    for h in horizons:
        best_sym = max(
            [s for s in results if h in results[s]],
            key=lambda s: results[s][h]["ensemble_hr"],
        )
        r = results[best_sym][h]
        print(f"  {h}-bar: {best_sym} ensemble={r['ensemble_hr']:.1%} (vs markov={r['markov_hr']:.1%}, delta={r['ensemble_hr']-r['markov_hr']:+.1%})")

    # Overall best
    best_hr = 0
    best_config = ""
    for sym in results:
        for h in horizons:
            r = results[sym][h]
            if r["ensemble_hr"] > best_hr and r["n_ensemble"] > 50:
                best_hr = r["ensemble_hr"]
                best_config = f"{sym} {h}-bar ensemble"

    print(f"\n  BEST OVERALL: {best_config} = {best_hr:.1%}")
    print(f"{'=' * 70}")

    return results


if __name__ == "__main__":
    run_ceiling_test()
