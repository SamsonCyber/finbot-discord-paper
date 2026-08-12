# Subject resolution (scope-first)

## Why this exists

Constant patches (STOP lists, one-off ITS rejects, new oversold regexes) are
process waste. They fight English/ticker collision at the wrong layer.

## Axioms

1. **Subject is a scope problem.** Market-wide vs name-level vs none.
2. **High-precision extract may claim a name.** Free English must not invent one.
3. **Sticky is a continuation hypothesis for name-level discourse only.**
   Market-universe asks never inherit sticky, even if memory is poisoned.
4. **The model owns soft judgment.** Deterministic code only enforces
   impossible-to-be-true constraints (no English free-mint; no market+sticky).

## Theoretical floor

Ideal: zero false subjects, zero missed sticky continuations, zero denylist
growth. Achieved when scope is decided before sticky bind.

## Architecture

```
user text + active_ticker
        │
        ▼
 resolve_subject()     ← src/agent/subject_resolve.py
        │
        ├─ banter      → no subject
        ├─ extract     → name (explicit tickers), sticky_bound=false
        ├─ market      → scan universe, never sticky
        ├─ anaphora/TA → name + sticky_bound=true
        └─ none        → open research / ask which symbol
        │
        ▼
 classify_intent()     ← tool budget + path only
        │
        ▼
 sticky_policy / memory  ← set/get reject hard-stop (ITS, HELLO, …)
```

## Rules for future changes

- **Do not** add one-off English words to STOP unless they are pure function
  words that must never be equities even with `$`.
- **Do** extend market-scope or anaphora cues in `subject_resolve.py` when a
  new discourse class appears.
- **Do** keep extract high-precision only (cashtag, lone symbol, ticker-first,
  explicit frames).
- Optional later: LLM adjudicator behind the same `SubjectResolution` schema
  when rules are ambiguous — still one entry point.

## LLM adjudicator (ambiguous only)

When rules return `scope=none` and discourse is still unclear (`needs_adjudicator`):

1. Call a cheap chat completion (MiniMax/SuperGrok via `GrokClient.simple_chat`).
2. Parse JSON → same `SubjectResolution` via `parse_adjudicator_payload` + `sanitize_resolution`.
3. On failure/timeout/bad JSON: fallback `none` (never invent English tickers; never sticky-bind ITS).

Disable with `FINBOT_SUBJECT_ADJUDICATOR=0`. Tests inject via `set_adjudicator_fn`.

High-confidence paths (market screens, `$NVDA`, banter, clear anaphora) **never** call the LLM.

## Idiot index (legacy approach)

| Cost | What |
|------|------|
| High | 450+ STOP words + 24 intent regexes + sticky poison + yfinance on garbage |
| Floor | Scope check + high-precision extract + sticky bind only on name-level + rare LLM |

Gap = patch churn and Discord incidents (ITS, DIDN, FIRST).
