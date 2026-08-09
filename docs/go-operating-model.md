# equity-research-agent Go Operating Model

Day-to-day rules for changing this agent without growing dead tests or test-only structure.
Built on `docs/domain-first-operating-model.md`.

**Tree:** this repository (`equity-research-agent`). Keep tests aligned with the tree you ship.

## Test presence tax

Every test must answer:

1. What user-visible or agent-visible failure does this catch?
2. If production code refactors without behavior change, does this still pass?
3. Does it call a shipped entry point (or a documented domain helper)?

If (1) is empty or (2) is no, delete or rewrite the test.

## Kill list (do not write these)

| Pattern | Why it dies |
|---------|-------------|
| `inspect.getsource` / read `.py` and `assert "foo" in src` | Locks spelling, not behavior |
| Assert module body lacks a substring (`"elliott" not in body`) | Breaks on rename/comment; use call path |
| Grep `NODES` / `PATHS` / `SYSTEM_PROMPT` for marketing copy | Catalog prose is not a domain move; assert intent allowlists or tool output instead |
| Assert membership in private sets (`_CACHEABLE`, `_L2_TOOLS`, `_NEVER`) | Mirrors implementation constants; use public `should_cache()` / key behavior |
| Scripts under `tests/` with only `main()` / print harnesses | Never run under pytest; put under `scripts/` |
| `assert X or True` | Always green |
| Exact equality to large internal constant maps that mirror source | Change tax on every rename |
| Meta-test that the test file imports the right symbols | Self-licking ice cream |
| Deploy/doc markdown greps as unit tests | Docs are not the runtime path |
| Live wall-clock microbenches (parallel_ms vs serial_ms on real network) | Flake under load; not a domain move. Measure in `scripts/` benches if needed |

## Keep list (these justify their keep)

| Pattern | Example |
|---------|---------|
| Input → shipped function → output / side effect | `extract_tickers("FIRST look at NVDA") == ["NVDA"]` |
| Registry path | `ToolRegistry.call("chart_tv", ...)` image_ready |
| Fail-closed security | Z-class tool returns forbidden; attachment jail rejects outside root |
| Soft-fail contracts | TV down → matplotlib backup still ready, source not labeled TradingView |
| Negative cases | Hallucinated VERIFIED price without tool history is rejected |
| Public policy APIs | `should_cache("save_thesis") is False` when cache enabled |
| Intent path behavior | Casual allowlist has `dossier_quick`, not `get_full_dossier` |

## Seams

Allowed when the domain needs a substitute for network, Discord, or chart host:

- Chart: `_tv_request_fn` / `_mpl_fallback_fn` on `chart_tools` (inject fakes; prod leaves `None`).
- Cache / HTTP: `reset_shared_cache_for_tests`, `reset_shared_http_client_for_tests` for isolation between cases.
- Env: secrets dir, `RAVEN_CHART_*`, allowlist/PIN flags (process env may still use historical `FINBOT_*` prefixes).
- Earnings pack: injectable `yf_events_fn` / `finnhub_*_fn` on `fetch_earnings_pack` (product DI for offline CI).

Rules:

1. Seam is product DI, not a test-only monkeypatch into private guts when a public hook exists.
2. Fake must exercise the same branch labels the product uses (source, image_ready, error).
3. Live cases may skip on hard network failure; they must never greenwash empty success.
4. Do not add a public DI hook only so a test can avoid a network call if a pure builder already exists for that shape.

## Lessons from the 2026-08 test sweep

What we removed or rewrote (pattern → replacement):

| Removed pattern | Replacement |
|-----------------|-------------|
| `NODES["get_full_dossier"].avoid` string grep | `classify_intent` allowlist: casual has `dossier_quick`, not `get_full_dossier` |
| `assert "dossier_quick" in tc._CACHEABLE` | `should_cache("dossier_quick")` with cache env on/off |
| Catalog `how` text must contain "consensus" | Intent/prefetch already assert `get_earnings` on stock paths; pack tests assert lean fields on fixtures |
| `SYSTEM_PROMPT` substring "last"/"next" | Domain: pack + intent, not prompt copy |
| Live parallel vs serial wall-time asserts | Structured multi-tool call still returns envelopes; perf lives in scripts |

What we did **not** delete: chart DI budget tests that assert `fail_fast` passes a finite `max_total_s` to the TV hook (product contract, fakes only). Security, price grounding, earnings lean matrix, heatmap fill/aspect.

Prod seams: no private helper was deleted. Cache policy is already exposed via `should_cache` / `make_cache_key`; tests must not reach into `_CACHEABLE` frozensets.

## Cleanup rules

- Prefer deleting a bad test over wrapping it in skip theater.
- When deleting production APIs, restore them or rewrite callers; do not leave ImportError suite death.
- One product API name for a capability (e.g. chart entry) unless dual registration is intentional and tested.
- If a test only fails when you rename a private constant, it is not protecting users.

## Done definition for a change

1. Domain move named.
2. Shipped code path updated.
3. Test calls that path (positive + at least one negative when risk warrants).
4. Offline suite green for the touched slice.
5. No new getsource / body-substring / catalog-copy / wall-clock microbench tests.
