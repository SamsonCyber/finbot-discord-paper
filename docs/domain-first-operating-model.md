# Domain-First Operating Model

How **equity-research-agent** is designed and verified. Domain behavior is the product.
Tests protect behavior. Structure follows the domain, not the other way around.

## Core idea

1. Name the domain move first (what the user or agent path must do).
2. Implement the smallest shipped function that does that move.
3. Prove the move with a test that calls the shipped entry point.
4. Refactor structure only after behavior is proven.

Structure without a domain move is noise. Tests without a domain move are ceremony.

## What is a domain move

Examples that count:

- Extract tickers so English words like FIRST never become research subjects.
- Chart TV fail must still ship a PNG via matplotlib with a non-TV source label.
- SEC claim reply must append an EDGAR citation when tools returned filings.
- Z-class tools (`place_order`, `run_shell`) stay forbidden even for owners.
- Help for friends omits owner-only kill controls.

Examples that do not count:

- File A imports helper B.
- Function body contains the string `"fail_fast=True"`.
- Module X does not mention the word `elliott`.
- Deploy unit file still lists a hostname string.

## Domain layers

| Layer | Owns | Entry points to test |
|-------|------|----------------------|
| Intent | Message → kind, tickers, tool budget | `classify_intent`, `extract_tickers` |
| Tools | Named research actions | `ToolRegistry.call(name, args)` |
| Charts | Image ready path + source labels | `fetch_chart_sync`, `chart_tv` / `chart` |
| Security | Allowlist, Z-class, sanitizer, attachment jail | `is_allowed`, `sanitize_agent_output`, `is_safe_attachment_path` |
| SEC | Harvest + enforce citations | `harvest_sec_cites`, `enforce_sec_citations` |
| Earnings | Last/next pack + consensus lean | `fetch_earnings_pack`, `earnings_lean_for_consensus` |
| Heatmaps | Treemap / sector PNG | `render_heatmap_png`, `build_heatmap` |

## Proof classes

Label proof honestly: `fixture` / `mocked` / `local` / `live`. Live claims need real subjects and fresh readback.

## Related

`docs/go-operating-model.md` is the operational playbook (test hygiene, seams, cleanup rules).
