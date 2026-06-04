# Phase 9 BTC Shadow-Confirmation Plan

Phase 8 selected a historical BTC winner. Phase 9 confirms that locked rule on
future, uninspected data before any paper-deployment review. The first Phase 9
lane is signals-only: it records decisions and evidence, but it cannot submit
orders, request approvals, or promote the strategy from monthly snapshots.

## Locked Phase 8 Winner

Freeze this candidate without parameter, model, feature, target, selection, or
fallback changes:

```text
config: configs/experiment.btc_phase8_guarded_gate_bull_risk_off_override_partial_support.yaml
run: artifacts/runs/btc_phase8_guarded_gate_bull_risk_off_override_partial_support/20260602T081225Z
historical code lock: ce01124
```

The historical out-of-sample run beat BTC buy-and-hold by `+2.2940` at
`35 bps` and `+0.8094` at `50 bps`, and it passed the unchanged strict research
gate. That result selects the shadow candidate; it does not approve paper or
live trading.

The locked winner still has material weaknesses:

- score-to-realized-utility correlation was `-0.0614`
- gate-bull active-return sum was `-0.6571`
- missed positive gate-bull benchmark return was `2.0599`
- selected folds used `10` `best_active_fallback` and `5`
  `regime_policy_fallback` selections
- no fold selected a strict validation candidate
- no validation candidate passed the required benchmark excess at both
  `35 bps` and `50 bps`

## Goal And Boundaries

Phase 9 must produce an immutable, reproducible forward record of the winner's
next-effective BTC allocation decisions.

In scope:

- run the frozen daily allocation-utility rule after each completed BTC bar
- use only labels matured as of the decision time
- emit only `0%`, `25%`, `50%`, or `100%` next-effective allocation targets
- append idempotent decision records and supporting diagnostics
- publish monthly non-promoting snapshots and one final graduation report

Out of scope:

- broker submission, Alpaca reconciliation, approvals, and LLM decisions
- parameter tuning or accepting a replacement candidate into the locked lane
- using the existing `configs/experiment.btc_paper_daily.yaml` stack as the
  winner mirror
- paper or live promotion before the final graduation review

The existing BTC paper stack is a separate `4h` direction-target consensus
strategy. It may continue as operational infrastructure, but its outcomes are
not Phase 9 approval evidence.

## Confirmation Window

- Shadow start: `June 3, 2026`
- Shadow end: `June 2, 2027`
- Earliest final labeled evaluation: `June 16, 2027`
- Target maturity lag: `14` daily bars

Any tuning, feature, target, model, selection, or fallback change creates a new
candidate and restarts its confirmation clock. Missing runs must be recorded
explicitly; they must not be silently backfilled with information that was
unavailable at the original decision time.

## Planned Runtime Contract

Implement the shadow lane through dedicated commands rather than the paper
submission services:

```text
phase9-shadow-decision --config configs/experiment.btc_phase9_shadow_daily.yaml
phase9-shadow-scheduler --config configs/experiment.btc_phase9_shadow_daily.yaml --once
phase9-shadow-status --config configs/experiment.btc_phase9_shadow_daily.yaml
phase9-shadow-report --config configs/experiment.btc_phase9_shadow_daily.yaml [--as-of YYYY-MM-DD]
```

`configs/experiment.btc_phase9_shadow_daily.yaml` must be a frozen
winner-behavior mirror with paper execution disabled. The implementation must
fail closed if its locked behavior hash differs from the approved winner
contract.

The scheduler may invoke decision and reporting services only. It must not
invoke paper approval, broker, submission, or reconciliation services.

## Artifact Contract

Use a dedicated root:

```text
artifacts/phase9-shadow/
  decisions/<effective-date>.json
  reports/monthly/<year-month>/
  reports/final/
  state/status.json
```

Each decision record must include:

- schema version, candidate identifier, config hash, and behavior/code lock
- run timestamp, signal date, next-effective date, and matured-label cutoff
- selected candidate and selection source, including any fallback mode
- target allocation and the diagnostics needed to reproduce the decision
- input-data fingerprint and output fingerprint
- explicit success, skipped, or failed status with a reason

Writing the same effective-date decision with the same fingerprints must be
idempotent. A conflicting write must fail and preserve the original record.
Decision records are append-only evidence and must not be rewritten by reports.

## Implementation Workstreams

1. Freeze the config and behavior contract, including a deterministic lock
   check against the Phase 8 winner.
2. Add the label-safe daily decision service and append-only journal without
   importing paper submission behavior.
3. Add scheduler and status surfaces with explicit skipped and failed states.
4. Add monthly and final reports that evaluate strict-gate, cost, methodology,
   fallback, and data-completeness evidence without promoting the strategy.
5. Add operator documentation and remote CI coverage before starting the lane.

Each workstream should land as a small reviewable PR. The locked lane must
remain usable while parallel research challengers are developed separately.

## Graduation Criteria

Require all of the following before a winner-mirror paper-deployment review:

- complete the full 365-day shadow window and the 14-day maturity lag
- preserve the locked behavior and record a complete, immutable decision trail
- pass the unchanged strict research gate
- keep active return versus buy-and-hold positive at `35 bps` and `50 bps`
- pass the methodology `signal_validity_gate`, including positive
  score-to-utility correlation
- pass the methodology `bull_participation_gate`, including positive
  gate-bull active return and no missed positive underexposed benchmark return
- record zero `best_active_fallback` selections
- record zero deterministic regime-policy fallback selections

Monthly reports are progress evidence only. A failed graduation criterion
keeps paper and live deployment blocked and requires an explicit methodology
decision before another candidate begins confirmation.

