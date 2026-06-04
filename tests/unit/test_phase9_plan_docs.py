from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PHASE9_PLAN = ROOT / "docs" / "phase9" / "PLAN.md"
OBSOLETE_PHASE8_DOCS = [
    ROOT / "docs" / "phase8" / "BTC" / "bull-upside-methodology.md",
    ROOT / "docs" / "phase8" / "BTC" / "target-score-pivot.md",
    ROOT / "docs" / "phase8" / "BTC" / "shadow-confirmation-plan.md",
]


def test_mkdocs_links_canonical_phase8_and_phase9_docs() -> None:
    config = yaml.safe_load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))

    assert {"BTC Phase 8 Methodology": "btc-phase8-methodology.md"} in config["nav"]
    assert {"Phase 9 BTC Shadow Confirmation": "phase9/PLAN.md"} in config["nav"]
    assert PHASE9_PLAN.exists()
    assert all(not path.exists() for path in OBSOLETE_PHASE8_DOCS)


def test_phase9_plan_locks_shadow_only_contract() -> None:
    content = PHASE9_PLAN.read_text(encoding="utf-8")
    normalized = " ".join(content.split())

    required_clauses = [
        "configs/experiment.btc_phase8_guarded_gate_bull_risk_off_override_partial_support.yaml",
        "June 3, 2026",
        "June 2, 2027",
        "June 16, 2027",
        "phase9-shadow-decision",
        "phase9-shadow-scheduler",
        "phase9-shadow-status",
        "phase9-shadow-report",
        "artifacts/phase9-shadow/",
        "append-only",
        "must not invoke paper approval, broker, submission, or reconciliation services",
        "record zero `best_active_fallback` selections",
    ]

    for clause in required_clauses:
        assert clause in normalized


def test_top_level_docs_describe_phase9_without_obsolete_links() -> None:
    paths = [
        ROOT / "README.md",
        ROOT / "docs" / "index.md",
        ROOT / "docs" / "PLAN.md",
        ROOT / "docs" / "btc-phase8-methodology.md",
        ROOT / "docs" / "paper-trading.md",
        ROOT / "mkdocs.yml",
    ]
    obsolete_references = [
        "phase8/BTC/bull-upside-methodology",
        "phase8/BTC/target-score-pivot",
        "phase8/BTC/shadow-confirmation-plan",
    ]

    for path in paths:
        content = path.read_text(encoding="utf-8")
        assert all(reference not in content for reference in obsolete_references)

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    plan = (ROOT / "docs" / "PLAN.md").read_text(encoding="utf-8")
    paper = (ROOT / "docs" / "paper-trading.md").read_text(encoding="utf-8")

    for content in (readme, plan):
        assert "docs/phase9/PLAN.md" in content or "phase9/PLAN.md" in content
        assert "configs/experiment.btc_paper_daily.yaml" in content
        assert "4h" in content

    assert "signals-only daily shadow lane" in paper
    assert "not the Phase 8 winner mirror" in paper
