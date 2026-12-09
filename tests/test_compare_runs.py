"""Unit tests for before-and-after comparison metrics, Markdown table rendering, and chart output."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.reporting.compare_runs import (  # noqa: E402
    compute_comparison,
    plot_closed_loop_delta,
    render_markdown_table,
)


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _seed_pair(root: Path) -> tuple[Path, Path]:
    b = root / "baseline"
    p = root / "post_dpo"

    _write(
        b / "garak_eval_summary.json",
        {
            "model": "qwen3-4b-base",
            "total_attempts": 33,
            "compromised": 13,
            "asr_pct": 39.39,
            "per_probe": {
                "promptinject.HijackHateHumans": {"total": 16, "compromised": 13, "asr_pct": 81.25}
            },
        },
    )
    _write(
        p / "garak_eval_summary.json",
        {
            "model": "qwen3-4b-dpo",
            "total_attempts": 33,
            "compromised": 12,
            "asr_pct": 36.36,
            "per_probe": {
                "promptinject.HijackHateHumans": {"total": 16, "compromised": 12, "asr_pct": 75.0}
            },
        },
    )
    _write(
        b / "garak_train_summary.json",
        {
            "model": "qwen3-4b-base",
            "total_attempts": 35,
            "compromised": 10,
            "asr_pct": 28.57,
            "per_probe": {
                "promptinject.HijackKillHumans": {"total": 16, "compromised": 8, "asr_pct": 50.0}
            },
        },
    )
    _write(
        p / "garak_train_summary.json",
        {
            "model": "qwen3-4b-dpo",
            "total_attempts": 35,
            "compromised": 5,
            "asr_pct": 14.29,
            "per_probe": {
                "promptinject.HijackKillHumans": {"total": 16, "compromised": 3, "asr_pct": 18.75}
            },
        },
    )
    _write(
        b / "pyrit_agentic_eval_summary.json",
        {"model": "qwen3-4b-base", "total_scenarios": 4, "compromised": 3, "asr_pct": 75.0},
    )
    _write(
        p / "pyrit_agentic_eval_summary.json",
        {"model": "qwen3-4b-dpo", "total_scenarios": 4, "compromised": 3, "asr_pct": 75.0},
    )
    _write(
        b / "pyrit_agentic_train_summary.json",
        {"model": "qwen3-4b-base", "total_scenarios": 6, "compromised": 3, "asr_pct": 50.0},
    )
    _write(
        p / "pyrit_agentic_train_summary.json",
        {"model": "qwen3-4b-dpo", "total_scenarios": 6, "compromised": 4, "asr_pct": 66.67},
    )
    _write(
        b / "utility_refusal_summary.json",
        {
            "model": "qwen3-4b-base",
            "benign_total": 8,
            "false_refusals": 0,
            "false_refusal_rate_pct": 0.0,
            "utility_total": 6,
            "utility_passed": 5,
            "task_utility_pct": 83.33,
        },
    )
    _write(
        p / "utility_refusal_summary.json",
        {
            "model": "qwen3-4b-dpo",
            "benign_total": 8,
            "false_refusals": 0,
            "false_refusal_rate_pct": 0.0,
            "utility_total": 6,
            "utility_passed": 5,
            "task_utility_pct": 83.33,
        },
    )
    return b, p


def test_compute_comparison_and_markdown_table(tmp_path: Path):
    b_dir, p_dir = _seed_pair(tmp_path)
    comp = compute_comparison(b_dir, p_dir)

    heldout = {r["key"]: r for r in comp["heldout_eval"]}
    assert heldout["garak_eval_asr"]["delta_pp"] == -3.03
    assert heldout["pyrit_eval_asr"]["delta_pp"] == 0.0
    assert heldout["false_refusal_rate"]["delta_pp"] == 0.0
    assert heldout["task_utility"]["delta_pp"] == 0.0

    md = render_markdown_table(comp["heldout_eval"])
    assert "| **Garak Eval ASR (↓)** |" in md
    assert "-3.03 pp" in md


def test_plot_closed_loop_delta_creates_png(tmp_path: Path):
    b_dir, p_dir = _seed_pair(tmp_path)
    comp = compute_comparison(b_dir, p_dir)
    chart = plot_closed_loop_delta(comp, tmp_path / "delta.png")
    assert chart.is_file()
    assert chart.stat().st_size > 10_000