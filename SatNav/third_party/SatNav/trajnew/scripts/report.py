#!/usr/bin/env python3
"""Render a MeanflowVLN-style report from a traj_new evaluation run.

Reads ``summary.json`` (and, unless disabled, ``rank_*/episodes.jsonl``) written
by :class:`satnav.evaluation.Evaluator` and prints a Markdown report:

* aggregate SR / OSR / SPL / GP / OGP / IoU / trajectory length / GT length;
* one MeanflowVLN-style metric line for copy/paste;
* an optional per-episode table.

Examples
--------
    CUDA_VISIBLE_DEVICES="" python trajnew/scripts/report.py --split val_unseen
    CUDA_VISIBLE_DEVICES="" python trajnew/scripts/report.py \
        --output-dir data/results/trajnew/val_unseen --out report.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_DEFAULT_RESULTS_ROOT = _REPO_ROOT / "data" / "results" / "trajnew"

# (label, metric key, unit, meaning)
_METRIC_ROWS: Sequence[tuple] = (
    ("SR", "sr", "%", "success rate (MeanflowVLN `sr`)"),
    ("OSR", "oracle_sr", "%", "oracle success rate (`oracle_sr`)"),
    ("SPL", "spl_percent", "%", "success weighted by path length (`spl_percent`)"),
    ("GP", "gp", "m", "goal progress, `gt_net_length - distance_to_goal`"),
    ("OGP", "oracle_gp", "m", "oracle goal progress (best point on the path)"),
    ("IoU", "iou", "", "final inscribed-circle IoU (last step, not averaged)"),
    ("Success", "success", "", "0/1 success indicator"),
    ("Oracle success", "oracle_success", "", "0/1 any-step IoU threshold indicator"),
    ("Distance to goal", "distance_to_goal", "m", "final centre-to-goal-centre distance"),
    ("SPL (0-1)", "spl", "", "unscaled SPL"),
    ("Path length (TL)", "path_length", "m", "predicted centre trajectory length"),
    ("GT length", "gt_length", "m", "ground-truth centre trajectory length"),
    ("GT net length", "gt_net_length", "m", "straight start-centre to goal-centre distance"),
)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MeanflowVLN-style report for a traj_new evaluation run.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Evaluation result directory (default: data/results/trajnew/<split>).",
    )
    parser.add_argument(
        "--results-root",
        default=str(_DEFAULT_RESULTS_ROOT),
        help="Root under which <split> result directories live.",
    )
    parser.add_argument(
        "--split",
        default="val_unseen",
        help="Split used to locate the default output directory.",
    )
    parser.add_argument(
        "--summary",
        default=None,
        help="Explicit summary.json path (overrides --output-dir/--split).",
    )
    parser.add_argument(
        "--per-episode",
        action="store_true",
        help="Include a per-episode table (read from rank_*/episodes.jsonl).",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=25,
        help="Max per-episode rows to print (0 or negative = all).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Write the Markdown report to this path instead of printing it.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the raw summary.json payload as JSON instead of a report.",
    )
    return parser.parse_args(argv)


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return payload


def _iter_episodes(output_dir: Path) -> Iterable[Dict[str, Any]]:
    """Yield episode records from all rank directories, one per episode key."""

    records: Dict[str, Dict[str, Any]] = {}
    for rank_dir in sorted(Path(output_dir).glob("rank_[0-9][0-9][0-9][0-9][0-9]")):
        records_path = rank_dir / "episodes.jsonl"
        if not records_path.is_file():
            continue
        with records_path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(record, dict):
                    continue
                key = str(record.get("episode_key") or f"{rank_dir.name}:{len(records)}")
                records[key] = record
    yield from records.values()


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)):
        return f"{float(value):.4f}"
    return "-" if value is None else str(value)


def _metric(record: Mapping[str, Any], key: str) -> Any:
    metrics = record.get("metrics")
    if isinstance(metrics, Mapping):
        return metrics.get(key)
    return None


def _meanflow_line(metrics: Mapping[str, Any]) -> str:
    return (
        f"SR: {metrics.get('sr', float('nan')):.2f} | "
        f"OSR: {metrics.get('oracle_sr', float('nan')):.2f} | "
        f"SPL: {metrics.get('spl_percent', float('nan')):.2f} | "
        f"GP: {metrics.get('gp', float('nan')):.2f} | "
        f"OGP: {metrics.get('oracle_gp', float('nan')):.2f} | "
        f"TL: {metrics.get('path_length', float('nan')):.2f} | "
        f"GT_length: {metrics.get('gt_length', float('nan')):.2f} | "
        f"IoU: {metrics.get('iou', float('nan')):.4f}"
    )


def build_report(
    summary: Mapping[str, Any],
    output_dir: Path,
    *,
    per_episode: bool = False,
    max_rows: int = 25,
) -> str:
    """Build the Markdown report text."""

    metrics = dict(summary.get("metrics") or {})
    lines: List[str] = []
    lines.append("# traj_new evaluation report")
    lines.append("")
    lines.append(f"- Split: `{summary.get('split', output_dir.name)}`")
    lines.append(f"- Results: `{output_dir}`")
    lines.append(f"- Status: `{summary.get('status', 'unknown')}`")
    lines.append(
        f"- Episodes: planned `{summary.get('expected_episode_count', '?')}`, "
        f"ok `{summary.get('ok_episode_count', '?')}`, "
        f"errors `{summary.get('error_episode_count', '?')}`, "
        f"records `{summary.get('unique_record_count', '?')}`"
    )
    lines.append("")
    lines.append("## Aggregate metrics")
    lines.append("")
    lines.append("| Metric | Value | Meaning |")
    lines.append("| --- | ---: | --- |")
    for label, key, unit, meaning in _METRIC_ROWS:
        if key not in metrics:
            continue
        value = f"{float(metrics[key]):.4f}"
        if unit:
            value += f" {unit}"
        lines.append(f"| {label} | {value} | {meaning} |")
    if not metrics:
        lines.append("| (none) | - | no successful episode records |")
    lines.append("")
    lines.append("```text")
    lines.append(_meanflow_line(metrics))
    lines.append("```")
    lines.append("")

    if per_episode:
        records = list(_iter_episodes(output_dir))
        records.sort(key=lambda record: int(record.get("episode_index") or 0))
        shown = records if max_rows <= 0 else records[:max_rows]
        lines.append("## Per-episode")
        lines.append("")
        lines.append(
            "| Episode | Steps | Terminated by | IoU | Success | SPL % | GP (m) |"
        )
        lines.append("| --- | ---: | --- | ---: | ---: | ---: | ---: |")
        for record in shown:
            lines.append(
                "| {episode} | {steps} | {terminated} | {iou} | {success} | "
                "{spl} | {gp} |".format(
                    episode=str(record.get("episode_key", "?")),
                    steps=_fmt(record.get("steps_taken")),
                    terminated=str(record.get("terminated_by", "?")),
                    iou=_fmt(_metric(record, "iou")),
                    success=_fmt(_metric(record, "success")),
                    spl=_fmt(_metric(record, "spl_percent")),
                    gp=_fmt(_metric(record, "gp")),
                )
            )
        if len(records) > len(shown):
            lines.append("")
            lines.append(f"_Showing {len(shown)} of {len(records)} episodes._")
        lines.append("")

    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.summary:
        summary_path = Path(args.summary).expanduser().resolve()
    elif args.output_dir:
        summary_path = Path(args.output_dir).expanduser().resolve() / "summary.json"
    else:
        summary_path = (
            Path(args.results_root).expanduser().resolve() / args.split / "summary.json"
        )

    if not summary_path.is_file():
        print(f"error: summary.json not found at {summary_path}", file=sys.stderr)
        print(
            "hint: run trajnew/scripts/evaluate.py first, or pass --output-dir "
            "/ --summary.",
            file=sys.stderr,
        )
        return 2

    try:
        summary = _load_json(summary_path)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"error: cannot read {summary_path}: {error}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    output_dir = summary_path.parent
    report = build_report(
        summary,
        output_dir,
        per_episode=bool(args.per_episode),
        max_rows=args.rows,
    )

    if args.out:
        out_path = Path(args.out).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
        print(f"wrote {out_path}")
        print()
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
