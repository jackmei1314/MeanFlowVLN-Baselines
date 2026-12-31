#!/usr/bin/env python3
"""Evaluate a policy on the RemoteUAV ``traj_new`` dataset.

Uses the official :class:`satnav.evaluation.Evaluator` for rollout bookkeeping
(episode planning, resume, per-episode JSONL, aggregation) and the traj_new
task / measures for MeanflowVLN-parity metrics.

Examples
--------
Smoke test with the built-in goal follower (2 episodes)::

    CUDA_VISIBLE_DEVICES="" python trajnew/scripts/evaluate.py \
        --split val_unseen --limit 2 --max-steps 15

Full split, resumable::

    CUDA_VISIBLE_DEVICES="" python trajnew/scripts/evaluate.py \
        --split val_unseen --resume

Results land in ``data/results/trajnew/<split>/`` by default; the aggregate is
written to ``summary.json`` there.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

# Make the repository root importable when this file is executed directly
# (`python trajnew/scripts/evaluate.py` puts only trajnew/scripts on sys.path).
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from omegaconf import open_dict  # noqa: E402

from satnav.core.config import load_config  # noqa: E402
from satnav.core.env import Env  # noqa: E402
from satnav.evaluation import (  # noqa: E402
    EvaluationConfig,
    Evaluator,
    ResumeRequiredError,
)

from trajnew.measures import DEFAULT_IOU_THRESHOLD  # noqa: E402
from trajnew.policies.goal_follower import GoalFollowerPolicy  # noqa: E402

_DEFAULT_CONFIG = _REPO_ROOT / "trajnew" / "configs" / "traj_new_eval.yaml"
_DEFAULT_RESULTS_ROOT = _REPO_ROOT / "data" / "results" / "trajnew"

# MeanflowVLN's reporting table: (label, key, unit).
_REPORT_ROWS: Sequence[tuple] = (
    ("SR", "sr", "%"),
    ("OSR", "oracle_sr", "%"),
    ("SPL", "spl_percent", "%"),
    ("GP", "gp", "m"),
    ("OGP", "oracle_gp", "m"),
    ("IoU", "iou", ""),
    ("Success", "success", ""),
    ("Oracle success", "oracle_success", ""),
    ("Distance to goal", "distance_to_goal", "m"),
    ("Trajectory length", "path_length", "m"),
    ("GT length", "gt_length", "m"),
    ("GT net length", "gt_net_length", "m"),
)


def _cfg(config: Any, dotted_path: str, default: Any = None) -> Any:
    """Read ``a.b.c`` from an OmegaConf/dict config without raising."""

    node: Any = config
    for part in dotted_path.split("."):
        if node is None:
            return default
        try:
            if isinstance(node, dict):
                node = node.get(part)
            else:
                node = getattr(node, part)
        except (AttributeError, KeyError, TypeError):
            return default
    return default if node is None else node


def _build_dataset(config: Any) -> Any:
    """Instantiate the traj_new dataset (which owns the annotation format)."""

    try:
        from trajnew.dataset import TrajNewDataset
    except ImportError as error:  # pragma: no cover - depends on teammate timing
        raise SystemExit(
            "trajnew/dataset.py is not available yet "
            f"({error}); cannot build the traj_new dataset."
        ) from error

    dataset_config = getattr(config, "DATASET", config)
    try:
        return TrajNewDataset(dataset_config)
    except TypeError:
        # Tolerate an implementation that expects the full config object.
        return TrajNewDataset(config)


def _build_policy(config: Any, args: argparse.Namespace) -> Any:
    if str(args.policy) == "gt":
        from trajnew.policies.gt_follower import GTPathFollowerPolicy

        return GTPathFollowerPolicy(verbose=bool(args.verbose))

    if str(args.policy) == "teacher7":
        from trajnew.policies.teacher_follower import SevenActionTeacherFollowerPolicy

        return SevenActionTeacherFollowerPolicy(
            forward_step_m=float(_cfg(config, "SIMULATOR.FORWARD_STEP_SIZE", 10.0)),
            forward_step_large_m=float(_cfg(config, "SIMULATOR.FORWARD_STEP_SIZE_LARGE", 50.0)),
            turn_angle_deg=float(_cfg(config, "SIMULATOR.TURN_ANGLE", 15.0)),
            altitude_step_m=float(_cfg(config, "SIMULATOR.ALTITUDE_STEP_SMALL", 10.0)),
            min_altitude_m=float(_cfg(config, "SIMULATOR.MIN_ALTITUDE", 10.0)),
            max_altitude_m=float(_cfg(config, "SIMULATOR.MAX_ALTITUDE", 650.0)),
            verbose=bool(args.verbose),
        )

    if str(args.policy) == "teacher":
        from trajnew.policies.teacher_follower import DiscreteTeacherFollowerPolicy

        return DiscreteTeacherFollowerPolicy(
            forward_step_m=float(_cfg(config, "SIMULATOR.FORWARD_STEP_SIZE", 10.0)),
            turn_angle_deg=float(_cfg(config, "SIMULATOR.TURN_ANGLE", 15.0)),
            verbose=bool(args.verbose),
        )

    mode = args.policy_mode or str(_cfg(config, "POLICY.MODE", "continuous"))
    return GoalFollowerPolicy(
        iou_threshold=float(
            _cfg(config, "TASK.IOU_THRESHOLD", DEFAULT_IOU_THRESHOLD)
        ),
        mode=str(mode),
        turn_angle=float(_cfg(config, "SIMULATOR.TURN_ANGLE", 15.0)),
        altitude_step=float(_cfg(config, "SIMULATOR.ALTITUDE_STEP", 50.0)),
        max_altitude_m=float(_cfg(config, "SIMULATOR.MAX_ALTITUDE", 650.0)),
        forward_gain=float(_cfg(config, "POLICY.FORWARD_GAIN", 1.0)),
        verbose=bool(args.verbose),
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a policy on the traj_new dataset (SatNav Evaluator).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default=str(_DEFAULT_CONFIG),
        help="traj_new evaluation YAML.",
    )
    parser.add_argument(
        "--split",
        default=None,
        help="Dataset split; overrides DATASET.SPLIT (default: from config).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Result directory (default: data/results/trajnew/<split>).",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Skip the first N planned episodes.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate at most N episodes (<=0 means all).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Per-episode step cap; overrides ENVIRONMENT.MAX_EPISODE_STEPS.",
    )
    parser.add_argument(
        "--policy",
        default="goal_follower",
        choices=("goal_follower", "gt", "teacher", "teacher7"),
        help="Policy to evaluate.",
    )
    parser.add_argument(
        "--policy-mode",
        default=None,
        choices=("continuous", "discrete"),
        help="Action space for the goal follower (default: POLICY.MODE).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip episodes already present in the output directory.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop at the first episode error.",
    )
    parser.add_argument(
        "--fail-on-episode-error",
        action="store_true",
        help="Raise after aggregation if any episode recorded an error.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print one line per goal-follower action.",
    )
    return parser.parse_args(argv)


def _print_summary(summary: Dict[str, Any], output_dir: Path) -> None:
    metrics: Dict[str, float] = dict(summary.get("metrics") or {})
    print()
    print("=" * 72)
    print("traj_new evaluation complete")
    print(f"  output dir            : {output_dir}")
    print(f"  status                : {summary.get('status')}")
    print(f"  episodes (planned)    : {summary.get('expected_episode_count')}")
    print(f"  episodes (ok / error) : {summary.get('ok_episode_count')} / "
          f"{summary.get('error_episode_count')}")
    print(f"  records               : {summary.get('unique_record_count')}")
    print("-" * 72)
    for label, key, unit in _REPORT_ROWS:
        if key not in metrics:
            continue
        suffix = f" {unit}" if unit else ""
        print(f"  {label:<22s}: {metrics[key]:11.4f}{suffix}")
    print("-" * 72)
    print(
        "  all metrics: "
        + ", ".join(f"{key}={value:.4f}" for key, value in sorted(metrics.items()))
    )
    print(f"  summary.json: {output_dir / 'summary.json'}")
    print("=" * 72)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    config_path = Path(args.config).expanduser().resolve()
    if not config_path.is_file():
        print(f"error: config not found: {config_path}", file=sys.stderr)
        return 2
    config = load_config(str(config_path))

    split = args.split or str(_cfg(config, "DATASET.SPLIT", "val_unseen"))
    with open_dict(config):
        config.DATASET.SPLIT = split

    limit = args.limit if (args.limit is None or args.limit > 0) else None
    if args.offset < 0:
        print("error: --offset must be >= 0", file=sys.stderr)
        return 2
    if args.max_steps is not None and args.max_steps <= 0:
        print("error: --max-steps must be > 0", file=sys.stderr)
        return 2
    if args.max_steps is not None:
        # ``Env`` enforces ENVIRONMENT.MAX_EPISODE_STEPS itself, so the cap has to
        # be written into the config *before* the environment is built (setting
        # ``EvaluationConfig.max_steps`` alone can only shorten an episode).
        with open_dict(config):
            if "ENVIRONMENT" not in config:
                config.ENVIRONMENT = {}
            config.ENVIRONMENT.MAX_EPISODE_STEPS = int(args.max_steps)

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else (_DEFAULT_RESULTS_ROOT / split).resolve()
    )

    try:
        dataset = _build_dataset(config)
        environment = Env(config, dataset=dataset)
    except SystemExit:
        raise
    except Exception as error:  # pragma: no cover - defensive CLI surface
        print(f"error: could not build the traj_new environment: {error}", file=sys.stderr)
        return 2

    policy = _build_policy(config, args)
    evaluation_config = EvaluationConfig(
        output_dir=output_dir,
        split=split,
        policy_id=str(args.policy),
        offset=args.offset,
        limit=limit,
        max_steps=args.max_steps,
        resume=bool(args.resume),
        fail_fast=bool(args.fail_fast),
        fail_on_episode_error=bool(args.fail_on_episode_error),
    )
    evaluator = Evaluator(
        environment=environment,
        policy=policy,
        config=evaluation_config,
    )

    try:
        summary = evaluator.run()
    except ResumeRequiredError as error:
        print(f"error: {error}", file=sys.stderr)
        print("hint: pass --resume to continue an existing run.", file=sys.stderr)
        return 2
    except KeyboardInterrupt:  # pragma: no cover - interactive
        print("interrupted; partial results are kept for --resume", file=sys.stderr)
        return 130

    _print_summary(dict(summary), output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
