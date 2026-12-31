"""Prompt-VLM navigation inference / smoke test.

This is the counterpart of ``main.py`` for the remote prompt-VLM policies.  It
loads one or more episodes from a split, runs the navigation loop implemented by
``NavCMTAgent.prompt_rollout`` and reports the official ``eval_metrics`` numbers.

Examples
--------
Dry run (no network, checks the whole loop)::

    /home/my123/anaconda3/envs/Detectron2/bin/python eval_promptvlm.py \
        --root_dir /home/my123/Documents/RemoteUAV/datasets \
        --dataset_type data_small_pre --vlm_split val_unseen \
        --vlm_num_episodes 1 --vlm_dry_run

Live DeepSeek run (the key is registered in PromptVLMBase.py)::

    /home/my123/anaconda3/envs/Detectron2/bin/python eval_promptvlm.py \
        --root_dir /home/my123/Documents/RemoteUAV/datasets \
        --dataset_type data_small_pre --nav_model deepseek \
        --vlm_num_episodes 2 --vlm_max_calls 100

Switching model is a hyper-parameter, the key follows the model name::

    --nav_model glm      # GLM-5.3-FlashX, key from GLM_API_KEY or the registry
    --nav_model qwen     # qwen-38-flash, key from DASHSCOPE_API_KEY or the registry
"""
import argparse
import json
import os
import random
import time
import traceback

import numpy as np

from agent import NavCMTAgent
from env_mapdataset import SimulatorBatchMap, SimulatorMapDataSet
from parser import parse_args
from PromptRegistry import build_prompt_model, resolve_model_name
from PromptVLMBase import API_KEY_ENV_VARS
from PromptVLMPolicy import PromptVLMPolicy


def _jsonable(obj):
    """Recursively convert numpy / torch containers into JSON-friendly values."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _write_json(path, payload):
    with open(path, 'w') as f:
        json.dump(_jsonable(payload), f, indent=2)


def _episode_payload(traj):
    keep = ['instr_id', 'instructions', 'des_object_name', 'ended_by',
            'traveled_m', 'max_steps', 'final_progress', 'gt_progress',
            'vlm_choices', 'vlm_summary', 'map_limit_m', 'max_radial_m',
            'radial_m', 'start_altitude_m', 'goal_altitude_m',
            'range_hint_m', 'range_hint_kind']
    out = {key: traj.get(key) for key in keep if key in traj}
    out['path_corners'] = [
        {'step': i, 'corners': corners, 'heading': heading}
        for i, (corners, heading) in enumerate(traj.get('path_corners', []))
    ]
    out['actions'] = []
    for record in traj.get('actions', []):
        out['actions'].append({k: v for k, v in record.items() if k != 'messages'})
    return out


def main():
    args = parse_args()
    args.batch_size = 1  # prompt_rollout is intentionally single-episode

    # Reproducibility: fix the process RNGs as well as the dataset split seed.
    # The VLM backend gets its own ``--vlm_seed`` (passed below) because the
    # provider's decoder is the only truly external source of randomness.
    random.seed(int(args.seed))
    np.random.seed(int(args.seed) % (2 ** 32))

    run_tag = '{}__{}'.format(str(args.nav_model).lower(), args.vlm_split)
    run_dir = os.path.join(args.pred_dir, 'vlm_eval', time.strftime('%Y%m%d_%H%M%S') + '_' + run_tag)

    model = None
    if not args.vlm_dry_run:
        model = build_prompt_model(
            args.nav_model,
            api_key=args.vlm_api_key,
            model_id=args.vlm_model_id,
            base_url=args.vlm_base_url,
            temperature=args.vlm_temperature,
            max_tokens=args.vlm_max_tokens,
            timeout=args.vlm_timeout,
            max_retries=args.vlm_max_retries,
            seed=args.vlm_seed,
            reasoning_effort=args.vlm_reasoning_effort,
            extra_payload=args.vlm_extra_payload,
        )
        print('[eval] model: {}'.format(model.describe()))
        if not model.api_key:
            envs = ', '.join(API_KEY_ENV_VARS.get(resolve_model_name(args.nav_model), ()))
            print('[eval] ERROR: no API key for --nav_model {}. Pass --vlm_api_key, set one of [{}], '
                  'or edit API_KEYS in PromptVLMBase.py.'.format(args.nav_model, envs))
            raise SystemExit(2)
        if args.vlm_health_check:
            t0 = time.time()
            try:
                reply = model.health_check()
            except Exception as exc:
                print('[eval] ERROR: health check failed for {}: {}'.format(args.nav_model, exc))
                raise SystemExit(2)
            print('[eval] health check ok in {:.2f}s: {!r}'.format(time.time() - t0, reply.get('text')))
    else:
        print('[eval] dry run: scripted choices, no network calls')

    os.makedirs(run_dir, exist_ok=True)
    print('[eval] run_dir = {}'.format(run_dir))

    policy = PromptVLMPolicy(
        args,
        model=model,
        history_len=args.vlm_history_len,
        dry_run=args.vlm_dry_run,
        annotate=bool(args.vlm_annotate),
        annotate_style=getattr(args, 'vlm_annotate_style', 'arrows'),
        max_calls=args.vlm_max_calls,
        log_path=os.path.join(run_dir, 'chat_log.jsonl'),
        keep_prompts=args.vlm_keep_prompts,
        frame_dir=(os.path.join(run_dir, 'frames') if int(getattr(args, 'vlm_save_frames', 0)) else None),
        verbose=bool(args.vlm_verbose),
    )

    dataset = SimulatorBatchMap(
        args.val_anno_dir,
        args.val_dataset_dir,
        [args.vlm_split],
        seed=args.seed,
        iou=args.iou_thresheld,
    )
    n_total = len(dataset)
    start = max(0, int(args.vlm_start_index))
    end = n_total if args.vlm_num_episodes <= 0 else min(n_total, start + int(args.vlm_num_episodes))
    indices = list(range(start, end))
    print('[eval] split={} episodes={} (of {}), max_steps={} per episode'.format(
        args.vlm_split, indices, n_total, args.prompt_max_action_len))

    results = {}
    failures = []
    started = time.time()
    for count, idx in enumerate(indices, 1):
        episode_started = time.time()
        item = dataset[idx]
        env = SimulatorMapDataSet(
            [item],
            seg_dir=args.save_seg_label_file_path,
            dataset_type=args.dataset_type,
            num_queries=args.num_queries,
            is_load=None,
            is_load_seg=False,
            use_detect=False,
            use_seg=False,
            dataset_dir=args.train_dataset_dir,
        )
        agent = NavCMTAgent(args)
        agent.env = env
        agent.env_name = args.vlm_split
        agent.use_detect = False
        agent.use_seg = False
        agent.feedback = 'student'
        agent.vlm_policy = policy

        print('\n[eval] episode {}/{} | idx={} | {}__{}'.format(
            count, len(indices), idx, item['map_name'], item['route_index']))
        try:
            trajs = agent.rollout(not_in_train=True)
        except Exception as exc:  # keep going: one bad episode must not kill the sweep
            traceback.print_exc()
            failures.append({'idx': idx, 'instr_id': '{}__{}'.format(item['map_name'], item['route_index']),
                             'error': repr(exc)})
            continue

        for traj in trajs:
            results[traj['instr_id']] = traj
            _write_json(os.path.join(run_dir, 'traj_{}.json'.format(traj['instr_id'])), _episode_payload(traj))
        print('[eval] episode {} finished in {:.1f}s | choices={} | final_progress={:.3f}'.format(
            count, time.time() - episode_started,
            [t.get('choice') for t in trajs[0].get('actions', [])],
            trajs[0].get('final_progress', 0.0)))

    metrics = {}
    eval_result = []
    if results:
        metrics, eval_result = dataset.eval_metrics(results)
        print('\n[eval] metrics: {}'.format(json.dumps(_jsonable(metrics), indent=2)))
    else:
        print('\n[eval] no successful episode, nothing to evaluate')

    summary = {
        'config': {
            'nav_model': args.nav_model,
            'model_id': getattr(model, 'model_id', None) if model is not None else 'dry_run',
            'split': args.vlm_split,
            'max_action_len': args.max_action_len,
            'prompt_max_action_len': args.prompt_max_action_len,
            'vlm_max_steps': getattr(args, 'vlm_max_steps', None),
            'vlm_map_limit': getattr(args, 'vlm_map_limit', None),
            'vlm_map_limit_factor': getattr(args, 'vlm_map_limit_factor', None),
            'vlm_range_hint': getattr(args, 'vlm_range_hint', None),
            'vlm_save_frames': int(getattr(args, 'vlm_save_frames', 0)),
            'history_len': args.vlm_history_len,
            'num_directions': args.vlm_num_directions,
            'length_ratios': list(args.vlm_length_ratios),
            'include_l0': bool(getattr(args, 'vlm_include_l0', False)),
            'altitude_mode': args.vlm_altitude_mode,
            'temperature': args.vlm_temperature,
            'vlm_seed': args.vlm_seed,
            'dataset_seed': args.seed,
            'annotate': bool(args.vlm_annotate),
            'annotate_style': getattr(args, 'vlm_annotate_style', 'arrows'),
            'enhance': bool(int(args.vlm_enhance)),
            'episodes': indices,
            'elapsed_s': time.time() - started,
        },
        'policy': policy.summary(),
        'metrics': metrics,
        'failures': failures,
    }
    _write_json(os.path.join(run_dir, 'summary.json'), summary)
    _write_json(os.path.join(run_dir, 'eval_results.json'), eval_result)
    print('[eval] wrote {}'.format(run_dir))
    if failures:
        print('[eval] WARNING: {} episode(s) failed, see summary.json'.format(len(failures)))


if __name__ == '__main__':
    main()
