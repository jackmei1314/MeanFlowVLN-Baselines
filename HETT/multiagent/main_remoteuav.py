"""HETT training/eval entry point adapted to RemoteUAV (meanflowVLN data protocol)."""
import os
import json
import time
import numpy as np
from collections import defaultdict

import torch
import torch.distributed as dist

import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)  # allow `import agent/env`
sys.path.append(os.path.dirname(HERE))  # HETT root: allow `multiagent.*`

from utils.misc import set_random_seed
from utils.logger import write_to_record_file, print_progress, timeSince
from utils.distributed import init_distributed, is_default_gpu

from agent import NavCMTAgent
from remoteuav.env import RemoteUAVBatch
from parser import parse_args

from torch.utils.data.dataloader import DataLoader

CHECKPOINT_DIR = os.environ.get(
    "REMOTEUAV_CHECKPOINT_DIR",
    os.path.join(os.path.dirname(HERE), "checkpoints", "remoteuav"),
)


def get_tokenizer(args):
    from transformers import AutoTokenizer
    from defaultpaths import BERT_DIR
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path or BERT_DIR)
    return tokenizer


def build_train_dataset(args, rank=0):
    dataset_class = RemoteUAVBatch
    train_env = dataset_class(
        'train_seen', args,
        batch_size=args.batch_size,
        seed=args.seed + rank,
        rank=rank,
        world_size=args.world_size,
    )

    val_envs = {}
    for split in ['val_seen', 'val_unseen']:
        val_envs[split] = dataset_class(
            split, args,
            batch_size=args.batch_size,
            seed=args.seed + rank,
            rank=rank,
            world_size=1,
        )
    return train_env, val_envs


def build_val_dataset(args, rank=0):
    dataset_class = RemoteUAVBatch
    val_envs = {}
    splits = [s for s in os.environ.get('EVAL_SPLITS', 'val_seen,val_unseen').split(',') if s]
    for split in splits:
        val_envs[split] = dataset_class(
            split, args,
            batch_size=args.batch_size,
            seed=args.seed + rank,
            rank=rank,
            world_size=1,
        )
    return val_envs


def _eval_env(agent_eval, env):
    agent_eval.logs = defaultdict(list)
    agent_eval.env = env
    loader = DataLoader(env, batch_size=1)
    agent_eval.test(loader, feedback='student')
    pred_results = agent_eval.get_results()
    score_summary, result = env.eval_metrics(pred_results)
    return score_summary, result


def train(args, train_env, val_envs, rank=-1):
    default_gpu = is_default_gpu(args)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    if default_gpu:
        with open(os.path.join(CHECKPOINT_DIR, 'training_args.json'), 'w') as outf:
            json.dump(vars(args), outf, indent=4)
        record_file = os.path.join(CHECKPOINT_DIR, 'train.txt')
        write_to_record_file(str(args) + '\n\n', record_file)

    best_val = {'val_unseen': {"sr": 0., "state": ""}, 'val_seen': {"sr": 0., "state": ""}}

    torch.cuda.empty_cache()
    agent = NavCMTAgent(args, rank=rank)

    start_epoch = 0
    if args.checkpoint is not None:
        start_epoch = agent.load(os.path.join(args.checkpoint))
        if default_gpu:
            write_to_record_file(
                "\nLOAD the model from {}, epoch {}".format(args.checkpoint, start_epoch), record_file)

    start = time.time()
    for idx in range(start_epoch, args.epochs):
        agent.logs = defaultdict(list)
        agent.env = train_env
        loader = DataLoader(agent.env, batch_size=1)
        agent.train(loader, args.log_every, feedback=args.feedback, nss_w_weighting=1)

        if not default_gpu:
            torch.cuda.empty_cache()
            continue

        mean = lambda k: sum(agent.logs[k]) / max(len(agent.logs[k]), 1)
        write_to_record_file(
            "\nIL_loss %.4f direction_loss %.4f progress_loss %.4f goal_predict_loss %.4f altitude_loss %.4f goal_refine_loss %.4f\nstage %.4f %.4f %.4f" % (
                mean('IL_loss'), mean('direction_loss'), mean('progress_loss'), mean('goal_predict_loss'),
                mean('altitude_loss'), mean('goal_refine_loss'), mean('stage1_step'), mean('stage2_step'), mean('stage2_rotate')), record_file)

        loss_str = "\nepoch {}".format(idx)
        agent.save(idx, os.path.join(CHECKPOINT_DIR, "latest"))
        agent_eval = NavCMTAgent(args, rank=rank, allow_ngpus=False)
        print("Loaded the listener model at epoch %d from %s" % (
            agent_eval.load(os.path.join(CHECKPOINT_DIR, "latest")),
            os.path.join(CHECKPOINT_DIR, "latest")))

        for env_name, env in val_envs.items():
            score_summary, _ = _eval_env(agent_eval, env)
            loss_str += "\n%s " % env_name
            for metric, val in score_summary.items():
                loss_str += ', %s: %.2f' % (metric, val)
            if env_name in best_val and score_summary['sr'] >= best_val[env_name]['sr']:
                best_val[env_name]['sr'] = score_summary['sr']
                best_val[env_name]['state'] = 'Epoch %d %s' % (idx, loss_str)
                agent_eval.save(idx, os.path.join(CHECKPOINT_DIR, "best_%s" % env_name))

        write_to_record_file(
            ('\n%s (%d %d%%) %s' % (
                timeSince(start, float(idx + 1) / args.epochs), idx + 1,
                float(idx + 1) / args.epochs * 100, loss_str)), record_file)
        write_to_record_file("BEST RESULT TILL NOW", record_file)
        for env_name in best_val:
            write_to_record_file(env_name + ' | ' + best_val[env_name]['state'], record_file)
        torch.cuda.empty_cache()


def valid(args, val_envs, rank=-1):
    default_gpu = is_default_gpu(args)
    if not default_gpu:
        return
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    agent_eval = NavCMTAgent(args, rank=rank, allow_ngpus=False)
    epoch = agent_eval.load(args.checkpoint)
    print("Loaded the listener model at epoch %d from %s" % (epoch, args.checkpoint))
    loss_str = "\nepoch {}".format(epoch)

    with open(os.path.join(CHECKPOINT_DIR, 'validation_args.json'), 'w') as outf:
        json.dump(vars(args), outf, indent=4)
    record_file = os.path.join(CHECKPOINT_DIR, 'valid.txt')

    for env_name, env in val_envs.items():
        score_summary, _ = _eval_env(agent_eval, env)
        loss_str += "\n%s " % env_name
        for metric, val in score_summary.items():
            loss_str += ', %s: %.2f' % (metric, val)
        print("%s %s" % (env_name, score_summary))
    write_to_record_file(('\n%s' % loss_str), record_file)


def main():
    args = parse_args()
    if getattr(args, 'tokenizer_path', None) is None:
        from defaultpaths import BERT_DIR
        args.tokenizer_path = BERT_DIR

    rank = 0
    if args.world_size > 1:
        rank = init_distributed(args)
        args.local_rank = rank
        torch.cuda.set_device(args.local_rank)
    set_random_seed(args.seed + rank)

    if args.mode == 'train':
        train_env, val_envs = build_train_dataset(args, rank=rank)
        train(args, train_env, val_envs, rank=rank)
    elif args.mode == 'eval':
        val_envs = build_val_dataset(args, rank=rank)
        valid(args, val_envs, rank=rank)


if __name__ == '__main__':
    main()
