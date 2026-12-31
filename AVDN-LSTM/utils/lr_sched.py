# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math

def adjust_learning_rate(optimizer_list, epoch, args):
    """Decay the learning rate with half-cycle cosine after warmup"""
    if epoch < args.warmup_epochs:
        lr = args.lr * epoch / args.warmup_epochs 
    else:
        lr = args.min_lr + (args.lr - args.min_lr) * 0.5 * \
            (1. + math.cos(math.pi * (epoch - args.warmup_epochs) / (args.end_epoch - args.warmup_epochs)))
    for optimizer in optimizer_list:
        for param_group in optimizer.param_groups:
            if "lr_scale" in param_group:
                param_group["lr"] = lr * param_group["lr_scale"]
            else:
                param_group["lr"] = lr
    return lr


def warmUpLearningRate(max_num_epochs,warm_up_epochs=1,base_lr=1e-5,min_lr=1e-6,scheduler='cosine'):
    lr_milestones = [20, 40]
    # MultiStepLR without warm up
    finnalScheduler = lambda epoch: 0.1 ** len([m for m in lr_milestones if m <= epoch])
    if scheduler == 'multistep':
        # warm_up_with_multistep_lr
        finnalScheduler = lambda epoch: (epoch + 1) / warm_up_epochs if epoch < warm_up_epochs else 0.1 ** len(
            [m for m in lr_milestones if m <= epoch])
    elif scheduler == 'step':
        # warm_up_with_step_lr
        gamma = 0.9
        stepsize = 1
        finnalScheduler = lambda epoch: (epoch + 1) / warm_up_epochs if epoch < warm_up_epochs \
            else gamma ** (((epoch - warm_up_epochs) / (max_num_epochs - warm_up_epochs)) // stepsize * stepsize)
    elif scheduler == 'cosine':
        # warm_up_with_cosine_lr
        finnalScheduler = lambda epoch: (epoch + 1) / warm_up_epochs if epoch < warm_up_epochs \
            else 0.5 * (math.cos((epoch - warm_up_epochs) / (max_num_epochs - warm_up_epochs) * math.pi) + 1)

    return finnalScheduler