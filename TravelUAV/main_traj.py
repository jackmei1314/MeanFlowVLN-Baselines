import warnings
warnings.filterwarnings("ignore")  # 全局忽略所有警告
import os
# os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TOKENIZERS_PARALLELISM"] = "true"
import json
import time
import numpy as np
from collections import defaultdict
import tqdm
import torch
import torch.distributed as dist
# from tensorboardX import SummaryWriter
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))    #先加入绝对路径，否则会报错，注意__file__表示的是当前执行文件的路径
from utils.misc import set_random_seed
from utils.logger import write_to_record_file, print_progress, timeSince
from utils.distributed import init_distributed, is_default_gpu
from utils.distributed import all_gather, merge_dist_results
# from transformers import RobertaModel,RobertaTokenizerFast
from agent import NavCMTAgent
from env_mapdataset import ANDHNavBatchMap,SimulatorAVDN,simple_cat_collate
from parser import parse_args
import random
import torch.backends.cudnn as cudnn
# import torch.multiprocessing as mp
# import loratorch as lora
import utils.lr_sched as lr_sched
torch.set_printoptions(precision=16)
# from torch.cuda.amp import autocast, GradScaler
# # Mixed precision training setup
# scaler = GradScaler()


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed(seed)
    cudnn.deterministic = True
    cudnn.benchmark =  False

setup_seed(114514)

def build_dataset(args, rank=0, is_test=False):
    train_env = None
    if not args.inference:
        train_env = ANDHNavBatchMap(
            args.train_anno_dir,
            args.train_dataset_dir,
            ['train'],
            seed=args.seed + rank,
            iou=args.iou_thresheld)

    train_full_traj_env = None
    if args.inference:
        val_env_names = [s.strip() for s in args.eval_splits.split(',') if s.strip()]
    else:
        val_env_names = ['val_unseen']

    val_envs = {}
    for split in val_env_names:
        val_env = ANDHNavBatchMap(
            args.val_anno_dir,
            args.val_dataset_dir,
            [split],
            seed=args.seed,
            iou=args.iou_thresheld)
        if getattr(args, 'limit', 0) > 0:
            val_env.data_list = val_env.data_list[:args.limit]
        val_envs[split] = val_env

    val_full_traj_envs = None

    return train_env, train_full_traj_env, val_envs, val_full_traj_envs


def save_model(model, optimizer_list, epoch, path):
    the_dir, _ = os.path.split(path)
    os.makedirs(the_dir, exist_ok=True)
    states = {
                'epoch': epoch + 1,
                'model': model.state_dict(),
                'optimizer_llamauav': optimizer_list[0].state_dict(),
                'optimizer_traj': optimizer_list[1].state_dict(),
                # 'optimizer_action': optimizer_list[2].state_dict(),
                # 'optimizer_compensite_action': optimizer_list[0].state_dict(),
                # 'lora_layers': lora.lora_state_dict(model)
            }
    torch.save(states,path)
    

def load_model(model,optimizer_list,path):
    ''' Loads parameters (but not training state) '''
    all_states = torch.load(path,map_location='cpu')
    optimizer_list[0].load_state_dict(all_states['optimizer_llamauav'])
    optimizer_list[1].load_state_dict(all_states['optimizer_traj'])
    # optimizer_list[2].load_state_dict(all_states['optimizer_action'])
    epoch = all_states['epoch']
    # epoch = 0

    load_states = all_states['model']
    agent_model_dict = model.state_dict()
    # print(agent_model_dict.keys())
    agent_state_dict = {}
    agent_count_n = 0
    for k,v in load_states.items():
        # if 'temporal_fusion_model' in k or 'cross_model' in k or 'head_model' in k or 'dire_model' in k:
        #     k = 'action_model.' + k

        if( k in agent_model_dict.keys()) and (v.shape == agent_model_dict[k].shape):
            agent_state_dict[k] = v
            agent_count_n += 1
        # else:
        #     print(k)
        # print(k)
        
    
    agent_model_dict.update(agent_state_dict)
    model.load_state_dict(agent_model_dict)
    print('loading model success, agent model match state number:',len(load_states),' ',agent_count_n)
    return model,optimizer_list,epoch
    

def test_once(agent, agent_optimizer_list, loader, env_name = 'no_name_provided', feedback='student', not_in_train = False, **kwargs):
    ''' Evaluate once on each instruction in the current environment '''
    agent.feedback = feedback
    agent.env_name = env_name

    agent.eval()

    agent.losses = []
    agent.results = {}
    agent.loss = 0
    with torch.no_grad():
        for idxx,batch_data in enumerate(loader):
            for kk in range(len(agent_optimizer_list)):
                agent_optimizer_list[kk].zero_grad()

            agent.env = SimulatorAVDN(batch_data, agent.args.batch_size, dataset_dir=agent.args.train_dataset_dir)
            for traj in agent.rollout(not_in_train=True, **kwargs): # loop for #batch times
                agent.loss = 0
                agent.results[traj['instr_id']] = traj

            if idxx % 10 == 0:
                print(idxx)


def train_once(agent, agent_optimizer_list, loader, feedback='student', nss_w_weighting = 1, **kwargs):
    ''' Train for a given number of epochs '''
    agent.feedback = feedback
    agent.train()
    # agent.eval()
    # agent.compensite_action_model.train()
    agent.losses = []
    for data_iter_step,batch_data in enumerate(loader):
        for kk in range(len(agent_optimizer_list)):
            agent_optimizer_list[kk].zero_grad()
        agent.loss = 0
        # print(batch_data.keys(),len(batch_data['map_name']),agent.args.batch_size)
        # print(batch_data['map_name'])
        agent.env = SimulatorAVDN(batch_data, agent.args.batch_size, dataset_dir=agent.args.train_dataset_dir)
        # fp16 training
        # with autocast():
        if feedback == 'teacher':
            agent.feedback = 'teacher'
            agent.rollout(train_ml=agent.args.teacher_weight, not_in_train=False, train_rl=False, nss_w = agent.args.nss_w*nss_w_weighting, **kwargs)
        elif feedback == 'student':  # agents in teacher and student separately
            agent.feedback = 'teacher'
            agent.rollout(train_ml=agent.args.ml_weight, not_in_train=False, train_rl=False, nss_w = 0, **kwargs)#self.args.nss_w*nss_w_weighting, **kwargs)
            agent.feedback = 'student'
            agent.rollout(train_ml=agent.args.ml_weight, not_in_train=False, train_rl=False, nss_w = agent.args.nss_w*nss_w_weighting, **kwargs)
        else:
            assert False
        
        agent.loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.parameters(), 40.)
        for kk in range(len(agent_optimizer_list)):
            agent_optimizer_list[kk].step()
        

        # Backward pass with mixed precision
        # scaler.scale(agent.loss).backward()
        # scaler.unscale_(agent_optimizer_list[0])
        # scaler.unscale_(agent_optimizer_list[1])
        # scaler.unscale_(agent_optimizer_list[2])
        # torch.nn.utils.clip_grad_norm_(agent.parameters(), 40.)
        # scaler.step(agent_optimizer_list[0])
        # scaler.step(agent_optimizer_list[1])
        # scaler.step(agent_optimizer_list[2])
        # scaler.update()

        if data_iter_step % 10 == 0:
            print(data_iter_step)

def train(agent, agent_optimizer_list, args, train_env, train_full_traj_env, val_envs, val_full_traj_envs, aug_env=None, rank=-1):
    default_gpu = is_default_gpu(args)
    best_val = {'val_seen': {"spl": 0., "state":""}, 'val_unseen': {"spl": 0., "state":""}}
    
    with open(os.path.join(args.log_dir, 'training_args.json'), 'w') as outf:
        json.dump(vars(args), outf, indent=4)

    record_file = os.path.join(args.log_dir, 'train.txt')
    write_to_record_file(str(args) + '\n\n', record_file)
    
    start_epoch = args.start_epoch
    end_epoch = args.end_epoch

    ##################################
    # training dataset
    if args.train_val_on_full:
        train_datasets = train_full_traj_env
    else:
        train_datasets = train_env

    train_loader = torch.utils.data.DataLoader(train_datasets, batch_size=args.batch_size, shuffle=True, num_workers=8, pin_memory=True, collate_fn=simple_cat_collate)

    # testing dataset
    test_dict = {}
    for env_name, env_data in val_envs.items():
        test_loader = torch.utils.data.DataLoader(env_data, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=0, collate_fn=simple_cat_collate)
        test_dict[env_name] = [env_data,test_loader]

    ##################################

    # resume file
    if args.resume_file is not None:
        agent,agent_optimizer_list,start_epoch = load_model(agent,agent_optimizer_list,os.path.join(args.resume_file))
        if default_gpu:
            write_to_record_file(
                "\nLOAD the model from {}, epoch {}".format(args.resume_file, start_epoch),
                record_file
            )
        
        ###################################
        loss_str = "epoch {}".format(start_epoch - 1)
        for env_name, env_and_loader in test_dict.items():
            env_data, test_loader = env_and_loader[0],env_and_loader[1]
            # Get validation distance from goal under test evaluation conditions
            # agent.logs = defaultdict(list)
            test_once(agent, agent_optimizer_list, test_loader, feedback='student')
            pred_results = agent.get_results()

            score_summary, result = env_data.eval_metrics(pred_results)
            loss_str += ", %s " % env_name

            # test_IL_loss = sum(agent.logs['IL_loss']) / max(len(agent.logs['IL_loss']), 1)
            # loss_str += ", %.4f " % test_IL_loss
            for metric, val in score_summary.items():
                loss_str += ', %s: %.2f' % (metric, val)

            if env_name in best_val:
                if score_summary['spl'] >= best_val[env_name]['spl']:
                    best_val[env_name]['spl'] = score_summary['spl']
                    best_val[env_name]['state'] = '%s' % (loss_str)

        write_to_record_file("RESUME, BEST RESULT TILL NOW", record_file)
        for env_name in best_val:
            write_to_record_file(env_name + ' | ' + best_val[env_name]['state'], record_file)
        ###################################
    
    # Start Training
    start = time.time()
    if default_gpu:
        if args.resume_file is not None:
            write_to_record_file(
                '\nListener training starts, start epoch: %s' % str(start_epoch), record_file
            )
        else:
            write_to_record_file(
                '\nListener training starts, start epoch: %s' % str(start_epoch + 1), record_file
            )

    for epoch in range(start_epoch, end_epoch):
        print('Training')
        agent.logs = defaultdict(list)

        
        train_once(agent, agent_optimizer_list, train_loader, feedback=args.feedback, nss_w_weighting = 1) 
        c_lr = lr_sched.adjust_learning_rate(agent_optimizer_list, epoch+1, args)

        IL_loss = sum(agent.logs['IL_loss']) / max(len(agent.logs['IL_loss']), 1)

        if args.resume_file is not None:
            count_time_epoch = (epoch - start_epoch) +1
        else:
            count_time_epoch = epoch +1

        write_to_record_file("\nIL_loss:%.4f, lr: %.7f, cost times:%s" %(IL_loss, c_lr, timeSince(start, float(count_time_epoch) / (end_epoch - start_epoch))), record_file)
        
        save_model(agent, agent_optimizer_list, epoch, os.path.join(args.ckpt_dir, "last_model"))
        # print('save last model success!')
        
        print('Testing')
        loss_str = "epoch {}".format(epoch+1)
        for env_name, env_and_loader in test_dict.items():
            env_data, test_loader = env_and_loader[0],env_and_loader[1]
            # Get validation distance from goal under test evaluation conditions
            test_once(agent, agent_optimizer_list, test_loader, feedback='student')
            pred_results = agent.get_results()

            score_summary, result = env_data.eval_metrics(pred_results)
            loss_str += ", %s " % env_name
            for metric, val in score_summary.items():
                loss_str += ', %s: %.2f' % (metric, val)
                # writer.add_scalar('%s/%s' % (metric, env_name), score_summary[metric], iter)
            if env_name in best_val:
                if score_summary['spl'] >= best_val[env_name]['spl']:
                    best_val[env_name]['spl'] = score_summary['spl']
                    best_val[env_name]['state'] = '%s' % (loss_str)
                    save_model(agent, agent_optimizer_list, epoch, os.path.join(args.ckpt_dir, "best_val_unseen"))

        if args.resume_file is not None:
            count_time_epoch = (epoch - start_epoch) +1
        else:
            count_time_epoch = epoch +1
        write_to_record_file(
            ('%s (%d / %d) %s' % (timeSince(start, float(count_time_epoch)/(end_epoch - start_epoch)), epoch+1, args.end_epoch, loss_str)),
            record_file
        )
        write_to_record_file("BEST RESULT TILL NOW", record_file)
        for env_name in best_val:
            write_to_record_file(env_name + ' | ' + best_val[env_name]['state'], record_file)


def valid(agent, agent_optimizer_list, args, val_envs,  val_full_traj_envs, rank=-1):

    if args.resume_file is not None:
        agent,agent_optimizer_list,start_epoch = load_model(agent,agent_optimizer_list,os.path.join(args.resume_file))

    with open(os.path.join(args.log_dir, 'validation_args.json'), 'w') as outf:
        json.dump(vars(args), outf, indent=4)
    record_file = os.path.join(args.log_dir, 'valid.txt')
    write_to_record_file(str(args) + '\n\n', record_file)
    loss_str = "Testing model: "

    for env_name, env in val_envs.items():
        agent.env = env

        loader = torch.utils.data.DataLoader(agent.env, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=0, collate_fn=simple_cat_collate)

        # Get validation distance from goal under test evaluation conditions
        test_once(agent, agent_optimizer_list,loader, feedback='student', env_name=env_name)
        pred_results = agent.get_results()

        if 'test_unseen' in env_name:
            print('inference_result on test is generated.')
            np.save('./output_test_result.npy', pred_results)
        else:
            score_summary, result = env.eval_metrics(pred_results)
            loss_str = "Testing model: Env name: %s" % env_name
            for metric, val in score_summary.items():
                loss_str += ', %s: %.2f' % (metric, val)
            write_to_record_file(loss_str+'\n', record_file)



def main():
    args = parse_args()
    if args.train_val_on_full:
        args.max_action_len *= 4
    if args.world_size > 1:
        rank = init_distributed(args)
        torch.cuda.set_device(args.local_rank)
    else:
        rank = 0
    if args.vision_only:
        print("!!! Vision only")
    if args.language_only:
        print("!!! Language only")

    # set_random_seed(args.seed + rank)
    train_env, train_full_traj_env, val_envs, val_full_traj_envs = build_dataset(args, rank=rank)

    # agent 
    agent = NavCMTAgent(args, rank=rank)
    # lora.mark_only_lora_as_trainable(agent.lang_model)

    import peft

    # Config for the LoRA Injection via PEFT
    peft_config = peft.LoraConfig(
        r=2, # rank dimension of the LoRA injected matrices
        lora_alpha=8, # parameter for scaling, use 8 here to make it comparable with our own implementation
         target_modules=['self_attn.q_proj'], # be
        # target_modules=['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj','mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj'], # be precise about dense because classifier has dense too
        # modules_to_save=["LayerNorm", "classifier", "qa_outputs"], # Retrain the layer norm; classifier is the fine-tune head; qa_outputs is for SQuAD
        lora_dropout=0.1, # dropout probability for layers
        # bias="all", # none, all, or lora_only
        bias="none",
    )

    # agent.model.model = peft.get_peft_model(agent.model.model, peft_config)
    print("Checking for agent.model:")
    for name, parameter in agent.model.named_parameters():
        if not parameter.requires_grad:
            print('no grad:',name)
        # print(name)
    print("Checking for agent.traj:")
    for name, parameter in agent.traj_model.named_parameters():
        if not parameter.requires_grad:
            print('no grad:',name)
    print('----------------------')

    print("Checking for agent.model:")
    for name, parameter in agent.model.named_parameters():
        if parameter.requires_grad:
            print('grad:',name)
        # print(name)
    print("Checking for agent.traj:")
    for name, parameter in agent.traj_model.named_parameters():
        if parameter.requires_grad:
            print('grad:',name)
        # print(name)
    # print('base model............................\n',agent.model.model.base_model.model.model)
    # print(agent.model.model.base_model.model.model.layers[0].self_attn.q_proj.weight.dtype)

    # print('base model............................\n',agent.model.model)
    # print(agent.model.model.layers[0].self_attn.q_proj.weight.dtype)

    # optimizer        
    import bitsandbytes as bnb

    assert args.optim in ("adam", "adamW")
    OptimizerClass = torch.optim.Adam if args.optim == "adam" else torch.optim.Adam #
    agent_llamva_optimizer = OptimizerClass(filter(lambda p: p.requires_grad, agent.model.parameters()), lr=args.lr)
    agent_traj_optimizer = OptimizerClass(filter(lambda p: p.requires_grad, agent.traj_model.parameters()), lr=args.lr)
    # agent_action_optimizer = OptimizerClass(filter(lambda p: p.requires_grad, agent.action_model.parameters()), lr=args.lr)
    # agent_compensite_action_optimizer = OptimizerClass(filter(lambda p: p.requires_grad, agent.compensite_action_model.parameters()), lr=args.lr)
    agent_optimizer_list = [agent_llamva_optimizer, agent_traj_optimizer]
    # agent_optimizer_list = [agent_compensite_action_optimizer]

    if not args.inference:
        train(agent, agent_optimizer_list, args, train_env, train_full_traj_env, val_envs, val_full_traj_envs, rank=rank)
    else:
        valid(agent, agent_optimizer_list, args, val_envs, val_full_traj_envs, rank=rank)
            


if __name__ == '__main__':
    main()
