import os
import torch
import warnings
# os.environ["OPENCV_LOG_LEVEL"] = "ERROR" 
warnings.filterwarnings("ignore")

# 基础稳定配置
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# 第1级：默认配置（最稳定）
# 不设置 PYTORCH_CUDA_ALLOC_CONF

# 第2级：如果仍有问题，添加轻量级优化
# os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

# 第3级：如果显存碎片严重
# os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'garbage_collection_threshold:0.6'

# 初始化清理
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    
    # 可选：重置内存统计，便于监控
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.reset_accumulated_memory_stats()
    
import json
import time
import numpy as np
from collections import defaultdict
import tqdm
# from tensorboardX import SummaryWriter
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))    #先加入绝对路径，否则会报错，注意__file__表示的是当前执行文件的路径
from utils.misc import set_random_seed
from utils.logger import write_to_record_file, print_progress, timeSince
from utils.distributed import init_distributed, is_default_gpu
from utils.distributed import all_gather, merge_dist_results
# from transformers import RobertaModel,RobertaTokenizerFast
from agent import NavCMTAgent
from env_mapdataset import SimulatorBatchMap,SimulatorMapDataSet,ObjInfoDataSet, SegInfoDataSet, simple_cat_collate
from parser import parse_args
import random
import torch.backends.cudnn as cudnn
# import torch.multiprocessing as mp
# import loratorch as lora
# from peft import LoraConfig, TaskType, get_peft_model, PeftModel
import utils.lr_sched as lr_sched
torch.set_printoptions(precision=16)
from torch import autocast, GradScaler
# Mixed precision training setup
scaler = GradScaler()


def build_dataset(args, rank=0, is_test=False):
    train_env = SimulatorBatchMap(
        args.train_anno_dir,
        args.train_dataset_dir,
        ['train'],
        seed=args.seed + rank, 
        iou=args.iou_thresheld)

    val_env_names = ['val_unseen',]
    # val_env_names = ['val_seen','val_unseen','t_unseen']
    # val_env_names = ['t_unseen']

    # if args.submit:
    #     val_env_names.append('t_unseen')

    val_envs = {}
    for split in val_env_names:
        val_env = SimulatorBatchMap(
            args.val_anno_dir,
            args.val_dataset_dir,
            [split],
            seed=args.seed, 
            iou=args.iou_thresheld)
        val_envs[split] = val_env


    return train_env, val_envs


def save_model(model, optimizer_list, epoch, path):
    the_dir, _ = os.path.split(path)
    os.makedirs(the_dir, exist_ok=True)

    optimizer_name_list = ['optimizer_lang', 'optimizer_vision', 'optimizer_action']
    states = {
                'epoch': epoch + 1,
                'object_cond_topk': getattr(model, 'current_anneal_topk', None),
                'model': model.state_dict(),
                # 'lora_layers': lora.lora_state_dict(model)
            }
    
    for idx in range(len(optimizer_name_list)):
        states[optimizer_name_list[idx]] = optimizer_list[idx].state_dict()
        
    torch.save(states,path)
    

def load_model(args, model,optimizer_list,path):
    # ''' Loads parameters (but not training state) '''
    all_states = torch.load(path,map_location='cpu')

    # should keep the same order with save_model function
    # optimizer_name_list = ['optimizer_lang', 'optimizer_vision', 'optimizer_action']
    # for idx in range(len(optimizer_list)):
    #     optimizer_list[idx].load_state_dict(all_states[optimizer_name_list[idx]])
  
    epoch = all_states['epoch']
    # epoch = 0

    saved_topk = all_states.get('object_cond_topk')
    if saved_topk is None:
        model.current_anneal_topk = annealed_object_topk(args, max(0, int(epoch) - 1))
    else:
        model.current_anneal_topk = int(saved_topk)
    print('restored object_cond_topk:', model.current_anneal_topk)

    load_states = all_states['model']
    agent_model_dict = model.state_dict()
    # print(agent_model_dict.keys())
    agent_state_dict = {}
    agent_count_n = 0
    for k,v in load_states.items():
        if( k in agent_model_dict.keys()) and (v.shape == agent_model_dict[k].shape):
            agent_state_dict[k] = v
            agent_count_n += 1
        else:
            print('not load param:', k, ' with shape ', v.shape)
    
    agent_model_dict.update(agent_state_dict)
    model.load_state_dict(agent_model_dict)
    print('loading model success, agent model match state number:',len(load_states),' ',agent_count_n)


    if args.use_flow_query:
        epoch = 0
        for param in model.parameters():
            param.requires_grad = False

        for name, param in model.named_parameters():
            # if 'flow_matching_query' in name or 'task_embedding' in name:
            #     param.requires_grad = True

            if 'flow_matching_query' in name :
                param.requires_grad = True

        print('note: training stage2 and frozen all parameters, except flow_matching_query and joint task_embedding !')

        # # for ablation study
        # for param in model.action_model.detection_action_model.init_actions_features.parameters():
        #     param.requires_grad = True
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                print('trainable name:', name)

    return model,optimizer_list,epoch
    

def test_once(agent, agent_optimizer_list, loader, env_name = 'no_name_provided', feedback='student', not_in_train = False, **kwargs):
    ''' Evaluate once on each instruction in the current environment '''

    agent.use_detect = False
    agent.use_seg = False
    agent.Scheduled_Sampling_threshled = 1
    agent.feedback = feedback
    agent.env_name = env_name
    agent.eval()

    len_optim = len(agent_optimizer_list)
    
    agent.results = {}
    agent.student_loss = 0
    agent.teacher_loss = 0
    with torch.no_grad():
        for idxx,batch_data in enumerate(loader):
            for k in range(len_optim):
                agent_optimizer_list[k].zero_grad()

            agent.env = SimulatorMapDataSet(batch_data, seg_dir =agent.args.save_seg_label_file_path, dataset_type=agent.args.dataset_type, num_queries=agent.args.num_queries, is_load =None, is_load_seg =False, use_detect=agent.use_detect, use_seg=agent.use_seg, train_obj_dataset=None, dataset_dir=agent.args.train_dataset_dir)
            for traj in agent.rollout(not_in_train=True, **kwargs): # loop for #batch times
                agent.student_loss = 0
                agent.teacher_loss = 0
                agent.results[traj['instr_id']] = traj


def train_once(args, agent, agent_optimizer_list, loader, Scheduled_Sampling_threshled, feedback='student', nss_w_weighting = 1, train_obj_dataset=None,  **kwargs):
    ''' Train for a given number of epochs '''
    agent.use_detect = args.use_detect
    agent.use_seg = args.use_seg
    agent.Scheduled_Sampling_threshled = Scheduled_Sampling_threshled
    agent.feedback = feedback
    agent.train()

    len_optim = len(agent_optimizer_list)
    for k in range(len_optim):
        agent_optimizer_list[k].zero_grad()

    for data_iter_step,batch_data in enumerate(loader):
        if np.random.random() < Scheduled_Sampling_threshled:
            feedback = 'teacher'
            agent.use_detect = args.use_detect
            agent.use_seg = args.use_seg
            # agent.use_detect = False
        else:
            # be care, student mode can not use train_obj_dataset (because it was generate from teacher traj which is fixed. ), it should generate obj bbox during the navigation stage.
            feedback = 'student'
            agent.use_detect = False
            agent.use_seg = False

            # agent.use_detect = args.use_detect
            # agent.use_seg = args.use_seg
            
            # agent.use_detect = True
        
        agent.student_loss = 0
        agent.teacher_loss = 0
        agent.env = SimulatorMapDataSet(batch_data, seg_dir =agent.args.save_seg_label_file_path, dataset_type=agent.args.dataset_type, num_queries=agent.args.num_queries, is_load_seg =False, use_detect=agent.use_detect, use_seg=agent.use_seg, is_load =feedback, train_obj_dataset=train_obj_dataset,  dataset_dir=agent.args.train_dataset_dir)
        # fp16 training
        # with autocast(device_type="cuda",enabled=agent.args.mix_precision):
        if feedback == 'teacher':
            agent.feedback = 'teacher'
            agent.rollout(train_ml=agent.args.teacher_weight, not_in_train=False, train_rl=False, nss_w = agent.args.nss_w*nss_w_weighting, **kwargs)
        elif feedback == 'student':  # agents in teacher and student separately
            agent.feedback = 'teacher'
            agent.rollout(train_ml=agent.args.ml_weight, not_in_train=False, train_rl=False, nss_w = agent.args.nss_w*nss_w_weighting, **kwargs)
            agent.feedback = 'student'
            agent.rollout(train_ml=agent.args.ml_weight, not_in_train=False, train_rl=False, nss_w = agent.args.nss_w*nss_w_weighting, **kwargs)
        else:
            assert False

        # print('\n\n feedback:',feedback, agent.student_loss, agent.teacher_loss)
        if feedback == 'teacher':
            if agent.student_loss != 0:
                print('warning!!! in teacher forcing stage, agent.student_loss is not equal to  0 !!!')
            total_loss =  agent.teacher_loss
        elif feedback == 'student':
            total_loss = agent.student_loss * 0.6 + agent.teacher_loss * 0.4

        total_loss = total_loss / agent.args.accumulation_steps 
        if agent.args.mix_precision:
            scaler.scale(total_loss).backward()
        else:
            total_loss.backward()

        if (data_iter_step + 1) % agent.args.accumulation_steps == 0:
            if agent.args.mix_precision:
                # Backward pass with mixed precision
                for k in range(len_optim):
                    scaler.unscale_(agent_optimizer_list[k])
              
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.)
                for k in range(len_optim):
                    scaler.step(agent_optimizer_list[k])
               
                scaler.update()

                for k in range(len_optim):
                    agent_optimizer_list[k].zero_grad()
            else:
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.)
                for k in range(len_optim):
                    agent_optimizer_list[k].step()
              
                for k in range(len_optim):
                    agent_optimizer_list[k].zero_grad()

    
        # torch.cuda.empty_cache()



def annealed_object_topk(args, epoch):
    """Return the effective object_cond_topk for a given 0-based epoch."""
    if not (getattr(args, 'object_cond_mask', False)
            and getattr(args, 'object_cond_anneal', False)):
        return int(args.object_cond_topk)
    start_k = int(args.num_queries)
    end_k = max(1, int(args.object_cond_topk))
    warmup = max(1, int(args.warmup_epochs))
    if epoch < warmup:
        return start_k
    span = getattr(args, 'object_cond_anneal_span', None)
    if span is None:
        span = max(1, int(args.end_epoch) - warmup)
    anneal_end = warmup + max(1, int(span))
    if epoch >= anneal_end:
        return end_k
    progress = min(1.0, (epoch + 1 - warmup) / max(1, anneal_end - warmup))
    return max(1, min(start_k, int(round(start_k + (end_k - start_k) * progress))))


def train(agent, agent_optimizer_list, args, train_env, val_envs, train_obj_dataset=None, train_seg_dataset=None):
    default_gpu = is_default_gpu(args)
    best_val = {'val_unseen': {"spl": 0., "state":""}, 'full_data_v3_0605': {"spl": 0., "state":""}}
    
    with open(os.path.join(args.log_dir, 'training_args.json'), 'w') as outf:
        json.dump(vars(args), outf, indent=4)

    record_file = os.path.join(args.log_dir, 'train.txt')
    write_to_record_file(str(args) + '\n\n', record_file)
    
    start_epoch = args.start_epoch
    end_epoch = args.end_epoch

    ##################################
    # training dataset
    train_datasets = train_env

    train_loader = torch.utils.data.DataLoader(train_datasets, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=False, collate_fn=simple_cat_collate)

    # testing dataset
    test_dict = {}
    for env_name, env_data in val_envs.items():
        test_loader = torch.utils.data.DataLoader(env_data, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=0, collate_fn=simple_cat_collate)
        test_dict[env_name] = [env_data,test_loader]

    ##################################

    # resume file
    if args.resume_file is not None:
        agent,agent_optimizer_list,start_epoch = load_model(args, agent,agent_optimizer_list,os.path.join(args.resume_file))
        agent.current_anneal_topk = annealed_object_topk(args, start_epoch)
        agent.update_class_text_embeddings()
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

    stage1 = int(end_epoch * 0.1)
    # stage2  = int(end_epoch * 0.8)
    # stage3 = end_epoch - stage2 - stage1

    stage2  = end_epoch - stage1
    Scheduled_Sampling_threshled_list = torch.cat([
        torch.full((stage1,), 1),
        torch.linspace(0.8, 0.2, stage2)
        # ,torch.full((stage3,), 0)
    ])
    for epoch in range(start_epoch, end_epoch):
        print('Training')
        agent.logs = defaultdict(list)
        agent.current_anneal_topk = annealed_object_topk(args, epoch)
        agent.update_class_text_embeddings()
        Scheduled_Sampling_threshled = Scheduled_Sampling_threshled_list[epoch]
        train_once(args, agent, agent_optimizer_list, train_loader, Scheduled_Sampling_threshled, feedback=args.feedback, nss_w_weighting = 1, train_obj_dataset=train_obj_dataset, train_seg_dataset=train_seg_dataset) 
        c_lr = lr_sched.adjust_learning_rate(agent_optimizer_list, epoch+1, args)

        total_loss = sum(agent.logs['total_loss']) / max(len(agent.logs['total_loss']), 1)
        navigation_loss = sum(agent.logs['navigation_loss']) / max(len(agent.logs['navigation_loss']), 1)
        detect_loss = sum(agent.logs['detect_loss']) / max(len(agent.logs['detect_loss']), 1)

        if args.resume_file is not None:
            count_time_epoch = (epoch - start_epoch) +1
        else:
            count_time_epoch = epoch +1

        log_line = "\n total_loss:%.4f, navigation_loss:%.4f, detect_loss:%.4f, topk_used:%d, lr: %.7f, cost times:%s" %(
            total_loss, navigation_loss, detect_loss,
            int(getattr(agent, 'current_anneal_topk', agent.args.object_cond_topk)), c_lr,
            timeSince(start, float(count_time_epoch) / (end_epoch - start_epoch)))
        if agent.logs['object_sel_recall']:
            log_line += ", obj_sel_recall:%.3f, obj_sel_cov:%.3f, obj_sel_margin:%.3f, obj_sel_pos:%.3f, obj_sel_neg:%.3f, obj_sel_loss:%.4f" % (
                sum(agent.logs['object_sel_recall']) / len(agent.logs['object_sel_recall']),
                sum(agent.logs['object_sel_coverage']) / len(agent.logs['object_sel_coverage']),
                sum(agent.logs['object_sel_margin']) / len(agent.logs['object_sel_margin']),
                sum(agent.logs['object_sel_pos_score']) / len(agent.logs['object_sel_pos_score']),
                sum(agent.logs['object_sel_neg_score']) / len(agent.logs['object_sel_neg_score']),
                sum(agent.logs['object_sel_loss']) / len(agent.logs['object_sel_loss']),
            )
        write_to_record_file(log_line, record_file)
        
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


def valid(agent, agent_optimizer_list, args, val_envs):

    if args.resume_file is not None:
        agent,agent_optimizer_list,start_epoch = load_model(args, agent,agent_optimizer_list,os.path.join(args.resume_file))

    with open(os.path.join(args.log_dir, 'validation_args.json'), 'w') as outf:
        json.dump(vars(args), outf, indent=4)
    record_file = os.path.join(args.log_dir, 'valid.txt')
    write_to_record_file(str(args) + '\n\n', record_file)
    loss_str = "Testing model: "

    for env_name, env in val_envs.items():
        agent.env = env

        loader = torch.utils.data.DataLoader(agent.env, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=4, collate_fn=simple_cat_collate)

        agent.current_anneal_topk = annealed_object_topk(args, start_epoch)
        agent.update_class_text_embeddings()
        # Get validation distance from goal under test evaluation conditions
        test_once(agent, agent_optimizer_list,loader, feedback='student', env_name=env_name)
        pred_results = agent.get_results()

        if 'test_unseen' in env_name:
            print('inference_result on test is generated.')
            np.save('./output_test_result.npy', pred_results)
        else:
            score_summary, result = env.eval_metrics(pred_results)
            loss_str += "Env name: %s" % env_name
            for metric, val in score_summary.items():
                loss_str += ', %s: %.2f' % (metric, val)
            write_to_record_file(loss_str+'\n', record_file)


def prepare_obj_dataset(agent,  args, train_env,  nss_w_weighting = 1):
    train_loader = torch.utils.data.DataLoader(train_env, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=simple_cat_collate)
    total_len = len(train_loader)
    for data_iter_step, batch_data in enumerate(train_loader):
        agent.student_loss = 0
        agent.teacher_loss = 0
        agent.feedback = 'teacher'
        agent.use_detect = True
        agent.use_seg = False
        agent.collect_seg_dataset = {}
        agent.prepare_dataset = True
        agent.env = SimulatorMapDataSet(batch_data, seg_dir =None, dataset_type=agent.args.dataset_type, num_queries=agent.args.num_queries, is_load = 'student', is_load_seg =True, use_detect=agent.use_detect, use_seg=agent.use_seg, train_obj_dataset=None, dataset_dir=agent.args.train_dataset_dir)
        agent.rollout(train_ml=agent.args.teacher_weight, not_in_train=False, train_rl=False, nss_w = agent.args.nss_w*nss_w_weighting, is_collect_dataset=True)
        # print(agent.collect_dataset)

        if data_iter_step % 200 == 0:
            print('progress: {} / {}'.format(data_iter_step,total_len))


    json_str = json.dumps([agent.collect_dataset], indent=4, ensure_ascii=False)
    with open(agent.args.save_obj_label_file_name, 'w', encoding='utf-8') as f:
        f.write(json_str)

    agent.prepare_dataset = False


# def prepare_seg_dataset(agent,  args, train_env,  nss_w_weighting = 1):
#     train_loader = torch.utils.data.DataLoader(train_env, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=simple_cat_collate)
#     total_len = len(train_loader)
#     time1 = time.time()
#     for data_iter_step, batch_data in enumerate(train_loader):
#         agent.student_loss = 0
#         agent.teacher_loss = 0
#         agent.feedback = 'teacher'
#         agent.use_detect = False
#         agent.collect_dataset = {}
#         agent.use_seg = True
#         agent.prepare_dataset = True

#         agent.env = SimulatorMapDataSet(batch_data, seg_dir =None, dataset_type=agent.args.dataset_type, num_queries=agent.args.num_queries, is_load = 'student', is_load_seg =True, use_detect=agent.use_detect, use_seg=agent.use_seg, train_obj_dataset=None,  dataset_dir=agent.args.train_dataset_dir)
#         agent.rollout(train_ml=agent.args.teacher_weight, not_in_train=False, train_rl=False, nss_w = agent.args.nss_w*nss_w_weighting, is_collect_dataset=True)
#         # print(agent.collect_dataset)

#         if data_iter_step % 20 == 0:
#             time2 = time.time()
#             print('progress: {} / {}, cost time:{}'.format(data_iter_step,total_len, (time2 - time1)))


#         for key in agent.collect_seg_dataset.keys():
#             tmp_path = os.path.join(agent.args.save_seg_label_file_path, key + '.npz')
#             np.savez_compressed(tmp_path, info=agent.collect_seg_dataset[key])
#             # np.save(tmp_path, agent.collect_seg_dataset[key])

#         agent.collect_seg_dataset = {}
        
#     agent.prepare_dataset = False


import h5py
import numpy as np
import torch
import time
import os

def prepare_seg_dataset(agent, args, train_env, nss_w_weighting=1):
    train_loader = torch.utils.data.DataLoader(
        train_env, batch_size=args.batch_size, shuffle=False, 
        num_workers=0, collate_fn=simple_cat_collate
    )
    total_len = len(train_loader)
    time1 = time.time()
    
    for data_iter_step, batch_data in enumerate(train_loader):
        agent.student_loss = 0
        agent.teacher_loss = 0
        agent.feedback = 'teacher'
        agent.use_detect = False
        agent.collect_dataset = {}
        agent.use_seg = True
        agent.prepare_dataset = True

        agent.env = SimulatorMapDataSet(
            batch_data, seg_dir =None, dataset_type=agent.args.dataset_type, 
            num_queries=agent.args.num_queries, is_load='student', 
            is_load_seg=True, use_detect=agent.use_detect, 
            use_seg=agent.use_seg, train_obj_dataset=None, 
            dataset_dir=agent.args.train_dataset_dir
        )
        agent.rollout(
            train_ml=agent.args.teacher_weight, not_in_train=False, 
            train_rl=False, nss_w=agent.args.nss_w * nss_w_weighting, 
            is_collect_dataset=True
        )

        if data_iter_step % 20 == 0:
            time2 = time.time()
            print('progress: {} / {}, cost time:{}'.format(
                data_iter_step, total_len, (time2 - time1)
            ))

        # 写入 HDF5 文件
        for key, info_list in agent.collect_seg_dataset.items():
            # 为每个 key 创建单独的文件或使用同一个文件的不同组
            current_h5_path = os.path.join(agent.args.save_seg_label_file_path, key + '.h5')
            # print('info_list:',len(info_list))
            step_info = info_list
            # print('step_info:',step_info[0].keys())
            # 以追加模式打开文件
            with h5py.File(current_h5_path, 'a') as f:
                for step_info in info_list:
                    step = str(step_info['step'])
                    step_group = f.create_group(f'step_{step}')
                    
                    # 处理 masks
                    seg_masks_list = step_info['seg_masks']
                    if len(seg_masks_list) > 0:
                        masks_array = np.stack(seg_masks_list)
                        step_group.create_dataset(
                            'masks', 
                            data=masks_array, 
                            compression='lzf',
                            chunks=True
                        )
                    else:
                        step_group.create_dataset('masks', data=np.array([]), compression='lzf')
                    
                    # 存储类别ID
                    class_ids = np.array(step_info['seg_class_ids'])
                    step_group.create_dataset('class_ids', data=class_ids, compression='lzf')
                    
                    # 存储元数据
                    step_group.attrs['step'] = step

        # 清空收集的数据
        agent.collect_seg_dataset = {}
        
    agent.prepare_dataset = False


# def prepare_obj_seg_dataset(agent,  args, train_env,  nss_w_weighting = 1):
#     train_loader = torch.utils.data.DataLoader(train_env, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=simple_cat_collate)
#     total_len = len(train_loader)
#     for data_iter_step, batch_data in enumerate(train_loader):
#         agent.student_loss = 0
#         agent.teacher_loss = 0
#         agent.feedback = 'teacher'
#         agent.use_detect = True
#         agent.use_seg = True
#         agent.prepare_dataset = True
#         agent.env = SimulatorMapDataSet(batch_data, seg_dir =None, dataset_type=agent.args.dataset_type, num_queries=agent.args.num_queries, is_load = 'student', is_load_seg =True, use_detect=agent.use_detect, train_obj_dataset=None, train_seg_dataset=None, dataset_dir=agent.args.train_dataset_dir)
#         agent.rollout(train_ml=agent.args.teacher_weight, not_in_train=False, train_rl=False, nss_w = agent.args.nss_w*nss_w_weighting, is_collect_dataset=True)
#         # print(agent.collect_dataset)

#         if data_iter_step % 200 == 0:
#             print('progress: {} / {}'.format(data_iter_step,total_len))

#     json_str = json.dumps([agent.collect_dataset], indent=4, ensure_ascii=False)
#     with open(agent.args.save_obj_label_file_name, 'w', encoding='utf-8') as f:
#         f.write(json_str)

#     json_seg_str = json.dumps([agent.collect_seg_dataset], indent=4, ensure_ascii=False)
#     with open(agent.args.svae_seg_label_file_name, 'w', encoding='utf-8') as f:
#         f.write(json_seg_str)
        
#     agent.prepare_dataset = False
        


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

    set_random_seed(args.seed + rank)
    train_env, val_envs = build_dataset(args, rank=rank)

    # agent 
    agent = NavCMTAgent(args, rank=rank)

    # optimizer        
    assert args.optim in ("adam", "adamW")
    OptimizerClass = torch.optim.Adam if args.optim == "adam" else torch.optim.AdamW
    agent_lang_optimizer = OptimizerClass(filter(lambda p: p.requires_grad, agent.lang_model.parameters()), lr=args.lr)
    agent_vision_optimizer = OptimizerClass(filter(lambda p: p.requires_grad, agent.vision_model.parameters()), lr=args.lr)
    agent_action_optimizer = OptimizerClass(filter(lambda p: p.requires_grad, agent.action_model.parameters()), lr=args.lr)
    agent_optimizer_list = [agent_lang_optimizer,agent_vision_optimizer,agent_action_optimizer]

    if not args.inference:
        # !!! note: if changed teacher path, it also should create a new 'tmp_teacher_obj_info.json' file.
        # prepare dataset for training faster
        train_obj_dataset = None
        train_seg_dataset = None
        if args.init_teacher_obj_label and not os.path.exists(args.save_obj_label_file_name):
        # if args.init_teacher_obj_label:
            print('init obj dataset, it will cost some time...')
            prepare_obj_dataset(agent, args, train_env)
            agent.collect_dataset = {}
            agent.collect_seg_dataset = {}
            print('obj finished\n')

        # if args.init_teacher_obj_label and  (not os.path.exists(args.save_seg_label_file_path) or len(os.listdir(args.save_seg_label_file_path)) == 0):
        #     print('init seg dataset, it will cost some time...')
        #     prepare_seg_dataset(agent, args, train_env)
        #     agent.collect_dataset = {}
        #     agent.collect_seg_dataset = {}
        #     print('seg finished\n')

        # if args.init_teacher_obj_label and (not os.path.exists(args.save_obj_label_file_name) or not os.path.exists(args.svae_seg_label_file_name)):
        #     print('init obj and seg dataset, it will cost some time...')
        #     prepare_obj_seg_dataset(agent, args, train_env)
        #     agent.collect_dataset = {}
        #     agent.collect_seg_dataset = {}
        #     print('obj and seg finished\n')

        if os.path.exists(args.save_obj_label_file_name):
            train_obj_dataset = ObjInfoDataSet(args.save_obj_label_file_name)

        # if os.path.exists(args.save_seg_label_file_path):
        #     train_seg_dataset = SegInfoDataSet(args.save_seg_label_file_path)
        train_seg_dataset = None
        # train
        train(agent, agent_optimizer_list, args, train_env,  val_envs, train_obj_dataset, train_seg_dataset)
    else:
        valid(agent, agent_optimizer_list, args, val_envs)
            


if __name__ == '__main__':
    main()
