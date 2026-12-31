import argparse
import os
import torch

_METHOD_DIR = os.path.dirname(os.path.abspath(__file__))
_COMPARED_ROOT = os.path.abspath(os.path.join(_METHOD_DIR, '..'))
_WORKSPACE_ROOT = os.path.abspath(os.path.join(_COMPARED_ROOT, '..'))
_DEFAULT_DATASET_DIR = os.path.join(_WORKSPACE_ROOT, 'datasets')
_DEFAULT_PRETRAINED_DIR = os.path.join(_COMPARED_ROOT, 'weights', 'pretrained_weights')


def parse_args():
    parser = argparse.ArgumentParser(description="")

    ##############
    parser.add_argument('--vocab_size', type=int, default=1000)

    parser.add_argument('--run_type', type=str, default="train", help="run_type in [collect, train, eval]")
    parser.add_argument('--policy_type', type=str, default="seq2seq", help="policy_type in [seq2seq, cma]")
    parser.add_argument('--collect_type', type=str, default="TF", help="seq2seq in [TF, dagger, SF]")
    parser.add_argument('--name', type=str, default='default', help='experiment name')

    parser.add_argument('--maxInput', type=int, default=300, help="max input instruction")
    parser.add_argument('--maxAction', type=int, default=500, help='max action sequence')

    parser.add_argument('--Image_Height_RGB', type=int, default=224)
    parser.add_argument('--Image_Width_RGB', type=int, default=224)
    parser.add_argument('--Image_Height_DEPTH', type=int, default=256)
    parser.add_argument('--Image_Width_DEPTH', type=int, default=256)

    parser.add_argument('--inflection_weight_coef', type=float, default=1.9)

   
    parser.add_argument('--dagger_mode_load_scene', nargs='+', default=[])
    parser.add_argument('--dagger_update_size', type=int, default=8000)
    parser.add_argument('--dagger_mode', type=str, default="end", help='dagger mode in [end middle nearest]')
    parser.add_argument('--dagger_p', type=float, default=1.0, help='dagger p')

    parser.add_argument('--TF_mode_load_scene', nargs='+', default=[])

    parser.add_argument('--ablate_instruction', type=bool, default=False)
    parser.add_argument('--ablate_rgb', type=bool, default=False)
    parser.add_argument('--ablate_depth', type=bool, default=False)
    parser.add_argument('--SEQ2SEQ_use_prev_action', type=bool, default=False)
    parser.add_argument('--PROGRESS_MONITOR_use', type=bool, default=False)
    parser.add_argument('--PROGRESS_MONITOR_alpha', type=float, default=1.0)

    # parser.add_argument('--EVAL_CKPT_PATH_DIR', type=str)
    # parser.add_argument('--EVAL_DATASET', type=str, default="val_unseen")
    # parser.add_argument("--EVAL_NUM", type=int, default=-1)
    # parser.add_argument('--EVAL_GENERATE_VIDEO', action="store_true")

    parser.add_argument('--rgb_encoder_use_place365',  type=bool, default=False)
    parser.add_argument('--tokenizer_use_bert', type=bool, default=True)

    parser.add_argument("--simulator_tool_port", type=int, default=30000, help="simulator_tool port")
    parser.add_argument("--DDP_MASTER_PORT", type=int, default=20000, help="DDP MASTER_PORT")

    parser.add_argument("--continue_start_from_dagger_it", type=int)
    parser.add_argument("--continue_start_from_checkpoint_path", type=str)

    ##############

    parser.add_argument('--root_dir', type=str, default=_DEFAULT_DATASET_DIR)

    parser.add_argument('--output_dir', type=str, default='default', help='experiment id')
    parser.add_argument('--seed', type=int, default=2333)

    # distributional training (single-node, multiple-gpus)
    parser.add_argument('--world_size', type=int, default=1, help='number of gpus')
    parser.add_argument('--local_rank', type=int, default=-1)
    parser.add_argument("--node_rank", type=int, default=0, help="Id of the node")
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')
    parser.add_argument("--device_id", type=int, default=0)
    parser.add_argument("--accumulation_steps", type=int, default=1)
    parser.add_argument("--mix_precision", type=bool, default=False)

    # IOU thresheld
    parser.add_argument("--iou_thresheld",type=float, default=0.5)
    # General
    parser.add_argument('--start_epoch', type=int, default=0, help='training start epoch')
    parser.add_argument('--end_epoch', type=int, default=300, help='training end epoch')
    parser.add_argument('--warmup_epochs', type=int, default=10, help="the learning rate")

    parser.add_argument('--fintune_start_epoch', type=int, default=200, help='training end epoch')
        
    parser.add_argument('--inference', action='store_true', default=False)
    parser.add_argument('--dataset_type', type=str, default='traj')
    parser.add_argument('--eval_splits', type=str, default='val_seen,val_unseen,t_unseen')

    # Data preparation
    parser.add_argument("--img_aug", type=bool, default=False)
    parser.add_argument("--text_aug", type=bool, default=False)
    parser.add_argument('--tokenizer', choices=['bert', 'xlm'], default='bert')
    parser.add_argument('--max_instr_len', type=int, default=80)
    parser.add_argument('--max_action_len', type=int, default=15)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--ignoreid', type=int, default=-100, help='ignoreid for action')
    
    # Load the model from
    parser.add_argument("--resume_file", default=None, help='path of the trained model')
    parser.add_argument("--pretrained_weight_for_lora", default=None, help='path of the trained model')

    # Load the model from
    # parser.add_argument("--resume_file", default='/home/wkq/PyProjects/AerialVDN/src/3_et_imga_mhca_ground_gat_robert_yolov5x_ngpus/logs/best_val_unseen', help='path of the trained model')

    # pretrained vit weight
    parser.add_argument('--pretrained_weights', default='/home/my123/pyProjects/AerialVDN1030/src/baseline_TGGAT_autocast/pretrained_vit_ckpt/rn_mc_checkpoint300.pth', type=str, help="Path to pretrained weights to evaluate.")
    parser.add_argument('--arch', default='vit_small', type=str, help='Architecture')
    parser.add_argument('--patch_size', default=8, type=int, help='Patch resolution of the model.')
    parser.add_argument("--checkpoint_key", default="teacher", type=str, help='Key to use in the checkpoint (example: "teacher")')
    
    # xview
    parser.add_argument("--nss_w",type=float, default=1)
    parser.add_argument("--nss_r",type=int, default=0)
    parser.add_argument('--darknet_model_file', type=str, default=os.path.join(_DEFAULT_PRETRAINED_DIR, 'yolo_v3.cfg'))
    parser.add_argument('--backbone_weight_file', type=str, default=os.path.join(_DEFAULT_PRETRAINED_DIR, 'best.pt'))
    # ET
    parser.add_argument('--vision_demb', type=int, default=512)
    parser.add_argument('--demb', type=int, default=256)
    parser.add_argument('--encoder_heads', type=int, default=12)
    parser.add_argument('--encoder_layers', type=int, default=2)
    parser.add_argument("--dropout_full_connect",type=float, default=0.1)
    parser.add_argument("--dropout_transformer_encoder",type=float, default=0.1)
    parser.add_argument('--num_input_actions', type=int, default=1)
    parser.add_argument('--parsed_instruction', '-parsed_instruction', action='store_true', default=False)
    # dropout rate for processed lang and visual embeddings
    parser.add_argument("--dropout_emb",type=float, default=0)

    # Listener Model Config
    parser.add_argument("--ml_weight", type=float, default=0.20)
    parser.add_argument('--entropy_loss_weight', type=float, default=0.01)
    parser.add_argument("--teacher_weight", type=float, default=1.)

    parser.add_argument('--no_direction', action='store_true', default=False)
    parser.add_argument('--language_only', action='store_true', default=False)
    parser.add_argument('--vision_only', action='store_true', default=False)
    parser.add_argument('--fix_obs_embedding', action='store_true', default=False)

    parser.add_argument('--train_val_on_full', '-train_val_on_full', action='store_true', default=False)

    parser.add_argument('--act_pred_token', default='ob_txt', choices=['ob', 'ob_txt', 'ob_hist', 'ob_txt_hist'])

    # Submision configuration
    parser.add_argument("--submit", action='store_true', default=False)
    parser.add_argument('--no_cand_backtrack', action='store_true', default=False)

    # Training Configurations
    parser.add_argument(
        '--optim', type=str, default='rms',
        choices=['rms', 'adam', 'adamW', 'sgd']
    )    # rms, adam
    parser.add_argument('--lr', type=float, default=0.00001, help="the learning rate")
    parser.add_argument('--min_lr', type=float, default=0.000001, help="the learning rate")
    parser.add_argument('--decay', dest='weight_decay', type=float, default=0.)
    parser.add_argument(
        '--feedback', type=str, default='student',
        help='How to choose next position, one of ``teacher``, ``sample`` and ``argmax``'
    )
    parser.add_argument(
        '--teacher', type=str, default='final',
        help="How to get supervision. one of ``next`` and ``final`` "
    )

    args, _ = parser.parse_known_args()

    args = postprocess_args(args)

    return args


def postprocess_args(args):
    ROOTDIR = args.root_dir

    # Setup input paths
    ft_file_map = {
        'vitbase': 'pth_vit_base_patch16_224_imagenet.hdf5',
        'vitbase_r2rfte2e': 'pth_vit_base_patch16_224_imagenet_r2r.e2e.ft.22k.hdf5',
    }
    args.train_dataset_dir = os.path.join(ROOTDIR,  'train_images')
    args.train_dataset_mask_dir = os.path.join(ROOTDIR, 'train_masksv2')
    
    args.val_dataset_dir = os.path.join(ROOTDIR,  'train_images')

    args.train_anno_dir = os.path.join(ROOTDIR, 'annotations', args.dataset_type)
    args.val_anno_dir = os.path.join(ROOTDIR, 'annotations', args.dataset_type)

    # Build paths
    args.ckpt_dir = os.path.join(args.output_dir, 'ckpts')
    args.log_dir = os.path.join(args.output_dir, 'logs')
    args.pred_dir = os.path.join(args.output_dir, 'preds')

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.pred_dir, exist_ok=True)
    os.makedirs(args.pred_dir + '/pred_images', exist_ok=True)
    os.makedirs(args.pred_dir + '/gt_images', exist_ok=True)

    return args

