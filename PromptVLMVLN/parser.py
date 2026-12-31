import argparse
import os
import torch


def parse_args():
    parser = argparse.ArgumentParser(description="")

    parser.add_argument('--root_dir', type=str, default='/sequoia/data1/shichen/datasets')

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

    # General
    parser.add_argument('--start_epoch', type=int, default=0, help='training start epoch')
    parser.add_argument('--end_epoch', type=int, default=300, help='training end epoch')
    parser.add_argument('--warmup_epochs', type=int, default=10, help="the learning rate")
    parser.add_argument('--inference', action='store_true', default=False)

    # axillary tasks
    parser.add_argument('--use_detect', type=bool, default=True)
    parser.add_argument('--use_seg', type=bool, default=False)
    parser.add_argument('--use_joint_decoder', action='store_true', default=True)
    parser.add_argument('--action_history_len', type=int, default=3)
    parser.add_argument('--object_cond_mode', type=str, default='legacy',
                        choices=['legacy', 'none', 'topk', 'avg', 'lang_topk', 'lang_conf_topk'])
    parser.add_argument('--object_cond_topk', type=int, default=60)
    parser.add_argument('--object_cond_mask', type=bool, default=True,
                        help='mask unselected det queries from action attention in later layers')
    parser.add_argument('--object_cond_anneal', type=bool, default=False,
                        help='anneal object_cond_topk from num_queries to target over training')
    parser.add_argument('--object_cond_anneal_span', type=int, default=20,
                        help='finish topk annealing this many epochs after warmup; default is the whole training tail')
    parser.add_argument('--object_cond_sel_loss_weight', type=float, default=0.05,
                        help='weight of explicit object-selection supervision')
    parser.add_argument('--object_cond_sel_margin', type=float, default=0.1,
                        help='margin for object-selection ranking loss')
    # training stage2, using flow matching query
    parser.add_argument('--use_flow_query', type=bool, default=True)
    parser.add_argument('--jvp_tangent', type=str, default='v_t',
                        choices=['v_c', 'v_t'],
                        help='v_c: iMF mode, v_t: original meanflow/FM mode')

    # IOU thresheld
    parser.add_argument("--iou_thresheld",type=float, default=0.6)

    # history
    parser.add_argument('--is_show', type=bool, default=False)
    parser.add_argument('--use_history_len', type=int, default=4)
    parser.add_argument('--init_teacher_obj_label', type=bool, default=True)
    parser.add_argument('--save_obj_label_file_name', type=str, default='./tmp_teacher_obj_info.json')
    parser.add_argument('--save_seg_label_file_path', type=str, default='./tmp_teacher_seg_info_v2')
    parser.add_argument("--vocab_size", type=int, default=60)

    # Data preparation
    parser.add_argument('--tokenizer', choices=['bert', 'xlm'], default='bert')
    parser.add_argument('--max_instr_len', type=int, default=80)
    parser.add_argument('--max_action_len', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--ignoreid', type=int, default=-100, help='ignoreid for action')

    # ------------------------------------------------------------------ #
    # Prompt-VLM navigation hyper-parameters
    # ------------------------------------------------------------------ #
    parser.add_argument('--nav_model', type=str, default='deepseek',
                        help='VLM backend: deepseek | glm | qwen (aliases such as '
                             'GLM-5.3-FlashX / qwen-38-flash are accepted); "none" disables VLM')
    parser.add_argument('--vlm_model_id', type=str, default=None,
                        help='override the provider model id (e.g. qwen3.8-flash)')
    parser.add_argument('--vlm_api_key', type=str, default=None,
                        help='override the API key; otherwise the key registered for --nav_model is used')
    parser.add_argument('--vlm_base_url', type=str, default=None)
    parser.add_argument('--vlm_history_len', type=int, default=3,
                        help='number of previous frames attached to each prompt')
    parser.add_argument('--vlm_action_len_scale', type=int, default=3,
                        help='max actions = max_action_len * this (task asks for 3x)')
    parser.add_argument('--vlm_max_steps', type=int, default=30,
                        help='hard cap on prompt-VLM episode steps; 0 disables the cap (default 30)')
    parser.add_argument('--vlm_map_limit', type=int, default=1, choices=[0, 1],
                        help='stop the episode once the drone is farther than '
                             'max(map width, map height) * factor from the start; default on')
    parser.add_argument('--vlm_map_limit_factor', type=float, default=1.0,
                        help='multiplier for the map-size search radius (default 1.0)')
    parser.add_argument('--vlm_range_hint', type=str, default='map',
                        choices=['off', 'map', 'annotation'],
                        help='search-range hint in the prompt: off, map (non-privileged '
                             'map-diagonal upper bound), or annotation (uses GT des_distance; '
                             'privileged, diagnostic only)')
    parser.add_argument('--vlm_num_directions', type=int, default=8, choices=[4, 8])
    parser.add_argument('--vlm_length_ratios', type=str, default='0.1,0.2,1.0',
                        help='3 candidate lengths (or 3 + implicit L0 when --vlm_include_l0=1) '
                             'as fractions of half the view edge')
    parser.add_argument('--vlm_include_l0', type=int, default=1, choices=[0, 1],
                        help='add L0 (zero ground translation, rotate/zoom only) to the action grid; default on, set 0 to disable')
    parser.add_argument('--vlm_temperature', type=float, default=None,
                        help='sampling temperature; use 0.0 for greedy decoding / reproducibility')
    parser.add_argument('--vlm_seed', type=int, default=None,
                        help='seed forwarded to providers that support it (DeepSeek); '
                             'also used to seed Python/NumPy RNG')
    parser.add_argument('--vlm_max_tokens', type=int, default=None,
                        help='per-call completion budget; default: provider default (Qwen 1024, GLM 2048, DeepSeek 512)')
    parser.add_argument('--vlm_timeout', type=int, default=120)
    parser.add_argument('--vlm_max_retries', type=int, default=3)
    parser.add_argument('--vlm_reasoning_effort', type=str, default=None,
                        choices=['low', 'high', 'max'])
    parser.add_argument('--vlm_extra_payload', type=str, default=None,
                        help='JSON object merged into every request body')
    parser.add_argument('--vlm_dry_run', action='store_true', default=False,
                        help='scripted choices, no network call (loop smoke test)')
    parser.add_argument('--vlm_stop_on_success', action='store_true', default=False,
                        help='ORACLE stop for debugging only: end as soon as GT IoU >= threshold')
    parser.add_argument('--vlm_altitude_mode', type=str, default='auto',
                        choices=['auto', 'hold', 'vlm'],
                        help='altitude handling: auto = controller zooms toward des_altitude, '
                             'hold = constant scale, vlm = model also picks A0/A1/A2')
    parser.add_argument('--vlm_enhance', type=int, default=1,
                        help='CLAHE contrast enhancement before JPEG encoding; 0 sends raw crops')
    parser.add_argument('--vlm_annotate', type=int, default=1,
                        help='1: draw the 8 candidate headings on the current frame')
    parser.add_argument('--vlm_annotate_style', type=str, default='arrows',
                        choices=['arrows', 'ring', 'off'],
                        help='annotation style: arrows (through-centre, legacy), '
                             'ring (edge ticks, clear centre, bottom HUD), off')
    parser.add_argument('--vlm_max_calls', type=int, default=400,
                        help='hard cap on remote calls per episode (cost guard)')
    parser.add_argument('--vlm_save_frames', type=int, default=0, choices=[0, 1],
                        help='save the exact per-step prompt view to <run_dir>/frames (default 0)')
    parser.add_argument('--vlm_keep_prompts', action='store_true', default=False,
                        help='store the text-only prompt of every step in the JSON logs')
    parser.add_argument('--vlm_num_episodes', type=int, default=1)
    parser.add_argument('--vlm_start_index', type=int, default=0)
    parser.add_argument('--vlm_split', type=str, default='val_unseen',
                        choices=['train', 'val_seen', 'val_unseen', 't_unseen'])
    parser.add_argument('--vlm_health_check', type=int, default=1,
                        help='1: one tiny text call before the first episode')
    parser.add_argument('--vlm_verbose', type=int, default=1)

    # Load the model from
    parser.add_argument("--resume_file", default=None, help='path of the trained model')
    parser.add_argument("--pretrained_weight_for_lora", default=None, help='path of the trained model')

    # EUPE dir
    parser.add_argument('--REPO_DIR', type=str, default='/home/my123/Documents/RemoteUAV/src/model/SpareRCNN_nav_full_time_query/EUPE')
    parser.add_argument('--weights_DIR', type=str, default='/home/my123/Documents/RemoteUAV/datasets/pretrained_weights/EUPE-ViT-B.pt')

    # pretrained vit weight
    parser.add_argument('--pretrained_weights', default='/home/my123/Documents/RemoteUAV/datasets/pretrained_weights/RemoteCLIP-ViT-B-32.pt', type=str, help="Path to pretrained weights to evaluate.")
    parser.add_argument('--arch', default='vit_small', type=str, help='Architecture')
    parser.add_argument('--patch_size', default=8, type=int, help='Patch resolution of the model.')
    parser.add_argument("--checkpoint_key", default="teacher", type=str, help='Key to use in the checkpoint (example: "teacher")')
    
    # dataset type
    parser.add_argument('--dataset_type', type=str, default='data_small', help='[data_small , data_large_scale]')
    # detect
    parser.add_argument('--detect_decoder_layers', type=int, default=2)
    parser.add_argument("--num_queries",type=int, default=60)
    parser.add_argument("--num_classes",type=int, default=60)
    # xview
    parser.add_argument("--nss_w",type=float, default=1)
    parser.add_argument("--nss_r",type=int, default=0)
    parser.add_argument('--darknet_model_file', type=str, default='/home/my123/Documents/RemoteUAV/datasets/pretrained_weights/yolo_v3.cfg')
    parser.add_argument('--backbone_weight_file', type=str, default='/home/my123/Documents/RemoteUAV/datasets/pretrained_weights/best.pt')
    # model hyparameters
    parser.add_argument('--vision_demb', type=int, default=768)
    parser.add_argument('--vision_compression', type=str, default='patch_merge2',
                        choices=['legacy_conv4', 'patch_merge2', 'current_dense'],
                        help='patch_merge2: 2x2 PatchMerger to 7x7=49 tokens; '
                             'legacy_conv4: old 4x4=16 tokens; '
                             'current_dense: current frame uses 14x14=196 tokens, history stays 49 tokens')
    parser.add_argument('--demb', type=int, default=768)
    parser.add_argument('--encoder_heads', type=int, default=16)
    parser.add_argument('--encoder_layers', type=int, default=2)
    parser.add_argument("--dropout_full_connect",type=float, default=0.1)
    parser.add_argument("--dropout_transformer_encoder",type=float, default=0.1)
    parser.add_argument('--num_input_actions', type=int, default=1)
    parser.add_argument('--parsed_instruction', '-parsed_instruction', action='store_true', default=False)
    # dropout rate for processed lang and visual embeddings
    parser.add_argument("--dropout_emb",type=float, default=0)

    # Listener Model Config
    parser.add_argument("--ml_weight", type=float, default=1)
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
    DATASET_TYPE = args.dataset_type
    
    # setup object detection file path
    args.save_obj_label_file_name = '{}_{}.json'.format(args.save_obj_label_file_name.split('.json')[0], args.dataset_type)
    args.save_seg_label_file_path = '{}_{}'.format(args.save_seg_label_file_path, args.dataset_type)

    # Setup input paths
    args.train_dataset_dir = os.path.join(ROOTDIR,  'train_images')
    args.train_dataset_mask_dir = os.path.join(ROOTDIR,  'train_masksv2')
    
    args.val_dataset_dir = os.path.join(ROOTDIR,  'train_images')

    args.train_anno_dir = os.path.join(ROOTDIR,  'annotations/{}'.format(DATASET_TYPE))
    args.val_anno_dir = os.path.join(ROOTDIR, 'annotations/{}'.format(DATASET_TYPE))

    # Build paths
    args.ckpt_dir = os.path.join(args.output_dir, 'ckpts')
    args.log_dir = os.path.join(args.output_dir, 'logs')
    args.pred_dir = os.path.join(args.output_dir, 'preds')

    os.makedirs(args.save_seg_label_file_path, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.pred_dir, exist_ok=True)
    os.makedirs(args.pred_dir + '/pred_images', exist_ok=True)
    os.makedirs(args.pred_dir + '/pred_obj_detect', exist_ok=True)
    os.makedirs(args.pred_dir + '/gt_images', exist_ok=True)

    # VLM navigation: widen the action budget (default 3x) and normalise the
    # candidate length ratios into a tuple the policy can consume directly.
    scale = max(1, int(getattr(args, 'vlm_action_len_scale', 3)))
    computed_max_steps = max(1, int(args.max_action_len) * scale)
    max_steps_cap = int(getattr(args, 'vlm_max_steps', 30) or 0)
    args.prompt_max_action_len = (min(computed_max_steps, max_steps_cap)
                                  if max_steps_cap > 0 else computed_max_steps)

    ratios = getattr(args, 'vlm_length_ratios', '0.1,0.2,1.0')
    if isinstance(ratios, str):
        ratios = tuple(float(x) for x in ratios.replace(' ', '').split(',') if x)
    include_l0 = bool(getattr(args, 'vlm_include_l0', 0))
    if include_l0:
        if len(ratios) == 3:
            ratios = (0.0,) + ratios
        if len(ratios) != 4:
            raise ValueError('--vlm_include_l0=1 needs 3 or 4 length values, got {}'.format(ratios))
        if abs(float(ratios[0])) > 1e-9:
            raise ValueError('--vlm_include_l0=1 requires the first ratio to be 0.0, got {}'.format(ratios))
    elif len(ratios) != 3:
        raise ValueError('--vlm_length_ratios must contain exactly 3 values without L0, got {}'.format(ratios))
    args.vlm_length_ratios = ratios
    args.vlm_include_l0 = include_l0

    if getattr(args, 'vlm_extra_payload', None):
        import json as _json
        args.vlm_extra_payload = _json.loads(args.vlm_extra_payload)

    if getattr(args, 'nav_model', 'none').lower() != 'none':
        print('[parser] prompt-VLM navigation: model={} max_action_len={} '
              '({}x{} cap {}) altitude={} seed={} L0={} map_limit={}x{}'.format(
                  args.nav_model, args.prompt_max_action_len, args.max_action_len, scale,
                  max_steps_cap, args.vlm_altitude_mode,
                  getattr(args, 'vlm_seed', None),
                  int(getattr(args, 'vlm_include_l0', 0)),
                  int(getattr(args, 'vlm_map_limit', 1)),
                  getattr(args, 'vlm_map_limit_factor', 1.0)))
        print('[parser] prompt range hint: {}'.format(getattr(args, 'vlm_range_hint', 'map')))

    return args
