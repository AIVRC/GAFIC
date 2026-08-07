import os
import sys
import numpy as np
from tensorboardX import SummaryWriter
import torch
import time
import datetime
import csv
from tqdm import tqdm
import shutil
import pickle
from scipy.stats import spearmanr, pearsonr
import torch.backends.cudnn as cudnn
import math
import torchvision.transforms as transforms
from PIL import Image, ImageDraw

from cropping_dataset import FCDBDataset, FLMSDataset, GAICDataset, generate_target_size_crop_mask
from config_GAICD import cfg
from gafic_model import HumanCentricCroppingModel


device = torch.device('cuda:{}'.format(cfg.gpu_id))
torch.cuda.set_device(cfg.gpu_id)
IMAGE_NET_MEAN = [0.485, 0.456, 0.406]
IMAGE_NET_STD = [0.229, 0.224, 0.225]

def denormalize_image(tensor):
    """将归一化的图像张量转换为可保存的PIL图像"""
    inp = tensor.cpu().numpy().transpose((1, 2, 0))
    # 反归一化
    mean = np.array(IMAGE_NET_MEAN)
    std = np.array(IMAGE_NET_STD)
    inp = inp * std + mean
    inp = np.clip(inp, 0, 1)  # 确保值在0-1范围内
    inp = (inp * 255).astype(np.uint8)
    return Image.fromarray(inp)


def draw_red_box_on_image(image, box, output_path=None):
    """
    在图片上绘制红色边界框
    :param image: PIL Image对象或者图像路径
    :param box: 边界框坐标 (x1, y1, x2, y2)
    :param output_path: 输出图像路径（如果为None则不保存）
    :return: 带边界框的PIL Image对象
    """

    if isinstance(image, str):
        img = Image.open(image)
    else:
        img = image

    # 创建Draw对象
    draw = ImageDraw.Draw(img)

    # 设置红色边框参数
    border_color = (255, 0, 0)  # 红色
    border_width = 3  # 边框宽度
    # print('box', box)


    # 绘制矩形框
    draw.rectangle(box, outline=border_color, width=border_width)

    if output_path:
        img.save(output_path)

    return img


def save_qualitative_results(original_image, pred_box, gt_box, save_dir, tag):
    """
    保存定性结果（每张测试图生成4个文件）：
      {tag}_original.jpg    —— 原图
      {tag}_pred_best.jpg   —— 模型预测分数最高的候选框裁剪
      {tag}_gt_best.jpg     —— 标签（GT）分数最高的候选框裁剪
      {tag}_comparison.jpg  —— 对比图：红框=模型预测，绿框=GT
    :param original_image: PIL Image（与原图同尺寸）
    :param pred_box: (x1, y1, x2, y2) 模型预测最佳框（像素坐标）
    :param gt_box:   (x1, y1, x2, y2) GT最佳框（像素坐标）
    :param save_dir: 输出目录
    :param tag: 文件名前缀
    """
    os.makedirs(save_dir, exist_ok=True)
    im_w, im_h = original_image.size

    def clamp_box(box):
        """把框坐标裁剪到图像范围内，防止越界"""
        x1 = max(0, min(int(box[0]), im_w - 1))
        y1 = max(0, min(int(box[1]), im_h - 1))
        x2 = max(0, min(int(box[2]), im_w))
        y2 = max(0, min(int(box[3]), im_h))
        return [x1, y1, x2, y2]

    pred_box = clamp_box(pred_box)
    gt_box   = clamp_box(gt_box)

    # 1. 原图
    original_image.save(os.path.join(save_dir, '{}_original.jpg'.format(tag)))

    # 2. 模型预测最佳裁剪
    if pred_box[2] > pred_box[0] and pred_box[3] > pred_box[1]:
        pred_crop_img = original_image.crop(tuple(pred_box))
        pred_crop_img.save(os.path.join(save_dir, '{}_pred_best.jpg'.format(tag)))

    # 3. GT 最佳裁剪
    if gt_box[2] > gt_box[0] and gt_box[3] > gt_box[1]:
        gt_crop_img = original_image.crop(tuple(gt_box))
        gt_crop_img.save(os.path.join(save_dir, '{}_gt_best.jpg'.format(tag)))

    # 4. 对比图（红=预测，绿=GT）
    cmp_img = original_image.copy()
    draw = ImageDraw.Draw(cmp_img)
    draw.rectangle(pred_box, outline=(255, 0, 0), width=3)   # 红框：模型预测
    draw.rectangle(gt_box,   outline=(0, 255, 0), width=3)   # 绿框：GT
    cmp_img.save(os.path.join(save_dir, '{}_comparison.jpg'.format(tag)))


def compute_acc(gt_scores, pr_scores):
    assert (len(gt_scores) == len(pr_scores)), '{} vs. {}'.format(len(gt_scores), len(pr_scores))
    sample_cnt = 0
    acc4_5  = [0 for i in range(4)]
    acc4_10 = [0 for i in range(4)]
    for i in range(len(gt_scores)):
        gts, preds = gt_scores[i], pr_scores[i]
        id_gt = sorted(range(len(gts)), key=lambda j : gts[j], reverse=True)
        id_pr = sorted(range(len(preds)), key=lambda j : preds[j], reverse=True)
        for k in range(4):
            temp_acc4_5  = 0.
            temp_acc4_10 = 0.
            for j in range(k+1):
                if gts[id_pr[j]] >= gts[id_gt[4]]:
                    temp_acc4_5 += 1.0
                if gts[id_pr[j]] >= gts[id_gt[9]]:
                    temp_acc4_10 += 1.0
            acc4_5[k]  += (temp_acc4_5 / (k+1.0))
            acc4_10[k] += ((temp_acc4_10) / (k+1.0))
        sample_cnt += 1
    acc4_5  = [i / sample_cnt for i in acc4_5]
    acc4_10 = [i / sample_cnt for i in acc4_10]
    # print('acc4_5', acc4_5)
    # print('acc4_10', acc4_10)
    avg_acc4_5  = sum(acc4_5)  / len(acc4_5)
    avg_acc4_10 = sum(acc4_10) / len(acc4_10)
    return avg_acc4_5, avg_acc4_10

def compute_iou_and_disp(gt_crop, pre_crop, im_w, im_h):
    """
    :param gt_crop: [[x1,y1,x2,y2]]
    :param pre_crop: [[x1,y1,x2,y2]]
    :return:
    """
    gt_crop = gt_crop[gt_crop[:,0] >= 0]
    zero_t  = torch.zeros(gt_crop.shape[0])
    over_x1 = torch.maximum(gt_crop[:,0], pre_crop[:,0])
    over_y1 = torch.maximum(gt_crop[:,1], pre_crop[:,1])
    over_x2 = torch.minimum(gt_crop[:,2], pre_crop[:,2])
    over_y2 = torch.minimum(gt_crop[:,3], pre_crop[:,3])
    over_w  = torch.maximum(zero_t, over_x2 - over_x1)
    over_h  = torch.maximum(zero_t, over_y2 - over_y1)
    inter   = over_w * over_h
    area1   = (gt_crop[:,2] - gt_crop[:,0]) * (gt_crop[:,3] - gt_crop[:,1])
    area2   = (pre_crop[:,2] - pre_crop[:,0]) * (pre_crop[:,3] - pre_crop[:,1])
    union   = area1 + area2 - inter
    iou     = inter / union
    disp    = (torch.abs(gt_crop[:, 0] - pre_crop[:, 0]) + torch.abs(gt_crop[:, 2] - pre_crop[:, 2])) / im_w + \
              (torch.abs(gt_crop[:, 1] - pre_crop[:, 1]) + torch.abs(gt_crop[:, 3] - pre_crop[:, 3])) / im_h
    iou_idx = torch.argmax(iou, dim=-1)
    dis_idx = torch.argmin(disp, dim=-1)
    index   = dis_idx if (iou[iou_idx] == iou[dis_idx]) else iou_idx
    return iou[index].item(), disp[index].item()


def evaluate_on_GAICD(model, only_human=True):
    model.eval()
    print('='*5, 'Evaluating on GAICD dataset', '='*5)
    srcc_list = []
    gt_scores = []
    pr_scores = []
    count = 0
    test_dataset = GAICDataset(only_human_images=only_human,
                               split='test',
                               keep_aspect_ratio=cfg.keep_aspect_ratio)
    test_loader  = torch.utils.data.DataLoader(
                        test_dataset, batch_size=1,
                        shuffle=False, num_workers=cfg.num_workers,
                        drop_last=False)
    device = next(model.parameters()).device
    timestamp_seconds = int(time.time())

    # ===== 新增：定性结果输出目录（原图 / 预测最佳裁剪 / GT最佳裁剪 / 对比图）=====
    qualitative_dir = './qualitative_results'
    os.makedirs(qualitative_dir, exist_ok=True)

    with torch.no_grad():
        for batch_idx, batch_data in enumerate(tqdm(test_loader)):
            im        = batch_data[0].to(device)
            crop      = batch_data[1].to(device)
            humanbox  = batch_data[2].to(device)
            heat_map  = batch_data[3]
            crop_mask = batch_data[4].to(device)
            part_mask = batch_data[5].to(device)
            scores    = batch_data[6].reshape(-1).numpy().tolist()
            width     = batch_data[7]
            height    = batch_data[8]
            count    += im.shape[0]

            part_feat, heat_map, pre_scores = model(im, crop, humanbox, crop_mask, part_mask, heat_map.to(device))
            pre_scores = pre_scores.cpu().detach().numpy().reshape(-1)

            # ===== 修改：保存定性结果（替代原来的 output_pre_images 红框逻辑）=====
            original_image = denormalize_image(im[0])
            tag = '{:04d}_{}'.format(batch_idx, timestamp_seconds)

            # 模型预测分数最高的候选框
            predicted_idx = int(np.argmax(pre_scores))
            pred_box = crop[0, predicted_idx].cpu().numpy()

            # GT 标签分数最高的候选框
            gt_best_idx = int(np.argmax(scores))
            gt_box = crop[0, gt_best_idx].cpu().numpy()

            save_qualitative_results(original_image, pred_box, gt_box,
                                     qualitative_dir, tag)
            # ===== 修改结束 =====

            srcc_list.append(spearmanr(scores, pre_scores)[0])
            gt_scores.append(scores)
            pr_scores.append(pre_scores)

    srcc = sum(srcc_list) / len(srcc_list)
    acc5, acc10 = compute_acc(gt_scores, pr_scores)
    print('Test on GAICD {} images, SRCC={:.3f}, acc5={:.3f}, acc10={:.3f}'.format(
        count, srcc, acc5, acc10
    ))
    return srcc, acc5, acc10

def get_pdefined_anchor():
    # get predefined boxes(x1, y1, x2, y2)
    pdefined_anchors = np.array(pickle.load(open(cfg.predefined_pkl, 'rb'), encoding='iso-8859-1')).astype(np.float32)
    print('num of pre-defined anchors: ', pdefined_anchors.shape)
    return pdefined_anchors

def get_pdefined_anchor_v1(im_w, im_h):
    bins = 12.0
    step_h = im_h / bins
    step_w = im_w / bins
    pdefined_anchors = []
    for x1 in range(0,4):
        for y1 in range(0,4):
            for x2 in range(8,12):
                for y2 in range(8,12):
                    if (x2 - x1) * (y2 - y1) > 0.4999 * bins * bins and (y2 - y1) * step_w / (
                            x2 - x1) / step_h > 0.5 and (y2 - y1) * step_w / (x2 - x1) / step_h < 2.0:
                        x1 = float(step_h*(0.5+x1)) / im_w
                        y1 = float(step_w*(0.5+y1)) / im_h
                        x2 = float(step_h * (0.5 + x2)) / im_w
                        y2 = float(step_w*(0.5+y2)) / im_h
                        pdefined_anchors.append([x1, y1, x2, y2])
    pdefined_anchors = np.array(pdefined_anchors).reshape(-1,4)
    print('num of pre-defined anchors: ', pdefined_anchors.shape)
    return pdefined_anchors

def evaluate_on_FCDB_and_FLMS(model, dataset='both', only_human=True):
    from config_CPC import cfg
    model.eval()
    device = next(model.parameters()).device
    pdefined_anchors = get_pdefined_anchor() # n,4, (x1,y1,x2,y2)
    accum_disp = 0
    accum_iou  = 0
    crop_cnt = 0
    alpha = 0.75
    alpha_cnt = 0
    cnt = 0

    print('=' * 5, 'Evaluating on FCDB&FLMS', '=' * 5)
    with torch.no_grad():
        if dataset == 'FCDB':
            test_set = [FCDBDataset]
        elif dataset == 'FLMS':
            test_set = [FLMSDataset]
        else:
            test_set = [FCDBDataset,FLMSDataset]
        for dataset in test_set:
            test_dataset= dataset(only_human_images=only_human,
                                  keep_aspect_ratio=cfg.keep_aspect_ratio)
            test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1,
                                                      shuffle=False, num_workers=cfg.num_workers,
                                                      drop_last=False)
            for batch_idx, batch_data in enumerate(tqdm(test_loader)):
                im = batch_data[0].to(device)
                gt_crop = batch_data[1]
                humanbox = batch_data[2].to(device)
                part_mask = batch_data[3].to(device)
                width = batch_data[4].item()
                height = batch_data[5].item()

                crop = np.zeros((len(pdefined_anchors), 4), dtype=np.float32)
                crop[:, 0::2] = pdefined_anchors[:, 0::2] * im.shape[-1]
                crop[:, 1::2] = pdefined_anchors[:, 1::2] * im.shape[-2]
                crop_mask = generate_target_size_crop_mask(crop, im.shape[-1], im.shape[-2], 64, 64)

                crop = torch.from_numpy(crop).unsqueeze(0).to(device)
                crop_mask = torch.from_numpy(crop_mask).unsqueeze(0).to(device)
                # FCDB 没有 heat_map，生成与 crop_mask 空间尺寸一致的 dummy（模型内部处理分辨率）
                _, _, H, W = crop_mask.shape
                dummy_heat_map = torch.ones(1, 1, H, W).to(device)
                part_feat, heat_map, scores = model(im, crop, humanbox, crop_mask, part_mask, dummy_heat_map)
                # get best crop
                scores = scores.reshape(-1).cpu().detach().numpy()
                idx = np.argmax(scores)
                pred_x1 = int(pdefined_anchors[idx][0] * width)
                pred_y1 = int(pdefined_anchors[idx][1] * height)
                pred_x2 = int(pdefined_anchors[idx][2] * width)
                pred_y2 = int(pdefined_anchors[idx][3] * height)
                pred_crop = torch.tensor([[pred_x1, pred_y1, pred_x2, pred_y2]])
                gt_crop   = gt_crop.reshape(-1,4)

                iou, disp = compute_iou_and_disp(gt_crop, pred_crop, width, height)
                if iou >= alpha:
                    alpha_cnt += 1
                accum_iou += iou
                accum_disp += disp
                cnt += 1

    avg_iou  = accum_iou / cnt
    avg_disp = accum_disp / (cnt * 4.0)
    avg_recall = float(alpha_cnt) / cnt
    print('Test on {} images, IoU={:.4f}, Disp={:.4f}, recall={:.4f}(iou>={:.2f})'.format(
        cnt, avg_iou, avg_disp, avg_recall, alpha
    ))
    return avg_iou, avg_disp

def weight_translate():
    model = HumanCentricCroppingModel(loadweights=False, cfg=cfg)
    model_dir = './experiments/ablation_study/GAICD_PA_CP'

    src_weight_path = os.path.join(model_dir, 'checkpoints_origin')
    tar_weight_path = os.path.join(model_dir, 'checkpoints')
    for file in os.listdir(src_weight_path):
        if not file.endswith('.pth'):
            continue
        weight = os.path.join(src_weight_path, file)
        weight_dict = torch.load(weight)
        model_state_dict = model.state_dict()
        new_state_dict = dict()
        for name,params in weight_dict.items():
            if name in model_state_dict:
                new_state_dict[name] = params
            else:
                if 'p_conv' in name:
                    name = name.replace('p_conv', 'group_conv')
                    new_state_dict[name] = params
                else:
                    print(name)
        try:
            model.load_state_dict(new_state_dict)
            torch.save(new_state_dict, os.path.join(tar_weight_path, file))
            print(f'trans {file} successfully...')
        except:
            print(f'trans {file} failed...')
            break


if __name__ == '__main__':
    from config_GAICD import cfg
    cfg.use_partition_aware = True
    cfg.partition_aware_type = 9
    cfg.use_content_preserve = True
    cfg.content_preserve_type = 'conv'
    cfg.only_content_preserve = False

    model = HumanCentricCroppingModel(loadweights=False, cfg=cfg)

    # Auto-discover experiments with checkpoints
    exp_root = cfg.exp_root
    target_candidates = []
    if os.path.isdir(exp_root):
        for subdir in sorted(os.listdir(exp_root)):
            ckpt_dir = os.path.join(exp_root, subdir, 'checkpoints')
            if os.path.isdir(ckpt_dir):
                ckpt_files = [f for f in os.listdir(ckpt_dir) if f.endswith('.pth')]
                if ckpt_files:
                    # Tag matches content_preserve_type in experiment name
                    match_tag = (cfg.content_preserve_type == 'conv' and '-conv' in subdir) or \
                                (cfg.content_preserve_type == 'gcn' and '-conv' not in subdir
                                 and '-gcn' not in subdir)
                    target_candidates.append((subdir, ckpt_dir, ckpt_files, match_tag))
    if not target_candidates:
        print(f'ERROR: No experiment with checkpoints found in {exp_root}')
        print('Make sure you have trained the model first (train_GAFIC.py)')
        exit(1)

    # List all
    print('Available experiments with checkpoints:')
    for name, ckpt_dir, files, match in target_candidates:
        tag = '  [MATCH config]' if match else '  [config mismatch]'
        print(f'  {name}: {len(files)} checkpoint(s){tag}')

    # Prefer experiments matching content_preserve_type; among those take latest by name
    matching = [c for c in target_candidates if c[3]]
    if matching:
        latest_name, ckpt_dir, files, _ = matching[-1]
    else:
        latest_name, ckpt_dir, files, _ = target_candidates[-1]
        print(f'\nWARNING: No experiment matches content_preserve_type={cfg.content_preserve_type}. '
              f'Expect state_dict mismatch.')
    print(f'\nUsing experiment: {latest_name}')

    # Choose checkpoint file
    checkpoint_path = os.path.join(ckpt_dir, 'best-srcc.pth')
    if not os.path.exists(checkpoint_path):
        checkpoint_path = os.path.join(ckpt_dir, sorted(files)[-1])
        print(f'best-srcc.pth not found, using: {os.path.basename(checkpoint_path)}')

    print(f'Loading checkpoint: {checkpoint_path}')
    raw_state_dict = torch.load(checkpoint_path, map_location='cpu')
    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(raw_state_dict.keys())

    # ===== Translate old state_dict keys to new architecture =====
    new_state_dict = {}
    missing_from_ckpt = []
    for name in model_keys:
        if name in raw_state_dict:
            new_state_dict[name] = raw_state_dict[name]
            continue

        param = model.state_dict()[name]

        # 1) content_preserve relation_encoder: gcn -> conv
        #    Old (GCN GraphResoningModule): phi, theta, weight
        #    New (Conv Sequential): .0: Conv2d(c,c,3), .2: Conv2d(c,inter,1)
        if name.startswith('content_preserve.relation_encoder.'):
            layer_idx = int(name.split('.')[3])
            if layer_idx == 0:
                # Conv2d(in_dim, in_dim, kernel=3)
                c = param.shape[0]
                if 'content_preserve.relation_encoder.weight' in raw_state_dict:
                    gcn_w = raw_state_dict['content_preserve.relation_encoder.weight']
                    identity_3x3 = torch.zeros(c, c, 3, 3)
                    for i in range(c):
                        identity_3x3[i, i % gcn_w.shape[1], 1, 1] = 1.0
                    if name.endswith('.weight'):
                        new_state_dict[name] = identity_3x3
                    else:
                        new_state_dict[name] = torch.zeros(c)
                    continue
            elif layer_idx == 2:
                c_out = param.shape[0]
                if 'content_preserve.relation_encoder.weight' in raw_state_dict:
                    gcn_w = raw_state_dict['content_preserve.relation_encoder.weight']
                    conv1x1 = gcn_w.T[:c_out, :].unsqueeze(-1).unsqueeze(-1)
                    if conv1x1.shape == tuple(param.shape):
                        if name.endswith('.weight'):
                            new_state_dict[name] = conv1x1
                        else:
                            new_state_dict[name] = torch.zeros(c_out)
                        continue
            # Fallback: init from scratch
            if name.endswith('.weight'):
                torch.nn.init.kaiming_normal_(param, mode='fan_out', nonlinearity='relu')
            else:
                torch.nn.init.zeros_(param)
            new_state_dict[name] = param
            continue

        # 2) roi_feat_layer -> fusion_layer / roi_layer / rod_layer
        #    Old roi_feat_layer: [0] Conv2d(r*2,fc1,alignsize), [1] ReLU, [2] Flatten, [3] Linear(fc1,fc2)
        #    New: fusion_layer.0 (Conv2d(r*2,fc1,alignsize)) / fusion_layer.1 ReLU / fusion_layer.2 (Conv2d(fc1,fc2,1x1))
        #         roi_layer.0 (Conv2d(r,r,3x3)), rod_layer.0 (Conv2d(r,r,3x3))
        if 'fusion_layer.' in name:
            fidx = int(name.split('.')[2])
            if fidx == 0 and 'roi_feat_layer.0.weight' in raw_state_dict:
                old_name = name.replace('fusion_layer.0', 'roi_feat_layer.0')
                if old_name in raw_state_dict:
                    new_state_dict[name] = raw_state_dict[old_name]
                    continue
            if fidx == 2 and 'roi_feat_layer.3.weight' in raw_state_dict:
                # Linear(fc1,fc2) -> Conv2d(fc1,fc2,1,1)
                old_w = raw_state_dict['roi_feat_layer.3.weight']  # fc2 x fc1
                new_conv_w = old_w.unsqueeze(-1).unsqueeze(-1)    # fc2 x fc1 x 1 x 1
                if name.endswith('.weight') and new_conv_w.shape == tuple(param.shape):
                    new_state_dict[name] = new_conv_w
                    continue
                if name.endswith('.bias'):
                    new_state_dict[name] = torch.zeros(param.shape)
                    continue

        # 3) New roi_layer / rod_layer: init as near-identity 3x3 conv
        if name.startswith('roi_layer.0.') or name.startswith('rod_layer.0.'):
            if name.endswith('.weight'):
                c = param.shape[0]
                init_tensor = torch.zeros_like(param)
                for i in range(c):
                    init_tensor[i, i, 1, 1] = 1.0
                new_state_dict[name] = init_tensor
                continue
            else:
                new_state_dict[name] = torch.zeros_like(param)
                continue

        missing_from_ckpt.append(name)
        new_state_dict[name] = param

    # Report summary
    extra_in_ckpt = sorted(ckpt_keys - set(new_state_dict.keys()) - {'roi_feat_layer.0.weight',
                            'roi_feat_layer.0.bias', 'roi_feat_layer.3.weight',
                            'roi_feat_layer.3.bias',
                            'content_preserve.relation_encoder.phi.weight',
                            'content_preserve.relation_encoder.theta.weight',
                            'content_preserve.relation_encoder.weight'})
    if missing_from_ckpt:
        print(f'INFO: {len(missing_from_ckpt)} keys initialized (new layers, e.g. roi_layer/rod_layer):')
        for n in missing_from_ckpt[:10]:
            print(f'   {n}')
    if extra_in_ckpt:
        print(f'INFO: {len(extra_in_ckpt)} old keys skipped (no longer in model):')
        for n in extra_in_ckpt[:10]:
            print(f'   {n}')

    model.load_state_dict(new_state_dict, strict=False)
    model = model.eval().to(device)

    evaluate_on_GAICD(model, only_human=False)
    # evaluate_on_GAICD(model, only_human=True)
    # evaluate_on_FCDB_and_FLMS(model, dataset='FCDB&FLMS', only_human=True)
    evaluate_on_FCDB_and_FLMS(model, dataset='FCDB', only_human=False)
    evaluate_on_FCDB_and_FLMS(model, dataset='FLMS', only_human=False)