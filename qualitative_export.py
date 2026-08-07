"""
定性结果导出脚本：加载已训练权重，导出原图 / 预测裁剪 / GT 裁剪 / 对比图。

示例（对论文：CPC 训练 + FCDB 可视化，默认导出全部）:
  python qualitative_export.py \
    --exp CPC_PA_CP_repeat42 \
    --ckpt best-iou.pth \
    --dataset FCDB

只导出前 N 张可加: --max_images 50

输出目录默认:
  ./qualitative_results/<exp>_<dataset>/
每张图 4 个文件:
  {idx}_{name}_original.jpg
  {idx}_{name}_pred_best.jpg
  {idx}_{name}_gt_best.jpg
  {idx}_{name}_comparison.jpg   # 红框=预测，绿框=GT
"""

import argparse
import os
import pickle

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from cropping_dataset import (
    FCDBDataset,
    FLMSDataset,
    GAICDataset,
    generate_target_size_crop_mask,
)
from gafic_model import HumanCentricCroppingModel
from test import compute_iou_and_disp, denormalize_image, save_qualitative_results


IMAGE_NET_MEAN = [0.485, 0.456, 0.406]
IMAGE_NET_STD = [0.229, 0.224, 0.225]


def parse_args():
    parser = argparse.ArgumentParser(description='Export qualitative cropping results')
    parser.add_argument('--exp', type=str, default='CPC_PA_CP_repeat42',
                        help='experiment folder name under ./experiments/')
    parser.add_argument('--ckpt', type=str, default='best-iou.pth',
                        help='checkpoint filename under experiments/<exp>/checkpoints/')
    parser.add_argument('--dataset', type=str, default='FCDB',
                        choices=['FCDB', 'FLMS', 'GAICD'],
                        help='dataset used for qualitative export')
    parser.add_argument('--max_images', type=int, default=0,
                        help='max number of images to export (0 = all)')
    parser.add_argument('--out_dir', type=str, default='',
                        help='output directory (default: ./qualitative_results/<exp>_<dataset>)')
    parser.add_argument('--only_human', action='store_true',
                        help='only evaluate human-centric subset')
    parser.add_argument('--gpu_id', type=int, default=0)
    return parser.parse_args()


def get_pdefined_anchors(predefined_pkl):
    anchors = np.array(
        pickle.load(open(predefined_pkl, 'rb'), encoding='iso-8859-1')
    ).astype(np.float32)
    return anchors


def load_model(exp_name, ckpt_name, gpu_id):
    from config_CPC import cfg as cpc_cfg
    from config_GAICD import cfg as gaicd_cfg

    is_cpc = exp_name.startswith('CPC')
    cfg = cpc_cfg if is_cpc else gaicd_cfg
    cfg.use_partition_aware = True
    cfg.partition_aware_type = 9
    cfg.use_content_preserve = True
    cfg.content_preserve_type = 'conv' if '-conv' in exp_name else 'gcn'
    cfg.only_content_preserve = False
    cfg.gpu_id = gpu_id

    ckpt_path = os.path.join('./experiments', exp_name, 'checkpoints', ckpt_name)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError('Checkpoint not found: {}'.format(ckpt_path))

    device = torch.device('cuda:{}'.format(gpu_id))
    torch.cuda.set_device(gpu_id)
    model = HumanCentricCroppingModel(loadweights=False, cfg=cfg)
    state = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(state, strict=False)
    model = model.eval().to(device)
    print('Loaded:', ckpt_path)
    print('Config: dataset_prefix={}, content_preserve_type={}'.format(
        'CPC' if is_cpc else 'GAICD', cfg.content_preserve_type))
    return model, cfg, device


def export_fcdb_or_flms(model, cfg, device, dataset_name, out_dir, max_images, only_human):
    anchors = get_pdefined_anchors(cfg.predefined_pkl)
    DatasetCls = FCDBDataset if dataset_name == 'FCDB' else FLMSDataset
    dataset = DatasetCls(only_human_images=only_human,
                         keep_aspect_ratio=cfg.keep_aspect_ratio)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=1, shuffle=False,
        num_workers=cfg.num_workers, drop_last=False)

    os.makedirs(out_dir, exist_ok=True)
    count = 0
    with torch.no_grad():
        for batch_idx, batch_data in enumerate(tqdm(loader, desc=dataset_name)):
            if max_images > 0 and count >= max_images:
                break

            im = batch_data[0].to(device)
            gt_crop = batch_data[1]
            humanbox = batch_data[2].to(device)
            part_mask = batch_data[3].to(device)
            width = batch_data[4].item()
            height = batch_data[5].item()

            crop = np.zeros((len(anchors), 4), dtype=np.float32)
            crop[:, 0::2] = anchors[:, 0::2] * im.shape[-1]
            crop[:, 1::2] = anchors[:, 1::2] * im.shape[-2]
            crop_mask = generate_target_size_crop_mask(
                crop, im.shape[-1], im.shape[-2], 64, 64)
            crop_t = torch.from_numpy(crop).unsqueeze(0).to(device)
            crop_mask_t = torch.from_numpy(crop_mask).unsqueeze(0).to(device)
            _, _, H, W = crop_mask_t.shape
            dummy_heat = torch.ones(1, 1, H, W, device=device)

            _, _, scores = model(im, crop_t, humanbox, crop_mask_t, part_mask, dummy_heat)
            scores = scores.reshape(-1).cpu().numpy()
            idx = int(np.argmax(scores))

            pred_box = [
                int(anchors[idx][0] * width),
                int(anchors[idx][1] * height),
                int(anchors[idx][2] * width),
                int(anchors[idx][3] * height),
            ]
            pred_t = torch.tensor([pred_box], dtype=torch.float32)
            gt_t = gt_crop.reshape(-1, 4).float()
            iou, disp = compute_iou_and_disp(gt_t, pred_t, width, height)

            gt_valid = gt_t[gt_t[:, 0] >= 0]
            if gt_valid.numel() == 0:
                gt_box = pred_box
            else:
                inter_x1 = torch.maximum(gt_valid[:, 0], pred_t[:, 0])
                inter_y1 = torch.maximum(gt_valid[:, 1], pred_t[:, 1])
                inter_x2 = torch.minimum(gt_valid[:, 2], pred_t[:, 2])
                inter_y2 = torch.minimum(gt_valid[:, 3], pred_t[:, 3])
                inter = torch.clamp(inter_x2 - inter_x1, min=0) * torch.clamp(inter_y2 - inter_y1, min=0)
                area1 = (gt_valid[:, 2] - gt_valid[:, 0]) * (gt_valid[:, 3] - gt_valid[:, 1])
                area2 = (pred_t[:, 2] - pred_t[:, 0]) * (pred_t[:, 3] - pred_t[:, 1])
                ious = inter / (area1 + area2 - inter + 1e-6)
                gt_box = gt_valid[int(torch.argmax(ious))].tolist()

            image_name = dataset.image_list[batch_idx]
            image_file = os.path.join(dataset.image_dir, image_name)
            if os.path.exists(image_file):
                original = Image.open(image_file).convert('RGB')
            else:
                original = denormalize_image(im[0]).resize((int(width), int(height)))

            stem = os.path.splitext(os.path.basename(image_name))[0]
            tag = '{:04d}_{}_iou{:.3f}_disp{:.3f}'.format(count, stem, iou, disp)
            save_qualitative_results(original, pred_box, gt_box, out_dir, tag)
            count += 1

    print('Saved {} {} qualitative samples to {}'.format(count, dataset_name, out_dir))


def export_gaicd(model, cfg, device, out_dir, max_images, only_human):
    dataset = GAICDataset(only_human_images=only_human,
                          split='test',
                          keep_aspect_ratio=cfg.keep_aspect_ratio)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=1, shuffle=False,
        num_workers=cfg.num_workers, drop_last=False)

    os.makedirs(out_dir, exist_ok=True)
    count = 0
    with torch.no_grad():
        for batch_idx, batch_data in enumerate(tqdm(loader, desc='GAICD')):
            if max_images > 0 and count >= max_images:
                break

            im = batch_data[0].to(device)
            crop = batch_data[1].to(device)
            humanbox = batch_data[2].to(device)
            heat_map = batch_data[3].to(device)
            crop_mask = batch_data[4].to(device)
            part_mask = batch_data[5].to(device)
            scores = batch_data[6].reshape(-1).numpy()
            width = batch_data[7].item()
            height = batch_data[8].item()

            _, _, pre_scores = model(im, crop, humanbox, crop_mask, part_mask, heat_map)
            pre_scores = pre_scores.cpu().numpy().reshape(-1)
            pred_idx = int(np.argmax(pre_scores))
            gt_idx = int(np.argmax(scores))

            # crop boxes are in network input resolution; map to original size
            net_h, net_w = im.shape[-2], im.shape[-1]
            scale_x = float(width) / net_w
            scale_y = float(height) / net_h
            pred_box_net = crop[0, pred_idx].cpu().numpy()
            gt_box_net = crop[0, gt_idx].cpu().numpy()
            pred_box = [
                pred_box_net[0] * scale_x, pred_box_net[1] * scale_y,
                pred_box_net[2] * scale_x, pred_box_net[3] * scale_y,
            ]
            gt_box = [
                gt_box_net[0] * scale_x, gt_box_net[1] * scale_y,
                gt_box_net[2] * scale_x, gt_box_net[3] * scale_y,
            ]

            image_name = dataset.image_list[batch_idx]
            image_file = os.path.join(dataset.image_dir, image_name)
            if os.path.exists(image_file):
                original = Image.open(image_file).convert('RGB')
            else:
                original = denormalize_image(im[0]).resize((int(width), int(height)))

            stem = os.path.splitext(os.path.basename(image_name))[0]
            tag = '{:04d}_{}'.format(count, stem)
            save_qualitative_results(original, pred_box, gt_box, out_dir, tag)
            count += 1

    print('Saved {} GAICD qualitative samples to {}'.format(count, out_dir))


def main():
    args = parse_args()
    model, cfg, device = load_model(args.exp, args.ckpt, args.gpu_id)

    out_dir = args.out_dir or os.path.join(
        './qualitative_results', '{}_{}'.format(args.exp, args.dataset))
    print('Output directory:', out_dir)

    if args.dataset in ['FCDB', 'FLMS']:
        export_fcdb_or_flms(
            model, cfg, device, args.dataset, out_dir,
            args.max_images, args.only_human)
    else:
        export_gaicd(
            model, cfg, device, out_dir,
            args.max_images, args.only_human)

    print('Done. Red box = prediction, green box = GT.')


if __name__ == '__main__':
    main()
