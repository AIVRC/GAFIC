import torch
import torch.nn as nn
from torch.nn.functional import avg_pool2d, max_pool2d

try:
    from torchvision.ops import roi_align as tv_roi_align
except ImportError:
    tv_roi_align = None


def _roi_align(input, boxes, output_size, spatial_scale=1.0, sampling_ratio=-1):
    if tv_roi_align is None:
        raise ImportError("torchvision.ops.roi_align is not available. "
                          "Please install torchvision >= 0.9.")
    boxes = boxes.float()
    return tv_roi_align(input, boxes, output_size,
                        spatial_scale=spatial_scale,
                        sampling_ratio=sampling_ratio,
                        aligned=True)


class RoIAlign(nn.Module):
    def __init__(self, aligned_height, aligned_width, spatial_scale):
        super().__init__()
        self.aligned_width = int(aligned_width)
        self.aligned_height = int(aligned_height)
        self.spatial_scale = float(spatial_scale)

    def forward(self, features, rois):
        return _roi_align(features, rois,
                          (self.aligned_height, self.aligned_width),
                          spatial_scale=self.spatial_scale)


class RoIAlignAvg(nn.Module):
    def __init__(self, aligned_height, aligned_width, spatial_scale):
        super().__init__()
        self.aligned_width = int(aligned_width)
        self.aligned_height = int(aligned_height)
        self.spatial_scale = float(spatial_scale)

    def forward(self, features, rois):
        x = _roi_align(features, rois,
                       (self.aligned_height + 1, self.aligned_width + 1),
                       spatial_scale=self.spatial_scale)
        return avg_pool2d(x, kernel_size=2, stride=1)


class RoIAlignMax(nn.Module):
    def __init__(self, aligned_height, aligned_width, spatial_scale):
        super().__init__()
        self.aligned_width = int(aligned_width)
        self.aligned_height = int(aligned_height)
        self.spatial_scale = float(spatial_scale)

    def forward(self, features, rois):
        x = _roi_align(features, rois,
                       (self.aligned_height + 1, self.aligned_width + 1),
                       spatial_scale=self.spatial_scale)
        return max_pool2d(x, kernel_size=2, stride=1)


class RoDAlign(nn.Module):
    def __init__(self, aligned_height, aligned_width, spatial_scale):
        super().__init__()
        self.aligned_width = int(aligned_width)
        self.aligned_height = int(aligned_height)
        self.spatial_scale = float(spatial_scale)

    def forward(self, features, rois):
        return _roi_align(features, rois,
                          (self.aligned_height, self.aligned_width),
                          spatial_scale=self.spatial_scale)


class RoDAlignAvg(nn.Module):
    def __init__(self, aligned_height, aligned_width, spatial_scale):
        super().__init__()
        self.aligned_width = int(aligned_width)
        self.aligned_height = int(aligned_height)
        self.spatial_scale = float(spatial_scale)

    def forward(self, features, rois):
        x = _roi_align(features, rois,
                       (self.aligned_height + 1, self.aligned_width + 1),
                       spatial_scale=self.spatial_scale)
        return avg_pool2d(x, kernel_size=2, stride=1)


class RoDAlignMax(nn.Module):
    def __init__(self, aligned_height, aligned_width, spatial_scale):
        super().__init__()
        self.aligned_width = int(aligned_width)
        self.aligned_height = int(aligned_height)
        self.spatial_scale = float(spatial_scale)

    def forward(self, features, rois):
        x = _roi_align(features, rois,
                       (self.aligned_height + 1, self.aligned_width + 1),
                       spatial_scale=self.spatial_scale)
        return max_pool2d(x, kernel_size=2, stride=1)