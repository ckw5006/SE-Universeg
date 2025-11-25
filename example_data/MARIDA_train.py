import os
import pathlib
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

# 类别映射 (英文和中文说明)
CLASS_MAPPING = {
    1: "Marine Debris (海洋垃圾)",
    2: "Dense Sargassum (密集的马尾藻)",
    3: "Sparse Sargassum (稀疏的马尾藻)",
    4: "Natural Organic Material (天然有机物)",
    5: "Ship (船)",
    6: "Clouds (云)",
    7: "Marine Water (海水)",
    8: "Sediment-Laden Water (沉积物负载水体)",
    9: "Foam (泡沫)",
    10: "Turbid Water (浑浊水体)",
    11: "Shallow Water (浅水)",
    12: "Waves (波浪)",
    13: "Cloud Shadows (云影)",
    14: "Wakes (尾流)",
    15: "Mixed Water (混合水体)"
}

def process_img_color(path: pathlib.Path):
    """加载彩色图像，转换为RGB，归一化到[0,1]，并转为 (3,H,W) 格式"""
    img = Image.open(path).convert("RGB")
    img = np.array(img)
    img = img.astype(np.float32) / 255.0
    # 转换通道顺序：H,W,C -> C,H,W
    img = np.transpose(img, (2, 0, 1))
    return img


# def process_img(path: pathlib.Path):
#     """处理图像文件，利用学习到的调制权重将RGB图像转换为灰度图像，并归一化到[0,1]。
#
#     学习到的权重：
#       R: 1.0
#       G: 1.9038893725453754e-11
#       B: 5.882653392186299e-11
#     """
#     # 读取原始RGB图像
#     img = Image.open(path).convert("RGB")
#     img = np.array(img, dtype=np.float32)  # shape: (H, W, 3)
#
#     # 定义学习到的权重
#     weights = np.array([1.0, 1.9038893725453754e-11, 5.882653392186299e-11], dtype=np.float32)
#
#     # 对每个像素做加权求和，得到灰度图像
#     # np.dot 会对最后一个维度做内积，结果形状为 (H, W)
#     grayscale = np.dot(img, weights)
#
#     # 归一化到 [0,1] （假设输入图像像素值在0-255范围内）
#     grayscale = grayscale / 255.0
#     return grayscale

def process_img(path: pathlib.Path):
    """处理图像文件，将其转换为灰度图像并进行归一化"""
    img = Image.open(path)
    img = img.convert("L")
    img = np.array(img)
    img = img.astype(np.float32) / 255.0  # 归一化到 [0, 1]
    return img


def process_seg(path: pathlib.Path, target_class: int):
    """
    处理标签文件，将指定类别转换为1，其余类别转换为0。
    target_class: 用户指定的目标类别
    """
    seg = Image.open(path)
    seg = np.array(seg)
    seg = seg.astype(np.float32)
    seg[seg != target_class] = 0  # 确保只有目标类别为1，其他类别为0
    seg[seg == target_class] = 1  # 设置目标类别为1
    return seg

@dataclass
class MedicalDataset(Dataset):
    split: Literal["support", "test"]
    target_class: int  # 指定的目标类别
    support_frac: float = 0.5
    min_pixels: int = 10
    data_dir: pathlib.Path = pathlib.Path("./split_training_data/MARIDA/train")
    max_samples: int = 2000  # 限制加载的样本数量

    def __post_init__(self):
        T = torch.from_numpy
        self._data = []
        # 遍历图像文件（假设图像存放在 imagesTr，标签在 labelsTr）
        img_files = sorted((self.data_dir / "imagesTr").glob("*.png"))
        rng = np.random.default_rng(42)
        rng.shuffle(img_files)

        for img_file in img_files:
            label_file = self.data_dir / "labelsTr" / img_file.name
            if label_file.exists():
                # 加载彩色原图和灰度图
                color_img = process_img_color(img_file)  # shape: (3,H,W)
                gray_img = process_img(img_file)           # shape: (H,W)
                seg = process_seg(label_file, self.target_class)  # shape: (H,W)
                # 转换为张量，并增加通道维度：
                # 对于彩色图，保留 (3,H,W)
                # 对于灰度图和标签，增加一个通道得到 (1,H,W)
                self._data.append((T(color_img), T(gray_img)[None], T(seg)[None]))
                if len(self._data) >= self.max_samples:
                    break

        self._filter_data()
        self._idxs = self._split_indexes()

    def _filter_data(self):
        """过滤掉没有足够目标像素的图像"""
        filtered_data = []
        for color_img, gray_img, seg in self._data:
            if torch.sum(seg) >= self.min_pixels:
                filtered_data.append((color_img, gray_img, seg))
        self._data = filtered_data

    def _split_indexes(self):
        """根据支持集比例划分支持集和测试集"""
        rng = np.random.default_rng(42)
        N = len(self._data)
        p = rng.permutation(N)
        i = int(np.floor(self.support_frac * N))
        return {"support": p[:i], "test": p[i:]}[self.split]

    def __len__(self):
        """返回数据集大小"""
        return len(self._idxs)

    def __getitem__(self, idx):
        """返回一个样本：包含彩色图、灰度图、标签"""
        color_img, gray_img, seg = self._data[self._idxs[idx]]
        return color_img, gray_img, seg

# 使用示例:
# dataset = MedicalDataset(split='support', target_class=1, data_dir=pathlib.Path("./split_training_data/MARIDA/train"))
# color, gray, label = dataset[0]
# print(color.shape, gray.shape, label.shape)
