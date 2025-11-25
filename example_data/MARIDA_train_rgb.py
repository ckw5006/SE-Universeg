import os
import pathlib
from dataclasses import dataclass
from typing import Literal, Optional, List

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

def process_img(path: pathlib.Path):
    img = Image.open(path)
    img = img.convert("RGB")  # 转换为RGB图像
    img = np.array(img)
    img = img.astype(np.float32) / 255.0  # 归一化到 [0, 1]
    img = np.transpose(img, (2, 0, 1))  # 将通道维度移到前面 (C, H, W)

    print(f"Processed image shape: {img.shape}")

    return img

def process_seg(path: pathlib.Path, target_classes: List[int]):
    """
    处理标签文件，将指定类别转换为1，其余类别转换为0。
    target_classes: 用户指定的目标类别列表
    """
    seg = Image.open(path)
    seg = np.array(seg)
    seg = seg.astype(np.float32)
    mask = np.isin(seg, target_classes)  # 生成一个布尔掩码，匹配所有目标类别
    seg[~mask] = 0  # 非目标类别的像素设为0
    seg[mask] = 1  # 目标类别的像素设为1

    seg = np.expand_dims(seg, axis=0)  # 将seg扩展为 (1, H, W)

    print(f"Processed segmentation shape: {seg.shape}")

    return seg

@dataclass
class MedicalDataset(Dataset):
    split: Literal["support", "test"]
    target_classes: List[int]  # 指定的目标类别列表
    support_frac: float = 0.5
    min_pixels: int = 10
    data_dir: pathlib.Path = pathlib.Path("./split_training_data/MARIDA/train")
    max_samples: int = 2000  # 添加一个参数来限制加载的样本数量

    def __post_init__(self):
        T = torch.from_numpy
        self._data = []
        img_files = sorted((self.data_dir / "imagesTr").glob("*.png"))
        rng = np.random.default_rng(42)
        rng.shuffle(img_files)

        for img_file in img_files:
            label_file = self.data_dir / "labelsTr" / img_file.name
            if label_file.exists():
                img = process_img(img_file)
                seg = process_seg(label_file, self.target_classes)
                self._data.append((T(img)[None], T(seg)))
                if len(self._data) >= self.max_samples:  # 达到最大样本数则停止加载
                    break

        self._filter_data()
        self._idxs = self._split_indexes()

    def _filter_data(self):
        """ 过滤掉没有足够目标像素的图像 """
        filtered_data = []
        for img, seg in self._data:
            if torch.sum(seg) >= self.min_pixels:
                filtered_data.append((img, seg))
        self._data = filtered_data

    def _split_indexes(self):
        """ 根据支持集的比例，划分支持集和测试集 """
        rng = np.random.default_rng(42)
        N = len(self._data)
        p = rng.permutation(N)
        i = int(np.floor(self.support_frac * N))
        return {"support": p[:i], "test": p[i:]}[self.split]

    def __len__(self):
        """ 返回数据集的大小 """
        return len(self._idxs)

    def __getitem__(self, idx):
        """ 获取数据集中的一个样本 """
        img, seg = self._data[self._idxs[idx]]

        # 确保图像形状为 [3, 256, 256]
        if img.dim() == 3:
            img = img  # 形状为 [C, H, W]
        elif img.dim() == 4:
            img = img.squeeze(0)  # 去除额外的维度，如果存在，则形状为 [C, H, W]

        # 确保分割标签形状为 [1, 256, 256]
        if seg.dim() == 3:
            seg = seg.unsqueeze(0)  # 添加通道维度，形状为 [1, H, W]
        elif seg.dim() == 4:
            seg = seg.squeeze(0)  # 确保只有一个通道，形状为 [1, H, W]

        return img, seg
