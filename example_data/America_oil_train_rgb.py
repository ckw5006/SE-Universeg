import os
import pathlib
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

def process_img(path: pathlib.Path):
    img = Image.open(path)
    img = img.convert("RGB")  # 转换为RGB图像
    img = np.array(img)
    img = img.astype(np.float32) / 255.0  # 归一化到 [0, 1]
    img = np.transpose(img, (2, 0, 1))  # 将通道维度移到前面 (C, H, W)
    print(f"Processed image shape: {img.shape}")
    return img

def process_seg(path: pathlib.Path):
    seg = Image.open(path)
    seg = np.array(seg)
    seg = seg.astype(np.float32)  # 转换为 float32 以便与 BCE 损失兼容
    seg[seg != 1] = 0  # 确保只有 0 和 1 存在
    print(f"Processed segmentation shape: {seg.shape}")
    return seg

@dataclass
class MedicalDataset(Dataset):
    split: Literal["support", "test"]
    support_frac: float = 0.5
    min_pixels: int = 10
    data_dir: pathlib.Path = pathlib.Path("./split_training_data/America_oil/train")
    max_samples: int = 800  # 限制加载的样本数量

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
                seg = process_seg(label_file)
                print(f"Appending image with shape: {img.shape} and seg with shape: {seg.shape}")
                self._data.append((T(img), T(seg)[None]))  # 注意：img 不再需要 [None]，因为它已经是 (C, H, W)
                if len(self._data) >= self.max_samples:  # 达到最大样本数则停止加载
                    break

        self._filter_data()
        print(f"Total data loaded: {len(self._data)}")
        self._idxs = self._split_indexes()
        print(f"Data after filtering: {len(self._data)}")
        print(f"Support set size: {len(self._idxs[:int(self.support_frac * len(self._data))])}, Test set size: {len(self._idxs[int(self.support_frac * len(self._data)):])}")

    def _filter_data(self):
        filtered_data = []
        for img, seg in self._data:
            if torch.sum(seg) >= self.min_pixels:
                filtered_data.append((img, seg))
        self._data = filtered_data

    def _split_indexes(self):
        rng = np.random.default_rng(42)
        N = len(self._data)
        p = rng.permutation(N)
        i = int(np.floor(self.support_frac * N))
        return {"support": p[:i], "test": p[i:]}[self.split]

    def __len__(self):
        return len(self._idxs)

    def __getitem__(self, idx):
        img, seg = self._data[self._idxs[idx]]
        print(f"Returning image with shape: {img.shape} and seg with shape: {seg.shape}")
        return img, seg

# 使用示例
# dataset = MedicalDataset(split='support', data_dir=pathlib.Path("./split_training_data/CHN6-CUG ROADS DATASET/am/train"))
# image, label = dataset[0]
# print(image.shape, label.shape)
