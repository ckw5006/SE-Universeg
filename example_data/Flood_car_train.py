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
    img = img.convert("L")
    img = np.array(img)
    img = img.astype(np.float32) / 255.0  # Normalize to [0, 1]
    return img

def process_seg(path: pathlib.Path):
    seg = Image.open(path)
    seg = np.array(seg)
    seg = seg.astype(np.float32)  # Convert to float32 for BCE loss compatibility
    seg[seg != 255] = 0  # Ensure only 0 and 1 are present
    return seg

@dataclass
class MedicalDataset(Dataset):
    split: Literal["support", "test"]
    support_frac: float = 0.5
    min_pixels: int = 10
    data_dir: pathlib.Path = pathlib.Path("./FloodNet Dataset/train")
    max_samples: int = 400  # Limit the number of samples loaded

    def __post_init__(self):
        T = torch.from_numpy
        self._data = []
        # 遍历标签文件（PNG），再查找对应的图像（JPG）
        label_files = sorted((self.data_dir / "train-label-img-7-256").glob("*.png"))
        rng = np.random.default_rng(42)
        rng.shuffle(label_files)

        for label_file in label_files:
            # 构造对应的图像文件路径，文件名以标签的stem为准
            img_file = self.data_dir / "train-org-img-256" / (label_file.stem + ".jpg")
            if img_file.exists():
                img = process_img(img_file)
                seg = process_seg(label_file)
                self._data.append((T(img)[None], T(seg)[None]))
                if len(self._data) >= self.max_samples:
                    break

        self._filter_data()
        self._idxs = self._split_indexes()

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
        return img, seg

# 使用示例:
# dataset = MedicalDataset(split='support', data_dir=pathlib.Path("./FloodNet Dataset/train"))
# image, label = dataset[0]
# print(image.shape, label.shape)
