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
    seg[seg != 1] = 0  # Ensure only 0 and 1 are present
    return seg

@dataclass
class MedicalDataset(Dataset):
    split: Literal["support", "test"]
    support_frac: float = 0.5
    min_pixels: int = 10
    data_dir: pathlib.Path = pathlib.Path("./split_training_data/America_oil/train")
    max_samples: int = 800  # Add a parameter to limit the number of samples loaded

    def __post_init__(self):
        T = torch.from_numpy
        self._data = []
        img_files = sorted((self.data_dir / "imagesTr").glob("*.png"))
        # print(img_files)
        rng = np.random.default_rng(42)
        rng.shuffle(img_files)

        for img_file in img_files:
            label_file = self.data_dir / "labelsTr" / img_file.name
            if label_file.exists():
                # print("exist")
                img = process_img(img_file)
                seg = process_seg(label_file)
                self._data.append((T(img)[None], T(seg)[None]))
                if len(self._data) >= self.max_samples:  # Stop loading if max_samples is reached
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

# 使用示例
# dataset = MedicalDataset(split='support', data_dir=pathlib.Path("./split_training_data/Task01_BrainTumour"))
# image, label = dataset[0]
# print(image.shape, label.shape)
