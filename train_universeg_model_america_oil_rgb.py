import math
import itertools
from tqdm.auto import tqdm
import numpy as np
import matplotlib.pyplot as plt
import einops as E
import sys
# from example_data.wbc import WBCDataset
# from example_data.ACDC import ACDCDataset
# from example_data.Atrial import AtrialDataset
# from example_data.Stare import StareDataset
from example_data.America_oil_train_rgb import MedicalDataset
from example_data.America_oil_val_rgb import MedicalDataset as MedicalDataset2
from fvcore.nn import FlopCountAnalysis
import torch.nn as nn
from ptflops import get_model_complexity_info
from fvcore.nn import FlopCountAnalysis, parameter_count_table

import torch
from collections import defaultdict
import torch.optim as optim
from torch.nn.functional import binary_cross_entropy_with_logits
import os
# from improved_model import universeg
from universeg_rgb import universeg

sys.path.append('UniverSeg')


device = 'cuda' if torch.cuda.is_available() else 'cpu'

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


model = universeg(pretrained=False)
_ = model.to(device)

print(f'The model has {count_parameters(model):,} trainable parameters')

#scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=20, factor=0.5, verbose=True)

def visualize_tensors(tensors, col_wrap=8, col_names=None, title=None):
    M = len(tensors)
    N = len(next(iter(tensors.values())))

    cols = col_wrap
    rows = math.ceil(N/cols) * M

    d = 2.5
    fig, axes = plt.subplots(rows, cols, figsize=(d*cols, d*rows))
    if rows == 1:
      axes = axes.reshape(1, cols)

    for g, (grp, tensors) in enumerate(tensors.items()):
        for k, tensor in enumerate(tensors):
            col = k % cols
            row = g + M*(k//cols)
            x = tensor.detach().cpu().numpy().squeeze()
            ax = axes[row, col]
            if len(x.shape) == 2:
                ax.imshow(x,vmin=0, vmax=1, cmap='gray')
            else:
                ax.imshow(E.rearrange(x,'C H W -> H W C'))
            if col == 0:
                ax.set_ylabel(grp, fontsize=16)
            if col_names is not None and row == 0:
                ax.set_title(col_names[col])

    for i in range(rows):
        for j in range(cols):
            ax = axes[i,j]
            ax.grid(False)
            ax.set_xticks([])
            ax.set_yticks([])

    if title:
        plt.suptitle(title, fontsize=20)

    plt.show()


def dice_score(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    y_pred = y_pred.long()
    y_true = y_true.long()
    score = 2*(y_pred*y_true).sum() / (y_pred.sum() + y_true.sum())
    return score.item()

def miou(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    y_pred = y_pred.long()
    y_true = y_true.long()
    intersection = (y_pred & y_true).float().sum((1, 2))
    union = (y_pred | y_true).float().sum((1, 2))
    iou = intersection / union
    return iou.mean().item()

from ptflops import get_model_complexity_info


def inference(model, image, label, support_images, support_labels):
    image, label = image.to(device), label.to(device)

    # inference
    logits = model(
        image[None],
        support_images[None],
        support_labels[None]
    )[0] # outputs are logits

    loss = binary_cross_entropy_with_logits(logits, label)
    loss.backward()
    optimizer.step()

    soft_pred = torch.sigmoid(logits)
    hard_pred = soft_pred.round().clip(0,1)

    #  score
    score = dice_score(hard_pred, label)
    miou_score = miou(hard_pred, label)

    return {'Image': image,
            'Soft Prediction': soft_pred,
            'Prediction': hard_pred,
            'Ground Truth': label,
            'score': score,
            'miou': miou_score}




def inference_val(model, image, label, support_images, support_labels):
    image, label = image.to(device), label.to(device)

    # inference
    with torch.no_grad():  # 确保在评估过程中不计算梯度
        logits = model(
            image[None],
            support_images[None],
            support_labels[None]
        )[0]  # outputs are logits
    loss = binary_cross_entropy_with_logits(logits, label)
    # loss.backward()
    # optimizer.step()

    soft_pred = torch.sigmoid(logits)
    hard_pred = soft_pred.round().clip(0,1)

    #  score
    score = dice_score(hard_pred, label)
    miou_score = miou(hard_pred, label)

    return {'Image': image,
            'Soft Prediction': soft_pred,
            'Prediction': hard_pred,
            'Ground Truth': label,
            'score': score,
            'miou': miou_score,
            'loss': loss.item()}


# 定义包装模型类
class WrappedModel(nn.Module):
    def __init__(self, original_model):
        super(WrappedModel, self).__init__()
        self.original_model = original_model

    def forward(self, image, support_images, support_labels):
        return self.original_model(image, support_images, support_labels)


def calculate_flops(model, input_shapes):
    # 使用单独的张量作为输入计算FLOPs
    dummy_input = torch.randn(*input_shapes[0]).to(device)
    dummy_support_images = torch.randn(*input_shapes[1]).to(device)
    dummy_support_labels = torch.randn(*input_shapes[2]).to(device)

    wrapped_model = WrappedModel(model).to(device)

    # 计算 FLOPs
    inputs = (dummy_input, dummy_support_images, dummy_support_labels)
    flops = FlopCountAnalysis(wrapped_model, inputs)
    print(f"FLOPs: {flops.total()}")


# 准备一些输入数据形状
# dummy_input_shape = (1, 1, 224, 224)  # 更改为 (1, 1, 224, 224) 因为原始模型的 input 是 (B 1 H W)
# dummy_support_images_shape = (1, 16, 1, 224, 224)  # 更改为 (1, 16, 1, 224, 224) 因为 support_images 是 (B S 1 H W)
# dummy_support_labels_shape = (1, 16, 1, 224, 224)  # 更改为 (1, 16, 1, 224, 224) 因为 support_labels 是 (B S 1 H W)
#
# # 计算 FLOPs
# calculate_flops(model, [dummy_input_shape, dummy_support_images_shape, dummy_support_labels_shape])

best_model_path = "./checkpoints/best_universeg_16_train_america_oil_rgb.pth"
best_model_path_val = "./checkpoints/best_universeg_16_val_america_oil_rgb.pth"
# 检查是否存在预训练权重并加载
weights_path = best_model_path
if os.path.exists(weights_path):
    model.load_state_dict(torch.load(weights_path))
    print("Loaded pretrained weights.")
optimizer = optim.Adam(model.parameters(), lr=0.00001)

best_score = 0.00
best_score_val = 0.00

epochs = 100
import logging
import csv

log_dir = './logs'
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, 'training_log_america_oil_16_miou_rgb.csv')
# 如果文件不存在，则创建并写入表头
if not os.path.exists(log_file):
    with open(log_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Epoch', 'Validation Dice Score'])

start_epoch = 0
for epoch in range(start_epoch, start_epoch + epochs):
    logging.info(f"Epoch {epoch+1}/{epochs}")

    # 加载支持集数据，进行左心室（lv）分割
    d_support = MedicalDataset(split='support')
    # # 加载测试集数据，进行心肌（myo）分割
    d_train = MedicalDataset(split='test')
    model.train()
    n_support = 20
    support_idxs = np.random.choice(len(d_support), n_support, replace=False)
    support_images, support_labels = zip(*[d_support[idx] for idx in support_idxs])

    support_images = torch.stack(support_images).to(device)
    support_labels = torch.stack(support_labels).to(device)
    #
    idx = np.random.permutation(len(d_train))[0]
    # #
    image, label = d_train[idx]
    image, label = image.to(device), label.to(device)
    #
    n_predictions = 30
    #
    results = defaultdict(list)
    #
    idxs = np.random.permutation(len(d_train))[:n_predictions]
    #
    for i in tqdm(idxs):
        image, label = d_train[i]
        optimizer.zero_grad()

        trains = inference(model, image, label, support_images, support_labels)
        for k, v in trains.items():
            results[k].append(v)
    #
    # # 更新和保存最佳模型
    current_score = trains['score']

    scores = results.pop('score')
    avg_score = np.mean(scores)
    mious = results.pop('miou')
    avg_miou = np.mean(mious)

    # scheduler.step(avg_score)

    # visualize_tensors(results,
    #                   col_names=[f'Dice = {100*s:.1f}' for s in scores],
    #                   title='Test Predictions',
    #                   col_wrap=n_predictions)
    if avg_score > best_score:
        best_score = avg_score
        torch.save(model.state_dict(), best_model_path)
        print(f"New best model saved with score: {best_score}")
        # visualize_tensors(results,
        #                   col_names=[f'Dice = {100 * s:.1f}' for s in scores],
        #                   title='Test Predictions',
        #                   col_wrap=n_predictions)

    # 验证阶段
    model.eval()  # 设置模型为评估模式
    total_val_score = 0
    total_val_loss = 0
    val_iterations = 0

    # 加载验证数据集
    d_support_val = MedicalDataset2(split='support')
    d_val = MedicalDataset2(split='test')

    n_support_val = 20
    support_idxs_val = np.random.choice(len(d_support_val), n_support_val, replace=False)
    support_images_val, support_labels_val = zip(*[d_support_val[idx] for idx in support_idxs_val])

    support_images_val = torch.stack(support_images_val).to(device)
    support_labels_val = torch.stack(support_labels_val).to(device)
    n_predictions = 20

    results_val = defaultdict(list)

    idxs_val = np.random.permutation(len(d_val))[:n_predictions]

    for i in tqdm(idxs_val):
        image, label = d_val[i]
        optimizer.zero_grad()

        vals = inference(model, image, label, support_images_val, support_labels_val)
        for k, v in vals.items():
            results_val[k].append(v)

    # 更新和保存最佳模型
    current_score = vals['score']
    current_miou = vals['miou']

    scores_val = results_val.pop('score')
    avg_val_score = np.mean(scores_val)
    mious_val = results_val.pop('miou')
    avg_val_miou = np.mean(mious_val)

    # 计算平均验证得分和损失
    print(f"Validation - Average Score: {avg_val_score:.4f}, Average mIoU: {avg_val_miou:.4f}")

    # 可以考虑在此处保存表现最好的模型
    if avg_val_score > best_score_val:
        best_score_val = avg_val_score
        torch.save(model.state_dict(), best_model_path_val)
        print(f"Saved new best validation model with score: {best_score_val:.4f}")
        # visualize_tensors(results_val,
        #                   col_names=[f'Dice = {100 * s:.1f}' for s in scores_val],
        #                   title='Test Predictions',
        #                   col_wrap=n_predictions)
    # 写入CSV日志
    with open(log_file, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([epoch + 1, avg_score, avg_val_score, avg_miou, avg_val_miou])


# 保存最后一轮的权重
final_model_path = "./checkpoints/final_universeg_16_epoch_{}.pth".format(epochs)
torch.save(model.state_dict(), final_model_path)
print(f"Final model of epoch {epochs} saved.")

visualize_tensors(results,
                      col_names=[f'Dice = {100*s:.1f}' for s in scores],
                      title='Test Predictions',
                      col_wrap=n_predictions)

















