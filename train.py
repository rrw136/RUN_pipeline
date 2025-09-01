import math
import torch
import torch.nn as nn
import unet
import cv2
import dataset
import os
import csv
import numpy as np

from tqdm import tqdm
from torch import optim
from torch.utils.data import DataLoader
from torch.utils.data.sampler import SubsetRandomSampler
from torchvision.ops import sigmoid_focal_loss
from torch.nn.parallel import DistributedDataParallel as DDP
torch.cuda.empty_cache()
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# hyper parameters
session = '254'
model_name = f'best_model{session}'
model_path = f'./{model_name}/'
image_path = f"{model_path}images/"
best_model = f'./weights/{model_name}.pt'
weight_path = f'/pscratch/sd/r/rrw23/{session}_halo/'
if os.path.exists(model_path):
    raise Exception(f"{model_name} already exists.")
os.makedirs(model_path)
os.makedirs(image_path)
os.makedirs(weight_path)
epochs = 500
batch_size = 16
lr = 0.0001 # 0.000005
weight_decay = 1e-5
# momentum = 0.9
# threshold = 0.95
# checkpoints = [80, 100, 150, 200, 300]
fl_alpha = 0.5 # default: 0.25 (range: [0, 1])
fl_gamma = 1 # default: 2
fl_reduction = 'mean' # sum / mean / None

"""
Training setup
"""

# model
model = unet.UNet(n_channels = 1, n_classes = 1)
model = nn.DataParallel(model, device_ids=[0, 1, 2, 3])
# torch.distributed.init_process_group(backend='nccl', world_size=4, init_method='...')
# model = DDP(model)
model.to(device = device)

best_model = None

optimizer = optim.Adam(model.parameters(), lr = lr, weight_decay = weight_decay)
# scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma = 0.99)
# scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[35, 70, 100, 120, 150, 200, 250, 300, 350, 400, 450], gamma=0.5)
# scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor = 0.5, patience = 15)
# optimizer = optim.RMSprop(model.parameters(), lr = lr, weight_decay = weight_decay, momentum = momentum)
# criterion = nn.BCEWithLogitsLoss()

# dataset
train_dataset = dataset.FeatureDataset(is_train = True)
# train_indices, valid_indices = train_dataset.randomSplit(0.2) # split dataset for training and validate
train_indices = np.load('/global/cfs/cdirs/cosmo/work/users/xhuang/segmentation_rw/fixed_train_inds.npy')
valid_indices = np.load('/global/cfs/cdirs/cosmo/work/users/xhuang/segmentation_rw/fixed_valid_inds.npy')
print(train_indices[:5], valid_indices[:5])
# train_indices = np.load('/global/cfs/cdirs/cosmo/work/users/xhuang/segmentation_rw/cross_validation_train_inds_5.npy')
# valid_indices = np.load('/global/cfs/cdirs/cosmo/work/users/xhuang/segmentation_rw/cross_validation_valid_inds_5.npy')
# train_indices = np.array([i for i in range(0, 16000)])
# valid_indices = np.array([i for i in range(16000, 20000)])
print(len(train_indices), len(valid_indices))
train_sampler = SubsetRandomSampler(train_indices)
valid_sampler = SubsetRandomSampler(valid_indices)

train_loader = DataLoader(dataset = train_dataset, batch_size = batch_size, sampler = train_sampler)
valid_loader = DataLoader(dataset = train_dataset, batch_size = batch_size, sampler = valid_sampler)

best_loss = float('inf')

best_epoch = 0
total_train_batchs = math.ceil(len(train_indices) / batch_size)
total_valid_batchs = math.ceil(len(valid_indices) / batch_size)

for epoch in range(epochs):
    model.train()
    # shuffle for the train set and the valid set
    # if (0 < epoch) and (0 == epoch % 10):
        # train_indices, valid_indices = train_dataset.randomSplit(0.2) # split dataset for training and validate
        # train_sampler = SubsetRandomSampler(train_indices)
        # valid_sampler = SubsetRandomSampler(valid_indices)

        # train_loader = DataLoader(dataset = train_dataset, batch_size = batch_size, sampler = train_sampler)
        # valid_loader = DataLoader(dataset = train_dataset, batch_size = batch_size, sampler = valid_sampler)

    # record loss and accs
    train_loss = []
    tp, fp, tn, fn, inc = 0, 0, 0, 0, 0
    batch = 0

    for data, labels in tqdm(train_loader):
        batch += 1
        # if 0 == batch % 100:
        #     print(f"[ Train Batch | {batch:04d}/{total_train_batchs:04d} ]")

        optimizer.zero_grad()

        data = data.to(device = device, dtype = torch.float32)
        labels = labels.to(device = device, dtype = torch.float32)
        pred = model(data)
        loss = sigmoid_focal_loss(pred, labels, alpha = fl_alpha, gamma = fl_gamma, reduction = fl_reduction)
        pred, labels = pred[:,0].detach().cpu().numpy(), labels[:,0].detach().cpu().numpy()
        for i in range(pred.shape[0]):
            x0, y0 = np.unravel_index(pred[i].argmax(), pred[i].shape)
            x1, y1 = np.unravel_index(labels[i].argmax(), labels[i].shape)
            dist = ((x0 - x1) ** 2 + (y0 - y1) ** 2) ** (1/2)
            if np.max(pred[i]) > 0: # predict lens
                if dist <= 1.5 and np.max(labels[i]) == 1:
                    tp += 1
                elif dist > 1.5 and np.max(labels[i]) == 1:
                    inc += 1
                else:
                    fp += 1
            else: # predict non-lens
                if np.max(labels[i]) == 1:
                    fn += 1
                else:
                    tn += 1
        optimizer.zero_grad()
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm = 10)
        optimizer.step()

        train_loss.append(loss.item())

    # calculate loss and accs
    train_loss = sum(train_loss) / len(train_loss)
    train_acc = tp / (tp + fp + inc) if (tp + fp + inc) > 0 else 0.0

    print(f"[ Train | {epoch + 1:03d}/{epochs:03d} ] loss = {train_loss:.9f}, split = {tp} / {fp} / {inc} / {tn} / {fn}, acc = {train_acc:.5f}")
    

    model.eval()

    # record loss and accs
    valid_loss = []
    valid_accs = []
    tp, fp, tn, fn, inc = 0, 0, 0, 0, 0
    batch = 0
    for data, labels in tqdm(valid_loader):
        batch += 1
        # if 0 == batch % 100:
        #     print(f"[ Valid Batch | {batch:04d}/{total_valid_batchs:04d} ]")

        data = data.to(device = device, dtype = torch.float32)
        labels = labels.to(device = device, dtype = torch.float32)

        with torch.no_grad():
            pred = model(data)

        loss = sigmoid_focal_loss(pred, labels, alpha = fl_alpha, gamma = fl_gamma, reduction = fl_reduction)

        pred, labels = pred[:,0].detach().cpu().numpy(), labels[:,0].detach().cpu().numpy()
        for i in range(pred.shape[0]):
            x0, y0 = np.unravel_index(pred[i].argmax(), pred[i].shape)
            x1, y1 = np.unravel_index(labels[i].argmax(), labels[i].shape)
            dist = ((x0 - x1) ** 2 + (y0 - y1) ** 2) ** (1/2)
            if np.max(pred[i]) > 0: # predict lens
                if dist <= 1.5 and np.max(labels[i]) == 1:
                    tp += 1
                elif dist > 1.5 and np.max(labels[i]) == 1:
                    inc += 1
                else:
                    fp += 1
            else: # predict non-lens
                if np.max(labels[i]) == 1:
                    fn += 1
                else:
                    tn += 1
        valid_loss.append(loss.item())
 
    valid_loss = sum(valid_loss) / len(valid_loss)
    valid_acc = tp / (tp + fp + inc) if (tp + fp + inc) > 0 else 0.0
    
    with open(f'{model_path}accs.csv', 'a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([train_loss, train_acc, valid_loss, valid_acc, tp, fp, inc, tn, fn])

    print(f"[ Valid | {epoch + 1:03d}/{epochs:03d} ] loss = {valid_loss:.9f}, split = {tp} / {fp} / {inc} / {tn} / {fn}, acc = {valid_acc:.5f}")

    # save model
    if epoch >= 0:
        torch.save(best_model, f'{weight_path}/best_model{session}-{epoch+1}.pt')
    if valid_loss < best_loss:
        best_loss = valid_loss
        best_epoch = epoch + 1
        best_model = model.state_dict()
        torch.save(best_model, './weights/best_model' + session + '.pt')
        print(f'[ Save Model at Epoch {best_epoch} with Loss: {best_loss} ]\n')
        with open(model_path + 'training_log' + session + '.txt', 'a') as f:
            f.write(f'[ Save Model at Epoch {best_epoch} with Loss: {best_loss} ]\n')
    # scheduler.step(valid_loss)
    # scheduler.step()

print(f'[ Best Epoch: {best_epoch} with Loss: {best_loss} ]')
