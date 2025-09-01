import os
import random
from typing import final
import numpy as np
import matplotlib.pyplot as plt
import cv2
import torch
import copy
import scipy
import lenstronomy.Util.image_util as image_util

from scipy.ndimage.filters import gaussian_filter
from PIL import Image
from skimage.transform import resize
from torch.utils.data import Dataset, DataLoader
from scipy.signal import convolve2d
from numpy.random import exponential
from scipy.stats import norm
from copy import deepcopy

path = os.path.dirname(os.path.abspath(__file__))

# hyper-parameter
exp_time = 10000
background_rms = 1.615479000000E-01
size_width = 125
size_height = 125
n = 20000
do_img_augment = False

class FeatureDataset(Dataset):
    # data = np.load('/global/cfs/cdirs/cosmo/work/users/xhuang/segmentation_rw/halo_lens_light.npy')
    # data = np.load('/global/cfs/cdirs/cosmo/work/users/xhuang/segmentation_rw/halo_data_s.npy') # 10000 images dataset
    # data = np.load('/global/u2/r/rrw23/halo_segmentation/test/single_img.npy')
    # data = np.load('/global/cfs/cdirs/cosmo/work/users/xhuang/segmentation_rw/all_halo_data_s_trunc.npy') # 20000 images dataset
    path = '/global/cfs/cdirs/cosmo/work/users/xhuang/segmentation_rw/all_halo_data_s.npy' # 20000 images dataset
    # path = '/global/cfs/cdirs/cosmo/work/users/xhuang/segmentation_rw/lens_data_kfold28-34.npy'
    print(path)
    data = np.load(path) # cross validation set
    # data = np.load('/global/cfs/cdirs/cosmo/work/users/xhuang/segmentation_rw/all_halo_data_s_type2.npy') # 20000 images dataset
    # data = np.load("/global/cfs/cdirs/cosmo/work/users/xhuang/segmentation_rw/unlensed_source.npy") # 20000 images dataset
    # data = np.load("/global/cfs/cdirs/cosmo/work/users/xhuang/segmentation_rw/unlensed_source_trunc.npy") # 20000 images dataset
    # data = np.load("/global/cfs/cdirs/cosmo/work/users/xhuang/segmentation_rw/no_lensing_effect.npy") # 20000 images dataset
    # data = np.load("/global/cfs/cdirs/cosmo/work/users/xhuang/segmentation_rw/no_lensing_effect_trunc.npy") # 20000 images dataset
    # data = np.load("/global/cfs/cdirs/cosmo/work/users/xhuang/segmentation_rw/no_lens_data.npy") # 20000 images dataset
    # data = np.load('/global/cfs/cdirs/cosmo/work/users/xhuang/segmentation_rw/all_halo_data_s_valid.npy') # valid
    # data = np.load('/global/cfs/cdirs/cosmo/work/users/xhuang/segmentation_rw/no_lens.npy') # 10000 non-lensed images
    
    def __init__(self, is_train = True, is_test = False, output_ori_image = False):
        self.is_train = is_train
        self.is_test = is_test
        self.output_ori_image = output_ori_image
        self.images = [i for i in range(n)]
        self.labels = [i + n for i in self.images]
        self.image_size = [[125, 125] for i in range(n)]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        data_path = self.images[idx]
        orig, log = self.getImgs(data_path)
        data = self.getImg(data_path)
        label = data_path # for test        
        label_path = self.labels[idx]
        label = self.getImg(label_path)
        if not self.is_train:
            return data, label, orig, log
        return self.getImg(data_path), label

    def process(self, image):
        image = image / np.percentile(image, 95)
        image = (image - image.min()) * 254 / image.max() + 1
        image[image>255] = 255
        return image
        
    def getImg(self, img_path):
        image = None
        # if self.is_test:
        #     return self.process(np.log(self.process(np.expand_dims((FeatureDataset.test_data[img_path]), axis = 0))))
        if img_path >= n: # get label
            # print(FeatureDataset.data[img_path][1:].shape)
            return FeatureDataset.data[img_path - n][1:] # 1 x 125 x 125
        else: # get image
            im = FeatureDataset.data[img_path][0]
            poisson = image_util.add_poisson(im/1.547190779092E+02, exp_time=exp_time)*1.547190779092E+02
            bkg = image_util.add_background(im, sigma_bkd=background_rms)
            im = im + poisson + bkg
            im = np.expand_dims(im, axis = 0)
            # cpy = deepcopy(self.process(im))
            # cpy *= exponential(2)
            # image = self.process(np.arcsinh(self.process(image)))
            im = self.process(im)
            return im
    
    def getImgs(self, img_path):
        image = None
        if img_path >= n: # get label
            return FeatureDataset.data[img_path - n][1:] # 1 x 125 x 125
        else: # get image
            # orig = np.expand_dims(FeatureDataset.data[img_path][0], axis = 0)
            orig = self.process(np.expand_dims(FeatureDataset.data[img_path][0], axis = 0))
            log = self.process(np.arcsinh((np.expand_dims(FeatureDataset.data[img_path][0], axis = 0))))
            return orig, log
        
    def randomSplit(self, percentage):
        np.random.seed(12) # match the dataset EMS uses  
#         np.random.seed(42)
        dataset_size = len(self.images)
        indices = list(range(dataset_size))
        split = int(np.floor(percentage * dataset_size))

        
        np.random.shuffle(indices)
        train = indices[split:]
        val = indices[:split]
#         train.sort()
#         val.sort()
        return [train, val]
        return [train, val]

    def getOriImgSize(self, idx):
        return self.image_size[idx]

if '__main__' == __name__:
    dataset = FeatureDataset(is_train = True)
    print("Numbers: ", len(dataset))
    train_loader = DataLoader(dataset = dataset, batch_size = 2, shuffle = True)
    for image, label in train_loader:
        print(image.shape)
