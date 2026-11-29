import os
import random

import h5py
import numpy as np
import torch
from einops import repeat
from scipy import ndimage
from scipy.ndimage import zoom
from torch.utils.data import Dataset


def random_rot_flip(image, label):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    return image, label


def random_rotate(image, label):
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=0, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image, label


def center_fit(image, label, out_h, out_w):
    h, w = image.shape
    out_image = np.zeros((out_h, out_w), np.float32)
    out_label = np.zeros((out_h, out_w), np.int64)
    src_y = max(0, (h - out_h) // 2)
    src_x = max(0, (w - out_w) // 2)
    dst_y = max(0, (out_h - h) // 2)
    dst_x = max(0, (out_w - w) // 2)
    copy_h = min(h, out_h)
    copy_w = min(w, out_w)
    out_image[dst_y:dst_y + copy_h, dst_x:dst_x + copy_w] = image[src_y:src_y + copy_h, src_x:src_x + copy_w]
    out_label[dst_y:dst_y + copy_h, dst_x:dst_x + copy_w] = label[src_y:src_y + copy_h, src_x:src_x + copy_w]
    return out_image, out_label


def random_scale(image, label, low=0.85, high=1.15):
    scale = random.uniform(low, high)
    h, w = image.shape
    scaled_h = max(1, int(round(h * scale)))
    scaled_w = max(1, int(round(w * scale)))
    image_s = zoom(image, (scaled_h / h, scaled_w / w), order=1)
    label_s = zoom(label, (scaled_h / h, scaled_w / w), order=0)
    return center_fit(image_s, np.rint(label_s).astype(np.int64), h, w)


def elastic_deform(image, label, alpha=30.0, sigma=10.0):
    h, w = image.shape
    dy = ndimage.gaussian_filter(np.random.rand(h, w) * 2 - 1, sigma) * alpha
    dx = ndimage.gaussian_filter(np.random.rand(h, w) * 2 - 1, sigma) * alpha
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    coords = [np.reshape(yy + dy, -1), np.reshape(xx + dx, -1)]
    image_w = ndimage.map_coordinates(image, coords, order=1, mode='reflect').reshape(h, w)
    label_w = ndimage.map_coordinates(label.astype(np.float32), coords, order=0, mode='constant', cval=0).reshape(h, w)
    return image_w.astype(np.float32), np.rint(label_w).astype(np.int64)


class RandomGenerator(object):
    def __init__(self, output_size, low_res, geom_aug=False):
        self.output_size = output_size
        self.low_res = low_res
        self.geom_aug = geom_aug

    def __call__(self, sample):
        image, label = sample['image'], sample['label']

        if random.random() > 0.5:
            image, label = random_rot_flip(image, label)
        elif random.random() > 0.5:
            image, label = random_rotate(image, label)
        # Paper section 4.2: rotation, elastic deformation and scaling.
        if self.geom_aug and random.random() < 0.5:
            image, label = random_scale(image, label)
        if self.geom_aug and random.random() < 0.5:
            image, label = elastic_deform(image, label)
            image = np.clip(image, 0.0, 1.0)
        x, y = image.shape
        if x != self.output_size[0] or y != self.output_size[1]:
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=3)
            label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        label_h, label_w = label.shape
        low_res_label = zoom(label, (self.low_res[0] / label_h, self.low_res[1] / label_w), order=0)
        label = np.rint(label).astype(np.int64)
        low_res_label = np.rint(low_res_label).astype(np.int64)
        image = torch.from_numpy(np.ascontiguousarray(image.astype(np.float32))).unsqueeze(0)
        image = repeat(image, 'c h w -> (repeat c) h w', repeat=3)
        label = torch.from_numpy(np.ascontiguousarray(label.astype(np.float32)))
        low_res_label = torch.from_numpy(np.ascontiguousarray(low_res_label.astype(np.float32)))
        sample = {'image': image, 'label': label.long(), 'low_res_label': low_res_label.long()}
        return sample


class Synapse_dataset(Dataset):
    def __init__(self, base_dir, list_dir, split, transform=None):
        self.transform = transform
        self.split = split
        self.sample_list = open(os.path.join(list_dir, self.split + '.txt')).readlines()
        self.data_dir = base_dir

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        if self.split == "train":
            slice_name = self.sample_list[idx].strip()
            data_path = os.path.join(self.data_dir, slice_name + '.npz')
            data = np.load(data_path)
            image, label = data['image'], data['label']
        else:
            vol_name = self.sample_list[idx].strip()
            filepath = os.path.join(self.data_dir, "{}.npy.h5".format(vol_name))
            with h5py.File(filepath, 'r') as data:
                image, label = data['image'][:], data['label'][:]

        sample = {'image': image, 'label': label}
        if self.transform:
            sample = self.transform(sample)
        sample['case_name'] = self.sample_list[idx].strip()
        return sample
