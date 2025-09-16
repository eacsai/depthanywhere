import os

os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = '2'

import torch
import torch.nn as nn
from dataset_360Loc import load_360Loc_data
from model_360loc import Model360Loc
from tqdm import tqdm # 1. 首先导入 tqdm

import numpy as np
import os
import argparse
import time

def train(net, device):

    time_start = time.time()
    for epoch in range(0, 1):
        net.train()

        trainloader = load_360Loc_data(4, stage='train')

        print('batch_size:', 4, '\n num of batches:', len(trainloader))

        for rgb_paths in tqdm(trainloader, desc=f"Epoch {epoch}"):
            rgb_paths_list = [element
                for item in rgb_paths
                for element in (item if isinstance(item, tuple) else (item,))
            ]
            # print(rgb_paths)
            net.create_data(rgb_paths_list[0], rgb_paths_list[1:])


    print('Finished Training')


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', type=int, default=0, help='resume the trained model')
    parser.add_argument('--train', type=int, default=1, help='test with trained model')

    parser.add_argument('--epochs', type=int, default=1, help='number of training epochs')

    parser.add_argument('--rotation_range', type=float, default=0., help='degree')

    parser.add_argument('--batch_size', type=int, default=8, help='batch size')

    parser.add_argument('--area', type=str, default='same', help='same or cross')

    args = parser.parse_args()

    return args


if __name__ == '__main__':

    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    np.random.seed(2022)

    net = Model360Loc(device)
    net.to(device)

    train(net, device)

