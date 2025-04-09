import os

os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = '2'

import torch
import torch.nn as nn
from Vigor_dataset import load_vigor_data
from models_vigor import ModelVIGOR

import numpy as np
import os
import argparse
import time

def train(net, args, device):

    time_start = time.time()
    for epoch in range(args.resume, args.epochs):
        net.train()

        trainloader = load_vigor_data(args.batch_size, area=args.area, rotation_range=args.rotation_range,
                                                 train=args.train, weak_supervise=True)

        print('batch_size:', args.batch_size, '\n num of batches:', len(trainloader))

        for Loop, (grd_path, grd, save_path) in enumerate(trainloader, 0):
            grd = grd.to(device)
            net.create_data(grd_path, grd, save_path)

            if Loop % 10 == 9:  #
                time_end = time.time()

                print('Epoch: ' + str(epoch) + ' Loop: ' + str(Loop) +
                        ' Time: ' + str(time_end - time_start))

                time_start = time_end

    print('Finished Training')


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', type=int, default=0, help='resume the trained model')
    parser.add_argument('--train', type=int, default=1, help='test with trained model')

    parser.add_argument('--epochs', type=int, default=10, help='number of training epochs')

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

    args = parse_args()

    net = ModelVIGOR(args, device)
    net.to(device)

    train(net, args, device)

