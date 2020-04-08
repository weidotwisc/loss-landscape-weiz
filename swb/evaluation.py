"""
    The calculation to be performed at each point (modified model), evaluating
    the loss value, accuracy and eigen values of the hessian matrix
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import os
import sys
from torch.autograd.variable import Variable

# print("len source, ", len(source)) 329 , for swb300 heldout loss batch size 256
# fea size  torch.Size([256, 21, 260])
# lab size  torch.Size([5376])  5376 = 256*21
# lab: tensor([30591, 30591, 30591,  ..., 30816, 30816, 30838], device='cuda:0')
# out size torch.Size([5376, 32000])
# out: tensor([[ 0.5525,  0.4464, -2.5535,  ...,  9.9299, 10.7624, 13.4514],
#         [ 0.3551,  0.5342, -2.5309,  ...,  9.6670, 10.3754, 13.2653],
#         [ 0.2132,  0.6777, -2.3534,  ...,  9.4703, 10.2396, 13.1359],
#         ...,
#         [-1.0344,  2.9867, -3.3412,  ..., 14.9629, 10.9810, 13.5267],
#         [-0.4205,  3.9045, -3.1182,  ..., 15.2527, 10.9645, 13.6935],
#         [-0.4196,  3.9774, -2.2986,  ..., 15.0432, 10.8531, 13.5042]],
#        device='cuda:0', grad_fn=<AddmmBackward>)

def eval_loss(net, criterion, source, use_cuda=True):
    net.cuda()
    net.eval()
    loss = 0.0
    count = 0.0
    correct = 0.0
    total = 0.0
    with torch.no_grad():
        for fea, lab in source:
            fea = Variable(fea.cuda())
            lab = Variable(lab.long().view(-1).cuda())
            out = net(fea)
            loss += criterion(out,lab).data.item() * fea.data.size()[0]
            count += fea.data.size()[0]
            _, predicted = torch.max(out.data, 1)
            correct += predicted.eq(lab).sum().item()
            total += lab.size()[0] # it is 21*260, 21 is number of frame, 260 is the number of elements in a frame
        
    return loss/count, correct/total
