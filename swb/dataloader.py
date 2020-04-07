import argparse
import cfg
import h5py
import logging
import math
import os
import pickle
import sys
import tmpcache
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from speechdata import scramble
from speechdata import SubsetSequentialSampler
from speechdata import SpeechHDF5Dataset
import model
from torch.autograd import Variable
from get_para import get_parameters

def get_data_loaders():
    heldData = cfg.heldData
    hldD = SpeechHDF5Dataset(heldData,cfg.seqN)
    hldS = SubsetSequentialSampler(hldD.nonoverlapping())
    hldLoader = DataLoader(hldD,batch_size=cfg.batchN,sampler=hldS,num_workers=1,pin_memory=True)
    return hldLoader