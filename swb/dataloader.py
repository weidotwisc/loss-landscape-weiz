import argparse
import swb.cfg as cfg
import h5py
import logging
import math
import os
import pickle
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from swb.speechdata import scramble
from swb.speechdata import SubsetSequentialSampler
from swb.speechdata import SpeechHDF5Dataset
import swb.model
from torch.autograd import Variable


def get_data_loaders():
    heldData = cfg.heldData
    hldD = SpeechHDF5Dataset(heldData,cfg.seqN)
    hldS = SubsetSequentialSampler(hldD.nonoverlapping())
    hldLoader = DataLoader(hldD,batch_size=cfg.batchN,sampler=hldS,num_workers=7,pin_memory=True)
    return hldLoader
