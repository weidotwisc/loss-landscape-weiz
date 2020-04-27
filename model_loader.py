import os
import cifar10.model_loader
import swb.model_loader
import cifar.model_loader
def load(dataset, model_name, model_file, data_parallel=False):
    if dataset == 'cifar10':
        net = cifar10.model_loader.load(model_name, model_file, data_parallel)
    elif dataset == 'swb300': # weiz 2020-04-06
        net = swb.model_loader.load(model_name, model_file, False)
    elif dataset == 'cifar': # weiz 2020-04-27
        net = cifar.model_loader.load(model_name, model_file)
    return net
