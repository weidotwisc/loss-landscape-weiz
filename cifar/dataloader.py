import os
import torch
import torchvision
import torchvision.transforms as transforms



def get_data_loaders(train_bs):
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])

    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=train_bs, shuffle=True, num_workers=2)
    weiz_bs = int(os.getenv('WEIZ_BS', 200)) # added 2020-05-16 so that we can do hessian on some models with smaller batch size to overcome the gpu memory issue
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    testloader = torch.utils.data.DataLoader(testset, batch_size=weiz_bs, shuffle=True, num_workers=2) # weiz changed to shuffle=True on 2020-05-16 so we can skip safely 
    
    return trainloader, testloader
