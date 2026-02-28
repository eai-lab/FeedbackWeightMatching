import torch
from .custom_cv import TinyImageNet
from torchvision import transforms, datasets
import pickle
import random
import os

DATA_LIST = ['mnist', 'cifar10', 'cifar100', 'tinyimagenet', 'stl10','svhn']

MEAN = {
    'cifar10' : (0.491, 0.482,0.447),
    'cifar100' : (0.507, 0.487, 0.441),
    'tinyimagenet' : (0.485, 0.456, 0.406),
    'stl10' : (0.485, 0.456, 0.406),
    'svhn' : (0.485, 0.456, 0.406),
}

STD = {
    'cifar10' : (0.247, 0.243, 0.262),
    'cifar100' : (0.267, 0.256, 0.276),
    'tinyimagenet' :  (0.229, 0.224, 0.225),
    'stl10' :  (0.229, 0.224, 0.225),
    'svhn' :  (0.229, 0.224, 0.225),
}

SIZE = {
    'cifar10' : 32,
    'cifar100' : 32,
    'tinyimagenet' : 32,
    'stl10' : 32,
    'svhn' : 32,
}

def get_transform(name):
    
    mean = MEAN[name]
    std = STD[name]
    size = SIZE[name]

    # Data
    val_transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std= std) ##  mean, std
    ])
    
    train_transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomCrop(size,padding=2),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std= std) ##  mean, std
    ])

    return train_transform, val_transform


def get_dataset(name, train=True, tt=False):
    
    assert name in DATA_LIST, f"{name} dataset didn't implement!"
    data_path = os.path.expanduser("~/data")
    
    train_transform, val_transform = get_transform(name)
    train_data = None
    
    if name == 'mnist':
        if train:
            train_data = datasets.MNIST(root=data_path, train=True, download=True, transform=train_transform)
            train_data.num_classes = 10
        val_data = datasets.MNIST(root=data_path, train=False, download=True, transform=val_transform)
        val_data.num_classes = 10
        
    elif name == 'cifar100':
        if train:
            if tt:
                train_data = datasets.CIFAR100(root=data_path, train=True, download=True, transform=train_transform)
            else:
                train_data = datasets.CIFAR100(root=data_path, train=True, download=True, transform=val_transform)
        
            train_data.num_classes = 100
            
        val_data = datasets.CIFAR100(root=data_path, train=False, download=True, transform=val_transform)
        val_data.num_classes = 100
        
    elif name =='tinyimagenet':
        if train:
            if tt:
                train_data = TinyImageNet(root=data_path, train=True, transform=train_transform,tt=tt)
            else:
                train_data = TinyImageNet(root=data_path, train=True, transform=val_transform)
            train_data.num_classes = 200
            
        val_data = TinyImageNet(root=data_path, train=False , transform=val_transform)
        val_data.num_classes = 200
    
    elif name =='stl10':
        if train:
            if tt:
                train_data = datasets.STL10(root=data_path, split='train', download=True, transform=train_transform)
            else:
                train_data = datasets.STL10(root=data_path, split='train', download=True, transform=val_transform)
            train_data.num_classes = 10
                
        val_data = datasets.STL10(root=data_path, split='test', download=True, transform=val_transform)
        val_data.num_classes = 10
    
    elif name == 'svhn':
        if train:
            if tt:
                train_data = datasets.SVHN(root=data_path, split='train', download=True, transform=train_transform)
            else:
                train_data = datasets.SVHN(root=data_path, split='train', download=True, transform=val_transform)
            train_data.num_classes = 10
                
        val_data = datasets.SVHN(root=data_path, split='test', download=True, transform=val_transform)
        val_data.num_classes = 10
    
    elif name == 'cifar10':
        # cifar10
        if train:
            if tt:
                train_data = datasets.CIFAR10(root=data_path, train=True, download=True, transform=train_transform)
            else:
                train_data = datasets.CIFAR10(root=data_path, train=True, download=True, transform=val_transform)
            train_data.num_classes = 10
                
        val_data = datasets.CIFAR10(root=data_path, train=False, download=True, transform=val_transform)
        val_data.num_classes = 10
    else:
        raise Exception( f"{name} dataset didn't implement!")

    return train_data, val_data


def get_dataloader(cfg, train=True, tt=False, seed_worker=None):
    
    g = torch.Generator()
    g.manual_seed(cfg.seed)

    assert cfg.data.data_name in DATA_LIST, f"{cfg.data.data_name} dataset didn't implement!"
    train_loader = None
    
    train_data, val_data = get_dataset(cfg.data.data_name, train, tt)
    if train_data:
        train_loader = torch.utils.data.DataLoader(train_data, batch_size= cfg.trainer.optimizer.batch, shuffle=True, persistent_workers=True, pin_memory=True, num_workers=8, worker_init_fn=seed_worker, generator=g)
    val_loader = torch.utils.data.DataLoader(val_data, batch_size=cfg.trainer.optimizer.batch, shuffle=False, persistent_workers=True, pin_memory=True, num_workers=8)

    return train_loader, val_loader
    