import torch
from torchvision import transforms, datasets
import os
from data.imagenette import Imagenette

DATA_LIST = ['imagenet', 'imagenette', 'food101','stl10','flowers102', 'country', 'stanfordcar', 'cifar10', 'cifar100']

def get_transform(mean, std, size):

    # Data
    val_transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std= std) ##  mean, std
    ])
    
    train_transform = transforms.Compose([
        transforms.Resize((size, size)),
        # transforms.RandomHorizontalFlip(),
        # transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std= std) 
    ])

    return train_transform, val_transform


def get_dataset(name, train, mean, std, size):
    
    assert name in DATA_LIST, f"{name} dataset didn't implement!"
    data_path = os.path.expanduser("~/data")
    
    train_transform, val_transform = get_transform(mean, std, size)
    train_data = None
    
    if name == 'food101':
        if train:
            train_data = datasets.Food101(root=data_path, split='train', download=True, transform=train_transform)
            train_data.num_classes = 101
        val_data = datasets.Food101(root=data_path, split='test', download=True, transform=val_transform)
        val_data.num_classes = 101

    elif name =='stl10':
        if train:
            train_data = datasets.STL10(root=data_path, split='train', download=True, transform=train_transform)
            train_data.num_classes = 10
        val_data = datasets.STL10(root=data_path, split='test', download=True, transform=val_transform)
        val_data.num_classes = 10
    
    elif name == 'flowers102':
        if train:
            train_data = datasets.Flowers102(root=data_path, split='train', download=True, transform=train_transform)
            train_data.num_classes = 102
        val_data = datasets.Flowers102(root=data_path, split='test', download=True, transform=val_transform)
        val_data.num_classes = 102
    
    elif name == 'country':
        if train:
            train_data = datasets.Country211(root=data_path, split='train', download=True, transform=train_transform)
            train_data.num_classes = 211
        val_data = datasets.Country211(root=data_path, split='test', download=True, transform=val_transform)
        val_data.num_classes = 211
    
    elif name == 'imagenet':
        if train:
            train_data = datasets.ImageNet(root='/workspace/shared/dataset/imagenet2012', split='train', transform=train_transform)
            train_data.num_classes = 1000
        val_data = datasets.ImageNet(root='/workspace/shared/dataset/imagenet2012', split='val', transform=val_transform)
        val_data.num_classes = 1000
    
    elif name == 'stanfordcar':
        if train:
            train_data = datasets.StanfordCars(root=data_path, split='train', download=False, transform=train_transform)
            train_data.num_classes = 196
        val_data = datasets.StanfordCars(root=data_path, split='test', download=False, transform=val_transform)
        val_data.num_classes = 196
    
    elif name == 'imagenette':
        if train:
            train_data = Imagenette(root=data_path, split='train', download=False, size='320px', transform=train_transform)
            train_data.num_classes = 10
        val_data = Imagenette(root=data_path, split='val', download=False, size='320px',transform=val_transform)
        val_data.num_classes = 10
    
    elif name == 'cifar10':
        if train:
            train_data = datasets.CIFAR10(root=data_path, train=True, download=True, transform=train_transform)
            train_data.num_classes = 10
        val_data = datasets.CIFAR10(root=data_path, train=False, download=True, transform=val_transform)
        val_data.num_classes = 10
    
    elif name == 'cifar100':
        if train:
            train_data = datasets.CIFAR100(root=data_path, train=True, download=True, transform=train_transform)
            train_data.num_classes = 100
        val_data = datasets.CIFAR100(root=data_path, train=False, download=True, transform=val_transform)
        val_data.num_classes = 100


    else:
        raise Exception( f"{name} dataset didn't implement!")

    return train_data, val_data


def get_dataloader(cfg, train=True, tt=False, seed_worker=None):
    
    g = torch.Generator()
    g.manual_seed(cfg.seed)

    assert cfg.data.data_name in DATA_LIST, f"{cfg.data.data_name} dataset didn't implement!"
    train_loader = None
    
    train_data, val_data = get_dataset(cfg.data.data_name, train, cfg.data.mean, cfg.data.std, cfg.data.size)
    if train_data:
        train_loader = torch.utils.data.DataLoader(train_data, batch_size= cfg.trainer.optimizer.batch, shuffle=True, persistent_workers=True, pin_memory=True, num_workers=8, worker_init_fn=seed_worker, generator=g)
    val_loader = torch.utils.data.DataLoader(val_data, batch_size=cfg.trainer.optimizer.batch, shuffle=False, persistent_workers=True, pin_memory=True, num_workers=8)

    return train_loader, val_loader
    