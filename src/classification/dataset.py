import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import config

_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]


def get_transforms(train: bool = True):
    if train:
        return transforms.Compose([
            transforms.Resize((config.CLS_INPUT_SIZE, config.CLS_INPUT_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize(_MEAN, _STD),
        ])
    return transforms.Compose([
        transforms.Resize((config.CLS_INPUT_SIZE, config.CLS_INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(_MEAN, _STD),
    ])


def get_dataloaders():
    train_ds = datasets.ImageFolder(config.FGSC_TRAIN, transform=get_transforms(train=True))
    test_ds = datasets.ImageFolder(config.FGSC_TEST, transform=get_transforms(train=False))

    train_loader = DataLoader(
        train_ds, batch_size=config.CLS_BATCH_SIZE, shuffle=True,
        num_workers=config.NUM_WORKERS, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=config.CLS_BATCH_SIZE, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=True,
    )
    return train_loader, test_loader, train_ds.classes
