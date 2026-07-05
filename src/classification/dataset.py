"""
FAZA 1 — Učitavanje FGSC-23 dataseta za klasifikaciju.

Pretpostavka: slike su organizovane po folderima klasa, npr.
    data/fgsc23/train/<naziv_klase>/*.jpg
    data/fgsc23/test/<naziv_klase>/*.jpg

VAŽNO: Provjeri stvarnu strukturu FGSC-23 kad ga skineš. Ako dolazi kao
jedan folder + split fajl umjesto train/test podfoldera, prilagodi ovdje
(najlakše: ručno rasporedi u train/ i test/ pa ostavi ImageFolder).
"""

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import config

# Standardne ImageNet vrijednosti (jer koristimo pretrained ResNet)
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
    """
    Vraća (train_loader, test_loader, class_names).
    """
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
