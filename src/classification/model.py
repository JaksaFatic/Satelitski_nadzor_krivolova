import torch.nn as nn
from torchvision import models

import config


def build_resnet18(num_classes: int = config.CLS_NUM_CLASSES, pretrained: bool = True):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)

    # Zamijeni klasifikacionu glavu
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model
