"""Torchvision backbone with a task-specific classification head."""
from torch import nn
from torchvision import models as tv

def build(classes, pretrained=False):
    # Initialize the backbone; optional ImageNet weights require a download.
    m = tv.resnet50(weights=tv.ResNet50_Weights.DEFAULT if pretrained else None)
    # Replace the original classifier with fracture classes.
    m.fc = nn.Linear(m.fc.in_features, classes)
    return m
