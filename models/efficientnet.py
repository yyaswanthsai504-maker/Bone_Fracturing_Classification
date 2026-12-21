"""Torchvision backbone with a task-specific classification head."""
from torch import nn
from torchvision import models as tv

def build(classes, pretrained=False):
    # Initialize the backbone; optional ImageNet weights require a download.
    m = tv.efficientnet_b0(weights=tv.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
    # Replace the original classifier with fracture classes.
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, classes)
    return m
