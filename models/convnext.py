"""Torchvision backbone with a task-specific classification head."""
from torch import nn
from torchvision import models as tv

def build(classes, pretrained=False):
    # Initialize the backbone; optional ImageNet weights require a download.
    m = tv.convnext_tiny(weights=tv.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
    # Replace the original classifier with fracture classes.
    m.classifier[2] = nn.Linear(m.classifier[2].in_features, classes)
    return m
