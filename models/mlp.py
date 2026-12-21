"""MLP architecture for multiclass fracture classification."""
from torch import nn


def build(classes, pretrained=False):
    """Return raw class logits; cross entropy applies log-softmax internally."""
    # Layers are ordered from image input to classification output.
    model = nn.Sequential(
        nn.AdaptiveAvgPool2d((32, 32)),
        nn.Flatten(),
        nn.Linear(3072, 256),
        nn.ReLU(),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, classes),
    )
    return model
