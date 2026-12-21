"""Shared test-set inference helper."""
import torch
from torch import nn


def run(model, loader, device):
    model.eval()
    total_loss = 0.0
    truth = []
    predictions = []
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            total_loss += nn.functional.cross_entropy(logits, labels).item() * len(labels)
            truth.extend(labels.cpu().tolist())
            predictions.extend(logits.argmax(1).cpu().tolist())
    accuracy = sum(a == b for a, b in zip(truth, predictions)) / len(truth)
    return total_loss / len(truth), accuracy, truth, predictions
