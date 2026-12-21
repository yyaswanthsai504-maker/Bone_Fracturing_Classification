"""Train EFFICIENTNET independently with settings defined in this file."""
from pathlib import Path
import sys

# Allow direct execution from PyCharm, regardless of working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import csv
import random
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data.data_loader import loaders
from models.efficientnet import build

EPOCHS = 10
BATCH_SIZE = 16
LEARNING_RATE = 0.001
PRETRAINED = False
MODEL_NAME = 'efficientnet'
DATASET_PATH = PROJECT_ROOT / 'dataset'


def run_epoch(model, loader, criterion, device, optimizer=None):
    """Run one training or validation epoch and return loss and accuracy."""
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.set_grad_enabled(is_training):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            if is_training:
                optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            if is_training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def train_model():
    # Reproducible initialization and common stratified data split.
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    classes, (train_loader, val_loader, test_loader) = loaders(DATASET_PATH, BATCH_SIZE)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build(len(classes), PRETRAINED).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    output_dir = PROJECT_ROOT / 'outputs'
    output_dir.mkdir(exist_ok=True)
    checkpoint = PROJECT_ROOT / 'saved_models' / f'best_{MODEL_NAME}.pth'
    checkpoint.parent.mkdir(exist_ok=True)
    best_accuracy = -1.0
    history = []
    print(f'Model: {MODEL_NAME} | Device: {device} | Classes: {len(classes)}')
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_accuracy = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_accuracy = run_epoch(model, val_loader, criterion, device)
        record = dict(epoch=epoch, train_loss=train_loss, train_accuracy=train_accuracy,
                      val_loss=val_loss, val_accuracy=val_accuracy)
        history.append(record)
        print(f'Epoch {epoch}/{EPOCHS}: {record}', flush=True)
        # Save only the best validation checkpoint, not the test-set winner.
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save(dict(weights=model.state_dict(), classes=classes, model=MODEL_NAME), checkpoint)
    with (output_dir / f'{MODEL_NAME}_training_history.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    for metric in ('loss', 'accuracy'):
        plt.figure()
        plt.plot([r['epoch'] for r in history], [r['train_' + metric] for r in history], label='Training')
        plt.plot([r['epoch'] for r in history], [r['val_' + metric] for r in history], label='Validation')
        plt.xlabel('Epoch')
        plt.ylabel(metric.capitalize())
        plt.title(f'{MODEL_NAME.upper()} - {metric.capitalize()}')
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f'{MODEL_NAME}_{metric}.png')
        plt.close()
    print('Saved:', checkpoint)


if __name__ == '__main__':
    train_model()
