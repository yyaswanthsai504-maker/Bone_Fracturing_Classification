"""Evaluate the saved EFFICIENTNET checkpoint on the held-out test set."""
from pathlib import Path
import sys

# Allow direct execution from PyCharm, regardless of working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import csv
import json
import torch
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from models import build
from data.data_loader import loaders, ROOT
from evaluation.metrics import run

BATCH_SIZE = 16
DATASET_PATH = ROOT / 'dataset'
name = 'efficientnet'

def evaluate_model():
    classes, (_, _, te) = loaders(DATASET_PATH, BATCH_SIZE)
    ck = torch.load(ROOT / 'saved_models' / f'best_{name}.pth', map_location='cpu', weights_only=True)
    if classes != ck['classes']:
        raise ValueError('Dataset classes changed')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build(name, len(classes)).to(device)
    model.load_state_dict(ck['weights'])
    loss, acc, y, pred = run(model, te, device)
    report = classification_report(y, pred, labels=list(range(len(classes))), target_names=classes, output_dict=True, zero_division=0)
    out = ROOT / 'outputs'
    out.mkdir(exist_ok=True)
    metrics = dict(model=name, test_accuracy=acc, test_loss=loss, report=report)
    (out / f'{name}_metrics.json').write_text(json.dumps(metrics, indent=2))
    with (out / f'{name}_evaluation_metrics.csv').open('w', newline='') as f:
        row = dict(accuracy=acc, loss=loss, **{k: report['macro avg'][k] for k in ['precision', 'recall', 'f1-score']})
        writer = csv.DictWriter(f, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    with (out / f'{name}_classification_report.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['class', 'precision', 'recall', 'f1-score', 'support'])
        writer.writerows(([k, *[v[x] for x in ['precision', 'recall', 'f1-score', 'support']]] for k, v in report.items() if isinstance(v, dict)))
    plt.figure(figsize=(8, 7))
    plt.imshow(confusion_matrix(y, pred, labels=list(range(len(classes)))))
    plt.colorbar()
    plt.xticks(range(len(classes)), classes, rotation=45, ha='right')
    plt.yticks(range(len(classes)), classes)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(out / f'{name}_confusion_matrix.png')
    plt.close()
    print(metrics)

if __name__ == '__main__':
    evaluate_model()
