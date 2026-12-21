from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
import torch
ROOT = Path(__file__).resolve().parents[1]

def transform():
    return transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def loaders(path, batch=16):
    ds = datasets.ImageFolder(path, transform=transform())
    if len(ds.classes) < 2:
        raise ValueError('Need at least two class folders')
    ids = list(range(len(ds)))
    a, b = train_test_split(ids, test_size=0.3, random_state=42, stratify=ds.targets)
    v, t = train_test_split(b, test_size=0.5, random_state=42, stratify=[ds.targets[i] for i in b])
    return (ds.classes, [DataLoader(Subset(ds, i), batch_size=batch, shuffle=j == 0, generator=torch.Generator().manual_seed(42), num_workers=0) for j, i in enumerate((a, v, t))])
