import torch
from models import build, NAMES
from data.data_loader import ROOT, transform

def predict(name, image):
    if name not in NAMES:
        raise ValueError('Unknown model')
    ck = torch.load(ROOT / 'saved_models' / f'best_{name}.pth', map_location='cpu', weights_only=True)
    m = build(name, len(ck['classes']))
    m.load_state_dict(ck['weights'])
    m.eval()
    with torch.inference_mode():
        prob = m(transform()(image.convert('RGB')).unsqueeze(0)).softmax(1)[0]
    return sorted(zip(ck['classes'], prob.tolist()), key=lambda x: x[1], reverse=True)
