from pathlib import Path
import sys, json, base64, io, csv, math
from collections import Counter
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flask import Flask, render_template, request, send_from_directory, abort
from PIL import Image
from torchvision.datasets import ImageFolder
from models import NAMES
from frontend.predictor import predict
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 8 * 1024 * 1024
LABELS = dict(zip(NAMES, ['Perceptron','MLP','ANN','CNN','ResNet50','EfficientNet-B0','ConvNeXt-Tiny','RNN','LSTM','GRU']))
DETAILS = dict(zip(NAMES, ['Linear classifier on pooled RGB pixels.','Multilayer fully connected network with nonlinear activations.','Deep fully connected network with dropout.','Convolution and pooling extract spatial image features.','Residual connections support deep feature extraction.','Efficient convolutional architecture with compound scaling.','Modern convolutional architecture inspired by transformer design.','Recurrent network processes image rows as sequence steps.','Gated recurrent network with memory cells.','Gated recurrent unit with update and reset gates.']))
def read_rows(filename):
    try:
        with (ROOT / 'outputs' / filename).open(encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))
    except (OSError, ValueError, csv.Error):
        return []

def history_for(name):
    aliases = {'resnet':['resnet50'], 'efficientnet':['efficientnetb0','efficientnet_b0'], 'convnext':['convnexttiny','convnext_tiny']}
    for path in sorted((ROOT/'outputs').rglob('*.csv')):
        stem = path.stem.lower().replace('-', '_')
        if not any(stem.startswith(n+'_') or stem.endswith('_'+n) for n in [name,*aliases.get(name,[])]): continue
        if 'history' not in stem and 'train' not in stem: continue
        rows=[]
        try:
            with path.open(encoding='utf-8-sig', newline='') as f:
                for i, raw in enumerate(csv.DictReader(f),1):
                    r={k.strip().lower().replace(' ','_'):v for k,v in raw.items() if k}
                    def get(*keys):
                        return next(float(r[k]) for k in keys if k in r)
                    try:
                        item=dict(epoch=float(r.get('epoch',i)),train_loss=get('train_loss','training_loss','loss'),val_loss=get('val_loss','validation_loss'),train_accuracy=get('train_accuracy','train_acc','training_accuracy','accuracy','acc'),val_accuracy=get('val_accuracy','val_acc','validation_accuracy'))
                        if all(math.isfinite(v) for v in item.values()): rows.append(item)
                    except (ValueError,StopIteration,TypeError): continue
            if rows:
                for key in ('train_accuracy','val_accuracy'):
                    if any(r[key]>1 for r in rows):
                        for r in rows: r[key]/=100
                return sorted(rows,key=lambda r:r['epoch'])
        except (OSError,csv.Error): continue
    return []

@app.route('/outputs/<path:filename>')
def output(filename):
    if not filename.endswith(('.png','.csv','.json')): abort(404)
    return send_from_directory(ROOT / 'outputs', filename)
@app.route('/', methods=['GET','POST'])
@app.route('/<page>', methods=['GET','POST'])
def index(page='dashboard'):
    if page not in ['dashboard','prediction','comparison','dataset','eda','about',*NAMES]: abort(404)
    available = [n for n in NAMES if (ROOT/'saved_models'/f'best_{n}.pth').is_file()]
    metrics = {}
    for n in NAMES:
        try:
            m = json.loads((ROOT/'outputs'/f'{n}_metrics.json').read_text())
            macro = m['report']['macro avg']
            metrics[n] = dict(accuracy=float(m['test_accuracy']), precision=float(macro['precision']), recall=float(macro['recall']), f1=float(macro['f1-score']))
        except (OSError, ValueError, KeyError, TypeError): pass
    counts = {}; dataset_error = None
    try:
        ds = ImageFolder(ROOT/'dataset')
        c = Counter(ds.targets)
        counts = {name:c[i] for i,name in enumerate(ds.classes)}
    except (OSError, ValueError) as e: dataset_error = str(e)
    selected = page if page in NAMES else request.args.get('model', available[0] if available else NAMES[0])
    if selected not in NAMES: selected = NAMES[0]
    scores=[]; error=None; preview=None
    if request.method == 'POST':
        selected = page if page in NAMES else request.form.get('model','')
        if selected not in NAMES: selected = NAMES[0]
        try:
            if selected not in available: raise ValueError('Train the selected model first.')
            with Image.open(request.files['image']) as im:
                image = im.convert('RGB')
            scores = predict(selected,image)
            image.thumbnail((600,600)); buf=io.BytesIO(); image.save(buf,format='JPEG')
            preview=base64.b64encode(buf.getvalue()).decode()
        except Exception as e: error=str(e)
    graphs = {n: [(title, f'{n}_{suffix}.png') for title, suffix in [('Training and validation accuracy','accuracy'), ('Training and validation loss','loss'), ('Confusion matrix','confusion_matrix')] if (ROOT/'outputs'/f'{n}_{suffix}.png').is_file()] for n in NAMES}
    best=max(metrics,key=lambda n:metrics[n]['accuracy']) if metrics else None
    return render_template('index.html',page=page,names=NAMES,labels=LABELS,details=DETAILS,available=available,metrics=metrics,counts=counts,total=sum(counts.values()),dataset_error=dataset_error,selected=selected,scores=scores,error=error,preview=preview,graphs=graphs,best=best, history=history_for(selected), report=read_rows(f'{selected}_classification_report.csv'), evaluation=read_rows(f'{selected}_evaluation_metrics.csv'))
if __name__=='__main__':
    print('FractureLab TRAINING DASHBOARD v5 (original saved results):', __file__, flush=True)
    app.run(port=5003,debug=False)
