from importlib import import_module
NAMES = ['perceptron', 'mlp', 'ann', 'cnn', 'resnet', 'efficientnet', 'convnext', 'rnn', 'lstm', 'gru']

def build(name, classes, pretrained=False):
    if name not in NAMES:
        raise ValueError(name)
    return import_module('models.' + name).build(classes, pretrained)
