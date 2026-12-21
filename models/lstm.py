"""LSTM classifier treating image rows as sequence steps."""
from torch import nn


class LSTMClassifier(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((32, 32))
        # 32 rows, each with 3 channels x 32 pixels = 96 features.
        self.rnn = nn.LSTM(input_size=96, hidden_size=128, batch_first=True)
        self.fc = nn.Linear(128, classes)

    def forward(self, images):
        pooled = self.pool(images)
        sequence = pooled.permute(0, 2, 1, 3).flatten(2)
        sequence_output, hidden = self.rnn(sequence)
        last_step = sequence_output[:, -1, :]
        return self.fc(last_step)


def build(classes, pretrained=False):
    return LSTMClassifier(classes)
