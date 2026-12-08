"""CryptoTrade's recurrent architecture adapted to three-way classification."""
from torch import nn


class CryptoTradeLSTM(nn.Module):
    def __init__(self, input_size, num_classes=3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, 100, num_layers=2, batch_first=True)
        self.classifier = nn.Linear(100, num_classes)

    def forward(self, inputs):
        sequence, _ = self.lstm(inputs)
        return self.classifier(sequence[:, -1, :])
