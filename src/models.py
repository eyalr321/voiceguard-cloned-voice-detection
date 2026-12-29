"""C1: a small CNN on log-mel, trained from scratch. X1: XLS-R 300M with mean pooling and a linear head."""
import librosa
import torch
import torch.nn as nn


def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))


class CNN(nn.Module):
    """Takes raw 16 kHz audio; the log-mel front end and SpecAugment run on the GPU."""

    def __init__(self, dropout=0.3):
        super().__init__()
        self.register_buffer("mel", torch.from_numpy(librosa.filters.mel(sr=16000, n_fft=512, n_mels=64)), persistent=False)
        self.register_buffer("window", torch.hann_window(400), persistent=False)
        self.f = nn.Sequential(_block(1, 32), _block(32, 64), _block(64, 128), _block(128, 128))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(128, 1))

    def features(self, x):
        with torch.autocast(x.device.type, enabled=False):             # small mel energies need full precision
            s = torch.stft(x.float(), 512, 160, 400, self.window, center=True, pad_mode="constant", return_complex=True).abs() ** 2
            m = torch.log(self.mel @ s + 1e-6)
            return (m - m.mean((1, 2), keepdim=True)) / (m.std((1, 2), keepdim=True) + 1e-5)

    @staticmethod
    def spec_augment(m):
        for x in m:
            for _ in range(2):
                f, t = int(torch.randint(0, 8, ())), int(torch.randint(0, 40, ()))
                f0, t0 = int(torch.randint(0, 64 - f, ())), int(torch.randint(0, x.shape[1] - t, ()))
                x[f0 : f0 + f] = 0
                x[:, t0 : t0 + t] = 0
        return m

    def forward(self, x):
        m = self.features(x)
        if self.training:
            m = self.spec_augment(m)
        return self.head(self.f(m[:, None]).mean((2, 3))).squeeze(1)


class XLSR(nn.Module):
    def __init__(self, dropout=0.2, name="facebook/wav2vec2-xls-r-300m"):
        super().__init__()
        from transformers import Wav2Vec2Model
        self.enc = Wav2Vec2Model.from_pretrained(name)
        self.enc.feature_extractor._freeze_parameters()
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.enc.config.hidden_size, 1))

    def forward(self, x):
        x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-5)
        return self.head(self.enc(x).last_hidden_state.mean(1)).squeeze(1)


def build(kind, dropout):
    return {"cnn": CNN, "xlsr": XLSR}[kind](dropout=dropout)
