"""CNN digit classifier and the confidence threshold for the collect-or-skip rule.

Data: MNIST train (60k) = TRAIN 54k (fit) + DEV 6k (choose threshold only).
      MNIST test (10k)  = FINAL TEST (reported once, and used as board images).
Confidence = largest softmax probability. The robot collects only if
confidence >= tau, where tau is the smallest threshold whose error rate on
accepted DEV images is at most 0.1%.
"""
import hashlib
import json
import urllib.request
from collections import namedtuple
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
MNIST_PATH = ROOT / "data" / "mnist.npz"
MODEL_PATH = ROOT / "models" / "digit_cnn.pt"
INFO_PATH = ROOT / "models" / "classifier_info.json"
MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

Prediction = namedtuple("Prediction", "label confidence confident")


def load_mnist():
    """Returns (train_x, train_y, test_x, test_y); downloads the file once if missing."""
    if not MNIST_PATH.exists():
        MNIST_PATH.parent.mkdir(exist_ok=True)
        print("Downloading MNIST (11 MB) ...")
        urllib.request.urlretrieve(MNIST_URL, MNIST_PATH)
        if hashlib.sha256(MNIST_PATH.read_bytes()).hexdigest() != MNIST_SHA256:
            MNIST_PATH.unlink()
            raise RuntimeError("MNIST checksum mismatch")
    with np.load(MNIST_PATH, allow_pickle=False) as d:
        return d["x_train"], d["y_train"].astype(int), d["x_test"], d["y_test"].astype(int)


def to_tensor(images):
    """uint8 (N, 28, 28) -> normalised float tensor (N, 1, 28, 28)."""
    x = torch.tensor(images, dtype=torch.float32) / 255.0
    return ((x - 0.1307) / 0.3081).unsqueeze(1)


def build_model():
    """Small CNN: two convolutions, max-pooling, dropout and two dense layers."""
    return nn.Sequential(
        nn.Conv2d(1, 32, 3), nn.ReLU(), nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
        nn.Dropout(0.25), nn.Flatten(), nn.Linear(64 * 12 * 12, 128), nn.ReLU(),
        nn.Dropout(0.5), nn.Linear(128, 10))


def train(images, labels, epochs=8, seed=0):
    """Adam + cross-entropy; each batch is shifted by up to 2 pixels (augmentation)."""
    torch.manual_seed(seed)
    model = build_model().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.75)
    x, y = to_tensor(images), torch.tensor(labels)
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(x))
        for i in range(0, len(x), 128):
            idx = order[i:i + 128]
            shift = torch.randint(-2, 3, (2,)).tolist()
            batch = torch.roll(x[idx], shifts=shift, dims=(2, 3)).to(DEVICE)
            loss = nn.functional.cross_entropy(model(batch), y[idx].to(DEVICE))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
        print(f"  epoch {epoch + 1}/{epochs}  last batch loss {loss.item():.4f}")
    return model.eval()


def predict_proba(model, images):
    """Softmax probabilities, shape (N, 10), computed in batches of 2000 images."""
    with torch.no_grad():
        return torch.cat([torch.softmax(model(to_tensor(images[i:i + 2000]).to(DEVICE)), 1).cpu()
                          for i in range(0, len(images), 2000)]).numpy()


def select_threshold(confidence, correct, max_risk=0.001):
    """Smallest tau such that the error rate among DEV images with confidence >= tau
    is at most max_risk (= the largest coverage under the risk budget).
    Every distinct confidence value is tried, so ties (e.g. many values of exactly
    1.0) are accepted or rejected together, exactly as the `>= tau` rule does."""
    candidates = [t for t in np.unique(confidence)
                  if (~correct[confidence >= t]).mean() <= max_risk]
    return float(min(candidates))


class DigitClassifier:
    """Wraps the trained CNN + threshold: predict(image) -> Prediction."""

    def __init__(self, threshold=None):
        self.model = build_model().to(DEVICE)
        self.model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
        self.model.eval()
        self.threshold = json.loads(INFO_PATH.read_text())["threshold"] if threshold is None else threshold

    def predict(self, image):
        probs = predict_proba(self.model, image[None])[0]
        label = int(probs.argmax())
        return Prediction(label, float(probs[label]), probs[label] >= self.threshold)
