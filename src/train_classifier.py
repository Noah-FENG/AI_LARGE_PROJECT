"""Train the CNN, pick the confidence threshold on DEV data, evaluate on the final test set.

Usage: python src/train_classifier.py
Saves models/digit_cnn.pt, models/classifier_info.json and results/classifier/*.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from classifier import DEVICE, INFO_PATH, MODEL_PATH, ROOT, load_mnist, predict_proba, select_threshold, train

out = ROOT / "results" / "classifier"
out.mkdir(parents=True, exist_ok=True)
MODEL_PATH.parent.mkdir(exist_ok=True)

train_x, train_y, test_x, test_y = load_mnist()
order = np.random.default_rng(0).permutation(len(train_x))      # TRAIN 54k / DEV 6k split
dev, fit = order[:6000], order[6000:]
print(f"Training on {len(fit)} images ({DEVICE}) ...")
model = train(train_x[fit], train_y[fit])
torch.save(model.state_dict(), MODEL_PATH)

# Threshold: chosen on DEV only.
dev_probs = predict_proba(model, train_x[dev])
dev_conf, dev_correct = dev_probs.max(1), dev_probs.argmax(1) == train_y[dev]
tau = select_threshold(dev_conf, dev_correct)

# Final report on the test set (used here for the first time).
test_probs = predict_proba(model, test_x)
test_conf, test_correct = test_probs.max(1), test_probs.argmax(1) == test_y
info = {"threshold": tau, "max_risk": 0.001}
for name, conf, correct in (("dev", dev_conf, dev_correct), ("test", test_conf, test_correct)):
    accepted = conf >= tau
    info[name] = {"accuracy": float(correct.mean()), "coverage": float(accepted.mean()),
                  "risk": float(1 - correct[accepted].mean()), "accepted_errors": int((accepted & ~correct).sum()),
                  "all_errors": int((~correct).sum())}
    print(name, info[name])
print(f"threshold tau = {tau:.4f}")
INFO_PATH.write_text(json.dumps(info, indent=2))

# Figure: DEV coverage-risk curve + confidence of correct/wrong predictions.
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ts = np.unique(np.concatenate([np.linspace(0.5, 1, 300), 1 - np.logspace(-6, -1, 200)]))
cov = [np.mean(dev_conf >= t) for t in ts]
risk = [1 - dev_correct[dev_conf >= t].mean() if (dev_conf >= t).any() else 0 for t in ts]
ax[0].plot(cov, np.array(risk) * 100)
ax[0].axhline(0.1, color="red", ls="--", label="risk budget 0.1%")
ax[0].scatter([info["dev"]["coverage"]], [info["dev"]["risk"] * 100], color="red", zorder=3,
              label=f"tau = {tau:.4f}")
ax[0].set(xlabel="coverage (fraction of digits collected)", ylabel="% wrong among collected",
          title="DEV coverage-risk curve")
ax[0].legend()
ax[1].hist(dev_conf[dev_correct], 50, (0, 1), log=True, alpha=.7, label="correct")
ax[1].hist(dev_conf[~dev_correct], 50, (0, 1), log=True, alpha=.8, label="wrong", color="red")
ax[1].axvline(tau, color="black", ls="--", label="tau")
ax[1].set(xlabel="confidence (max softmax probability)", ylabel="count (log)", title="DEV confidence")
ax[1].legend()
fig.tight_layout()
fig.savefig(out / "coverage_risk_and_confidence.png", dpi=150)

# Figure: final test confusion matrix.
cm = np.zeros((10, 10), int)
np.add.at(cm, (test_y, test_probs.argmax(1)), 1)
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.imshow(np.log1p(cm), cmap="Blues")
for i in range(10):
    for j in range(10):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color="white" if i == j else "black")
ax.set(xticks=range(10), yticks=range(10), xlabel="predicted", ylabel="true",
       title=f"Test confusion matrix (accuracy {info['test']['accuracy']:.4f})")
fig.tight_layout()
fig.savefig(out / "confusion_matrix_test.png", dpi=150)
print(f"saved {MODEL_PATH} and figures in {out}")
