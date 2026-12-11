"""January-only classifier and autoencoder training."""
import time

import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch import nn
from torch.nn import functional as F


class Classifier(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(3, 32, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(5), nn.Flatten(), nn.Linear(320, classes),
        )

    def forward(self, x):
        return self.layers(x)


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(90, 96), nn.ReLU(),
                                     nn.Linear(96, 16))
        self.decoder = nn.Sequential(nn.Linear(16, 96), nn.ReLU(), nn.Linear(96, 90))

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z).reshape_as(x), z


def train(x, y, epochs, seed):
    """Train all three models on January; also return wall-clock seconds per model."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    groups = [np.flatnonzero(y.numpy() == k) for k in range(int(y.max()) + 1)]
    classifier, ae, cade = Classifier(len(groups)), Autoencoder(), Autoencoder()
    optimizers = [torch.optim.Adam(m.parameters(), lr=1e-3) for m in (classifier, ae, cade)]
    seconds = dict.fromkeys(("classifier", "autoencoder", "cade"), 0.0)

    def step(name, optimizer, loss_fn, started):
        loss = loss_fn()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        seconds[name] += time.perf_counter() - started

    for epoch in range(epochs):
        for index in np.array_split(rng.permutation(len(x)), max(1, (len(x) + 255) // 256)):
            inputs, labels = x[index], y[index]
            step("classifier", optimizers[0],
                 lambda: F.cross_entropy(classifier(inputs), labels), time.perf_counter())
            step("autoencoder", optimizers[1],
                 lambda: F.mse_loss(ae(inputs)[0], inputs), time.perf_counter())

            started = time.perf_counter()
            targets = labels.numpy()
            positive = rng.random(len(index)) < 0.5
            offset = rng.integers(1, len(groups), len(index))
            partner_classes = np.where(positive, targets, (targets + offset) % len(groups))
            partner_index = np.empty(len(index), dtype=int)
            for k in np.unique(partner_classes):
                mask = partner_classes == k
                partner_index[mask] = rng.choice(groups[k], mask.sum())
            partners = x[partner_index]

            def cade_loss():
                recon, latent = cade(inputs)
                other_recon, other_latent = cade(partners)
                distance = F.pairwise_distance(latent, other_latent)
                same = torch.from_numpy(positive)
                contrast = torch.where(same, distance.square(), (2 - distance).relu().square())
                return ((F.mse_loss(recon, inputs) + F.mse_loss(other_recon, partners)) / 2
                        + 0.1 * contrast.mean())
            step("cade", optimizers[2], cade_loss, started)
        print(f"Finished epoch {epoch + 1}/{epochs}", flush=True)
    models = tuple(model.eval() for model in (classifier, ae, cade))
    return models, seconds


@torch.inference_mode()
def latent_vectors(model, x):
    return np.concatenate([model.encoder(batch).numpy()
                           for batch in torch.from_numpy(x).split(1024)])


def fit_reference(model, x, y):
    z = latent_vectors(model, x)
    groups = [z[y == k] for k in np.unique(y)]
    centroids = np.stack([group.mean(axis=0) for group in groups])
    distances = [np.linalg.norm(group - center, axis=1)
                 for group, center in zip(groups, centroids)]
    medians = np.array([np.median(d) for d in distances])
    scales = 1.4826 * np.array([np.median(np.abs(d - center))
                               for d, center in zip(distances, medians)])
    return centroids, medians, np.maximum(scales, 1e-4)


@torch.inference_mode()
def score(models, reference, x):
    classifier, ae, cade = models
    centers, medians, scales = reference
    rows = []
    for batch in torch.from_numpy(x).split(1024):
        confidence, prediction = classifier(batch).softmax(dim=1).max(dim=1)
        reconstruction = (ae(batch)[0] - batch).square().mean(dim=(1, 2))
        distance = cdist(cade.encoder(batch).numpy(), centers)
        cade_score = ((distance - medians) / scales).min(axis=1)
        rows.append(np.column_stack([prediction.numpy(), 1 - confidence.numpy(),
                                     reconstruction.numpy(), cade_score]))
    return np.concatenate(rows)
