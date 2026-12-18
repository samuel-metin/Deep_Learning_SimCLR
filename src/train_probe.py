"""Entraîne le linear probe sur l'encodeur SimCLR et sauvegarde un checkpoint d'inférence.

Le checkpoint SimCLR (ckpt/simclr_*.pt) ne contient que l'encodeur + le projecteur.

Usage :
    python src/train_probe.py --simclr-ckpt ckpt/simclr_20261207_1334_ep200.pt --out ckpt/simclr_linear_probe.pt
"""
import argparse
import os
from datetime import datetime

import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, Subset, TensorDataset

from data import balanced_indices, cifar_split
from models import CIFAR10_CLASSES, LinearClassifier, build_encoder
from transforms import INPUT_SIZE, to_tensor


def load_simclr_encoder(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    state = ckpt["model_state_dict"]
    # Le state_dict SimCLR a les clés "encoder.*" et "projector.*" : on garde l'encodeur.
    enc_state = {k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")}
    encoder = build_encoder()
    encoder.load_state_dict(enc_state)
    return encoder.to(device).eval(), ckpt.get("epochs")


@torch.inference_mode()
def extract_features(encoder, loader, device):
    feats, labels = [], []
    for x, y in loader:
        feats.append(encoder(x.to(device)).cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)


def labeled_features(train_set, encoder, device, n_labels=100):
    """Features et labels des n_labels images labellisées (même sélection que le notebook)."""
    _, lab_idx, _ = cifar_split(train_set.targets)
    lab_idx = balanced_indices(lab_idx, train_set.targets, n_labels)
    return extract_features(encoder, DataLoader(Subset(train_set, lab_idx), batch_size=256), device)


def train_classifier(x, y, device, epochs=20, batch_size=5, lr=1e-3, verbose=False):
    """Entraîne un linear probe sur des features déjà extraites. Renvoie le classifieur en mode eval."""
    classifier = LinearClassifier().to(device)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True)

    for epoch in range(epochs):
        classifier.train()
        total = 0.0
        for h, t in loader:
            h, t = h.to(device), t.to(device)
            loss = criterion(classifier(h), t)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        if verbose:
            print(f"epoch {epoch + 1:>2}/{epochs}  loss {total / len(loader):.4f}")
    return classifier.eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--simclr-ckpt", required=True)
    p.add_argument("--out", default="ckpt/simclr_linear_probe.pt")
    p.add_argument("--data", default="data", help="dossier CIFAR-10 (téléchargé si absent)")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device : {device}")

    tf = to_tensor()  # même prétraitement que le notebook (pas de normalisation)
    train_set = torchvision.datasets.CIFAR10(args.data, train=True, download=True, transform=tf)
    test_set = torchvision.datasets.CIFAR10(args.data, train=False, download=True, transform=tf)

    encoder, simclr_epochs = load_simclr_encoder(args.simclr_ckpt, device)

    # Encodeur gelé et en mode eval : on calcule les features une fois pour toutes.
    lab_x, lab_y = labeled_features(train_set, encoder, device)
    print(f"images labellisées : {len(lab_y)}")
    test_x, test_y = extract_features(encoder, DataLoader(test_set, batch_size=256), device)

    classifier = train_classifier(lab_x, lab_y, device, args.epochs, args.batch_size, verbose=True)

    with torch.inference_mode():
        pred = classifier(test_x.to(device)).argmax(1).cpu()
    acc = (pred == test_y).float().mean().item()
    print(f"accuracy test : {acc:.2%}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({
        "encoder_state_dict": encoder.state_dict(),
        "classifier_state_dict": classifier.state_dict(),
        "classes": CIFAR10_CLASSES,
        "input_size": INPUT_SIZE,
        "test_accuracy": acc,
        "n_labels": len(lab_y),
        "simclr_ckpt": os.path.basename(args.simclr_ckpt),
        "simclr_epochs": simclr_epochs,
        "created": datetime.now().isoformat(timespec="seconds"),
    }, args.out)
    print(f"checkpoint d'inférence sauvegardé : {args.out}")


if __name__ == "__main__":
    main()
