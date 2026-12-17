"""Pré-entraînement SimCLR non supervisé de l'encodeur ResNet-18 sur CIFAR-10:
  - 39 900 images sans labels (même découpage, random_state=42), validation sur les 10k de val ;
  - deux vues augmentées par image (crop, flip, color jitter s=0.7, niveaux de gris, random erasing) ;
  - projecteur MLP 512 -> 512 -> 128, loss NT-Xent (température 0.5) ;
  - Adam lr=1e-3, weight_decay=1e-5, batch 512.

Usage :
    python src/pretrain_simclr.py --epochs 200 --out ckpt/simclr_ep200.pt
    python src/pretrain_simclr.py --epochs 300 --resume ckpt/simclr_ep200.pt --out ckpt/simclr_ep300.pt
"""
import argparse
import os

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

from data import cifar_split
from models import SimCLR
from transforms import simclr_augmentation, to_tensor


class SimCLRDataset(Dataset):
    """Renvoie deux vues augmentées de chaque image ; le label est ignoré."""

    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        x, _ = self.dataset[idx]
        return self.transform(x), self.transform(x)


def nt_xent_loss(z_i, z_j, temperature=0.5):
    batch_size = z_i.shape[0]
    z = torch.cat([z_i, z_j], dim=0)
    all_sim = F.cosine_similarity(z.unsqueeze(1), z.unsqueeze(0), dim=2)
    positives = torch.cat([torch.diag(all_sim, batch_size),
                           torch.diag(all_sim, -batch_size)], dim=0)
    self_mask = torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
    sim_excluding_self = all_sim[~self_mask].view(2 * batch_size, -1)
    numerator = torch.exp(positives / temperature)
    denominator = torch.sum(torch.exp(sim_excluding_self / temperature), dim=1)
    return -torch.log(numerator / denominator).mean()


def run_epoch(model, loader, temperature, device, optimizer=None):
    """Une passe sur loader ; entraîne si optimizer est donné, sinon évalue."""
    training = optimizer is not None
    model.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for x1, x2 in loader:
            z1 = model(x1.to(device, non_blocking=True))
            z2 = model(x2.to(device, non_blocking=True))
            loss = nt_xent_loss(z1, z2, temperature)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total += loss.item()
    return total / len(loader)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=200, help="nombre total d'epochs visé")
    p.add_argument("--out", default="ckpt/simclr_pretrain.pt")
    p.add_argument("--resume", help="checkpoint SimCLR à reprendre")
    p.add_argument("--data", default="data")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--projection-dim", type=int, default=128)
    p.add_argument("--color-strength", type=float, default=0.7, help="force s de la distorsion de couleur")
    p.add_argument("--crop-min-scale", type=float, default=0.2, help="échelle minimale du RandomResizedCrop")
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device : {device}")

    dataset = torchvision.datasets.CIFAR10(args.data, train=True, download=True,
                                           transform=to_tensor())
    augmentation = simclr_augmentation(crop_scale=(args.crop_min_scale, 1.0),
                                       color_strength=args.color_strength)
    unlab_idx, _, val_idx = cifar_split(dataset.targets)
    print(f"sans labels : {len(unlab_idx)}  validation : {len(val_idx)}")

    loader_kw = dict(batch_size=args.batch_size, num_workers=args.workers,
                     pin_memory=device == "cuda", persistent_workers=args.workers > 0)
    train_loader = DataLoader(SimCLRDataset(Subset(dataset, unlab_idx), augmentation),
                              shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(SimCLRDataset(Subset(dataset, val_idx), augmentation),
                            shuffle=False, **loader_kw)

    model = SimCLR(args.projection_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_losses, val_losses, start_epoch = [], [], 0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        train_losses, val_losses = list(ckpt["train_loss"]), list(ckpt["val_loss"])
        start_epoch = ckpt["epochs"]
        print(f"reprise depuis {args.resume} : {start_epoch} epochs déjà faites")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    pbar = tqdm(range(start_epoch, args.epochs), desc="SimCLR",
                initial=start_epoch, total=args.epochs)
    for epoch in pbar:
        train_losses.append(run_epoch(model, train_loader, args.temperature, device, optimizer))
        val_losses.append(run_epoch(model, val_loader, args.temperature, device))
        pbar.set_postfix(train=f"{train_losses[-1]:.4f}", val=f"{val_losses[-1]:.4f}")

        # Même format que le checkpoint du notebook ; écrit à chaque epoch pour pouvoir reprendre.
        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epochs": epoch + 1,
            "temperature": args.temperature,
            "train_loss": train_losses,
            "val_loss": val_losses,
        }, args.out)

    print(f"pré-entraînement sauvegardé dans {args.out}")


if __name__ == "__main__":
    main()
