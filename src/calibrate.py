"""Temperature scaling du linear probe sur les logits out-of-fold (OOF) des 100 images labellisées.

Le test set n'est jamais utilisé. Principe :
  1. validation croisée stratifiée (k folds) sur les 100 images labellisées : chaque fold est prédit
     par un probe entraîné sur les autres folds, exactement comme le probe final (train_classifier) ;
     on répète avec plusieurs découpages pour réduire la dépendance au découpage ;
  2. on choisit la température T qui maximise la vraisemblance des vrais labels sur ces logits OOF :
     p = softmax(logits / T) ;
  3. T est écrite dans le checkpoint d'inférence ("temperature"). Predictor l'applique au chargement
     en divisant les poids du linear probe par T, donc l'API et l'export ONNX en tiennent compte.

T ne change ni les prédictions ni l'ordre des confiances : seulement la valeur des probabilités.

Usage :
    python src/calibrate.py                                   # calibre ckpt/simclr_linear_probe.pt en place
    python src/calibrate.py --ckpt ckpt/simclr_linear_probe.pt --out ckpt/probe_calibre.pt
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from scipy.optimize import minimize_scalar
from sklearn.model_selection import StratifiedKFold

from models import build_encoder
from train_probe import labeled_features, train_classifier
from transforms import to_tensor


def oof_logits(x, y, device, n_folds, n_repeats, epochs, batch_size, seed):
    """Logits out-of-fold : n_repeats découpages x n_folds folds. Renvoie (logits, labels, ids d'image)."""
    logits, labels, ids = [], [], []
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed + r)
        for f, (tr, va) in enumerate(skf.split(x.numpy(), y.numpy())):
            torch.manual_seed(seed + 1000 * r + f)
            clf = train_classifier(x[tr], y[tr], device, epochs, batch_size)
            with torch.inference_mode():
                logits.append(clf(x[va].to(device)).cpu())
            labels.append(y[va])
            ids.append(torch.as_tensor(va))
    return torch.cat(logits), torch.cat(labels), torch.cat(ids)


def nll(logits, labels, T):
    return F.cross_entropy(logits / T, labels).item()


def fit_temperature(logits, labels):
    """T > 0 qui minimise la NLL (optimisation sur log T, bornée à T ∈ [0.05, 20])."""
    res = minimize_scalar(lambda lt: nll(logits, labels, float(np.exp(lt))),
                          bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))


def ece(logits, labels, T, n_bins=5):
    """Expected Calibration Error : écart moyen |confiance - accuracy| par tranche de confiance."""
    probs = torch.softmax(logits / T, dim=1)
    conf, pred = probs.max(1)
    correct = (pred == labels).float()
    edges = torch.linspace(0, 1, n_bins + 1)
    err = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            err += m.float().mean().item() * abs(conf[m].mean().item() - correct[m].mean().item())
    return err


def bootstrap_temperature(logits, labels, ids, n_boot, seed):
    """Intervalle à 95 % de T : on rééchantillonne les images (pas les prédictions, liées entre répétitions)."""
    rng = np.random.default_rng(seed)
    uniq = ids.unique().numpy()
    by_img = {i: (ids == i).nonzero().flatten() for i in uniq}
    temps = []
    for _ in range(n_boot):
        sel = torch.cat([by_img[i] for i in rng.choice(uniq, size=len(uniq), replace=True)])
        temps.append(fit_temperature(logits[sel], labels[sel]))
    return np.percentile(temps, [2.5, 97.5])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="ckpt/simclr_linear_probe.pt", help="checkpoint d'inférence (train_probe.py)")
    p.add_argument("--out", default=None, help="checkpoint de sortie (défaut : --ckpt, modifié en place)")
    p.add_argument("--data", default="data", help="dossier CIFAR-10 (téléchargé si absent)")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=5, help="nb de découpages de la validation croisée")
    p.add_argument("--epochs", type=int, default=20, help="comme train_probe.py")
    p.add_argument("--batch-size", type=int, default=5, help="comme train_probe.py")
    p.add_argument("--bootstrap", type=int, default=200, help="rééchantillonnages pour l'intervalle de T (0 = aucun)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    encoder = build_encoder()
    encoder.load_state_dict(ckpt["encoder_state_dict"])
    encoder.to(device).eval()

    train_set = torchvision.datasets.CIFAR10(args.data, train=True, download=True, transform=to_tensor())
    x, y = labeled_features(train_set, encoder, device, ckpt.get("n_labels", 100))
    print(f"images labellisées : {len(y)}  |  {args.repeats} × validation croisée {args.folds} folds")

    logits, labels, ids = oof_logits(x, y, device, args.folds, args.repeats,
                                     args.epochs, args.batch_size, args.seed)
    acc = (logits.argmax(1) == labels).float().mean().item()
    conf = torch.softmax(logits, 1).max(1).values.mean().item()
    T = fit_temperature(logits, labels)
    conf_T = torch.softmax(logits / T, 1).max(1).values.mean().item()

    print(f"\naccuracy OOF          : {acc:.1%}")
    print(f"{'':22s}  {'T = 1':>8s}  {f'T = {T:.2f}':>9s}")
    print(f"{'confiance moyenne':22s}  {conf:8.1%}  {conf_T:9.1%}")
    print(f"{'NLL':22s}  {nll(logits, labels, 1.0):8.3f}  {nll(logits, labels, T):9.3f}")
    print(f"{'ECE (5 tranches)':22s}  {ece(logits, labels, 1.0):8.3f}  {ece(logits, labels, T):9.3f}")
    print("(NLL et ECE mesurées sur les données qui ont servi à choisir T : optimistes après calibration)")
    if T > 1:
        print("T > 1 : le probe était trop confiant, les probabilités sont adoucies.")
    else:
        print("T < 1 : le probe n'était pas assez confiant, les probabilités sont accentuées.")

    calibration = {"method": "temperature_scaling_oof", "folds": args.folds, "repeats": args.repeats,
                   "oof_accuracy": acc, "nll_before": nll(logits, labels, 1.0),
                   "nll_after": nll(logits, labels, T)}
    if args.bootstrap:
        lo, hi = bootstrap_temperature(logits, labels, ids, args.bootstrap, args.seed)
        print(f"intervalle à 95 % de T (bootstrap sur les images) : [{lo:.2f}, {hi:.2f}]")
        calibration["temperature_ci95"] = [float(lo), float(hi)]

    ckpt["temperature"] = T
    ckpt["calibration"] = calibration
    out = args.out or args.ckpt
    torch.save(ckpt, out)
    print(f"\ntempérature écrite dans {out}")


if __name__ == "__main__":
    main()
