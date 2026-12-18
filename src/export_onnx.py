"""Exporte le modèle d'inférence (encodeur SimCLR + linear probe + softmax) en ONNX.

Le fichier .onnx tourne sans PyTorch : onnxruntime en Python, onnxruntime-web dans le navigateur
(voir web/index.html). Le script vérifie ensuite que l'export donne les mêmes prédictions que torch
sur le test set CIFAR-10, et écrit des images d'exemple pour la page web.

Usage :
    python src/export_onnx.py                       # ckpt/simclr_linear_probe.pt -> web/simclr_cifar10.onnx
    python src/export_onnx.py --no-verify           # sans la vérification sur le test set

Prérequis : pip install onnx onnxscript onnxruntime
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

from predict import Predictor


def export(predictor, out_path):
    # Softmax inclus dans le graphe : la sortie "probs" est directement une distribution.
    model = torch.nn.Sequential(predictor.model, torch.nn.Softmax(dim=1)).cpu().eval()
    size = predictor.input_size
    dummy = torch.rand(1, 3, size, size)  # seule la forme compte : batch × RGB × H × W, valeurs dans [0, 1]
    torch.onnx.export(
        model, (dummy,), out_path,
        input_names=["image"], output_names=["probs"],
        dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=1024)},),  # taille de batch libre
        external_data=False,  # un seul fichier, plus simple à servir sur le web
        verbose=False,
    )
    return model


def verify(model, onnx_path, data_dir):
    import onnxruntime as ort
    import torchvision
    from transforms import to_tensor

    test = torchvision.datasets.CIFAR10(data_dir, train=False, download=True, transform=to_tensor())
    x = torch.stack([img for img, _ in test])
    y = np.array(test.targets)

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    onnx_probs = np.concatenate([sess.run(None, {"image": b.numpy()})[0] for b in x.split(500)])
    with torch.inference_mode():
        torch_probs = torch.cat([model(b) for b in x.split(500)]).numpy()

    diff = np.abs(onnx_probs - torch_probs).max()
    agree = (onnx_probs.argmax(1) == torch_probs.argmax(1)).mean()
    acc = (onnx_probs.argmax(1) == y).mean()
    print(f"écart max ONNX/torch : {diff:.2e}")
    print(f"prédictions identiques : {agree:.2%}")
    print(f"accuracy test (ONNX) : {acc:.2%}")
    if diff > 1e-3 or agree < 0.999:
        raise SystemExit("l'export ONNX ne reproduit pas le modèle torch")


def write_samples(out_dir, classes, data_dir):
    """Une image du test set par classe, pour tester la page sans avoir d'image sous la main."""
    import torchvision

    test = torchvision.datasets.CIFAR10(data_dir, train=False, download=True)
    os.makedirs(out_dir, exist_ok=True)
    done = set()
    for img, label in test:
        if label not in done:
            img.save(os.path.join(out_dir, f"{classes[label]}.png"))
            done.add(label)
        if len(done) == len(classes):
            break
    return [f"{c}.png" for c in classes]


def main():
    # Les logs de torch.onnx contiennent des emojis : la console Windows (cp1252) plante sinon.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="ckpt/simclr_linear_probe.pt")
    p.add_argument("--out", default="web/simclr_cifar10.onnx")
    p.add_argument("--data", default="data", help="dossier CIFAR-10 (vérification et exemples)")
    p.add_argument("--no-verify", action="store_true")
    p.add_argument("--no-samples", action="store_true")
    args = p.parse_args()

    out_dir = os.path.dirname(args.out) or "."
    os.makedirs(out_dir, exist_ok=True)

    predictor = Predictor(args.ckpt, device="cpu")
    model = export(predictor, args.out)
    print(f"modèle exporté : {args.out} ({os.path.getsize(args.out) / 2**20:.1f} Mo)")

    # ONNX ne garde pas les noms de classes : on les écrit à côté, avec ce que la page web doit savoir.
    meta = {
        "classes": predictor.classes,
        "input_size": predictor.input_size,
        "normalization": None,  # pixels / 255, sans mean/std (comme à l'entraînement)
        "min_confidence": 0.3,
        "temperature": predictor.temperature,  # déjà intégrée aux poids du .onnx (src/calibrate.py)
        "test_accuracy": predictor.meta.get("test_accuracy"),
        "n_labels": predictor.meta.get("n_labels"),
        "samples": [] if args.no_samples
        else write_samples(os.path.join(out_dir, "samples"), predictor.classes, args.data),
    }
    meta_path = os.path.splitext(args.out)[0] + ".json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"métadonnées : {meta_path}")

    if not args.no_verify:
        verify(model, args.out, args.data)


if __name__ == "__main__":
    main()
