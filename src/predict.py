"""Inférence : classe une ou plusieurs images avec l'encodeur SimCLR + linear probe.

Une image non carrée n'est pas déformée : on en découpe 3 carrés (côté = petit côté) répartis le long
du grand côté, chacun réduit en 32x32, et on garde la prédiction du carré où le modèle est le plus
confiant. Image carrée : un seul carré, l'image entière.

Usage :
    python src/predict.py --ckpt ckpt/simclr_linear_probe.pt --image photo.jpg [autre.png ...] --topk 3
"""
import argparse

import torch
from PIL import Image

from models import SimCLRClassifier
from transforms import INPUT_SIZE, eval_crops


class Predictor:
    def __init__(self, ckpt_path, device=None, n_crops=3):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.classes = ckpt["classes"]
        self.input_size = ckpt.get("input_size", INPUT_SIZE)
        self.n_crops = n_crops
        # Infos du checkpoint hors poids (accuracy test, nb de labels, date...).
        self.meta = {k: v for k, v in ckpt.items() if not k.endswith("_state_dict")}

        self.model = SimCLRClassifier(num_classes=len(self.classes))
        self.model.encoder.load_state_dict(ckpt["encoder_state_dict"])
        self.model.classifier.load_state_dict(ckpt["classifier_state_dict"])
        # Temperature scaling (src/calibrate.py) : logits / T = (W/T) h + b/T. On l'intègre aux poids
        # du linear probe, donc tout ce qui utilise self.model (API, export ONNX) est calibré.
        self.temperature = ckpt.get("temperature", 1.0)
        with torch.no_grad():
            self.model.classifier.fc.weight.div_(self.temperature)
            self.model.classifier.fc.bias.div_(self.temperature)
        self.model.to(self.device).eval()  # eval indispensable : BatchNorm du ResNet

    @torch.inference_mode()
    def classify_batch(self, images, topk=3):
        """images : liste de PIL.Image.

        Renvoie, par image, un dict : "topk" (liste de (classe, proba)) et "box" (left, top, right, bottom),
        le carré retenu dans l'image d'origine.
        """
        crops, boxes, owners = [], [], []
        for i, img in enumerate(images):
            c, b = eval_crops(img, self.input_size, self.n_crops)
            crops += c
            boxes += b
            owners += [i] * len(c)

        # Tous les carrés de toutes les images passent dans un seul batch.
        probas = torch.softmax(self.model(torch.stack(crops).to(self.device)), dim=1).cpu()
        owners = torch.tensor(owners)
        k = min(topk, len(self.classes))

        results = []
        for i in range(len(images)):
            idx = (owners == i).nonzero().flatten()
            best = idx[probas[idx].max(dim=1).values.argmax()]  # carré le plus confiant
            top_p, top_i = probas[best].topk(k)
            results.append({
                "topk": [(self.classes[c], p) for p, c in zip(top_p.tolist(), top_i.tolist())],
                "box": boxes[best],
            })
        return results

    def predict_batch(self, images, topk=3):
        """Renvoie, par image, une liste de (classe, proba)."""
        return [r["topk"] for r in self.classify_batch(images, topk)]

    def predict(self, image, topk=3):
        return self.predict_batch([image], topk)[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="ckpt/simclr_linear_probe.pt")
    p.add_argument("--image", nargs="+", required=True)
    p.add_argument("--topk", type=int, default=3)
    p.add_argument("--crops", type=int, default=3, help="nb de carrés pour une image non carrée (1 = centre)")
    args = p.parse_args()

    predictor = Predictor(args.ckpt, n_crops=args.crops)
    images = [Image.open(path) for path in args.image]
    for path, img, res in zip(args.image, images, predictor.classify_batch(images, args.topk)):
        print(f"{path}  ({img.width}x{img.height}, carré retenu {res['box']})")
        for name, proba in res["topk"]:
            print(f"  {name:>12s} : {proba:.1%}")


if __name__ == "__main__":
    main()
