"""Inférence : classe une ou plusieurs images avec l'encodeur SimCLR + linear probe.

Usage :
    python src/predict.py --ckpt ckpt/simclr_linear_probe.pt --image photo.jpg [autre.png ...] --topk 3
"""
import argparse

import torch
from PIL import Image

from models import SimCLRClassifier
from transforms import INPUT_SIZE, eval_transform


class Predictor:
    def __init__(self, ckpt_path, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.classes = ckpt["classes"]
        self.input_size = size = ckpt.get("input_size", INPUT_SIZE)
        # Infos du checkpoint hors poids (accuracy test, nb de labels, date...).
        self.meta = {k: v for k, v in ckpt.items() if not k.endswith("_state_dict")}

        self.model = SimCLRClassifier(num_classes=len(self.classes))
        self.model.encoder.load_state_dict(ckpt["encoder_state_dict"])
        self.model.classifier.load_state_dict(ckpt["classifier_state_dict"])
        self.model.to(self.device).eval()  # eval indispensable : BatchNorm du ResNet

        # Même prétraitement qu'à l'entraînement : resize, ToTensor, pas de normalisation.
        self.transform = eval_transform(size)

    @torch.inference_mode()
    def predict_batch(self, images, topk=3):
        """images : liste de PIL.Image. Renvoie, par image, une liste de (classe, proba)."""
        x = torch.stack([self.transform(img) for img in images]).to(self.device)
        probas = torch.softmax(self.model(x), dim=1).cpu()
        k = min(topk, len(self.classes))
        top_p, top_i = probas.topk(k, dim=1)
        return [[(self.classes[i], p) for p, i in zip(ps.tolist(), is_.tolist())]
                for ps, is_ in zip(top_p, top_i)]

    def predict(self, image, topk=3):
        return self.predict_batch([image], topk)[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="ckpt/simclr_linear_probe.pt")
    p.add_argument("--image", nargs="+", required=True)
    p.add_argument("--topk", type=int, default=3)
    args = p.parse_args()

    predictor = Predictor(args.ckpt)
    images = [Image.open(path) for path in args.image]
    for path, preds in zip(args.image, predictor.predict_batch(images, args.topk)):
        print(path)
        for name, proba in preds:
            print(f"  {name:>12s} : {proba:.1%}")


if __name__ == "__main__":
    main()
