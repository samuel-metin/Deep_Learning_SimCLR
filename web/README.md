---
title: SimCLR CIFAR-10
emoji: 🖼️
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
---

Classifieur CIFAR-10 appris avec seulement 100 images labellisées : encodeur ResNet-18 pré-entraîné sans labels avec SimCLR, puis linear probe (75,4 % d'accuracy sur le test set).

Le modèle (ONNX) tourne entièrement dans le navigateur avec onnxruntime-web : aucune image n'est envoyée à un serveur.
