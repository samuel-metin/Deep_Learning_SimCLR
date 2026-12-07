# SimCLR sur CIFAR-10 avec 100 labels

Classification d'images CIFAR-10 quand on n'a que **100 images labellisées** (10 par classe). Un encodeur est d'abord pré-entraîné sans labels avec **SimCLR** (Chen et al., 2020, *A Simple Framework for Contrastive Learning of Visual Representations*) sur 39 900 images non labellisées. On entraîne ensuite un classifieur linéaire sur ses représentations.

Tout est dans le notebook [classif-simclr.ipynb](classif-simclr.ipynb), exécuté sur Kaggle (GPU).

## Ce que fait le notebook

1. **Données** : le train CIFAR-10 (50k) est découpé en 40k train / 10k validation. Le train est ensuite séparé en 39 900 images **sans labels** et 100 images **avec labels** (stratifié). Toutes les accuracies sont mesurées sur le test set CIFAR-10 (10k).
2. **Encodeur** : un ResNet-18 adapté au 32×32 (première conv 3×3 stride 1, pas de max-pool), sans poids ImageNet. Il sort un vecteur de 512 dimensions.
3. **Baseline** : le même ResNet-18 entraîné de zéro, en supervisé, sur N ∈ {10, …, 100} images labellisées.
4. **Pré-entraînement SimCLR** :
   - deux vues augmentées par image (crop aléatoire, flip, color jitter, niveaux de gris, random erasing) ;
   - un projecteur MLP 512 → 512 → 128 ;
   - la loss NT-Xent (température 0,5), batch de 512, Adam, **200 epochs** sur les 39 900 images non labellisées.
5. **Évaluation** : un classifieur linéaire 512 → 10 est entraîné sur l'encodeur pré-entraîné avec N ∈ {10, …, 100} labels (équilibrés par classe), sur 3 runs :
   - **linear probe** : l'encodeur est gelé, seul le classifieur apprend (c'est le protocole retenu) ;
   - fine-tuning complet : l'encodeur est dégelé.
6. **Test sur une image perso** : prédiction du linear probe sur une photo quelconque redimensionnée en 32×32.

## Résultats

Les figures sont dans [results/](results/).

### Résultat final : linear probe (encodeur gelé)

| Labels utilisés | 10 | 20 | 50 | 100 |
|---|---|---|---|---|
| Accuracy test (moyenne de 3 runs) | ~50 % | ~67 % | ~70 % | **~75 %** |

Avec 100 labels, le linear probe atteint **75,1 %** d'accuracy sur le test set, avec une variance très faible entre les runs.

![Linear probe](results/__results___files/__results___24_1.png)

La matrice de confusion à N = 100 montre que les véhicules (truck, ship, automobile) sont les classes les mieux reconnues. Les confusions principales sont cat ↔ dog et bird ↔ deer.

![Matrice de confusion du linear probe](results/__results___files/__results___25_0.png)

### Comparaison

| Méthode (100 labels) | Accuracy test |
|---|---|
| Baseline ResNet-18 de zéro | ~21 % |
| SimCLR + fine-tuning complet | ~37 % |
| **SimCLR + linear probe** | **~75 %** |

- **Baseline** : sans pré-entraînement, le ResNet-18 plafonne vers 20 % avec 100 images, et les runs varient beaucoup.
- **Fine-tuning complet** : avec si peu de labels, dégeler l'encodeur dégrade les représentations apprises par SimCLR (entre 35 et 43 % selon N). Le linear probe fait beaucoup mieux.

### Pré-entraînement SimCLR

La loss NT-Xent descend de ~6,4 à ~5,26 en 200 epochs. Les courbes train et validation restent superposées, donc il n'y a pas de sur-apprentissage.

![Loss SimCLR](results/__results___files/__results___20_2.png)

## Dépendances

`torch`, `torchvision`, `scikit-learn`, `matplotlib`, `numpy`, `tqdm`, `Pillow` (et en option `visualtorch` et `torchinfo` pour visualiser l'architecture).
