# SimCLR sur CIFAR-10 avec 100 labels

Classification d'images CIFAR-10 quand on n'a que **100 images labellisées** (10 par classe). Un encodeur est d'abord pré-entraîné sans labels avec **SimCLR** (Chen et al., 2020, *A Simple Framework for Contrastive Learning of Visual Representations*) sur 39 900 images non labellisées. On entraîne ensuite un classifieur linéaire sur ses représentations.

Cette expérience a d'abord été menée sur **MNIST** (projet académique, en groupe), mais le jeu de données s'est révélé trop facile : même sans pré-entraînement, un petit CNN dépasse 85 % avec 100 labels, ce qui laisse peu de place pour mesurer l'apport de SimCLR. J'ai donc refait l'expérience sur **CIFAR-10**, un jeu de données nettement plus difficile, ce qui a demandé un modèle plus grand (ResNet-18), des data augmentations plus adaptées et un pré-entraînement plus long.

L'expérience CIFAR-10 est dans le notebook [notebooks/classif-simclr.ipynb](notebooks/classif-simclr.ipynb), exécuté sur Kaggle (GPU).

## Essayer le modèle

**Démo en ligne : [huggingface.co/spaces/samuel-metin/simclr-cifar10](https://huggingface.co/spaces/samuel-metin/simclr-cifar10)**

Rien à installer : on dépose une image et le modèle tourne directement dans le navigateur (ONNX Runtime Web). L'image n'est envoyée à aucun serveur.

Le modèle ne connaît que les 10 classes CIFAR-10 (avion, automobile, oiseau, chat, cerf, chien, grenouille, cheval, bateau, camion) et travaille en 32×32 : les photos d'un objet centré qui remplit l'image marchent le mieux. Sous 30 % de confiance, la démo signale que l'image ne correspond peut-être à aucune classe.

Pour exécuter le code (inférence, API, réentraînement), voir [Utiliser le code](#utiliser-le-code).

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

![Linear probe](results/__results___24_1.png)

La matrice de confusion à N = 100 montre que les véhicules (truck, ship, automobile) sont les classes les mieux reconnues. Les confusions principales sont cat ↔ dog et bird ↔ deer.

![Matrice de confusion du linear probe](results/__results___25_0.png)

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

![Loss SimCLR](results/__results___20_2.png)

## Première expérience : MNIST

La première version du projet portait sur MNIST, avec le même protocole : 100 images labellisées, 49 900 images non labellisées pour le pré-entraînement SimCLR, puis un classifieur linéaire sur l'encodeur gelé. L'encodeur était un petit CNN (4 couches de convolution) et le pré-entraînement durait 20 epochs. Tout est dans le notebook [notebooks/classif_100lab_MNIST.ipynb](notebooks/classif_100lab_MNIST.ipynb).


Courbes d'accuracy sur MNIST en fonction du nombre de labels N, d'abord pour la baseline, puis pour le linear probe SimCLR :

![MNIST - baseline](previous_results/mnist_baseline.png)

![MNIST - linear probe](previous_results/mnist_linear_probe.png)


| Méthode (100 labels, MNIST) | Accuracy test (moyenne de 5 runs) |
|---|---|
| Baseline CNN de zéro | ~86 % |
| SimCLR + fine-tuning complet | ~90 % |
| **SimCLR + linear probe** | **~90 %** |

SimCLR apporte un gain, surtout avec très peu de labels (~82 % contre ~58 % pour la baseline avec 20 labels). Mais à 100 labels, la baseline est déjà proche du plafond, d'où le passage à CIFAR-10.

### MNIST vs CIFAR-10

| Jeu de données (100 labels) | Baseline | SimCLR + linear probe | Gain |
|---|---|---|---|
| MNIST | ~86 % | ~90 % | ~+4 points |
| CIFAR-10 | ~21 % | **~75 %** | **~+54 points** |

## Utiliser le code

### Organisation

| Chemin | Contenu |
|---|---|
| `notebooks/` | les expériences (CIFAR-10 sur Kaggle, MNIST) |
| `src/models.py` | ResNet-18 adapté au 32×32, modèle SimCLR, classifieur linéaire |
| `src/transforms.py` | augmentations SimCLR et prétraitement d'inférence |
| `src/data.py` | découpage CIFAR-10 identique au notebook |
| `src/pretrain_simclr.py` | pré-entraînement SimCLR sans labels |
| `src/train_probe.py` | linear probe, produit le checkpoint d'inférence |
| `src/calibrate.py` | temperature scaling du linear probe (validation croisée sur les 100 labels) |
| `src/predict.py` | inférence en ligne de commande (classe `Predictor`) |
| `src/api.py`, `Dockerfile` | API HTTP (FastAPI) |
| `src/export_onnx.py`, `web/` | export ONNX et démo navigateur (le Space Hugging Face) |

### Installation

```bash
pip install -r requirements.txt   # pour le GPU, voir la commande en tête du fichier
```

Les checkpoints ne sont pas dans le dépôt git, ils sont sur Hugging Face ([samuel-metin/simclr-cifar10-model](https://huggingface.co/samuel-metin/simclr-cifar10-model)) :

```bash
hf download samuel-metin/simclr-cifar10-model --include "*.pt" --local-dir ckpt
```

- `ckpt/simclr_20261207_1334_ep200.pt` : encodeur + projecteur SimCLR après 200 epochs ;
- `ckpt/simclr_linear_probe.pt` : encodeur + classifieur linéaire, utilisé pour l'inférence.

### Prédire en ligne de commande

```bash
python src/predict.py --image photo.jpg --topk 3
```

### Lancer l'API

Avec Docker :

```bash
docker build -t simclr-api .
docker run --rm -p 8000:8000 simclr-api
```

Ou sans Docker :

```bash
uvicorn api:app --app-dir src --port 8000
```

La documentation interactive est sur http://localhost:8000/docs. Avec curl (`curl.exe` sous PowerShell) :

```bash
curl -F "file=@photo.jpg" "http://localhost:8000/predict?topk=3"
```

La réponse donne la classe prédite, sa probabilité, les k classes les plus probables et un champ `uncertain` (confiance sous 30 %).

### Démo web en local

```bash
python src/export_onnx.py              # ckpt/simclr_linear_probe.pt -> web/simclr_cifar10.onnx (+ vérification sur le test set)
python -m http.server 8000 -d web
```

Puis ouvrir http://localhost:8000/?local (`?local` charge le `.onnx` local au lieu de celui hébergé sur Hugging Face).

### Réentraîner

```bash
python src/pretrain_simclr.py --epochs 200                                   # long : plusieurs heures sur GPU
python src/train_probe.py --simclr-ckpt ckpt/simclr_pretrain.pt              # quelques secondes
python src/calibrate.py                                                      # température des probabilités, ~15 s
```

CIFAR-10 est téléchargé automatiquement dans `data/`. Le notebook utilise aussi `matplotlib` (et en option `visualtorch` et `torchinfo` pour visualiser l'architecture).
