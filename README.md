# Total Perspective Vortex

Une interface cerveau-machine qui devine, à partir d'un enregistrement EEG, quel mouvement une personne fait ou imagine : poing gauche ou poing droit, deux poings ou deux pieds.

Projet de l'école 42, écrit en Python avec [MNE](https://mne.tools) et [scikit-learn](https://scikit-learn.org). Le cœur du sujet est l'algorithme de réduction de dimension **CSP** (Common Spatial Patterns), codé à la main et branché dans une pipeline scikit-learn.

**Résultat : 66,5 % de précision moyenne** sur les 109 sujets et les 6 expériences, sur des essais jamais vus à l'entraînement. Le sujet demande 60 %, et le hasard donne 50 %.

## Sommaire

- [Démarrage rapide](#démarrage-rapide)
- [Comment ça marche](#comment-ça-marche)
- [Les données](#les-données)
- [Commandes](#commandes)
- [Résultats](#résultats)
- [Structure du dépôt](#structure-du-dépôt)

## Démarrage rapide

Il faut Python 3.12 et [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run python mybci.py 1 14 train
uv run python mybci.py 1 14 predict
```

Les enregistrements nécessaires sont téléchargés automatiquement dans `data/` au premier lancement (environ 8 Mo pour une expérience d'un sujet).

## Comment ça marche

### Le signal exploité

Au repos, le cortex moteur oscille entre 8 et 30 Hz (rythmes mu et bêta). Quand on bouge une main, ou qu'on imagine la bouger, cette oscillation s'effondre du côté **opposé** du cerveau. Reconnaître le mouvement revient donc à mesurer où la puissance du signal chute.

### La chaîne de traitement

```mermaid
flowchart TD
    A["Fichiers EDF<br/>3 runs par expérience"] --> B["Filtre passe-bande<br/>7 à 30 Hz"]
    B --> C["Découpage en essais<br/>0,5 à 2,5 s après chaque marqueur T1 ou T2"]
    C --> D["CSP<br/>4 filtres spatiaux appris"]
    D --> E["LDA<br/>classifieur linéaire"]
    E --> F["Prédiction<br/>T1 ou T2"]

    subgraph MNE["Préparation avec MNE, rien n'est appris"]
        A
        B
        C
    end
    subgraph SK["Pipeline scikit-learn, apprise par sujet"]
        D
        E
    end
```

### La réduction de dimension

Un essai dure 2 secondes, mesurées 160 fois par seconde sur 64 électrodes. Le CSP le ramène à 4 nombres.

```mermaid
flowchart LR
    X["Un essai<br/>64 électrodes x 321 mesures<br/>20 544 valeurs"] -->|"4 sommes pondérées<br/>d'électrodes"| Z["4 signaux virtuels<br/>4 x 321"]
    Z -->|"log de la variance<br/>de chaque signal"| V["4 nombres"]
    V -->|"score = somme pondérée"| Y["T1 ou T2"]
```

- **Les filtres spatiaux.** Chaque filtre est une liste de 64 poids, un par électrode. Le CSP les calcule pour que le signal obtenu soit le plus fort possible pour une classe et le plus faible possible pour l'autre.
- **La variance.** Sur un signal filtré, la variance mesure la puissance de l'oscillation. C'est elle qui change selon le mouvement.
- **Un calcul direct.** Les poids ne sont pas ajustés par itérations : ils sortent d'un problème aux valeurs propres généralisé, `C1 w = λ (C1 + C2) w`, où `C1` et `C2` sont les covariances moyennes des deux classes.

L'implémentation est la classe `CSP` de [`mybci.py`](mybci.py), un transformeur scikit-learn (`BaseEstimator` + `TransformerMixin`).

### L'évaluation

```mermaid
flowchart TD
    A["Environ 45 essais<br/>un sujet, une expérience"] --> B["Entraînement<br/>80 %"]
    A --> C["Test<br/>20 %"]
    B --> D["cross_val_score<br/>10 tirages 80 / 20"]
    B --> E["Entraînement final<br/>modèle enregistré"]
    E --> F["predict<br/>essai par essai"]
    C --> F
```

- **Le découpage est tiré au hasard à chaque `train`**, et les essais de test sont enregistrés avec le modèle : `predict` ne rejoue que des essais que le modèle n'a jamais appris.
- **La validation croisée porte sur toute la pipeline** : le CSP est réentraîné à chaque tirage, donc il ne voit jamais les essais sur lesquels il est noté.
- **Un modèle par sujet et par expérience**, parce que les signaux varient beaucoup d'une personne à l'autre.

## Les données

Le projet utilise le jeu [EEG Motor Movement/Imagery](https://physionet.org/content/eegmmidb/1.0.0/) de PhysioNet : 109 sujets, 64 électrodes, 160 Hz, 14 enregistrements (runs) par sujet. Dans chaque run de tâche, les marqueurs `T1` et `T2` indiquent le début d'un essai.

| Runs | Tâche | T1 | T2 |
|---|---|---|---|
| 1, 2 | Repos, yeux ouverts puis fermés | | |
| 3, 7, 11 | Un poing, mouvement réel | poing gauche | poing droit |
| 4, 8, 12 | Un poing, mouvement imaginé | poing gauche | poing droit |
| 5, 9, 13 | Poings ou pieds, mouvement réel | deux poings | deux pieds |
| 6, 10, 14 | Poings ou pieds, mouvement imaginé | deux poings | deux pieds |

Les runs sont regroupés en six expériences :

| Expérience | Runs | Question |
|---|---|---|
| 0 | 3, 7, 11 | Poing gauche ou droit, réel |
| 1 | 4, 8, 12 | Poing gauche ou droit, imaginé |
| 2 | 5, 9, 13 | Poings ou pieds, réel |
| 3 | 6, 10, 14 | Poings ou pieds, imaginé |
| 4 | 3, 4, 7, 8, 11, 12 | Gauche ou droit, réel et imaginé |
| 5 | 5, 6, 9, 10, 13, 14 | Poings ou pieds, réel et imaginé |

> [!NOTE]
> Les données ne sont pas dans le dépôt. Elles sont téléchargées à la demande dans `data/`, qui est ignoré par git. Le jeu complet pèse environ 3,8 Go.

## Commandes

### Entraîner

```sh
uv run python mybci.py <sujet> <run> train
```

`<sujet>` va de 1 à 109 et `<run>` de 3 à 14. Le programme charge toute l'expérience qui contient ce run : `4 14` entraîne sur les runs 6, 10 et 14 du sujet 4.

```
[0.875 0.5   0.75  0.625 0.75  0.75  0.875 0.625 0.375 1.   ]
cross_val_score: 0.7125
modèle enregistré : models/S004_exp3.pkl
```

Sans numéro de run, la commande entraîne les six expériences du sujet, y compris les expériences 4 et 5 qui mélangent réel et imaginé :

```sh
uv run python mybci.py <sujet> train
```

### Prédire

```sh
uv run python mybci.py <sujet> <run> predict
```

Rejoue les essais de test un par un, comme un flux, et affiche le temps de chaque prédiction. Le sujet impose moins de 2 secondes par essai ; il en faut moins de 2 millisecondes.

```
epoch nb: [prediction] [truth] equal?
epoch 00: [2] [2] True  (0.9 ms)
epoch 01: [1] [1] True  (0.3 ms)
...
Accuracy: 0.8889
```

Sans numéro de run, `uv run python mybci.py <sujet> predict` rejoue les essais de test des six expériences du sujet.

### Évaluer tous les sujets

```sh
uv run python mybci.py                  # 6 expériences x 109 sujets
uv run python mybci.py --subjects 10    # limité aux 10 premiers sujets
```

> [!WARNING]
> Sans `--subjects`, le premier lancement télécharge les 3,8 Go du jeu complet et prend plusieurs dizaines de minutes.

L'option `--data <dossier>` change l'emplacement des données pour toutes les commandes.

### Explorer les signaux

```sh
uv run python src/main.py [dossier]
```

Ouvre une fenêtre Tkinter avec quatre vues par enregistrement : densité spectrale de puissance, signal brut, signal filtré 7–30 Hz avec les marqueurs T1/T2, et puissance par bande de fréquences. Sans argument, le viewer lit `data/MNE-eegbci-data/files/eegmmidb/1.0.0`, qui est rempli par `mybci.py`.

### Vérifier

```sh
uv run python test_mybci.py
```

Contrôle sur le sujet 1 que les noms d'électrodes sont corrects (l'alpha occipital augmente les yeux fermés) et que le CSP maison donne un score du même ordre que celui de MNE.

## Résultats

Précision moyenne sur les essais de test, pour les 109 sujets :

| Expérience | Précision |
|---|---|
| 0 : poing gauche ou droit, réel | 57,9 % |
| 1 : poing gauche ou droit, imaginé | 60,6 % |
| 2 : poings ou pieds, réel | 77,0 % |
| 3 : poings ou pieds, imaginé | 69,4 % |
| 4 : gauche ou droit, réel et imaginé | 61,5 % |
| 5 : poings ou pieds, réel et imaginé | 72,4 % |
| **Moyenne** | **66,5 %** |

Comme le découpage est aléatoire, ces chiffres varient légèrement d'un lancement à l'autre. Distinguer les poings des pieds est plus facile que distinguer la gauche de la droite : les zones du cortex concernées sont plus éloignées.

Réglages retenus : bande 7–30 Hz, fenêtre de 0,5 à 2,5 s après le marqueur, 4 composantes CSP.

## Structure du dépôt

| Fichier | Rôle |
|---|---|
| [`mybci.py`](mybci.py) | Chargement des essais, classe `CSP`, entraînement, prédiction, évaluation globale |
| [`src/main.py`](src/main.py) | Viewer Tkinter pour explorer les enregistrements |
| [`test_mybci.py`](test_mybci.py) | Vérifications sur le sujet 1 |
| `data/` | Enregistrements téléchargés (ignoré par git) |
| `models/` | Modèles entraînés (ignorés par git) |
