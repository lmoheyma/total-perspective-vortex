# Total Perspective Vortex

Implementation of dimensionality reduction algorithm (CSP)

## Usage

```sh
uv sync
uv run python src/main.py [dossier]      # viewer (défaut : data/MNE-eegbci-data/files/eegmmidb/1.0.0)
uv run python mybci.py 4 14 train        # sujet 4, expérience contenant le run 14
uv run python mybci.py 4 14 predict      # prédiction essai par essai sur le jeu de test
uv run python mybci.py                   # 6 expériences x 109 sujets (télécharge ~3 Go)
uv run python mybci.py --subjects 10     # idem sur les 10 premiers sujets
uv run python test_mybci.py              # vérifications sur S001
```

Les données PhysioNet EEGMMIDB sont téléchargées à la demande dans `data/`.
