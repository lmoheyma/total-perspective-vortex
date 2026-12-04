"""Total Perspective Vortex : CSP + LDA sur le dataset PhysioNet EEGMMIDB.

    python mybci.py 4 14 train      # sujet 4, expérience contenant le run 14
    python mybci.py 4 14 predict    # rejoue les essais de test un par un
    python mybci.py 4 train         # les 6 expériences du sujet 4
    python mybci.py 4 predict       # idem en prédiction
    python mybci.py                 # 6 expériences x 109 sujets
    python mybci.py --subjects 10   # idem, limité aux 10 premiers sujets
"""
import argparse
import pickle
import time
from pathlib import Path

import mne
import numpy as np
from mne.datasets import eegbci
from scipy.linalg import eigh
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import (ShuffleSplit, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline

EXPERIMENTS = [
    [3, 7, 11],               # 0 : poing gauche / droit, réel
    [4, 8, 12],               # 1 : poing gauche / droit, imaginé
    [5, 9, 13],               # 2 : deux poings / deux pieds, réel
    [6, 10, 14],              # 3 : deux poings / deux pieds, imaginé
    [3, 4, 7, 8, 11, 12],     # 4 : gauche / droit, réel + imaginé
    [5, 6, 9, 10, 13, 14],    # 5 : poings / pieds, réel + imaginé
]
BAND = (7.0, 30.0)     # mu + bêta
# secondes après le signal visuel (réglé par CV sur 6 sujets)
WINDOW = (0.5, 2.5)


class CSP(BaseEstimator, TransformerMixin):
    """CSP binaire : (essais, canaux, temps) -> log-variances."""

    def __init__(self, n_components=4):
        self.n_components = n_components

    @staticmethod
    def _cov(trial):
        c = trial @ trial.T
        return c / np.trace(c)

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("CSP binaire : exactement 2 classes attendues")
        c1, c2 = (np.mean([self._cov(t) for t in X[y == k]], axis=0)
                  for k in self.classes_)
        # C1 w = λ (C1 + C2) w ; λ proche de 1 ou de 0 = filtre discriminant
        eigvals, eigvecs = eigh(c1, c1 + c2)
        order = np.argsort(np.abs(eigvals - 0.5))[::-1]
        self.filters_ = eigvecs[:, order[:self.n_components]].T
        return self

    def transform(self, X):
        Z = np.einsum("kc,nct->nkt", self.filters_, X)
        return np.log(Z.var(axis=2))


def make_pipeline():
    return Pipeline([("csp", CSP()), ("lda", LinearDiscriminantAnalysis())])


def load_epochs(subject, runs, data_dir="data"):
    """Renvoie X (essais, canaux, temps) et y (1 = T1, 2 = T2).

    Télécharge les fichiers manquants.
    """
    files = eegbci.load_data(subject, runs, path=data_dir, update_path=False,
                             verbose="error")
    raw = mne.concatenate_raws(
        [mne.io.read_raw_edf(f, preload=True, verbose="error") for f in files])
    eegbci.standardize(raw)
    # filtrer le signal continu, avant le découpage (pas d'effets de bord)
    raw.filter(*BAND, fir_design="firwin", skip_by_annotation="edge",
               verbose="error")
    event_id = {"T1": 1, "T2": 2}
    events, _ = mne.events_from_annotations(raw, event_id=event_id,
                                            verbose="error")
    epochs = mne.Epochs(raw, events, event_id, tmin=WINDOW[0], tmax=WINDOW[1],
                        picks="eeg", baseline=None, preload=True,
                        verbose="error")
    return epochs.get_data(copy=False), epochs.events[:, -1]


def split_indices(y):
    """Découpage train / test tiré au hasard à chaque appel."""
    return train_test_split(np.arange(len(y)), test_size=0.2, stratify=y)


def experiment_of(run):
    for i, runs in enumerate(EXPERIMENTS[:4]):
        if run in runs:
            return i
    raise SystemExit(f"run {run} : attendu entre 3 et 14")


def model_path(subject, exp):
    return Path("models") / f"S{subject:03d}_exp{exp}.pkl"


def train(subject, exp, data_dir):
    X, y = load_epochs(subject, EXPERIMENTS[exp], data_dir)
    train_idx, test_idx = split_indices(y)
    X_train, y_train = X[train_idx], y[train_idx]
    clf = make_pipeline()
    cv = ShuffleSplit(n_splits=10, test_size=0.2)
    scores = cross_val_score(clf, X_train, y_train, cv=cv)
    print(scores.round(4))
    print(f"cross_val_score: {scores.mean():.4f}")
    clf.fit(X_train, y_train)
    path = model_path(subject, exp)
    path.parent.mkdir(exist_ok=True)
    # les essais de test sont enregistrés avec le modèle : predict ne les a
    # jamais appris
    path.write_bytes(pickle.dumps({"clf": clf, "test_idx": test_idx}))
    print(f"modèle enregistré : {path}")


def predict(subject, exp, data_dir):
    path = model_path(subject, exp)
    if not path.exists():
        raise SystemExit(f"{path} introuvable : lance d'abord train")
    saved = pickle.loads(path.read_bytes())
    clf, test_idx = saved["clf"], saved["test_idx"]
    X, y = load_epochs(subject, EXPERIMENTS[exp], data_dir)
    X_test, y_test = X[test_idx], y[test_idx]
    correct = 0
    print("epoch nb: [prediction] [truth] equal?")
    for i, (epoch, truth) in enumerate(zip(X_test, y_test)):
        t0 = time.perf_counter()
        pred = clf.predict(epoch[np.newaxis])[0]
        dt = time.perf_counter() - t0
        correct += pred == truth
        print(f"epoch {i:02d}: [{pred}] [{truth}] {pred == truth}"
              f"  ({dt * 1000:.1f} ms)")
    print(f"Accuracy: {correct / len(y_test):.4f}")


def evaluate_all(n_subjects, data_dir):
    means = []
    for exp, runs in enumerate(EXPERIMENTS):
        accs = []
        for subject in range(1, n_subjects + 1):
            try:
                X, y = load_epochs(subject, runs, data_dir)
                train_idx, test_idx = split_indices(y)
                acc = make_pipeline().fit(X[train_idx], y[train_idx]).score(
                    X[test_idx], y[test_idx])
            # un sujet défectueux n'arrête pas les autres
            except Exception as e:
                print(f"experiment {exp}: subject {subject:03d}: ignoré ({e})")
                continue
            accs.append(acc)
            print(f"experiment {exp}: subject {subject:03d}: "
                  f"accuracy = {acc:.4f}")
        if not accs:
            raise SystemExit("erreur : aucun sujet n'a pu être évalué")
        means.append(np.mean(accs))
    print(f"\nMean accuracy of the six different experiments "
          f"for all {n_subjects} subjects:")
    for exp, m in enumerate(means):
        print(f"experiment {exp}: accuracy = {m:.4f}")
    print(f"Mean accuracy of 6 experiments: {np.mean(means):.4f}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("subject", type=int, nargs="?")
    p.add_argument("rest", nargs="*", metavar="[run] {train,predict}")
    p.add_argument("--subjects", type=int, default=109,
                   help="nombre de sujets pour l'évaluation globale")
    p.add_argument("--data", default="data", help="dossier des données")
    args = p.parse_args()
    if args.subject is None:
        return evaluate_all(args.subjects, args.data)
    *run, mode = args.rest or [None]
    if mode not in ("train", "predict") or len(run) > 1 or (
            run and not run[0].isdigit()):
        p.error("usage : mybci.py <sujet> [run] train|predict")
    if not 1 <= args.subject <= 109:
        p.error("sujet attendu entre 1 et 109")
    # sans run : les 6 expériences du sujet
    exps = [experiment_of(int(run[0]))] if run else range(len(EXPERIMENTS))
    action = train if mode == "train" else predict
    try:
        for exp in exps:
            if not run:
                print(f"\nexperiment {exp} (runs {EXPERIMENTS[exp]})")
            action(args.subject, exp, args.data)
    except Exception as e:  # dossier inaccessible, réseau coupé, fichier abîmé
        raise SystemExit(f"erreur : {e}")


if __name__ == "__main__":
    main()
