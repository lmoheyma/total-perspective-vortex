"""Vérifications sur S001 (téléchargé au besoin) : uv run python test_mybci.py"""
import mne
from mne.datasets import eegbci
from mne.decoding import CSP as MneCSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import ShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline

from mybci import EXPERIMENTS, load_epochs, make_pipeline


def occipital_alpha(run):
    raw = mne.io.read_raw_edf(
        eegbci.load_data(1, [run], path="data", update_path=False,
                         verbose="error")[0], preload=True, verbose="error")
    eegbci.standardize(raw)
    psd = raw.compute_psd(fmin=8, fmax=13, picks=["O1", "Oz", "O2"],
                          verbose="error")
    return psd.get_data().mean()


def test_channel_names():
    # l'alpha occipital explose les yeux fermés (R02) : les noms sont bons
    assert occipital_alpha(2) > 2 * occipital_alpha(1)


def test_csp_matches_mne():
    X, y = load_epochs(1, EXPERIMENTS[2])  # poings / pieds
    assert X.shape[1] == 64 and len(X) == len(y) and set(y) == {1, 2}
    cv = ShuffleSplit(n_splits=10, test_size=0.2, random_state=42)
    mine = cross_val_score(make_pipeline(), X, y, cv=cv).mean()
    ref = cross_val_score(
        Pipeline([("csp", MneCSP(n_components=4, log=True)),
                  ("lda", LinearDiscriminantAnalysis())]), X, y, cv=cv).mean()
    print(f"X {X.shape} | CSP maison {mine:.3f} | CSP MNE {ref:.3f}")
    assert mine > 0.6 and abs(mine - ref) < 0.15


if __name__ == "__main__":
    mne.set_log_level("error")
    test_channel_names()
    test_csp_matches_mne()
    print("OK")
