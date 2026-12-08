import numpy as np
import pandas as pd
import pytest

from sklearn.exceptions import NotFittedError

from FraudDetection.DataModelling.ModellingParameters import CustomIsolationForest
from FraudDetection.DataModelling.ModellingParameters import numeriques_sans_nan


def test_custom_isolation_forest_assert_erreur_avant_fit():
    """Vérifie que transform échoue avant l’apprentissage de la forêt."""

    dict = {"col_1":[1,2,3],"col_2":[10,20,30]}
    df_test = pd.DataFrame(dict)
    model = CustomIsolationForest(n_estimators=20, n_jobs=1)

    with pytest.raises(NotFittedError):
        model.transform(df_test)


def test_custom_isolation_forest_assert_format_sortie():
    """Vérifie la sortie NumPy de forme (n_lignes, 1) et ses scores finis."""

    dict = {"col_1":[1,2,3],"col_2":[10,20,30]}
    df_test = pd.DataFrame(dict)
    model = CustomIsolationForest(n_estimators=20, n_jobs=1)

    model.fit(df_test)
    scores = model.transform(df_test)

    assert isinstance(scores, np.ndarray)
    assert scores.shape == (len(df_test), 1)
    assert np.isfinite(scores).all()


def test_custom_isolation_forest_assert_calcul_score():
    """Vérifie que le score est l’opposé de decision_function."""

    dict = {"col_1":[1,2,3],"col_2":[10,20,30]}
    df_test = pd.DataFrame(dict)
    model = CustomIsolationForest(n_estimators=20, n_jobs=1)

    model.fit(df_test)
    scores = model.transform(df_test)
    scores_attendus = -model.model_.decision_function(df_test.to_numpy(dtype=np.float32))

    np.testing.assert_allclose(scores[:, 0], scores_attendus)


def test_custom_isolation_forest_assert_pas_de_reentrainement(monkeypatch):
    """Vérifie que transform conserve la forêt et ses scores sans réentraînement."""

    dict = {"col_1":[1,2,3],"col_2":[10,20,30]}
    df_test = pd.DataFrame(dict)
    model = CustomIsolationForest(n_estimators=20, n_jobs=1)
    model.fit(df_test)
    foret = model.model_
    scores_avant = model.transform(df_test)

    def fit_interdit(*args, **kwargs):
        """Fait échouer le test si la forêt est réentraînée."""
        raise AssertionError("transform ne doit pas réentraîner la forêt.")

    monkeypatch.setattr(type(foret), "fit", fit_interdit)

    df_validation = pd.DataFrame({"col_1":[100,200],"col_2":[1000,2000]})
    model.transform(df_validation)
    scores_apres = model.transform(df_test)

    assert model.model_ is foret
    np.testing.assert_array_equal(scores_avant, scores_apres)


def test_custom_isolation_forest_assert_reproductibilite():
    """Vérifie que les mêmes données et la même graine donnent les mêmes scores."""

    dict = {"col_1":[1,2,3],"col_2":[10,20,30]}
    df_test = pd.DataFrame(dict)
    model_1 = CustomIsolationForest(n_estimators=20, n_jobs=1, random_state=42)
    model_2 = CustomIsolationForest(n_estimators=20, n_jobs=1, random_state=42)

    model_1.fit(df_test)
    model_2.fit(df_test)
    scores_1 = model_1.transform(df_test)
    scores_2 = model_2.transform(df_test)

    np.testing.assert_array_equal(scores_1, scores_2)


def test_custom_isolation_forest_assert_sortie_pandas():
    """Vérifie la colonne score_anomalie et la conservation de l’index pandas."""

    dict = {"col_1":[1,2,3],"col_2":[10,20,30]}
    df_test = pd.DataFrame(dict, index=[10,30,20])
    model = CustomIsolationForest(n_estimators=20, n_jobs=1)
    model.set_output(transform="pandas")

    model.fit(df_test)
    scores = model.transform(df_test)

    assert isinstance(scores, pd.DataFrame)
    assert scores.shape == (len(df_test), 1)
    assert scores.columns.tolist() == ["score_anomalie"]
    pd.testing.assert_index_equal(scores.index, df_test.index)


@pytest.mark.parametrize("colonnes", [["col_1"], ["col_1","col_3"], ["col_2","col_1"]])
def test_custom_isolation_forest_assert_erreur_schema_incorrect(colonnes):
    """Vérifie le rejet des colonnes manquantes, renommées ou réordonnées."""

    dict = {"col_1":[1,2,3],"col_2":[10,20,30]}
    df_test = pd.DataFrame(dict)
    model = CustomIsolationForest(n_estimators=20, n_jobs=1)
    model.fit(df_test)
    df_incorrect = pd.DataFrame(np.ones((3, len(colonnes))), columns=colonnes)

    with pytest.raises(ValueError):
        model.transform(df_incorrect)


@pytest.mark.parametrize("valeur", [np.nan, np.inf, -np.inf, "texte"])
def test_custom_isolation_forest_assert_erreur_donnees_invalides(valeur):
    """Vérifie le rejet des NaN, infinis et textes non numériques au fit et au transform."""

    dict = {"col_1":[1,2,3],"col_2":[10,20,30]}
    df_test = pd.DataFrame(dict)
    df_incorrect = pd.DataFrame({"col_1":[1,2,valeur],"col_2":[10,20,30]})
    model = CustomIsolationForest(n_estimators=20, n_jobs=1)

    with pytest.raises(ValueError):
        model.fit(df_incorrect)

    model.fit(df_test)

    with pytest.raises(ValueError):
        model.transform(df_incorrect)


def test_numeriques_sans_nan_assert_numeriques_seulement():
    """Vérifie que seules les colonnes numériques sont sélectionnées."""

    dict = {"col_1":[1,2,3],"col_2":["a","b","c"]}
    df_test = pd.DataFrame(dict)

    new_df = numeriques_sans_nan(df_test)

    assert new_df == ["col_1"]


def test_numeriques_sans_nan_assert_numeriques_sans_nan_seulement():
    """Vérifie que les colonnes numériques contenant des NaN sont exclues."""

    dict = {"col_1":[1,np.nan,3],"col_2":[10,20,30]}
    df_test = pd.DataFrame(dict)

    new_df = numeriques_sans_nan(df_test)

    assert new_df == ["col_2"]
