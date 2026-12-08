import json
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from FastAPITools.FrontendData import demo_data, business_metrics, TEST_DATA
from FraudDetection.DataModelling.ModellingParameters import features_selected


RACINE_PROJET = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "react/fixtures"
pytestmark = pytest.mark.react


@pytest.fixture
def exports_react(tmp_path):
    """Prépare les exports de transactions et de métriques dans un dossier temporaire."""

    (tmp_path / "11_configs").mkdir()
    (tmp_path / "11_configs/paths.yaml").write_text("echantillon:\n  type: Full\n")
    (tmp_path / "07_artifacts").mkdir()

    donnees = json.loads((FIXTURES / "transactions.json").read_text())
    df = pd.DataFrame([
        {**observation["features"], "id_paiement": observation["id"],
         "date_paiement_utc": pd.Timestamp(observation["date_utc"])}
        for observation in donnees["observations"]
    ])
    (tmp_path / TEST_DATA).parent.mkdir(parents=True)
    df.to_parquet(tmp_path / TEST_DATA, index=False)

    metriques = json.loads((FIXTURES / "metrics.json").read_text())
    lignes = [
        {"mois": ligne["period"], "capacite_jour": ligne["capacity"], "methode": ligne["method"],
         "fraudes_controlees_a_temps_pct": ligne["fraud_on_time"],
         "dossiers_pertinents_pct": ligne["relevant_cases"],
         "montant_potentiellement_recuperable_pct": ligne["recoverable_amount"],
         "n_revues": ligne["cases"]}
        for ligne in metriques["results"] if ligne["period"] != "average"
    ]
    pd.DataFrame(lignes).to_csv(tmp_path / "07_artifacts/Full_metriques_simulation_metier.csv", index=False)
    (tmp_path / "07_artifacts/Full_parametres_export_metier.json").write_text(
        json.dumps({"date_export_utc": metriques["exported_at"]})
    )

    return tmp_path, donnees


def test_demo_data_assert_variables_et_valeurs_manquantes(exports_react):
    """Vérifie les identifiants, la journée, les variables et les valeurs manquantes exportés."""

    root, donnees = exports_react
    resultat = demo_data(root)

    assert [ligne["id"] for ligne in resultat["observations"]] == [
        ligne["id"] for ligne in donnees["observations"]
    ]
    assert resultat["day"] == "2025-04-21"
    assert set(resultat["observations"][0]["features"]) == set(features_selected())
    assert resultat["observations"][0]["features"]["pays_ip"] is None
    json.dumps(resultat, allow_nan=False)


def test_business_metrics_assert_moyenne_et_actualisation(exports_react):
    """Vérifie la moyenne mensuelle et la relecture des métriques après modification."""

    root, _ = exports_react
    resultat = business_metrics(root)
    moyenne = next(ligne for ligne in resultat["results"]
                   if ligne["period"] == "average" and ligne["capacity"] == 10 and ligne["method"] == "ML")
    taux_mensuels = [ligne["fraud_on_time"] for ligne in resultat["results"]
                    if ligne["period"] != "average" and ligne["capacity"] == 10 and ligne["method"] == "ML"]

    assert len(taux_mensuels) == 6
    assert moyenne["fraud_on_time"] == pytest.approx(sum(taux_mensuels) / 6)

    chemin = root / "07_artifacts/Full_metriques_simulation_metier.csv"
    df = pd.read_csv(chemin)
    df.loc[df.mois.eq("2025-01") & df.capacite_jour.eq(10) & df.methode.eq("ML"), "fraudes_controlees_a_temps_pct"] = 12
    df.to_csv(chemin, index=False)
    resultat = business_metrics(root)
    janvier = next(ligne for ligne in resultat["results"]
                   if ligne["period"] == "2025-01" and ligne["capacity"] == 10 and ligne["method"] == "ML")

    assert janvier["fraud_on_time"] == 12


def test_demo_data_assert_erreur_export_absent(exports_react):
    """Vérifie que l’absence du Parquet de démonstration lève FileNotFoundError."""

    root, _ = exports_react
    (root / TEST_DATA).unlink()

    with pytest.raises(FileNotFoundError):
        demo_data(root)


def test_business_metrics_assert_erreur_export_incomplet(exports_react):
    """Vérifie qu’un export de métriques incomplet lève ValueError."""

    root, _ = exports_react
    chemin = root / "07_artifacts/Full_metriques_simulation_metier.csv"
    df = pd.read_csv(chemin).iloc[1:]
    df.to_csv(chemin, index=False)

    with pytest.raises(ValueError):
        business_metrics(root)


def lancer_commande_react(commande, timeout):
    """Exécute les tests JavaScript et affiche leur sortie en cas d'échec."""

    resultat = subprocess.run(commande, cwd=RACINE_PROJET / "10_app_react",
                              capture_output=True, text=True, timeout=timeout)

    assert resultat.returncode == 0, resultat.stdout + resultat.stderr


@pytest.mark.node
def test_react_assert_relais_et_authentification():
    """Vérifie le relais vers FastAPI et l’authentification avec les tests Node."""

    lancer_commande_react(["npm", "test"], timeout=120)


@pytest.mark.e2e
def test_react_assert_parcours_navigateur():
    """Vérifie la construction React puis les parcours utilisateur avec Playwright."""

    lancer_commande_react(["npm", "run", "build"], timeout=180)
    lancer_commande_react(["npm", "run", "test:e2e", "--", "--reporter=line"], timeout=900)
