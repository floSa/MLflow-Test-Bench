"""
test_assistant.py - Contrôle automatique avec pytest
====================================================

Un test échoue si les réponses passent sous le seuil : la fusion est alors bloquée, comme pour
n'importe quel test. Le greffon de MLflow (conftest.py) range chaque session dans un run, où
l'on relit les réponses qui ont fait échouer le test.

Exécution:
---------
docker compose exec -e LLM_BASE_URL=http://llm-central:8080/v1 -e LLM_MODEL=chat -e LLM_API_KEY \\
    runner pytest -q test_assistant.py
"""

import mlflow
import pytest
from mlflow.genai.scorers import ResponseLength

from assistant_modele import repondre
from cas_commun_example import QUESTIONS as SOIXANTE
from cas_commun_example import RACINE, corriger_ligne, lire
from genai_example import QUESTIONS, contient_mot_cle, versionner_prompt


@pytest.fixture(scope="session", autouse=True)
def prompt():
    """L'assistant lit son prompt dans le registre : il doit y être."""
    versionner_prompt()


@mlflow.test
@pytest.mark.parametrize("cas", QUESTIONS, ids=lambda c: c["expectations"]["mots_cles"][0])
def test_reponse_exacte(cas):
    """Un test par question : le rapport dit laquelle a échoué."""
    notes = mlflow.genai.evaluate(data=[cas], predict_fn=repondre, scorers=[contient_mot_cle]).metrics
    assert notes["contient_mot_cle/mean"] == 1


@mlflow.test
def test_seuil_sur_le_jeu():
    """Un seuil sur l'ensemble tolère qu'une réponse varie d'un passage à l'autre."""
    notes = mlflow.genai.evaluate(
        data=QUESTIONS, predict_fn=repondre,
        scorers=[contient_mot_cle, ResponseLength(name="courte", max_length=400)],
    ).metrics
    assert notes["contient_mot_cle/mean"] >= 0.6
    assert notes["courte/mean"] == 1


@pytest.mark.parametrize("modele", ["chat", "gemma-4-26b-lite"])
def test_correcteur_commun(modele):
    """Le correcteur copié du socle rend toujours les verdicts déjà établis, sans modèle."""
    lignes = lire(RACINE / f"reponses/enregistrees/{modele}.jsonl")
    ecarts = [r["id"] for r in lignes if corriger_ligne(SOIXANTE, r)["verdict"] != r["verdict_connu"]]
    assert len(lignes) == 120 and not ecarts
