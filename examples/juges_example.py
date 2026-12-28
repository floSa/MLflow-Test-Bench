"""
juges_example.py - Correcteurs en code, juges fournis, juges maison : à qui se fier ?
=====================================================================================

Un juge est un LLM : il se trompe aussi. Ce script le met à l'épreuve sur des réponses dont le
verdict est déjà connu (cas_commun/), et compte ses accords avant de lui faire confiance.
- PIIDetection, RegexMatch, ResponseLength : les correcteurs fournis, sans LLM
- Correctness, RelevanceToQuery, Guidelines : des juges fournis
- mlflow.genai.make_judge() : un juge maison, avec sa consigne et son type de note
- make_scorer_ensemble() : plusieurs juges, un seul avis
- judge.register() : le juge est gardé et versionné par le serveur
- mlflow.log_feedback() : l'avis d'un humain, à côté de celui du juge

Règle suivie : un modèle ne juge ni ses réponses, ni celles d'un modèle de sa famille.

Exécution:
---------
docker compose exec -e LLM_BASE_URL=http://llm-central:8080/v1 -e LLM_API_KEY -e LLM_JUDGE=gemma-4-26b-lite \\
    runner python juges_example.py --limite 20

Interface MLflow:
----------------
Mode "GenAI", expérience "genai-juges" : onglets "Judges" et "Evaluation runs"
"""

import argparse
import os
from collections import Counter

os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_WORKERS", "1")
os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_SCORER_WORKERS", "1")

import mlflow
from mlflow.entities import AssessmentSource, AssessmentSourceType
from mlflow.genai import make_judge, make_scorer_ensemble
from mlflow.genai.scorers import (
    Correctness,
    Guidelines,
    PIIDetection,
    RegexMatch,
    RelevanceToQuery,
    ResponseLength,
    agg_all,
    scorer,
)

import assistant_modele  # noqa: F401  (règle l'adresse et la clé du serveur de modèles)
from cas_commun_example import QUESTIONS, RACINE, corriger_ligne, lire
from sklearn_example import configurer_mlflow

NOM_JUGE = os.getenv("LLM_JUDGE") or assistant_modele.MODELE
JUGE = f"openai:/{NOM_JUGE}"
REGLAGES = {"temperature": 0, "max_tokens": 2000} | assistant_modele.OPTIONS

bon_chiffre = make_judge(
    name="bon_chiffre",
    instructions=(
        "Question : {{ inputs }}\nRéponse de l'assistant : {{ outputs }}\nRéponse attendue : {{ expectations }}\n\n"
        "La réponse contient-elle tous les chiffres attendus ? Un arrondi ou une autre écriture du même "
        "nombre est accepté. Un chiffre absent ou différent rend la réponse fausse. "
        "Réponds true si tout y est, false sinon."
    ),
    feedback_value_type=bool,
    model=JUGE,
    inference_params=REGLAGES,
)


@scorer
def verdict_du_socle(inputs, outputs):
    """Le verdict de référence, en code : c'est à lui que les juges sont comparés."""
    ligne = LIGNES[inputs["id"]]
    return corriger_ligne(QUESTIONS, ligne)["verdict"] == "juste"


def oui(valeur):
    """Les juges fournis rendent 'yes' ou 'no', les autres un booléen."""
    return valeur in (True, "yes")


def bilan(notes, juge):
    """Accords, et surtout le sens des erreurs : accepter une réponse fausse coûte plus cher."""
    comptes = Counter()
    for note in notes:
        if note.get(juge) is None:
            comptes["sans avis"] += 1
        elif oui(note[juge]) == note["verdict_du_socle"]:
            comptes["accord"] += 1
        else:
            comptes["accepte une fausse" if oui(note[juge]) else "refuse une juste"] += 1
    return comptes


def main():
    parseur = argparse.ArgumentParser(description="Mesure l'accord de juges avec des verdicts connus")
    parseur.add_argument("--reponses", default="enregistrees/chat.jsonl")
    parseur.add_argument("--limite", type=int, default=60)
    args = parseur.parse_args()
    configurer_mlflow()
    mlflow.set_experiment("genai-juges")

    lignes = [r for r in lire(RACINE / "reponses" / args.reponses) if r["passage"] == 1][: args.limite]
    famille = NOM_JUGE.split("/")[-1].split("-")[0]
    if lignes[0]["modele"].split("/")[-1].startswith(famille):
        raise SystemExit(f"{NOM_JUGE} ne peut pas juger {lignes[0]['modele']} : même famille")
    LIGNES.update({r["id"]: r for r in lignes})
    donnees = [
        {
            "inputs": {"id": r["id"], "question": QUESTIONS[r["id"]]["messages"][0]},
            # Le tableau affiché fait partie de la réponse : le bon chiffre n'est parfois que là
            "outputs": "\n".join([r["reponse"] or "", *(r["tableaux"] or [])])[:4000],
            "expectations": {"expected_response": QUESTIONS[r["id"]]["attendu"]},
        }
        for r in lignes
    ]
    correctness = Correctness(model=JUGE, inference_params=REGLAGES)
    pertinence = RelevanceToQuery(model=JUGE, inference_params=REGLAGES)
    francais = Guidelines(name="en_francais", guidelines="La réponse est en français.", model=JUGE,
                          inference_params=REGLAGES)

    print(f"{len(donnees)} réponses de {lignes[0]['modele']}, jugées par {NOM_JUGE}")
    resultat = mlflow.genai.evaluate(
        data=donnees,
        scorers=[
            verdict_du_socle,
            RegexMatch(name="contient_un_chiffre", pattern=r"\d"),
            ResponseLength(name="moins_de_4000", max_length=4000),
            PIIDetection(name="donnees_personnelles"),
            correctness,
            bon_chiffre,
            pertinence,
            francais,
        ],
    )
    traces = mlflow.search_traces(run_id=resultat.run_id, return_type="list")
    notes = [{a.name: a.value for a in t.info.assessments if hasattr(a, "feedback")} for t in traces]
    with mlflow.start_run(run_id=resultat.run_id):
        for juge in ("correctness", "bon_chiffre"):
            comptes = bilan(notes, juge)
            mlflow.log_metric(f"accord_{juge}", comptes["accord"] / len(notes))
            print(f"{juge:<14} {dict(comptes)}")

    print("\n--- Plusieurs juges, un seul avis ---")
    # agg_all : un seul refus suffit, pour qu'un juge trop indulgent ne décide pas seul
    ensemble = make_scorer_ensemble(
        name="avis_commun", scorers=[correctness, bon_chiffre], ensemble_fn=agg_all
    )
    exemple = donnees[0]
    avis = ensemble(inputs=exemple["inputs"], outputs=exemple["outputs"], expectations=exemple["expectations"])
    print(f"{exemple['inputs']['id']} : {avis.value}")

    print("\n--- Le juge est gardé par le serveur ---")
    enregistre = bon_chiffre.register(name="bon_chiffre")
    print([s.name for s in mlflow.genai.list_scorers()], enregistre.name)

    mlflow.log_feedback(
        trace_id=traces[0].info.trace_id, name="relecture", value=True,
        source=AssessmentSource(source_type=AssessmentSourceType.HUMAN, source_id="relecteur"),
        rationale="Exemple d'avis humain, posé par le code ou depuis l'interface",
    )
    print(f"Avis humain ajouté à {traces[0].info.trace_id}")


LIGNES = {}

if __name__ == "__main__":
    main()
