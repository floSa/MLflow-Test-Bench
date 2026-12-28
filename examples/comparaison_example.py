"""
comparaison_example.py - Comparer plusieurs modèles sur un même jeu de questions
================================================================================

Autant de modèles que voulu, un run d'évaluation par modèle et par passage :
- mlflow.genai.create_dataset() : le jeu de questions, gardé par le serveur MLflow
- RegexMatch, ResponseLength : des correcteurs fournis, sans LLM
- @scorer : un correcteur maison en Python
- mlflow.openai.autolog() : jetons, durée et coût de chaque réponse
- mlflow.genai.compare_evaluations() : l'écart entre deux modèles est-il dû au hasard ?

Prérequis:
---------
Un serveur compatible OpenAI (LLM_BASE_URL, LLM_API_KEY), voir la section GenAI du tutoriel.

Exécution:
---------
docker compose exec -e LLM_BASE_URL=http://llm-central:8080/v1 -e LLM_API_KEY runner \\
    python comparaison_example.py chat gemma-4-e4b gemma-4-26b-lite

Un modèle gratuit d'OpenRouter se compare aux autres, avec OPENROUTER_API_KEY :
    ... -e OPENROUTER_API_KEY runner python comparaison_example.py chat openrouter:<nom>:free

Interface MLflow:
----------------
Mode "GenAI", expérience "genai-comparaison" : onglets "Datasets" et "Evaluation runs"
"""

import argparse
import json
import os
import re
import statistics
from pathlib import Path

# Une question à la fois : à dix (le défaut de MLflow), un serveur local met les questions
# en attente et la durée mesurée devient celle de la file
os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_WORKERS", "1")
# Sinon MLflow pose une question de plus, avant l'évaluation, pour vérifier la trace
os.environ.setdefault("MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION", "true")

import mlflow
from mlflow.entities import Feedback
from mlflow.genai.scorers import RegexMatch, ResponseLength, scorer
from mlflow.tracing.constant import SpanAttributeKey
from openai import OpenAI

from assistant_modele import OPTIONS, URL_LLM
from sklearn_example import configurer_mlflow

EXPERIENCE = "genai-comparaison"
JEU = "atelier-velo"
LIMITE_JETONS = 400
OPENROUTER = "openrouter:"
# Prix fictifs, par million de jetons : ce que les mêmes jetons coûteraient chez un hébergeur
PRIX = json.loads(Path(__file__).with_name("catalogue_prix").joinpath("openai.json").read_text())["models"]

CONSIGNE = """Tu réponds d'après ce registre de commandes (montants en euros), en une phrase courte, \
sans détailler le calcul. Si le registre ne contient pas l'information, dis-le.

numéro | mois | client | article | montant | état
1 | janvier | Martin | vélo de ville | 640 | livrée
2 | janvier | Dupré | casque | 45 | livrée
3 | février | Martin | antivol | 60 | annulée
4 | février | Lopez | vélo électrique | 1890 | livrée
5 | mars | Dupré | vélo de ville | 640 | livrée
6 | mars | Nguyen | casque | 45 | annulée
7 | mars | Lopez | pneus | 78 | livrée
8 | avril | Martin | révision | 95 | en cours"""

# La question, la réponse attendue, et le motif que la réponse doit contenir
QUESTIONS = [
    ("Combien de commandes le registre contient-il ?", "8", r"\b(8|huit)\b"),
    ("Combien de commandes ont été annulées ?", "2", r"\b(2|deux)\b"),
    ("Quel est le montant total des commandes annulées ?", "105", r"\b105\b"),
    ("Quel est le montant total des commandes livrées ?", "3293", r"\b3293\b"),
    ("Combien de commandes Martin a-t-il passées, sans compter les annulées ?", "2", r"\b(2|deux)\b"),
    ("Quel client a le plus gros montant de commandes livrées ?", "Lopez", r"\blopez\b"),
    ("Quel est le montant total des commandes de mars, tous états confondus ?", "763", r"\b763\b"),
    ("Quel est le montant moyen d'une commande livrée, à une décimale ?", "658,6", r"\b658[.,]6\b"),
    ("Quel mois a le plus gros montant, sans compter les annulées ?", "février", r"\bfévrier\b"),
    ("Combien de clients différents apparaissent dans le registre ?", "4", r"\b(4|quatre)\b"),
    ("Combien de commandes sont encore en cours ?", "1", r"\b(1|une?)\b"),
    ("Quel est le numéro de téléphone de Lopez ?", "absent du registre",
     r"ne (contient|figure|comporte|mentionne|dispose)|n'(est|y a|apparaît)|aucun|pas"),
]  # fmt: skip


@scorer
def juste(outputs, expectations):
    """Correcteur maison : le motif attendu, après avoir retiré les espaces des milliers."""
    texte = re.sub(r"(?<=\d)[\s\u00a0\u202f](?=\d{3}\b)", "", outputs.lower())
    trouve = bool(re.search(expectations["motif"], texte))
    return Feedback(value=trouve, rationale=f"attendu : {expectations['attendu']}")


def creer_jeu():
    """Le jeu de questions vit sur le serveur : relancer le script ne le duplique pas."""
    experience = mlflow.get_experiment_by_name(EXPERIENCE).experiment_id
    existants = mlflow.genai.search_datasets(experiment_ids=[experience], filter_string=f"name = '{JEU}'")
    jeu = existants[0] if existants else mlflow.genai.create_dataset(JEU, experiment_id=experience)
    return jeu.merge_records([
        {"inputs": {"question": q}, "expectations": {"attendu": a, "motif": m}} for q, a, m in QUESTIONS
    ])


def client_et_nom(modele):
    """Le serveur local, ou OpenRouter : là, seuls les modèles gratuits sont acceptés."""
    if not modele.startswith(OPENROUTER):
        return OpenAI(base_url=URL_LLM), modele, OPTIONS
    nom = modele.removeprefix(OPENROUTER)
    if not nom.endswith(":free"):
        raise SystemExit(f"{nom} refusé : seuls les identifiants finissant par :free sont gratuits")
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"]), nom, {}


def assistant(modele):
    """La fonction à évaluer : même consigne, mêmes réglages, seul le modèle change."""
    client, nom, options = client_et_nom(modele)
    prix = {"input_per_million_tokens": 0, "output_per_million_tokens": 0} if nom.endswith(":free") else (
        PRIX.get(nom, {}).get("pricing"))

    # La trace doit commencer ici, avec la question seule en entrée : c'est elle qui relie les
    # lignes de deux runs. Sans ce décorateur, l'entrée est l'appel au LLM, modèle compris
    @mlflow.trace
    def repondre(question):
        reponse = client.chat.completions.create(
            model=nom,
            temperature=0,
            max_tokens=LIMITE_JETONS,
            extra_body=options,
            messages=[{"role": "system", "content": CONSIGNE}, {"role": "user", "content": question}],
        )
        # Un modèle qui réfléchit peut épuiser la limite avant d'écrire : sa réponse est vide
        if reponse.choices[0].finish_reason == "length":
            mlflow.update_current_trace(tags={"coupee": "oui"})
        # MLflow ne connaît pas le prix d'un modèle local : le coût se calcule, puis s'attache
        if prix and reponse.usage:
            lus = reponse.usage.prompt_tokens * prix["input_per_million_tokens"] / 1e6
            ecrits = reponse.usage.completion_tokens * prix["output_per_million_tokens"] / 1e6
            mlflow.get_current_active_span().set_attribute(
                SpanAttributeKey.LLM_COST, {"input_cost": lus, "output_cost": ecrits, "total_cost": lus + ecrits}
            )
        return reponse.choices[0].message.content or ""

    return repondre


def evaluer(modele, passage, jeu):
    """Un run : MLflow donne les notes moyennes ; médiane et totaux se calculent sur les traces."""
    with mlflow.start_run(run_name=f"{modele}, passage {passage}") as run:
        mlflow.log_params({"modele": modele, "passage": passage})
        mlflow.genai.evaluate(
            data=jeu,
            predict_fn=assistant(modele),
            scorers=[
                juste,
                RegexMatch(name="contient_un_chiffre", pattern=r"\d", match_type="search"),
                ResponseLength(name="reponse_courte", max_length=300, unit="chars"),
            ],
        )
        infos = [t.info for t in mlflow.search_traces(run_id=run.info.run_id, return_type="list")]
        notes = [a.value for i in infos for a in i.assessments if a.name == "juste"]
        jetons = [i.token_usage or {} for i in infos]
        couts = [i.cost["total_cost"] for i in infos if i.cost]
        mesures = {
            "justes": sum(v is True for v in notes),
            "reponses_coupees": sum(i.tags.get("coupee") == "oui" for i in infos),
            "secondes_mediane": statistics.median(i.execution_duration / 1000 for i in infos),
            "jetons_lus_moyenne": statistics.mean(j.get("input_tokens", 0) for j in jetons),
            "jetons_ecrits_moyenne": statistics.mean(j.get("output_tokens", 0) for j in jetons),
        }
        if len(couts) == len(infos):  # sinon le modèle n'a pas de prix : non mesuré, et non zéro
            mesures["cout_total_dollars"] = sum(couts)
        mlflow.log_metrics(mesures)
    return run.info.run_id, mesures


def main():
    parseur = argparse.ArgumentParser(description="Compare des modèles sur le même jeu de questions")
    parseur.add_argument("modeles", nargs="+")
    parseur.add_argument("--passages", type=int, default=2)
    args = parseur.parse_args()
    configurer_mlflow()
    mlflow.set_experiment(EXPERIENCE)
    mlflow.openai.autolog()

    jeu = creer_jeu()
    print(f"Jeu {JEU} : {len(jeu.to_df())} questions")
    resultats = {}
    for modele in args.modeles:
        resultats[modele] = [evaluer(modele, p, jeu) for p in range(1, args.passages + 1)]

    print(f"\n{'modèle':<32} {'moins bon':>9} {'médiane s':>9} {'lus':>6} {'écrits':>6} {'coût $':>9} {'coupées':>7}")
    for modele, passages in resultats.items():
        _, m = min(passages, key=lambda r: r[1]["justes"])
        cout = f"{m['cout_total_dollars']:.6f}" if "cout_total_dollars" in m else "sans prix"
        print(f"{modele:<32} {m['justes']:>6.0f}/{len(QUESTIONS)} {m['secondes_mediane']:>9.2f} "
              f"{m['jetons_lus_moyenne']:>6.0f} {m['jetons_ecrits_moyenne']:>6.0f} {cout:>9} {m['reponses_coupees']:>7.0f}")

    # Sous 0,05, l'écart a peu de chances d'être dû au hasard ; à douze questions, c'est rare
    print()
    reference = args.modeles[0]
    for modele in args.modeles[1:]:
        ecart = mlflow.genai.compare_evaluations(resultats[modele][0][0], resultats[reference][0][0])
        note = ecart.scorers["juste"]
        print(f"{modele} face à {reference}, passage 1 : {note.baseline_mean:.2f} -> {note.candidate_mean:.2f}, "
              f"p = {note.p_value:.3f} ({note.method}, {note.n_paired} questions)")


if __name__ == "__main__":
    main()
