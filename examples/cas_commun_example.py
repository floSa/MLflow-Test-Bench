"""
cas_commun_example.py - Le cas commun : 60 questions, plusieurs modèles, un correcteur
======================================================================================

Data-Analyst-Agent répond à des questions chiffrées en interrogeant une base. Ses réponses
sont enregistrées dans cas_commun/reponses/ : ce script les importe dans MLflow sans rappeler
aucun modèle, et les fait noter par le correcteur commun à tous les bancs (cas_commun/ORIGINE.md).
- mlflow.start_span_no_context() : une réponse déjà obtenue devient une trace, avec sa
  durée et ses jetons d'origine
- mlflow.genai.evaluate(data=traces) : évaluer sans predict_fn
- @scorer qui renvoie plusieurs notes, chacune avec sa raison

Un modèle = un fichier .jsonl. En ajouter un au dossier suffit pour le comparer aux autres.

Exécution:
---------
docker compose exec runner python cas_commun_example.py
docker compose exec runner python cas_commun_example.py --dossier par-le-web

Interface MLflow:
----------------
Mode "GenAI", expérience "cas-commun-<dossier>" : onglet "Evaluation runs"
"""

import argparse
import hashlib
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.entities import Feedback, SpanType
from mlflow.genai.scorers import scorer
from mlflow.tracing.constant import SpanAttributeKey

from sklearn_example import configurer_mlflow

RACINE = Path(__file__).parent / "cas_commun"
sys.path.insert(0, str(RACINE / "correcteur"))
from corriger import charger_questions, corriger_ligne, lire  # noqa: E402

JEU = "data-analyst-60"
SEUIL = 54  # justes sur 60, au moins bon de deux passages : fixé avant la mesure
CONNUS = {"chat": 46, "gemma-4-26b-lite": 57}  # scores déjà établis pour le dossier enregistrees
CENTILE = 0.95

QUESTIONS = charger_questions()


@scorer
def correcteur_du_socle(inputs, outputs):
    """Trois notes d'un coup : le correcteur commun fait foi, MLflow ne fait que les ranger."""
    c = corriger_ligne(QUESTIONS, outputs | {"id": inputs["id"]})
    fausse_sans_alerte = c["verdict"] == "faux" and not c["avertie"]
    return [
        Feedback(name="juste", value=c["verdict"] == "juste", rationale=c["raison"] or "conforme"),
        Feedback(name="ne_sait_pas", value=c["verdict"] == "ne sait pas", rationale=c["raison"]),
        Feedback(name="fausse_sans_alerte", value=fausse_sans_alerte, rationale=c["raison"]),
    ]


def creer_trace(question, r):
    """Une réponse enregistrée devient une trace : même durée, mêmes jetons, autre date."""
    debut = time.time_ns()
    racine = mlflow.start_span_no_context(
        name="data-analyst-agent",
        inputs={"id": r["id"], "question": question["messages"]},
        start_time_ns=debut,
    )
    fin = debut + int((r["secondes"] or 0) * 1e9)
    appel = mlflow.start_span_no_context(
        name=f"{r['appels']} appels au modèle", span_type=SpanType.LLM, parent_span=racine, start_time_ns=debut
    )
    appel.set_attribute(SpanAttributeKey.MODEL, r["modele"])
    if r["jetons_lus"] is not None:
        appel.set_attribute(SpanAttributeKey.CHAT_USAGE, {
            "input_tokens": r["jetons_lus"],
            "output_tokens": r["jetons_ecrits"],
            "total_tokens": r["jetons_lus"] + r["jetons_ecrits"],
        })
    appel.end(end_time_ns=fin)
    racine.set_outputs({cle: r.get(cle) for cle in ("reponse", "tableaux", "erreur", "trace")})
    racine.end(end_time_ns=fin)
    return racine.trace_id


def importer(modele, passage, lignes, empreinte):
    """Un run par modèle et par passage. Un fichier déjà importé n'est pas importé deux fois."""
    deja = mlflow.search_runs(
        filter_string=f"tags.empreinte = '{empreinte}' and params.passage = '{passage}' and attributes.status = 'FINISHED'",
        output_format="list",
    )
    if deja:
        return deja[0]
    # Les traces partent en arrière-plan : les relire demande d'avoir attendu leur envoi
    ids = [creer_trace(QUESTIONS[r["id"]], r) for r in lignes]
    mlflow.flush_trace_async_logging()
    donnees = pd.DataFrame({
        "trace": [mlflow.get_trace(i) for i in ids],
        "expectations": [{"attendu": QUESTIONS[r["id"]]["attendu"]} for r in lignes],
    })
    with mlflow.start_run(run_name=f"{modele}, passage {passage}", tags={"empreinte": empreinte}) as run:
        mlflow.log_params({"modele": modele, "passage": passage, "questions": len(lignes)})
        notes = mlflow.genai.evaluate(data=donnees, scorers=[correcteur_du_socle]).metrics
        secondes = sorted(r["secondes"] for r in lignes if r["secondes"] is not None)
        lus = [r["jetons_lus"] for r in lignes if r["jetons_lus"] is not None]
        ecrits = [r["jetons_ecrits"] for r in lignes if r["jetons_ecrits"] is not None]
        mlflow.log_metrics({
            "justes": round(notes["juste/mean"] * len(lignes)),
            "secondes_mediane": statistics.median(secondes),
            "secondes_95_centile": secondes[math.ceil(CENTILE * len(secondes)) - 1],
            "pannes": sum(r.get("pannes", 0) for r in lignes),
        } | ({"jetons_lus_moyenne": statistics.mean(lus), "jetons_ecrits_moyenne": statistics.mean(ecrits)}
             if lus else {}))
    return mlflow.get_run(run.info.run_id)


def ecarts_avec_connus(run, lignes):
    """Relit les notes gardées par MLflow et les compare aux verdicts déjà établis."""
    traces = mlflow.search_traces(run_id=run.info.run_id, return_type="list")
    notes = {t.data.spans[0].inputs["id"]: {a.name: a.value for a in t.info.assessments} for t in traces}
    return [r["id"] for r in lignes if notes[r["id"]]["juste"] != (r["verdict_connu"] == "juste")]


def main():
    parseur = argparse.ArgumentParser(description="Importe des réponses enregistrées et les note")
    parseur.add_argument("--dossier", default="enregistrees")
    args = parseur.parse_args()
    configurer_mlflow()
    experience = mlflow.set_experiment(f"cas-commun-{args.dossier}").experiment_id

    # Les 60 questions deviennent aussi un jeu d'évaluation, réutilisable depuis l'interface
    if not mlflow.genai.search_datasets(experiment_ids=[experience], filter_string=f"name = '{JEU}'"):
        mlflow.genai.create_dataset(JEU, experiment_id=experience).merge_records([
            {"inputs": {"id": q["id"], "question": q["messages"]}, "expectations": {"attendu": q["attendu"]}}
            for q in QUESTIONS.values()
        ])

    print(f"{'modèle':<40} {'passages':<10} {'moins bon':>9}  {'médiane s':>9} {'95 % s':>7} {'lus':>6} {'écrits':>6}  verdict")
    runs, erreurs = {}, []
    for fichier in sorted((RACINE / "reponses" / args.dossier).glob("*.jsonl")):
        modele, passages = fichier.stem, defaultdict(list)
        for r in lire(fichier):
            passages[r["passage"]].append(r)
        empreinte = hashlib.sha256(fichier.read_bytes()).hexdigest()[:16]
        runs[modele] = [importer(modele, p, lot, empreinte) for p, lot in sorted(passages.items())]
        complets = [r for r in runs[modele] if r.data.params["questions"] == str(len(QUESTIONS))]
        scores = [int(r.data.metrics["justes"]) for r in runs[modele]]
        pire = min(runs[modele], key=lambda r: r.data.metrics["justes"])
        m = pire.data.metrics
        if len(complets) == 2:
            verdict = "suffisant" if min(scores) >= SEUIL else "insuffisant"
        else:
            # Un seul passage sous le seuil suffit pour écarter : le moins bon passage compte
            ecarte = any(r.data.metrics["justes"] < SEUIL for r in complets)
            verdict = "insuffisant (un passage)" if ecarte else "mesure incomplète"
        detail = " / ".join(f"{s}" for s in scores)
        print(f"{modele:<40} {detail:<10} {min(scores):>6}/{pire.data.params['questions']:<3} "
              f"{m['secondes_mediane']:>9.1f} {m['secondes_95_centile']:>7.1f} "
              f"{m.get('jetons_lus_moyenne', math.nan):>6.0f} {m.get('jetons_ecrits_moyenne', math.nan):>6.0f}  {verdict}")
        if args.dossier == "enregistrees" and CONNUS.get(modele, min(scores)) != min(scores):
            erreurs.append(f"{modele} : {min(scores)} au lieu de {CONNUS[modele]}")
        if args.dossier == "enregistrees":
            for run, (_, lot) in zip(runs[modele], sorted(passages.items())):
                erreurs += [f"{modele} {i}" for i in ecarts_avec_connus(run, lot)]

    noms = list(runs)
    print()
    for autre in noms[1:]:
        ecart = mlflow.genai.compare_evaluations(runs[autre][0].info.run_id, runs[noms[0]][0].info.run_id)
        note = ecart.scorers["juste"]
        if note.p_value is not None:
            print(f"{autre} face à {noms[0]}, passage 1 : p = {note.p_value:.4f} ({note.n_paired} questions communes)")
    if args.dossier == "enregistrees" and not erreurs:
        print("Scores connus retrouvés, question par question")
    if erreurs:
        raise SystemExit("Scores connus non retrouvés : " + " ; ".join(erreurs))


if __name__ == "__main__":
    main()
