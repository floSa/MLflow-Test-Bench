"""
import_resultats_example.py - Recevoir dans MLflow les résultats d'un autre outil
=================================================================================

MLflow n'a pas de bouton « importer des résultats » : il a de quoi les ranger. Une ligne de
résultat devient une trace (question, réponse, durée, jetons, coût) et chaque note une évaluation
attachée à cette trace. Aucun modèle n'est appelé et rien n'est noté à nouveau.
- mlflow.start_span_no_context() : la réponse, avec sa durée d'origine
- mlflow.log_feedback() : la note, avec le nom de l'outil qui l'a donnée
- mlflow.log_metrics() : les totaux du run

Deux formats lus :
- générique : un .jsonl, une ligne par réponse (voir resultats_exemple.jsonl)
- promptfoo : le fichier de « promptfoo eval --output resultats.json »

Exécution:
---------
docker compose exec runner python import_resultats_example.py resultats_exemple.jsonl
docker compose exec runner python import_resultats_example.py --format promptfoo resultats.json

Interface MLflow:
----------------
Mode "GenAI", expérience "resultats-importes" : onglet "Evaluation runs"
"""

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import mlflow
from mlflow.entities import AssessmentSource, SpanType
from mlflow.tracing.constant import SpanAttributeKey

from sklearn_example import configurer_mlflow


def lire_generique(chemin):
    """Clés attendues : outil, modele, id, question, reponse, notes ; le reste est facultatif."""
    return [json.loads(x) for x in chemin.read_text(encoding="utf-8").splitlines() if x.strip()]


def lire_promptfoo(chemin):
    """Le même contenu, sorti du format de promptfoo."""
    lignes = []
    for r in json.loads(chemin.read_text(encoding="utf-8"))["results"]["results"]:
        reponse, avis = r.get("response") or {}, r.get("gradingResult") or {}
        jetons = r.get("tokenUsage") or reponse.get("tokenUsage") or {}
        sortie = reponse.get("output")
        lignes.append({
            "outil": "promptfoo",
            "modele": r["provider"].get("label") or r["provider"]["id"],
            "id": r["testCase"].get("description") or str(r["testIdx"]),
            "passage": r.get("repeatIndex", 0) + 1,
            "question": r["vars"],
            "reponse": sortie if isinstance(sortie, str) else json.dumps(sortie, ensure_ascii=False),
            "erreur": r.get("error") if sortie is None else None,
            "secondes": (r.get("latencyMs") or 0) / 1000 or None,
            "jetons_lus": jetons.get("prompt"),
            "jetons_ecrits": jetons.get("completion"),
            "cout": r.get("cost") or None,  # promptfoo écrit 0 quand il ne connaît pas le prix
            "notes": {"reussi": {"valeur": r["success"], "raison": avis.get("reason") or ""}}
            | {nom: {"valeur": note} for nom, note in (r.get("namedScores") or {}).items()},
        })
    return lignes


FORMATS = {"generique": lire_generique, "promptfoo": lire_promptfoo}


def importer_ligne(r):
    debut = time.time_ns()
    span = mlflow.start_span_no_context(
        name=r["outil"], span_type=SpanType.LLM, inputs={"id": r["id"], "question": r["question"]},
        start_time_ns=debut,
    )
    span.set_attribute(SpanAttributeKey.MODEL, r["modele"])
    if r.get("jetons_lus") is not None and r.get("jetons_ecrits") is not None:
        span.set_attribute(SpanAttributeKey.CHAT_USAGE, {
            "input_tokens": r["jetons_lus"], "output_tokens": r["jetons_ecrits"],
            "total_tokens": r["jetons_lus"] + r["jetons_ecrits"],
        })
    if r.get("cout") is not None:
        # Un seul montant connu : le détail entrée et sortie n'est pas dans le fichier
        span.set_attribute(SpanAttributeKey.LLM_COST, {"total_cost": r["cout"]})
    span.set_outputs(r["reponse"])
    if r.get("erreur"):
        span.set_status("ERROR")
    span.end(end_time_ns=debut + int((r.get("secondes") or 0) * 1e9))
    return span.trace_id


def main():
    parseur = argparse.ArgumentParser(description="Range dans MLflow les résultats d'un autre outil")
    parseur.add_argument("fichier", type=Path)
    parseur.add_argument("--format", choices=FORMATS, default="generique")
    args = parseur.parse_args()
    configurer_mlflow()
    mlflow.set_experiment("resultats-importes")

    groupes = defaultdict(list)
    for r in FORMATS[args.format](args.fichier):
        groupes[r["outil"], r["modele"], r.get("passage", 1)].append(r)
    for (outil, modele, passage), lignes in groupes.items():
        # Le type de run fait apparaître l'import dans l'onglet "Evaluation runs"
        with mlflow.start_run(run_name=f"{outil}, {modele}, passage {passage}",
                              tags={"mlflow.runType": "genai_evaluate"}):
            mlflow.log_params({"outil": outil, "modele": modele, "passage": passage, "fichier": args.fichier.name})
            traces = [(importer_ligne(r), r) for r in lignes]
            mlflow.flush_trace_async_logging()
            notes = defaultdict(list)
            for trace_id, r in traces:
                for nom, note in r["notes"].items():
                    mlflow.log_feedback(
                        trace_id=trace_id, name=nom, value=note["valeur"], rationale=note.get("raison"),
                        source=AssessmentSource(source_type="CODE", source_id=outil),
                    )
                    notes[nom].append(float(note["valeur"]))
            secondes = [r["secondes"] for r in lignes if r.get("secondes")]
            mlflow.log_metrics({f"{nom}/mean": statistics.mean(v) for nom, v in notes.items()})
            if secondes:
                mlflow.log_metric("secondes_mediane", statistics.median(secondes))
            totaux = {nom: f"{sum(v):g}/{len(v)}" for nom, v in notes.items()}
            print(f"{outil}, {modele}, passage {passage} : {len(lignes)} réponses, {totaux}")


if __name__ == "__main__":
    main()
