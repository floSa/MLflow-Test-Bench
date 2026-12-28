"""
conversation_example.py - Évaluer une conversation, pas seulement une réponse
=============================================================================

Chaque message donne une trace ; un identifiant de session les réunit. Les juges de
conversation lisent alors l'échange entier.
- mlflow.update_current_trace(session_id=...) : rattache la trace à sa conversation
- ConversationCompleteness, UserFrustration : des juges fournis, une note par conversation
- @scorer avec un argument session : un correcteur de conversation en code
- ConversationSimulator : un LLM joue l'utilisateur, avec un but à atteindre

Exécution:
---------
docker compose exec -e LLM_BASE_URL=http://llm-central:8080/v1 -e LLM_MODEL=chat -e LLM_API_KEY \\
    -e LLM_JUDGE=gemma-4-26b-lite runner python conversation_example.py

Interface MLflow:
----------------
Mode "GenAI", expérience "genai-conversation" : onglet "Sessions"
"""

import os
import uuid

os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_WORKERS", "1")
os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_SCORER_WORKERS", "1")

import mlflow
from mlflow.genai.scorers import ConversationCompleteness, UserFrustration, scorer
from mlflow.genai.simulators import ConversationSimulator
from openai import OpenAI

from assistant_modele import MODELE, OPTIONS
from comparaison_example import CONSIGNE
from sklearn_example import configurer_mlflow

JUGE = f"openai:/{os.getenv('LLM_JUDGE') or MODELE}"
# Le deuxième message n'a de sens qu'avec le premier : c'est ce qu'une question seule ne teste pas
ECHANGE = [
    ("Combien de commandes Lopez a-t-il passées ?", ("2", "deux")),
    ("Et pour quel montant au total ?", ("1968",)),
    ("Et Dupré ?", ("685",)),
]


@mlflow.trace
def repondre(messages, mlflow_session_id=None, **_):
    """Reçoit tout l'historique : le serveur de modèles, lui, ne retient rien d'un appel à l'autre."""
    mlflow.update_current_trace(session_id=mlflow_session_id)
    reponse = OpenAI().chat.completions.create(
        model=MODELE, temperature=0, max_tokens=300, extra_body=OPTIONS,
        messages=[{"role": "system", "content": CONSIGNE}, *messages],
    )
    return reponse.choices[0].message.content or ""


@scorer
def montants_justes(session):
    """Correcteur de conversation : part des messages dont la réponse porte le nombre, en chiffres ou en lettres."""
    attendus = dict(ECHANGE)
    notes = []
    for trace in session:
        question = trace.data.spans[0].inputs["messages"][-1]["content"]
        if question in attendus:
            texte = str(trace.data.spans[0].outputs).replace("\u202f", "").replace("\u00a0", "").replace(" ", "")
            notes.append(any(forme in texte for forme in attendus[question]))
    return sum(notes) / len(notes) if notes else None


def main():
    configurer_mlflow()
    mlflow.set_experiment("genai-conversation")
    mlflow.openai.autolog()

    print("--- Une conversation écrite d'avance ---")
    session, messages = f"conv-{uuid.uuid4().hex[:8]}", []
    for question, _ in ECHANGE:
        messages.append({"role": "user", "content": question})
        texte = repondre(messages, mlflow_session_id=session)
        messages.append({"role": "assistant", "content": texte})
        print(f"{question}\n-> {texte}")
    mlflow.flush_trace_async_logging()

    traces = mlflow.search_traces(filter_string=f"metadata.`mlflow.trace.session` = '{session}'", return_type="list")
    resultat = mlflow.genai.evaluate(
        data=traces,
        scorers=[montants_justes, ConversationCompleteness(model=JUGE), UserFrustration(model=JUGE)],
    )
    print(f"Session {session}, {len(traces)} messages : {resultat.metrics}")

    print("\n--- Une conversation simulée ---")
    simulateur = ConversationSimulator(
        test_cases=[{
            "goal": "Savoir quel client a dépensé le plus en commandes livrées, puis le détail de ses commandes",
            "persona": "Gérant pressé, qui écrit en français par messages très courts",
        }],
        max_turns=3,
        user_model=JUGE,
    )
    resultat = mlflow.genai.evaluate(
        data=simulateur, predict_fn=repondre, scorers=[ConversationCompleteness(model=JUGE)]
    )
    for trace in mlflow.search_traces(run_id=resultat.run_id, return_type="list")[::-1]:
        dernier = trace.data.spans[0].inputs["messages"][-1]["content"]
        print(f"{dernier}\n-> {trace.data.spans[0].outputs}")
    print(resultat.metrics)


if __name__ == "__main__":
    main()
