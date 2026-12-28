"""
assistant_modele.py - Le code de l'assistant LLM
================================================

Un petit assistant répond à des questions sur le dataset Wine à partir de fiches.
MLflow enregistre ce fichier tel quel ("models from code") : l'assistant se sert ensuite
comme n'importe quel modèle. Il est utilisé par genai_example.py.

Le LLM vient de n'importe quel serveur compatible OpenAI (Ollama, LLM-Service, vLLM,
llama.cpp...), et le prompt vient du registre de prompts : le changer ne demande pas de redéployer le code.
"""

import json
import os

import mlflow
from mlflow.entities import SpanType
from openai import OpenAI

# N'importe quel serveur compatible OpenAI : LLM_BASE_URL, LLM_MODEL, et LLM_API_KEY s'il
# demande une clé. Sans ces variables, un Ollama local, avec les anciens noms OLLAMA_*.
URL_LLM = os.getenv("LLM_BASE_URL") or os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434/v1"
MODELE = os.getenv("LLM_MODEL") or os.getenv("OLLAMA_MODEL") or "gemma4:e4b"
# Réglages propres au serveur, en JSON. Exemple, pour couper la réflexion d'un modèle servi par
# llama.cpp ou vLLM : {"chat_template_kwargs": {"enable_thinking": false}}
OPTIONS = json.loads(os.getenv("LLM_OPTIONS") or "{}")
# Les prompts et les modèles partagent les mêmes noms : celui-ci doit rester distinct
PROMPT = "assistant-wine-prompt"

# Le client OpenAI lit OPENAI_BASE_URL, les juges OPENAI_API_BASE. Ollama ignore la clé, mais
# le client en exige une. La clé reste dans l'environnement : elle n'est jamais enregistrée.
os.environ["OPENAI_BASE_URL"] = URL_LLM
os.environ["OPENAI_API_BASE"] = URL_LLM
os.environ["OPENAI_API_KEY"] = os.getenv("LLM_API_KEY") or "ollama"

FICHES = {
    "classes": "Le dataset Wine contient 3 classes de vins : class_0, class_1 et class_2.",
    "caractéristiques": "Chaque vin est décrit par 13 caractéristiques chimiques, dont l'alcool et le magnésium.",
    "échantillons": "Le dataset Wine contient 178 échantillons.",
}

# Ajoute à la trace un span par appel au LLM : messages, réponse, jetons
mlflow.openai.autolog()


@mlflow.trace(span_type=SpanType.RETRIEVER)
def chercher_fiche(question):
    """Renvoie la fiche dont le titre apparaît dans la question."""
    return next((fiche for titre, fiche in FICHES.items() if titre in question.lower()), "")


@mlflow.trace
def repondre(question):
    """Répond à une question : la fiche d'abord, le LLM ensuite (deux spans de la trace)."""
    fiche = chercher_fiche(question)
    # L'alias désigne la version en production ; MLflow la garde en cache
    prompt = mlflow.genai.load_prompt(f"prompts:/{PROMPT}@production")
    reponse = OpenAI().chat.completions.create(
        model=MODELE,
        # Le plus reproductible possible : deux évaluations restent comparables
        temperature=0,
        extra_body=OPTIONS,
        messages=[
            {"role": "system", "content": prompt.format(fiche=fiche)},
            {"role": "user", "content": question},
        ],
    )
    return reponse.choices[0].message.content


class Assistant(mlflow.pyfunc.PythonModel):
    """L'interface de service : une liste de questions, une liste de réponses."""

    # Les annotations donnent la signature, sans appeler le LLM à l'enregistrement
    def predict(self, context, model_input: list[str], params=None) -> list[str]:
        return [repondre(question) for question in model_input]


mlflow.models.set_model(Assistant())
