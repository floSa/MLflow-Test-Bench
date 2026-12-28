"""
passerelle_example.py - La passerelle vers les modèles (AI Gateway) et ses budgets
==================================================================================

La passerelle fait partie du serveur MLflow. Les applications appellent MLflow, et MLflow appelle
le modèle : elles ne voient plus ni la clé ni l'adresse du fournisseur.
- secret : la clé du fournisseur, chiffrée en base et jamais réaffichée
- point d'accès : un nom stable ; le modèle derrière change sans toucher aux applications
- secours : si le premier modèle ne répond pas, le suivant prend la suite
- budget : au-delà du montant, la passerelle refuse (REJECT) ou prévient (ALERT)
- bac à sable de l'interface ("Playground") : il passe par ces points d'accès

MLflow 3.19 n'a pas de fonction Python publique pour la configurer : ce script utilise l'API
REST, comme l'interface.

Prérequis:
---------
Dans .env, si le serveur de modèles est local : MLFLOW_GATEWAY_API_BASE_ALLOWED_SCHEMES=http,https
et MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS=true. Et le conteneur mlflow doit joindre ce serveur.

Exécution:
---------
docker compose exec -e LLM_BASE_URL=http://llm-central:8080/v1 -e LLM_MODEL=chat -e LLM_API_KEY \\
    runner python passerelle_example.py

Interface MLflow:
----------------
Mode "GenAI" : menus "AI Gateway" et "Playground"
"""

import json
import os
import time
from pathlib import Path

import mlflow
import requests
from openai import APIStatusError, OpenAI

import assistant_modele

MLFLOW = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
QUESTION = [{"role": "user", "content": "Écris le mot bonjour, rien d'autre."}]
BUDGET = float(os.getenv("BUDGET_DOLLARS", "0.00001"))  # minuscule, pour voir le refus


def api(chemin, corps=None):
    adresse = f"{MLFLOW}/api/3.0/mlflow/gateway/{chemin}"
    reponse = requests.post(adresse, json=corps, timeout=30) if corps else requests.get(adresse, timeout=30)
    if not reponse.ok:
        raise SystemExit(f"{chemin} : {reponse.status_code} {reponse.text[:300]}")
    return reponse.json()


def effacer_essais():
    """Repart de zéro : relancer le script ne laisse ni doublon ni ancien budget."""
    for famille, liste, cle, nom in [
        ("budgets", "budget_policies", "budget_policy_id", None),
        ("endpoints", "endpoints", "endpoint_id", "name"),
        ("model-definitions", "model_definitions", "model_definition_id", "name"),
        ("secrets", "secrets", "secret_id", "secret_name"),
    ]:
        for objet in api(f"{famille}/list").get(liste, []):
            if nom is None and objet.get("created_by") == "tutoriel" or nom and objet[nom].startswith("tuto-"):
                requests.delete(f"{MLFLOW}/api/3.0/mlflow/gateway/{famille}/delete", json={cle: objet[cle]}, timeout=30).raise_for_status()


def creer_modele(nom, adresse):
    """Un secret (clé et adresse), et une définition de modèle qui l'utilise."""
    secret = api("secrets/create", {
        "secret_name": f"tuto-{nom}",
        "secret_value": {"api_key": os.environ["OPENAI_API_KEY"]},
        "provider": "openai",
        "auth_config": {"api_base": adresse},
    })["secret"]
    print(f"Secret tuto-{nom} : gardé chiffré, relu {secret.get('masked_values')}")
    return api("model-definitions/create", {
        "name": f"tuto-{nom}", "secret_id": secret["secret_id"],
        "provider": "openai", "model_name": assistant_modele.MODELE,
    })["model_definition"]["model_definition_id"]


def appeler(client, point):
    reponse = client.chat.completions.create(model=point, messages=QUESTION, temperature=0, max_tokens=300,
                                             extra_body=assistant_modele.OPTIONS)
    return reponse.choices[0].message.content, reponse.usage.total_tokens


def main():
    # Sans prix connu, chaque appel compte pour zéro : le budget existe mais n'arrête rien
    prix = json.loads(Path(__file__).with_name("catalogue_prix").joinpath("openai.json").read_text())["models"]
    if assistant_modele.MODELE not in prix:
        raise SystemExit(f"{assistant_modele.MODELE} : ajoutez son prix à catalogue_prix/openai.json")
    effacer_essais()
    bon = creer_modele("modele", assistant_modele.URL_LLM)
    en_panne = creer_modele("en-panne", "http://runner:9/v1")  # personne n'écoute à cette adresse

    direct = api("endpoints/create", {
        "name": "tuto-assistant", "usage_tracking": True,
        "model_configs": [{"model_definition_id": bon, "linkage_type": "PRIMARY", "weight": 1}],
    })["endpoint"]
    api("endpoints/create", {
        "name": "tuto-avec-secours", "usage_tracking": True,
        "model_configs": [
            {"model_definition_id": en_panne, "linkage_type": "PRIMARY", "weight": 1},
            {"model_definition_id": bon, "linkage_type": "FALLBACK", "fallback_order": 1},
        ],
        "fallback_config": {"strategy": "SEQUENTIAL", "max_attempts": 1},
    })

    # L'application ne connaît que MLflow : la clé donnée ici ne sert à rien
    client = OpenAI(base_url=f"{MLFLOW}/gateway/mlflow/v1", api_key="inutile", max_retries=0)
    print("\n--- Appel par la passerelle ---")
    print("tuto-assistant :", appeler(client, "tuto-assistant"))
    print("tuto-avec-secours, premier modèle en panne :", appeler(client, "tuto-avec-secours"))

    print(f"\n--- Budget de {BUDGET} dollar par jour, avec refus ---")
    api("budgets/create", {
        "budget_unit": "USD", "budget_amount": BUDGET, "duration": {"unit": "DAYS", "value": 1},
        "target_scope": "ENDPOINT", "target_value": direct["endpoint_id"],
        "budget_action": "REJECT", "created_by": "tutoriel",
    })
    for numero in range(1, 31):
        try:
            appeler(client, "tuto-assistant")
        except APIStatusError as refus:
            if refus.status_code != 429:
                raise
            print(f"Appel {numero} refusé : {refus.status_code} {refus.response.text[:200]}")
            break
        time.sleep(1)
    else:
        raise SystemExit("Budget jamais appliqué en 30 appels")
    print("Dépense suivie :", api("budgets/windows").get("windows"))
    mlflow.flush_trace_async_logging()


if __name__ == "__main__":
    main()
