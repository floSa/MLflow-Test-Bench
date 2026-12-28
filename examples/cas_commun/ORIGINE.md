# D'où viennent ces fichiers

Copie minimale du « socle » commun à plusieurs bancs d'essai (promptfoo, DeepEval, EvalScope, MLflow,
Langfuse, llmfit), pour que ce dépôt se suffise à lui-même. Bases de données et clients inventés.

| Fichier | Contenu |
|---|---|
| `questions/questions-60.jsonl` | 60 questions chiffrées, leur réponse attendue et la règle de correction |
| `correcteur/corriger.py` | le correcteur commun, copié sans changement (bibliothèque standard seulement) |
| `reponses/enregistrees/` | réponses déjà obtenues de `chat` (Qwen3.5-4B) et `gemma-4-26b-lite`, deux passages |
| `reponses/par-le-web/` | réponses de `chat`, `gemma-4-e4b` et `gemma-4-26b-lite`, obtenues par l'adresse web de l'application le 28 décembre 2026, une question à la fois, deux passages |
| `reponses/gratuits/` | tri des modèles gratuits d'OpenRouter sur 10 questions : Nemotron 3 Nano Omni seulement, les autres tris n'étant pas finis |

L'application interrogée est Data-Analyst-Agent, version `979293b` : elle choisit une base, écrit une
requête, calcule et répond. Les réponses ne sont donc pas celles d'un modèle seul.

Ces copies ne se modifient pas ici : `test_assistant.py` vérifie que les 240 verdicts connus de
`enregistrees/` sont toujours rendus à l'identique.
