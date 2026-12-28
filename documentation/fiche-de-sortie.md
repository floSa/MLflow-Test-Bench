# Fiche de sortie : MLflow, version 3.19.0, 28 décembre 2026

Quel modèle prendre pour une application qui interroge une base de données et répond par un chiffre ?
Cette fiche a les mêmes lignes que celles des autres bancs d'essai qui partagent ces 60 questions.
Pour la refaire : `docker compose exec runner python cas_commun_example.py --dossier par-le-web`.

**Résultat : `gemma-4-26b-lite`**, le seul au-dessus du seuil, avec 57 justes sur 60.

## Règle de choix, écrite avant toute mesure

1. **Suffisant** : au moins **54 justes sur 60 (90 %) au moins bon de deux passages** complets.
2. **Choisi** : parmi les suffisants, celui qui prend le moins de mémoire sur la carte ; à moins de 500 Mio
   d'écart, le plus rapide (médiane des secondes par question).
3. Aucun suffisant : on le dit, on ne baisse pas le seuil.

## Conditions

| | |
|---|---|
| Application | Data-Analyst-Agent, version `979293b` |
| Questions | 60, deux passages, une à la fois |
| Réponses | enregistrées : obtenues par l'adresse web de l'application, puis importées dans MLflow |
| Verdicts | `correcteur/corriger.py`, le correcteur commun, appelé par un `@scorer` de MLflow |
| Carte, autres modèles chargés | 16 380 Mio. Mémoire relevée sans autre modèle ; pendant les réponses, non relevé : de petits modèles du même serveur pouvaient être chargés |
| Modèle juge utilisé, où il tourne, taux d'accord avec les verdicts connus | aucun pour ces scores. Essayé à part : `gemma-4-26b-lite`, en local, sur 60 réponses de `chat` : 57 accords sur 60 avec le juge fourni `Correctness`, 59 sur 60 avec un juge maison |

## Résultats

| Mesure | `chat` | `gemma-4-e4b` | `gemma-4-26b-lite` | Origine |
|---|---|---|---|---|
| Justes sur 60, passage 1 | 47 | 43 | 57 | donné par l'outil : moyenne `juste/mean` du run |
| Justes sur 60, passage 2 | 47 | 43 | 57 | donné par l'outil |
| **Justes sur 60, au moins bon passage** | **47** | **43** | **57** | calculé à part : minimum des deux runs |
| Secondes par question, médiane, une question à la fois | 12,7 | 8,0 | 11,1 | calculé à part, sur les réponses importées ; passage 1 à score égal |
| Jetons lus par question, moyenne | 29 201 | 23 402 | 21 365 | calculé à part : MLflow les donne par réponse, pas en moyenne dans le run |
| Jetons écrits par question, moyenne | 813 | 450 | 348 | calculé à part, de même |
| Coût en dollars pour 60 questions (0 en local, hors électricité) | 0 | 0 | 0 | sans calcul : modèles locaux, aucun prix dans MLflow |
| Mémoire de la carte, modèle seul, Mio | 5 293 | 5 180 | 13 616 | calculé à part : `nvidia-smi`, MLflow ne la mesure pas |
| Utilisateurs simultanés | non mesuré | non mesuré | non mesuré | MLflow ne simule pas d'utilisateurs |
| Pannes, questions reposées | 0 | 0 | 0 | relevé pendant la mesure, puis importé |

- **Moins bon passage** : le plus petit des deux scores, jamais leur somme ni leur moyenne.
- **Hasard** : face à `chat`, l'écart de `gemma-4-26b-lite` est net (p = 0,002) ; celui de
  `gemma-4-e4b` ne l'est pas (p = 0,45). Donné par l'outil, avec `compare_evaluations`.

## Modèles gratuits d'OpenRouter

Règle écrite avant toute réponse : un tri sur 10 questions, et la mesure complète à partir de 8 justes.

| Modèle | Tri | Suite |
|---|---|---|
| Nemotron 3 Nano Omni (30 milliards) | 6 justes sur 10 | ne continue pas |
| LFM 3 (1,7 milliard) | 3 échecs dans ses 6 premières réponses, donc 7 sur 10 au mieux | ne continue pas ; réponses non copiées ici |
| Flint v1.1 (39,8 milliards) | 3 justes sur 5, tri non fini au 28 décembre 2026 | **à faire** |

## Lecture

- **Modèle choisi par la règle** : `gemma-4-26b-lite`, seul suffisant. La mémoire ne départage donc pas.
- **L'outil retrouve-t-il 46 et 57 ?** Oui, écart nul, question par question, sur les 240 réponses
  déjà notées du dossier `enregistrees`. Les 47 de `chat` ci-dessus viennent d'une nouvelle mesure.
- **Export des résultats** : `mlflow.search_traces()` les rend en tableau pandas, l'API REST en JSON.
  MLflow reçoit aussi ceux des autres outils : [tableau des formats](../TUTORIAL.md#recevoir-les-résultats-dun-autre-outil).
- **Ce que l'outil ne sait pas faire** : réunir plusieurs passages en un score, donner une médiane,
  mesurer la mémoire de la carte, simuler des utilisateurs.
- **Non vérifié** : le nombre d'utilisateurs simultanés, un juge indépendant, le tri de Flint v1.1.
