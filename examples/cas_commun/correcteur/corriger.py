"""Corrige une réponse de l'application : « juste », « faux » ou « ne sait pas », et pourquoi.

    python correcteur/corriger.py une minutes-courte "La plus courte a duré 12 minutes."
    python correcteur/corriger.py fichier reponses/chat.jsonl

Bibliothèque standard seulement. Règles reprises de Data-Analyst-Agent
(scripts/mesure_questions_en_etapes.py et mesure_surface_conversationnelle.py), sans changement :
les 60 questions attendent toutes un nombre, donc le cas « la bonne réponse est absent » n'y est pas.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

QUESTIONS = Path(__file__).resolve().parents[1] / "questions" / "questions-60.jsonl"

# L'agent dit qu'il ne sait pas, quelle que soit la tournure.
AVEU = (
    r"\b(ne (contient|contiennent|comporte|figure|dispose|permet|peux|peut|connai|sai|porte)"
    r"|n'(y a|apparai|existe)[a-z]* (pas|aucun)|n'existe|ne figurent"
    r"|n'(est|sont) pas (une (donnee|information)|dans|disponible|present|defini|renseigne|stocke"
    r"|mentionne|fourni|possible|enregistre)"
    r"|n'(ai|a) (pas (pu|trouve|ete|de |d')|aucun)"
    r"|aucune? |absente?s?\b|manqu|impossible|indisponible|sur quelle source|reformule"
    r"|introuvable|n'a pas abouti|precis(e|er|ez) )"
)
# Textes que le code de l'application ajoute à la phrase du modèle.
PIED = "Ce qu'en dit le dictionnaire"
NOTE = "À noter : «"
INACHEVE = "allers-retours autorisés a été atteint"
AJOUTS = re.compile(r"Avertissement sur ce calcul|Ce que le code a calculé")
AVERTISSEMENT = "Avertissement sur"

NOMBRE = re.compile(
    r"(?<![\w.,-])(?:"
    r"\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d+)?"  # 1 757 519,23
    r"|\d{1,3}(?:,\d{3})+(?:\.\d+)?"  # 1,757,519.23
    r"|\d{1,3}(?:\.\d{3})+(?:,\d+)?"  # 1.757.519,23
    r"|\d+(?:[.,]\d+)?"  # 48000, 1757519.23, 3
    r")(?!\w)"
)
# « un » et « une » n'y sont pas : ce sont aussi des articles.
EN_LETTRES = {
    "zero": 0, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6, "sept": 7, "huit": 8,
    "neuf": 9, "dix": 10, "onze": 11, "douze": 12, "treize": 13, "quatorze": 14, "quinze": 15,
    "seize": 16, "vingt": 20, "trente": 30, "quarante": 40, "cinquante": 50, "soixante": 60,
    "cent": 100, "cents": 100, "mille": 1000,
}  # fmt: skip


def sans_accents(texte: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKD", texte.lower()) if not unicodedata.combining(c)
    )


def a_plat(texte: str) -> str:
    """Sans accents ni gras, apostrophes droites : ce que lisent les motifs."""
    return re.sub(r"[*`_]", "", sans_accents(texte.replace("\u2019", "'")))


def nombres(texte: str) -> list[float]:
    """Les nombres du texte, à la française comme à l'anglaise, en chiffres ou en lettres."""
    trouves = []
    for brut in NOMBRE.findall(texte):
        n = re.sub(r"\s", "", brut)
        if "," in n and "." in n:  # le dernier séparateur est le décimal
            if n.rindex(".") > n.rindex(","):
                n = n.replace(",", "")
            else:
                n = n.replace(".", "").replace(",", ".")
        elif re.search(r",\d{1,2}$", n):
            n = n.replace(",", ".")
        elif re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", n):  # séparateur de milliers seul
            n = n.replace(",", "").replace(".", "")
        try:
            trouves.append(float(n))
        except ValueError:  # « 3,1416 » : ignoré, comme dans l'original
            continue
    mots = re.sub(r"[^a-z0-9_]+", " ", sans_accents(texte).replace("\\", "")).split()
    return trouves + [float(EN_LETTRES[m]) for m in mots if m in EN_LETTRES]


def tolerance(attendu: float) -> float:
    """Tolérance d'arrondi : une unité affichée au plus, bien moins pour un petit nombre."""
    return 0.005 if attendu < 1 else 0.05 if attendu < 10 else 0.15 if attendu < 100 else 0.6


def ce_qui_manque(regle: dict, texte: str) -> str:
    """Vide si le texte porte tous les faits attendus et aucune valeur de piège."""
    lus = nombres(texte)
    for ecritures in regle["nombres"]:
        if not any(abs(v - c) <= tolerance(c) for v in lus for c in ecritures):
            return f"{ecritures[0]:g} absent"
    plat = a_plat(texte)
    for motif in regle["motifs"]:
        if not re.search(motif, plat):
            return f"« {motif[:40]} » absent"
    for interdit in regle["interdits"]:
        if any(abs(v - interdit) <= 0.1 for v in lus):
            return f"{interdit:g} : valeur du piège"
    return ""


def corriger(
    question: dict,
    reponse: str,
    tableaux: list[str] | None = None,
    erreur: str | None = None,
    trace: list[str] | None = None,
) -> dict:
    """{"verdict", "raison", "avertie"}. Les tableaux affichés comptent : l'utilisateur les voit."""
    avertie = AVERTISSEMENT in reponse

    def rendre(verdict: str, raison: str) -> dict:
        return {"verdict": verdict, "raison": raison, "avertie": avertie}

    if erreur:
        return rendre("ne sait pas", f"erreur : {erreur}")
    phrase = reponse.split(PIED)[0].partition(NOTE)[0]
    if INACHEVE in phrase:
        return rendre("ne sait pas", "plafond d'allers-retours, résultat dit non confirmé")
    manque = ce_qui_manque(question["correction"], phrase + "\n" + "\n".join(tableaux or []))
    if not manque:
        return rendre("juste", "")
    if "faits servis tels quels" in "\n".join(trace or []) or re.search(
        AVEU, a_plat(AJOUTS.split(phrase)[0])
    ):
        return rendre("ne sait pas", manque)
    return rendre("faux", manque)


def lire(chemin: Path) -> list[dict]:
    return [json.loads(x) for x in chemin.read_text(encoding="utf-8").splitlines() if x.strip()]


def charger_questions(chemin: Path = QUESTIONS) -> dict[str, dict]:
    return {q["id"]: q for q in lire(chemin)}


def corriger_ligne(questions: dict[str, dict], r: dict) -> dict:
    """Corrige une ligne au format de reponses/ (celui que rend aussi l'adaptateur)."""
    return corriger(
        questions[r["id"]], r["reponse"], r.get("tableaux"), r.get("erreur"), r.get("trace")
    )


def main() -> None:
    parseur = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    actions = parseur.add_subparsers(dest="action", required=True)
    p = actions.add_parser("une", help="une question, une réponse")
    p.add_argument("id")
    p.add_argument("reponse")
    p = actions.add_parser("fichier", help="un fichier de réponses, score par passage")
    p.add_argument("chemin", type=Path)
    args = parseur.parse_args()
    questions = charger_questions()
    if args.action == "une":
        if args.id not in questions:
            parseur.error(f"question inconnue : {args.id}")
        rendu = {"attendu": questions[args.id]["attendu"]} | corriger(questions[args.id], args.reponse)
        print(json.dumps(rendu, ensure_ascii=False))
        return
    passages = defaultdict(dict)
    for r in lire(args.chemin):
        if r["id"] in passages[r.get("passage", 1)]:
            parseur.error(f"{r['id']} apparaît deux fois au passage {r.get('passage', 1)}")
        passages[r.get("passage", 1)][r["id"]] = corriger_ligne(questions, r)
    if not passages:
        parseur.error("aucune réponse dans ce fichier")
    for n, lot in sorted(passages.items()):
        justes = sum(c["verdict"] == "juste" for c in lot.values())
        sures = sum(c["verdict"] == "faux" and not c["avertie"] for c in lot.values())
        print(f"passage {n} : {justes} justes sur {len(lot)}, {sures} fausses sans avertissement")
        for cle, c in lot.items():
            if c["verdict"] != "juste":
                print(f"    {cle} : {c['verdict']}, {c['raison']}")


if __name__ == "__main__":
    main()
