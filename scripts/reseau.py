"""Ouverture HTTP des téléchargeurs, avec nouvelles tentatives.

Hugging Face limite le débit des téléchargements anonymes : après beaucoup de fichiers, il répond
HTTP 429 (« Too Many Requests ») jusqu'à la fin de sa fenêtre de 300 s. Plutôt que de s'arrêter,
on attend et on réessaie : la durée de l'en-tête Retry-After si le serveur la donne, sinon la fin
de la fenêtre annoncée par l'en-tête RateLimit de Hugging Face (« t=185 » : 185 s), sinon 5 s,
10 s, 20 s…
Les erreurs serveur (5xx) et les coupures réseau sont réessayées de même ; une erreur définitive
(404 fichier absent, 403 accès refusé) remonte tout de suite.
"""

from __future__ import annotations

import re
import time
import urllib.error
import urllib.request

ESSAIS = 7  # 6 attentes : 5 + 10 + 20 + 40 + 80 + 160 s, soit environ 5 min sans Retry-After
ATTENTE = 5.0
PLAFOND = 600.0  # jamais plus de 10 min d'attente d'un coup
A_REESSAYER = {429, 500, 502, 503, 504}


def _attente_annoncee(e: urllib.error.HTTPError) -> float | None:
    if not e.headers:
        return None
    valeur = e.headers.get("Retry-After")
    if valeur is not None:
        try:
            return float(valeur)
        except ValueError:  # forme date HTTP : on passe à l'en-tête suivant
            pass
    fenetre = re.search(r"\bt=(\d+)", e.headers.get("RateLimit") or "")
    return float(fenetre[1]) + 1 if fenetre else None


def ouvrir(req, timeout: float = 60, essais: int = ESSAIS, dormir=time.sleep):
    """`urllib.request.urlopen(req, timeout)` qui réessaie les erreurs passagères."""
    for essai in range(essais):
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            if e.code not in A_REESSAYER or essai == essais - 1:
                raise
            cause, pause = f"HTTP {e.code}", _attente_annoncee(e)
        except (urllib.error.URLError, TimeoutError) as e:
            if essai == essais - 1:
                raise
            cause, pause = f"réseau ({e})", None
        pause = min(pause if pause is not None else ATTENTE * 2**essai, PLAFOND)
        print(f"  {cause} : nouvel essai dans {pause:.0f} s ({essai + 2}/{essais})", flush=True)
        dormir(pause)
    raise AssertionError("inatteignable")
