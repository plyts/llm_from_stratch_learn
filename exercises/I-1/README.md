# I-1 — Page blanche et porte

1. Crée tes fichiers (squelette : signatures et docstrings seulement) :

   ```bash
   uv run python porte.py init I-1
   ```

2. Lis les énoncés de la porte (les indices s'ouvrent après 3 échecs sur un exercice) :

   ```bash
   uv run python porte.py enonce I-1
   ```

3. Écris ton code dans `exercises/I-1/porte_i1.py` sans regarder `python/portelib/solutions/`.
   Commande unique, même suite de tests que la référence :

   ```bash
   uv run pytest exercises/I-1 -q
   ```

4. Remplis `exercises/I-1/reponses.toml`, puis teste la porte :

   ```bash
   uv run python porte.py check I-1
   ```

5. Remets les fragments dans l'ordre des sections du guide I-1 et ouvre le bloc suivant :

   ```bash
   uv run python porte.py open I-2 <clé>
   ```

Chronomètre ta page blanche et note le temps dans le tableau de bord (`guides/index.html`).
