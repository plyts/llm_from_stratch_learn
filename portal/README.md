# Portail du parcours (React)

Source de `guides/index.html` : parcours, saisie des clés, tableau de bord. L'élève n'a pas besoin
de Node : le script compilé, `guides/assets/portal.js`, est commité, puis intégré à la page par
`scripts/build_guides_data.py` (la page s'ouvre seule, hors ligne, même en `file://`).

Pour modifier le portail (Node 22) :

```bash
cd portal
npm ci
npm run typecheck
npm test
npm run build
cd ..
uv run python scripts/build_guides_data.py
```

- `src/lib/` : logique sans DOM, testée sous Node (`test/`) : clés (PBKDF2 puis AES-GCM, comme
  `porte.py open`), lecture du tar, règles du tableau de bord, stockage local.
- `src/components/` : cartes de scénario, champ de clé, tableau de bord, sections fixes.
- Format IIFE (pas de module ES) : un `<script type="module">` est refusé depuis `file://`.
- La CI recompile et vérifie que `guides/assets/portal.js` est identique au fichier commité.
- Licences du code intégré au script : `LICENCES-TIERS.md`.
