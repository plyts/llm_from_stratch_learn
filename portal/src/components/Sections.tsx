// Sections sans état du portail (texte repris de l'ancienne page guides/index.html).

const COULEURS: [string, string, string][] = [
  ["Installation", "#64748B", "#fff"],
  ["S1", "#2563EB", "#fff"],
  ["S2", "#EAB308", "#422006"],
  ["S3", "#16A34A", "#052e16"],
  ["S4", "#EA580C", "#1c0a03"],
  ["S5", "#7C3AED", "#fff"],
];

export function Mission() {
  return (
    <section id="mission">
      <h2>
        Mission <span className="proof" data-s="propose">PROPOSÉ</span>
      </h2>
      <p>
        Un parcours en six blocs de couleur : Installation, puis S1 à S5. GPT-2 sert de fil conducteur.
        On le construit pièce par pièce en PyTorch, on le compare aux tenseurs dorés et à Hugging Face,
        puis on passe aux architectures modernes. On réécrit ensuite le tout en Rust, et on termine par
        le post-training (SFT, LoRA, DPO, GRPO).
      </p>
      <div className="box attention">
        <span className="box-title">Verrou pédagogique</span>
        Les clés de passage sont un verrou pédagogique, pas une sécurité forte. Le code et les solutions
        de référence sont dans le dépôt, car la CI en a besoin pour prouver que chaque porte s'ouvre. Tu
        t'engages à ne pas les lire avant d'avoir réussi.
      </div>
    </section>
  );
}

export function ParcoursIntro() {
  return (
    <p>
      Chaque bloc s'ouvre avec la clé du bloc précédent. Quand tu réussis un exercice de porte, il révèle
      une ou deux syllabes. Remets-les dans l'ordre logique du module, joins-les par des tirets et
      saisis la clé ci-dessous ou dans <code>python porte.py open</code>. La vérification se fait hors
      ligne (PBKDF2-SHA256 puis AES-256-GCM, via WebCrypto).
    </p>
  );
}

export function TableauIntro() {
  return (
    <p>
      Tes données restent dans ce navigateur (localStorage). Exporte-les régulièrement, puis commite le
      fichier dans <code>progress/progress.json</code>. Un module est validé quand ses quatre épreuves
      sont réussies : page blanche à 100 %, Anki J+1 ≥ 90 %, explication ≥ 16/20 et récitation exacte.
      Les révisions J+7 et J+30 se poursuivent en arrière-plan sans bloquer la clé.
    </p>
  );
}

const STATUTS: [string | null, string, string][] = [
  ["verifie", "EXÉCUTÉ ET VÉRIFIÉ", "Exécuté par l'IA ; le résultat correspond à l'attendu."],
  ["anomalie", "EXÉCUTÉ AVEC ANOMALIE", "Exécuté ; un écart subsiste et il est décrit."],
  ["utilisateur", "EXÉCUTÉ PAR L'UTILISATEUR", "Exécuté par l'élève, capture fournie."],
  [null, "DOCUMENTÉ PAR UNE SOURCE", "Fait tiré d'une source citée (lien + date)."],
  [null, "DÉDUIT", "Raisonnement sans exécution."],
  ["propose", "PROPOSÉ", "Suggestion non validée par l'élève."],
  ["non-teste", "NON TESTÉ", "Pas encore exécuté."],
  [null, "NON RÉALISABLE", "Impossible dans l'environnement disponible."],
];

export function Statuts() {
  return (
    <section id="statuts">
      <h2>Statuts de preuve</h2>
      <table>
        <thead>
          <tr>
            <th>Statut</th>
            <th>Sens</th>
          </tr>
        </thead>
        <tbody>
          {STATUTS.map(([s, label, sens]) => (
            <tr key={label}>
              <td>
                <span className="proof" data-s={s ?? undefined}>
                  {label}
                </span>
              </td>
              <td>{sens}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p>
        Statuts de test : <span className="status pass">PASS</span> <span className="status warn">WARN</span>{" "}
        <span className="status error">ERROR</span> <span className="status skip">SKIP</span>. Chaque
        statut a sa propre icône et son libellé, donc il reste lisible sans la couleur.
      </p>
    </section>
  );
}

export function Couleurs() {
  return (
    <section id="couleurs">
      <h2>
        Couleurs et contraste <span className="proof" data-s="verifie">EXÉCUTÉ ET VÉRIFIÉ</span>
      </h2>
      <p>
        La mesure est automatique : <code>tests/ui/run-ui-tests.mjs</code> parcourt chaque texte visible,
        dans les deux thèmes, et calcule son ratio de contraste WCAG avec le fond réel. Les ratios mesurés
        sont publiés dans <a href="../captures/raw/CAP-TEST-UI-CONTRAST.txt">CAP-TEST-UI-CONTRAST</a>.
      </p>
      <p>
        {COULEURS.map(([nom, bg, fg]) => (
          <span key={nom}>
            <span className="chip" style={{ background: bg, color: fg, borderColor: bg }}>
              {`${nom} ${bg}`}
            </span>{" "}
          </span>
        ))}
      </p>
    </section>
  );
}
