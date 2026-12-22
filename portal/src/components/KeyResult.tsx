import type { KeyView } from "../keyflow";

/** Message affiché sous un module après la saisie d'une clé (mêmes textes que l'ancien portail). */
export function KeyResult({ view, blockId }: { view: KeyView; blockId: string }) {
  const openCmd = <code>python porte.py open {blockId} &lt;clé&gt;</code>;
  switch (view.kind) {
    case "step":
      return <>{view.text}</>;
    case "no-gate":
      return <>Aucune porte connue pour ce bloc.</>;
    case "bad":
      return (
        <>
          <span className="status error">ERROR</span> Clé incorrecte (essai {view.essais}).
        </>
      );
    case "error":
      return (
        <>
          <span className="status error">ERROR</span> Vérification ou ouverture impossible dans ce
          navigateur : {view.message}. Lance {openCmd}.
        </>
      );
    case "not-produced":
      return (
        <>
          <span className="status pass">PASS</span> Clé correcte. Ce bloc n'est pas encore produit : il
          apparaîtra déverrouillé dès sa publication.
        </>
      );
    case "missing":
      return (
        <>
          <span className="status warn">WARN</span> Clé correcte, mais le bloc chiffré est introuvable :
          ouvre la page depuis le dossier <code>guides/</code> du dépôt (fichier{" "}
          <code>assets/locked/{blockId}.js</code>), ou lance {openCmd}.
        </>
      );
    case "opened":
      return (
        <>
          <span className="status pass">PASS</span> Bloc déchiffré : {view.nfiles} fichier(s). Pour
          l'installer dans le dépôt : {openCmd}.{" "}
          {view.html && view.previewUrl ? (
            <a href={view.previewUrl} target="_blank" rel="noopener">
              Ouvrir {view.html}
            </a>
          ) : null}
        </>
      );
  }
}
