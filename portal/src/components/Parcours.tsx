import { useState, type CSSProperties, type FormEvent, type ReactNode } from "react";
import { isSuccess, runKey, type KeyView } from "../keyflow";
import { moduleState, STATE_LABEL, type Module, type Progress, type Scenario } from "../lib/progress";
import { KeyResult } from "./KeyResult";

type Results = Record<string, KeyView>;

/** Les six cartes de scénario, chaque module avec son état et, s'il est verrouillé, son champ de clé. */
export function Parcours({ scenarios, progress }: { scenarios: Scenario[]; progress: Progress }) {
  // Remonté ici : le résultat d'une saisie (et le lien d'aperçu du bloc déchiffré) reste affiché
  // après l'ouverture du module, quand son champ de clé a disparu.
  const [results, setResults] = useState<Results>({});
  const setResult = (id: string, v: KeyView) => setResults((r) => ({ ...r, [id]: v }));
  return (
    <div id="dashboard" className="scenarios" aria-live="polite">
      {scenarios.map((sc) => {
        const scOpen = sc.modules.some((m) => moduleState(m, progress) !== "verrouille");
        return (
          <section
            key={sc.id}
            className="scenario"
            style={{ "--c": sc.couleur } as CSSProperties}
            aria-label={sc.titre}
          >
            <h3>
              {sc.titre}{" "}
              <span className="state" data-state={scOpen ? "en-cours" : "verrouille"}>
                {scOpen ? "ouvert" : "verrouillé"}
              </span>
            </h3>
            <ul>
              {sc.modules.map((mod) => (
                <ModuleItem
                  key={mod.id}
                  mod={mod}
                  progress={progress}
                  result={results[mod.id]}
                  onResult={(v) => setResult(mod.id, v)}
                />
              ))}
            </ul>
          </section>
        );
      })}
    </div>
  );
}

function ModuleItem(props: { mod: Module; progress: Progress; result?: KeyView; onResult: (v: KeyView) => void }) {
  const { mod, progress, result, onResult } = props;
  const st = moduleState(mod, progress);
  const title = `${mod.id} ${mod.titre}`;
  const out = (
    <div className="out" aria-live="polite">
      {result ? <KeyResult view={result} blockId={mod.id} /> : null}
    </div>
  );
  return (
    <li data-module={mod.id}>
      {mod.fichier && st !== "verrouille" ? <a href={mod.fichier}>{title}</a> : title}{" "}
      <span className="state" data-state={st}>
        {STATE_LABEL[st]}
      </span>
      {mod.produit ? null : (
        <>
          {" "}
          <span className="muted">(pas encore produit)</span>
        </>
      )}
      {st === "verrouille" && mod.ouvert_par ? (
        <KeyForm mod={mod} onResult={onResult}>
          {out}
        </KeyForm>
      ) : result ? (
        out
      ) : null}
    </li>
  );
}

function KeyForm(props: { mod: Module; onResult: (v: KeyView) => void; children: ReactNode }) {
  const { mod, onResult, children } = props;
  const [busy, setBusy] = useState(false);
  async function submit(ev: FormEvent<HTMLFormElement>) {
    ev.preventDefault();
    if (busy) return;
    const input = ev.currentTarget.elements.namedItem("cle") as HTMLInputElement;
    setBusy(true);
    const v = await runKey(mod.id, input.value, onResult);
    if (!isSuccess(v)) setBusy(false); // en cas de succès, le formulaire disparaît
  }
  return (
    <form className="keyform" onSubmit={submit}>
      <label className="muted" htmlFor={`k-${mod.id}`}>
        Clé de {mod.ouvert_par}
      </label>
      <input id={`k-${mod.id}`} name="cle" autoComplete="off" spellCheck={false} placeholder="syl-la-bes" />
      <button type="submit" disabled={busy}>
        Entrer la clé
      </button>
      {children}
    </form>
  );
}
