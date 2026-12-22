import { useRef, type ChangeEvent } from "react";
import { progressStore } from "../env";
import { moduleState, parseProgress, revisionDates, type Progress, type Scenario } from "../lib/progress";

interface Field {
  f: string;
  label: string;
  type: "date" | "number" | "checkbox";
  min?: number;
  max?: number;
  step?: number;
}

// Colonnes saisies par l'élève (l'ordre est celui de l'en-tête du tableau).
const FIELDS: Field[] = [
  { f: "debut", label: "début", type: "date" },
  { f: "page_blanche_min", label: "page blanche (min)", type: "number", min: 0 },
  { f: "quiz", label: "quiz %", type: "number", min: 0, max: 100 },
  { f: "anki_j1", label: "Anki J+1 %", type: "number", min: 0, max: 100 },
  { f: "anki_j7", label: "Anki J+7 %", type: "number", min: 0, max: 100 },
  { f: "anki_j30", label: "Anki J+30 %", type: "number", min: 0, max: 100 },
  { f: "explication", label: "explication /20", type: "number", min: 0, max: 20, step: 0.5 },
  { f: "recitation", label: "récitation", type: "checkbox" },
];

function readInput(inp: HTMLInputElement): string | number | boolean | null {
  if (inp.type === "checkbox") return inp.checked;
  if (inp.type === "number") return inp.value === "" ? null : Number(inp.value);
  return inp.value;
}

function update(moduleId: string, f: string, value: string | number | boolean | null): void {
  const p = progressStore.load();
  const m = (p.modules[moduleId] = p.modules[moduleId] ?? {});
  m[f] = value;
  progressStore.save(p);
}

/**
 * Tableau de bord des modules ouverts. Champs non contrôlés (defaultValue) : React ne réécrit
 * pas un nombre en cours de frappe (« 16. » avant « 16.5 »). `generation` change à l'import
 * d'un fichier : les lignes sont alors recréées avec les valeurs importées.
 */
export function ProgressTable(props: {
  scenarios: Scenario[];
  progress: Progress;
  generation: number;
  onImported: (ok: boolean) => void;
}) {
  const { scenarios, progress, generation, onImported } = props;
  const fileInput = useRef<HTMLInputElement>(null);
  const mods = scenarios.flatMap((s) => s.modules).filter((m) => moduleState(m, progress) !== "verrouille");

  function exportJson() {
    const data = JSON.stringify(progressStore.load(), null, 1);
    window.__lastExport = data; // lu par les tests de l'interface
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([data], { type: "application/json" }));
    a.download = "progress.json";
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  async function importJson(ev: ChangeEvent<HTMLInputElement>) {
    const f = ev.currentTarget.files?.[0];
    if (!f) return;
    try {
      progressStore.save(parseProgress(await f.text()));
      onImported(true);
    } catch {
      onImported(false);
    }
    if (fileInput.current) fileInput.current.value = ""; // le même fichier peut être réimporté
  }

  return (
    <>
      <table>
        <thead>
          <tr>
            <th>Module</th>
            <th>Début</th>
            <th>Page blanche (min)</th>
            <th>Quiz %</th>
            <th>Anki J+1 %</th>
            <th>Anki J+7 %</th>
            <th>Anki J+30 %</th>
            <th>Explication /20</th>
            <th>Récitation</th>
            <th>Révisions (J+1 · J+7 · J+30)</th>
            <th>Clé</th>
          </tr>
        </thead>
        <tbody id="progress-rows">
          {mods.map((mod) => {
            const m = progress.modules[mod.id] ?? {};
            const rev = revisionDates(m.debut);
            const k = progress.cles[mod.id];
            return (
              <tr key={`${generation}-${mod.id}`} data-module={mod.id}>
                <td>{mod.id}</td>
                {FIELDS.map((fd) => (
                  <td key={fd.f}>
                    <input
                      type={fd.type}
                      data-f={fd.f}
                      min={fd.min}
                      max={fd.max}
                      step={fd.step}
                      {...(fd.type === "checkbox"
                        ? { defaultChecked: m[fd.f] === true }
                        : { defaultValue: (m[fd.f] as string | number | null | undefined) ?? "" })}
                      aria-label={`${fd.label} ${mod.id}`}
                      onChange={(e) => update(mod.id, fd.f, readInput(e.currentTarget))}
                    />
                  </td>
                ))}
                <td>{rev ? rev.join(" · ") : "—"}</td>
                <td>{k ? `${k.ouvert_le ?? "—"} (${k.essais} essai·s)` : "—"}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p>
        <button id="export-json" type="button" onClick={exportJson}>
          Exporter la progression (JSON)
        </button>{" "}
        <label className="btn" htmlFor="import-json">
          Importer un JSON
        </label>
        <input
          ref={fileInput}
          id="import-json"
          type="file"
          accept="application/json"
          style={{ position: "absolute", left: "-999px" }}
          onChange={importJson}
        />
      </p>
    </>
  );
}
