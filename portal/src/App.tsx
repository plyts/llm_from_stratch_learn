import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import { Parcours } from "./components/Parcours";
import { ProgressTable } from "./components/ProgressTable";
import { Couleurs, Mission, ParcoursIntro, Statuts, TableauIntro } from "./components/Sections";
import { applyTheme, initialTheme, progressStore, type Theme } from "./env";
import { parseProgress, emptyProgress } from "./lib/progress";

function useProgress() {
  const raw = useSyncExternalStore(progressStore.subscribe, progressStore.snapshot);
  return useMemo(() => {
    if (raw === null) return emptyProgress();
    try {
      return parseProgress(raw);
    } catch {
      return emptyProgress();
    }
  }, [raw]);
}

function useToast(): [string | null, boolean, (msg: string) => void] {
  const [msg, setMsg] = useState<string | null>(null);
  const [shown, setShown] = useState(false);
  const timer = useRef<number | undefined>(undefined);
  const show = (m: string) => {
    setMsg(m);
    setShown(true);
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setShown(false), 1600);
  };
  return [msg, shown, show];
}

const SOMMAIRE: [string, string][] = [
  ["mission", "Mission"],
  ["parcours", "Parcours et clés"],
  ["tableau", "Tableau de bord"],
  ["statuts", "Statuts de preuve"],
  ["couleurs", "Couleurs et contraste"],
];

export function App() {
  const scenarios = window.PARCOURS ?? [];
  const progress = useProgress();
  const [theme, setTheme] = useState<Theme>(initialTheme);
  const [generation, setGeneration] = useState(0);
  const [toastMsg, toastShown, toast] = useToast();
  // Sur mobile, le sommaire est replié par défaut.
  const [tocOpen, setTocOpen] = useState(() => !window.matchMedia?.("(max-width: 860px)").matches);

  useEffect(() => applyTheme(theme, false), [theme]);
  // Progression changée dans un autre onglet : les champs (non contrôlés) sont recréés.
  useEffect(() => {
    const onStorage = (e: StorageEvent) => {
      if (e.key === null || e.key === "llmfs-progress-v1") setGeneration((g) => g + 1);
    };
    window.addEventListener("storage", onStorage);
    return () => window.removeEventListener("storage", onStorage);
  }, []);

  const toggleTheme = () => {
    const t: Theme = theme === "dark" ? "light" : "dark";
    applyTheme(t, true);
    setTheme(t);
  };

  return (
    <>
      <a href="#contenu" className="muted" style={{ position: "absolute", left: "-999px" }}>
        Aller au contenu
      </a>
      <header className="top">
        <a className="brand" href="index.html">
          LLM from scratch
        </a>
        <span className="chip">Parcours</span>
        <span className="spacer"></span>
        <button id="theme-toggle" type="button" aria-pressed={theme === "dark"} onClick={toggleTheme}>
          {theme === "dark" ? "☀ Thème clair" : "☾ Thème sombre"}
        </button>
      </header>

      <div className="layout">
        <nav className="toc" aria-label="Sommaire">
          <details
            className="toc-fold"
            open={tocOpen}
            onToggle={(e) => setTocOpen(e.currentTarget.open)}
          >
            <summary>
              <strong>Sommaire</strong>
            </summary>
            <ol>
              {SOMMAIRE.map(([id, label]) => (
                <li key={id}>
                  <a href={`#${id}`}>{label}</a>
                </li>
              ))}
            </ol>
            <p>
              <a href="I-1.html">→ Commencer : I-1 Environnement</a>
            </p>
          </details>
        </nav>

        <main id="contenu">
          <h1>Construire un LLM de zéro, puis en Rust, puis le post-training</h1>
          <Mission />
          <section id="parcours">
            <h2>
              Parcours et clés <span className="proof" data-s="verifie">EXÉCUTÉ ET VÉRIFIÉ</span>
            </h2>
            <ParcoursIntro />
            <Parcours scenarios={scenarios} progress={progress} />
          </section>
          <section id="tableau" className="dash">
            <h2>
              Tableau de bord <span className="proof" data-s="verifie">EXÉCUTÉ ET VÉRIFIÉ</span>
            </h2>
            <TableauIntro />
            <ProgressTable
              scenarios={scenarios}
              progress={progress}
              generation={generation}
              onImported={(ok) => {
                if (ok) setGeneration((g) => g + 1);
                toast(ok ? "Progression importée ✔" : "Fichier JSON invalide");
              }}
            />
          </section>
          <Statuts />
          <Couleurs />
        </main>
      </div>
      <footer>
        Code sous licence MIT. Crédits : <code>CREDITS.md</code>. Explications et schémas originaux.
      </footer>
      {toastMsg !== null ? (
        <div id="toast" className={toastShown ? "toast show" : "toast"} role="status">
          {toastMsg}
        </div>
      ) : null}
    </>
  );
}
