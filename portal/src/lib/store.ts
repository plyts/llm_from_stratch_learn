// Stockage local de la progression, partagé avec les guides (mêmes clés que app.js) et observable
// par React (useSyncExternalStore). Tolérant : dans un aperçu blob: ou un visualiseur de fichiers,
// localStorage peut être interdit ; on continue alors sans mémoriser.
import { emptyProgress, parseProgress, type Progress } from "./progress";

export const PROGRESS_KEY = "llmfs-progress-v1";
export const THEME_KEY = "llmfs-theme";

export interface KV {
  get(k: string): string | null;
  set(k: string, v: string): boolean;
}

export const browserKV: KV = {
  get(k) {
    try {
      return window.localStorage.getItem(k);
    } catch {
      return null;
    }
  },
  set(k, v) {
    try {
      window.localStorage.setItem(k, v);
      return true;
    } catch {
      return false;
    }
  },
};

export function memoryKV(): KV {
  const m = new Map<string, string>();
  return {
    get: (k) => m.get(k) ?? null,
    set: (k, v) => (m.set(k, v), true),
  };
}

export interface ProgressStore {
  load(): Progress;
  save(p: Progress): void;
  subscribe(listener: () => void): () => void;
  /** Texte brut stocké : une chaîne, donc stable tant que rien n'a changé. */
  snapshot(): string | null;
  /** À appeler quand le stockage a changé ailleurs (autre onglet). */
  notify(): void;
}

export function createProgressStore(kv: KV): ProgressStore {
  const listeners = new Set<() => void>();
  const notify = () => listeners.forEach((l) => l());
  return {
    load() {
      const raw = kv.get(PROGRESS_KEY);
      if (raw === null) return emptyProgress();
      try {
        return parseProgress(raw);
      } catch {
        return emptyProgress();
      }
    },
    save(p) {
      kv.set(PROGRESS_KEY, JSON.stringify(p, null, 1));
      notify();
    },
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    snapshot: () => kv.get(PROGRESS_KEY),
    notify,
  };
}
