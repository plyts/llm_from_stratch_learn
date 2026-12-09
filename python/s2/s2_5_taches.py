"""S2-5 Jeu d'instructions synthétique : des tâches courtes dont la bonne réponse se calcule.

Pourquoi synthétique ? Une réponse à « Write the sentence in uppercase » se vérifie mot pour mot :
on mesure l'exactitude (exact match) avant et après le fine-tuning sans juge humain ni grand modèle.
Tout est en anglais, la langue que GPT-2 a le plus lue. Le jeu est écrit ici (licence MIT du dépôt).

    from s2.s2_5_taches import make_dataset
    data = make_dataset(seed=0)   # {"train", "val", "test", "held_out"} : listes de dicts
"""

from __future__ import annotations

import random

# 124 mots anglais courants, en minuscules, tous différents.
WORDS = (
    "apple river green house small cat dog blue table window happy light stone music water garden "
    "yellow paper road bright cloud chair forest quiet morning orange bread night simple summer "
    "winter friend letter train mountain silver warm cold market city field flower child teacher "
    "school story bird horse boat island ocean sand fire snow rain wind sun moon star door key "
    "book pencil phone glass shoe shirt coat hat bag clock lamp wall floor roof kitchen bottle "
    "cup plate spoon knife fork salt sugar milk cheese egg rice soup cake tree leaf root seed "
    "grass hill lake valley bridge tower castle village farm path street corner square park bench "
    "gate fence yard pocket button ribbon thread needle candle mirror picture painting song dance "
    "game"
).split()

TASKS = {
    "upper": "Write the sentence in uppercase.",
    "reverse": "Reverse the order of the words.",
    "count": "How many words are in the sentence?",
    "sort": "Sort the numbers from smallest to largest.",
    "last": "Give the last word of the sentence.",
    "spell": "Spell the word with dashes between the letters.",
    "add": "Add the two numbers.",
    "parity": "Is the number even or odd?",
}
# Tâche jamais vue à l'entraînement : mesure si le modèle suit une consigne nouvelle.
HELD_OUT = {"first": "Give the first word of the sentence."}


def _sentence(rng: random.Random) -> list[str]:
    return [rng.choice(WORDS) for _ in range(rng.randint(3, 8))]


def make_item(task: str, rng: random.Random) -> tuple[str, str]:
    """(entrée, réponse attendue) pour une tâche."""
    if task in ("upper", "reverse", "count", "last", "first"):
        w = _sentence(rng)
        s = " ".join(w)
        return s, {
            "upper": s.upper(),
            "reverse": " ".join(reversed(w)),
            "count": str(len(w)),
            "last": w[-1],
            "first": w[0],
        }[task]
    if task == "sort":
        nums = [rng.randint(0, 99) for _ in range(rng.randint(3, 5))]
        return ", ".join(map(str, nums)), ", ".join(map(str, sorted(nums)))
    if task == "spell":
        w = rng.choice(WORDS)
        return w, "-".join(w)
    if task == "add":
        a, b = rng.randint(0, 50), rng.randint(0, 50)
        return f"{a} and {b}", str(a + b)
    if task == "parity":
        n = rng.randint(0, 999)
        return str(n), "even" if n % 2 == 0 else "odd"
    raise KeyError(task)


def make_dataset(
    n_train: int = 90, n_val: int = 10, n_test: int = 20, seed: int = 0
) -> dict[str, list[dict[str, str]]]:
    """Par tâche, des entrées toutes différentes, réparties en train / val / test (aucune entrée
    commune entre parties) ; la tâche HELD_OUT n'apparaît que dans « held_out » (n_test exemples)."""
    rng = random.Random(seed)
    out: dict[str, list[dict[str, str]]] = {"train": [], "val": [], "test": [], "held_out": []}
    plan = [(t, (n_train, n_val, n_test)) for t in TASKS] + [(t, (0, 0, n_test)) for t in HELD_OUT]
    for task, (a, b, c) in plan:
        instruction = {**TASKS, **HELD_OUT}[task]
        seen: dict[str, str] = {}
        tries = 0
        while len(seen) < a + b + c:
            inp, resp = make_item(task, rng)
            seen.setdefault(inp, resp)
            tries += 1
            if tries > 100 * (a + b + c):
                raise RuntimeError(f"pas assez d'entrées distinctes pour {task}")
        items = [
            {"task": task, "instruction": instruction, "input": i, "response": r}
            for i, r in seen.items()
        ]
        if task in HELD_OUT:
            out["held_out"].extend(items)
        else:
            out["train"].extend(items[:a])
            out["val"].extend(items[a : a + b])
            out["test"].extend(items[a + b :])
    rng.shuffle(out["train"])
    return out
