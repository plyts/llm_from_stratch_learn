"""Régénère les tenseurs dorés (sortie : golden/<module>/*.safetensors + SHA256SUMS).

Chaque module ajoute sa fonction d'export ici au moment où il est produit (à partir de I-2).
"""

GENERATORS: dict = {}

if __name__ == "__main__":
    print(f"{len(GENERATORS)} générateur(s) enregistré(s)")
