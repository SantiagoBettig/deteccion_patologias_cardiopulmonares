"""
fig_confusion.py
================
Figura de la sección 4.2 de la memoria: matriz de confusión de las seis clases del sistema con
la CNN6 adaptada en la prueba interna (9083 grabaciones de CirCor DigiScope y SPRSound, cada una
predicha por el modelo de la partición en la que es de prueba). Cada celda muestra el porcentaje
de la fila y la cantidad de grabaciones. La última columna reúne las grabaciones asignadas al
dominio equivocado.

Uso (desde la raíz del repo, con el venv de desarrollo/):
    desarrollo/.venv/Scripts/python.exe memoria/figuras/fig_confusion.py

Salida: memoria/desarrollo/Figures/confusion_cnn6.pdf
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

REPO_ROOT = Path(__file__).resolve().parents[2]
CSV = (REPO_ROOT / "desarrollo" / "reports" / "unified_model" / "circor_spr" / "cnn6_ours64_vs_cs_wide"
       / "cnn6_ours64_B" / "layer1_all_recordings.csv")
OUT_PDF = REPO_ROOT / "memoria" / "desarrollo" / "Figures" / "confusion_cnn6.pdf"

CLASES = ["Cardíaco\nnormal", "Soplo", "Pulmonar\nnormal", "Crepitantes", "Sibilancias",
          "Crepitantes y\nsibilancias"]
COLUMNAS = CLASES + ["Dominio\nequivocado"]
COLOR = "#1f4e79"


def main() -> None:
    d = pd.read_csv(CSV)
    cm = np.zeros((6, 7), dtype=int)
    for t, p in zip(d.true_class, d.system_class):
        cm[t, p] += 1
    pct = 100 * cm / cm.sum(axis=1, keepdims=True)

    cmap = LinearSegmentedColormap.from_list("azul", ["#ffffff", COLOR])
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    ax.imshow(pct, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(6):
        for j in range(7):
            color = "white" if pct[i, j] > 55 else "#222222"
            ax.text(j, i, f"{pct[i, j]:.0f} %\n({cm[i, j]})", ha="center", va="center", fontsize=8.5,
                    color=color)
    ax.set_xticks(range(7), COLUMNAS, fontsize=8.5)
    ax.set_yticks(range(6), [c.replace("\n", " ") for c in CLASES], fontsize=8.5)
    ax.set_xlabel("Clase asignada por el sistema", fontsize=9.5)
    ax.set_ylabel("Clase verdadera", fontsize=9.5)
    ax.set_xticks(np.arange(-0.5, 7), minor=True)
    ax.set_yticks(np.arange(-0.5, 6), minor=True)
    ax.grid(which="minor", color="#d0d0d0", linewidth=0.6)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_PDF, bbox_inches="tight")
    print(f"✓ {OUT_PDF}")


if __name__ == "__main__":
    main()
