"""Typeset the formal-goal equations (matplotlib mathtext) as PNGs for the PDF."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parent / "figs"
plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "STIXGeneral"})
EQ = {
    "eq_g1": r"$\mathrm{(G1)}\quad \forall x\in X:\;\; P(x) = M(x)$",
    "eq_g2": r"$\mathrm{(G2)}\quad \forall x\in X,\ \forall \sigma_P:\;\; P(x;\sigma_P) = M(x;\,\tau(\sigma_P))$",
    "eq_g3": r"$\mathrm{(G3)}\quad \forall x,\ \forall\sigma_P,\ \forall\sigma'\ \mathrm{on}\ E\setminus\tau(V_P):\;\; M(x;\,\tau(\sigma_P)\cup\sigma') = P(x;\sigma_P)$",
    "eq_g4": r"$\mathrm{(G4)}\quad \forall v\in V_P\ \ \exists\, x,x'\in X:\;\; P(x;\ v\leftarrow v(x'))\neq P(x)$",
    "eq_estar": r"$E^{*} = \{\, e\in E \;:\; \exists\, x,\sigma:\; M(x;\sigma)\neq M(x;\ \sigma\ \mathrm{with}\ e\ \mathrm{left\ unswapped})\,\}, \qquad \mathrm{target:}\ \ \tau(V_P) = E^{*}$",
}
for name, tex in EQ.items():
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=11.5, color="#1a1a1a")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.03, transparent=False, facecolor="white")
    plt.close(fig)
print("ok")
