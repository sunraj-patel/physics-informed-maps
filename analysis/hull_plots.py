from decimal import Decimal, ROUND_HALF_UP
def r3(v): return float(Decimal(f'{v:.6f}').quantize(Decimal('0.001'), ROUND_HALF_UP))
#!/usr/bin/env python3
"""Binary convex hulls: E_f (eV/atom) vs non-metal mole fraction.

Style follows scripts/gnn/analysis_report/scripts/20e_hull_plots_top10.py:
  blue solid line  = lower convex hull
  blue circles     = computed phases
  red star         = phase lying above the hull, with a dotted drop line to the hull
E_hull = E_f - H(x).

E_f values: energies/energies_final.csv.
"""
import os, re, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({"font.size": 9, "axes.labelsize": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 120,
                     "savefig.bbox": "tight", "legend.frameon": False, "pdf.fonttype": 42})
BLUE, RED = "#1b6ca8", "#d1495b"
OUT = "."

# phase -> (composition dict, E_f eV/atom)   [main-text Tables 9 & 10]
P = {
 'Mn4N':({'Mn':4,'N':1},-0.324870), 'MnN':({'Mn':1,'N':1},-0.491525),
 'Mn3N2':({'Mn':3,'N':2},-0.448577),'Mn2N':({'Mn':2,'N':1},-0.507386),
 'FeN':({'Fe':1,'N':1},-0.436294),  'Fe2N':({'Fe':2,'N':1},-0.238851),'Fe3N':({'Fe':3,'N':1},-0.250668),
 'MoN':({'Mo':1,'N':1},-0.748905),  'Mo2N':({'Mo':2,'N':1},-0.505425),
 'CrN':({'Cr':1,'N':1},-0.621480),  'V8N':({'V':8,'N':1},-0.406735),
 'Mn5C2':({'Mn':5,'C':2},-0.182248),'Mn3C':({'Mn':3,'C':1},-0.194508),'Mn6C':({'Mn':6,'C':1},-0.017409),
 'Fe2C':({'Fe':2,'C':1},-0.035167), 'Fe3C_O':({'Fe':3,'C':1},-0.033049),
 'Fe3C_H':({'Fe':3,'C':1},0.114577),'Fe5C2':({'Fe':5,'C':2},-0.038591),
 'MoC':({'Mo':1,'C':1},-0.209841),  'Mo2C':({'Mo':2,'C':1},-0.190992),
 'Cr23C6':({'Cr':23,'C':6},-0.136237),'Cr3C2':({'Cr':3,'C':2},-0.171101),'Cr3C':({'Cr':3,'C':1},-0.149851),
 'V2C_O':({'V':2,'C':1},-0.527256), 'V2C_T':({'V':2,'C':1},-0.510929),
 'V6C5':({'V':6,'C':5},-0.628072),  'V8C7':({'V':8,'C':7},-0.610037),
}

def pretty(n):
    n = n.replace('_O', r'$^{O}$').replace('_H', r'$^{H}$').replace('_T', r'$^{T}$')
    return re.sub(r'(\d+)', r'$_{\1}$', n)

def lower_hull(pts):
    best = {}
    for x, y in pts:
        k = round(float(x), 9); best[k] = min(float(y), best.get(k, np.inf))
    H = []
    for p in sorted(best.items()):
        while len(H) >= 2 and (H[-1][0]-H[-2][0])*(p[1]-H[-2][1]) - (H[-1][1]-H[-2][1])*(p[0]-H[-2][0]) <= 1e-12:
            H.pop()
        H.append(p)
    return np.array(H)

# group phases by binary system
sysmap = {}
for name, (comp, ef) in P.items():
    nm = [e for e in comp if e in ('C', 'N')][0]
    tm = [e for e in comp if e not in ('C', 'N')][0]
    x = comp[nm] / sum(comp.values())
    sysmap.setdefault((tm, nm), []).append((name, x, ef))

systems = sorted(sysmap)
fig, axes = plt.subplots(5, 2, figsize=(8.6, 17.4))
rows = []
for ax, key in zip(axes.ravel(), systems):
    A, B = key; ph = sorted(sysmap[key], key=lambda t: t[1])
    pts = [(0.0, 0.0), (1.0, 0.0)] + [(x, ef) for _, x, ef in ph]
    H = lower_hull(pts)
    ax.plot(H[:, 0], H[:, 1], "-", c=BLUE, lw=1.3, zorder=1)
    ax.plot([0.0, 1.0], [0.0, 0.0], "o", c=BLUE, ms=5, zorder=2)
    span = max(e for _, _, e in ph) - min(min(e for _, _, e in ph), H[:, 1].min()) or 1.0
    placed = []   # (x, ef) of labels already drawn, for collision offsetting
    for name, x, ef in ph:
        Hx = float(np.interp(x, H[:, 0], H[:, 1]))
        eh = ef - Hx
        above = eh > 1e-6   # collinear / degenerate points count as ON the hull
        if above:
            ax.plot([x, x], [Hx, ef], ":", c=RED, lw=1.1, zorder=3)
            ax.plot([x], [ef], "*", c=RED, ms=14, mec="k", mew=0.4, zorder=4)
            col = RED
        else:
            ax.plot([x], [ef], "o", c=BLUE, ms=5, zorder=2)
            col = BLUE
        # stagger labels that would land on top of an earlier one
        dy = 0.0
        for px, pe in placed:
            if abs(px - x) < 0.06 and abs(pe - ef) < 0.10 * span:
                dy -= 11.0
        placed.append((x, ef))
        ax.annotate(pretty(name), (x, ef), xytext=(7, dy), textcoords="offset points",
                    color=col, fontsize=7.5, va="center",
                    bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.8), zorder=5)
        rows.append((f"{A}-{B}", name, x, ef, Hx, eh, "above hull" if above else "on hull"))
    lo = min(H[:, 1].min(), min(e for _, _, e in ph)) - 0.25
    hi = max(0.0, max(e for _, _, e in ph)) + 0.30
    ax.set_ylim(lo, hi); ax.set_xlim(-0.03, 1.03)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xticklabels([A, "0.25", "0.5", "0.75", B])
    ax.axhline(0, c="#bbbbbb", lw=0.6, zorder=0)
    ax.set_xlabel(f"x({B})", fontsize=9)
    ax.set_ylabel("$E_f$ (eV/atom)", fontsize=9); ax.tick_params(labelsize=8)
    ax.set_title(f"{A}–{B}", fontsize=9.5)

h = [Line2D([], [], marker="o", ls="", c=BLUE, ms=6, label="phase on hull (stable)"),
     Line2D([], [], ls="-", c=BLUE, lw=1.3, label="lower convex hull"),
     Line2D([], [], marker="*", ls="", c=RED, mec="k", mew=0.4, ms=12, label="phase above hull (metastable)"),
     Line2D([], [], ls=":", c=RED, lw=1.1, label="distance to hull")]
fig.legend(handles=h, loc="lower center", ncol=4, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 0.012))
fig.tight_layout(rect=(0, 0.035, 1, 1), h_pad=3.2)
os.makedirs(OUT, exist_ok=True)
p = os.path.join(OUT, "fig_hulls_all.png")
fig.savefig(p, dpi=300); print("wrote", os.path.normpath(p))

with open(os.path.join(OUT, "hull_distances.csv"), "w") as f:
    f.write("system,phase,x_nonmetal,Ef_eV_per_atom,hull_eV_per_atom,E_above_hull,status\n")
    for r in sorted(rows):
        f.write("{},{},{:.4f},{:.3f},{:.4f},{:.4f},{}\n".format(*r))
print("wrote", os.path.normpath(os.path.join(OUT, "hull_distances.csv")))
for r in sorted(rows):
    if r[6] == "above hull":
        print(f"  ABOVE HULL: {r[1]:8s} ({r[0]})  +{r3(r[5]):.3f} eV/atom")
