"""Formation and cohesive energies (eV/atom) of all phases.

E_f   = [E(compound) - sum_i n_i E_bulk(i)] / N
E_coh = [sum_i n_i E_atom(i) - E(compound)] / N
Compound totals: compound_energies.csv. Elemental references (Ry/atom), computed at the cutoff
group of each compound: elemental_references.json.
Usage: python3 recompute_energies.py  -> writes energies_final.csv
"""
import csv, json, os, re
from math import gcd
from functools import reduce
import numpy as np

Ry = 13.605693
here = os.path.dirname(os.path.abspath(__file__))
refs = json.load(open(os.path.join(here, "elemental_references.json")))
rows = list(csv.DictReader(open(os.path.join(here, "compound_energies.csv"))))

def comp_of(s):
    return {m.group(1): int(m.group(2)) for m in re.finditer(r"([A-Z][a-z]?)(\d+)", s)}

res = {}
for r in rows:
    comp = comp_of(r["composition"]); n = sum(comp.values()); E = float(r["E_total_Ry"]); ref = refs[r["cutoff_group"]]
    ef = (E - sum(c * ref[el + "_bulk"] for el, c in comp.items())) / n * Ry
    ec = (sum(c * ref[el + "_atom"] for el, c in comp.items()) - E) / n * Ry
    res[r["phase"]] = (comp, ef, ec)

# distance to the lower convex hull of each binary system (endpoints = elements)
systems = {}
for ph, (comp, ef, ec) in res.items():
    nm = [e for e in comp if e in ("C", "N")][0]; tm = [e for e in comp if e not in ("C", "N")][0]
    systems.setdefault((tm, nm), []).append((ph, comp[nm] / sum(comp.values()), ef))
ehull = {}
for ph_list in systems.values():
    best = {0.0: 0.0, 1.0: 0.0}
    for _, x, e in ph_list: best[round(x, 9)] = min(e, best.get(round(x, 9), np.inf))
    H = []
    for p in sorted(best.items()):
        while len(H) >= 2 and (H[-1][0]-H[-2][0])*(p[1]-H[-2][1]) - (H[-1][1]-H[-2][1])*(p[0]-H[-2][0]) <= 1e-12: H.pop()
        H.append(p)
    H = np.array(H)
    for ph, x, e in ph_list: ehull[ph] = max(e - np.interp(x, H[:, 0], H[:, 1]), 0.0)

with open(os.path.join(here, "energies_final.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["Phase", "atoms_per_FU", "Ecoh_FU", "Ecoh", "Ef_FU", "Ef", "Ehull"])
    for r in rows:
        ph = r["phase"]; comp, ef, ec = res[ph]; fu = sum(comp.values()) // reduce(gcd, comp.values())
        w.writerow([ph, fu] + [f"{v:.6f}" for v in (ec*fu, ec, ef*fu, ef, ehull[ph])])
        print(f"{ph:7s} Ecoh {ec:6.2f}  Ef {ef:7.3f}  Ehull {ehull[ph]:.3f}")
