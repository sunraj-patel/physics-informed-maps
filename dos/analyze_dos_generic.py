"""PDOS metrics for one compound, comparable to analyze_mon_v2.py (MoN).

Usage: python3 analyze_dos_generic.py <dir> <prefix> <metal> <nonmetal> [out.png] [lower_edge_eV]
(lower_edge_eV overrides the automatic manifold lower edge, e.g. -6.72 for MoC to exclude the C-2s band)
<dir> holds <prefix>.pdos_atm#*, <prefix>.pdos_tot, nscf.out.
Spin-polarised files (ldosup/ldosdw columns) are summed over spin. Species labels such as Mn1/Mn2
are matched by prefix, so both AFM sublattices are included.

Reports (E_F = 0):
  N(E_F) total and metal-d share
  p-d bonding manifold: lower edge = onset of non-metal p, upper edge = total-DOS minimum in [-6,-1.5] eV
  metal-d share of (d + p) weight in the manifold
  metal-d and non-metal-p electrons between the manifold and E_F (the d-d region)
"""
import glob, os, re, sys
import numpy as np

d, prefix, metal, nonmetal = sys.argv[1:5]
out_png = sys.argv[5] if len(sys.argv) > 5 else None

ef = None
for line in open(os.path.join(d, "nscf.out"), errors="ignore"):
    m = re.search(r"the Fermi energy is\s+([-\d.]+)", line)
    if m: ef = float(m.group(1))
    m = re.search(r"the spin up/dw Fermi energies are\s+([-\d.]+)\s+([-\d.]+)", line)
    if m: ef = 0.5 * (float(m.group(1)) + float(m.group(2)))
assert ef is not None, "no Fermi energy in nscf.out"

def header_cols(f):
    h = open(f).readline().split()
    return h
def load(species, orb):
    tot = None; E = None
    files = [f for f in glob.glob(os.path.join(d, f"{prefix}.pdos_atm#*({species}*)_wfc#*({orb})"))
             if re.search(r"\((%s\d*)\)" % species, f)]
    for f in sorted(files):
        a = np.loadtxt(f); h = header_cols(f)
        E = a[:, 0] - ef
        # columns: E, ldos | E, ldosup, ldosdw  (then pdos components)
        hs = " ".join(h); y = a[:, 1] + a[:, 2] if ("ldosup" in hs and "ldosdw" in hs) else a[:, 1]
        tot = y if tot is None else tot + y
    return E, tot, len(files)

E, md, nmd = load(metal, "d")
_, np_, nnp = load(nonmetal, "p")
_, ns, _ = load(nonmetal, "s")
t = np.loadtxt(os.path.join(d, f"{prefix}.pdos_tot")); ht = header_cols(os.path.join(d, f"{prefix}.pdos_tot"))
Et = t[:, 0] - ef
dos = t[:, 1] + t[:, 2] if ("dosup(E)" in ht or "dosup" in " ".join(ht)) else t[:, 1]
dE = E[1] - E[0]
at = lambda y: float(np.interp(0.0, E, y))
integ = lambda y, lo, hi: float(y[(E >= lo) & (E < hi)].sum() * dE)

w = (Et > -6) & (Et < -1.5)
hi = float(Et[w][np.argmin(dos[w])])
mask = (E < hi) & (E > -14)
sig = mask & (np_ > 0.05 * np_[mask].max())
lo = float(E[np.where(sig)[0][0]])
if len(sys.argv) > 6: lo = float(E[np.argmin(np.abs(E - float(sys.argv[6])))])

nef = float(np.interp(0, Et, dos))
print(f"{prefix}: E_F = {ef:.4f} eV | files: {nmd} metal-d, {nnp} nonmetal-p")
print(f"  N(E_F) total {nef:.3f} st/eV/cell | metal-d {at(md):.3f} ({100*at(md)/nef:.0f}%) | nonmetal-p {at(np_):.3f}")
print(f"  manifold {lo:.2f} to {hi:.2f} eV (pseudogap DOS {float(np.interp(hi, Et, dos)):.2f})")
dm, pm = integ(md, lo, hi), integ(np_, lo, hi)
print(f"  in manifold: metal-d {dm:.2f} e, nonmetal-p {pm:.2f} e, d share {100*dm/(dm+pm):.0f}%")
dd, pd = integ(md, hi, 0), integ(np_, hi, 0)
print(f"  between manifold and E_F: metal-d {dd:.2f} e, nonmetal-p {pd:.2f} e, d fraction of occupied d {100*dd/(dd+dm):.0f}%")
print(f"  per metal atom ({nmd}): N(E_F) {nef/nmd:.3f} st/eV, d-d electrons {dd/nmd:.2f}, manifold d {dm/nmd:.2f}")

if out_png:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.fill_between(Et, dos, color="0.85", label="Total")
    ax.plot(E, md, color="#1f4e9c", lw=1.3, label=f"{metal} $d$")
    ax.plot(E, np_, color="#c0392b", lw=1.3, label=f"{nonmetal} $p$")
    ax.axvspan(lo, hi, color="#c0392b", alpha=0.06); ax.axvline(0, color="k", ls=":", lw=1)
    vis = (Et > -18) & (Et < 6); ax.set_xlim(-18, 6); ax.set_ylim(0, 1.1 * dos[vis].max())
    ax.set_xlabel("$E - E_F$ (eV)"); ax.set_ylabel("DOS (states eV$^{-1}$ cell$^{-1}$)")
    ax.set_title(prefix); ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(out_png, dpi=300); print("  wrote", out_png)
