"""MoN (delta, P6_3mc, 16-atom cell) DOS/PDOS analysis from the dos_v2 workflow.

Usage: python3 analyze_mon_v2.py <dir with MoN.pdos_* files, nscf.out, projwfc.out> <out.png>

Reports, with E_F = 0:
  - N(E_F) total and by channel
  - weight of each channel in the N-2p bonding manifold and near E_F
  - Mo-d / N-p overlap in the bonding manifold (integral of min(Mo-d, N-p))
  - Mo-d split by m (global z || c). In NiAs-type MoN the MoN6 octahedra share faces
    along c, so d_z2 (the trigonal a1g member of t2g) points at the face-sharing Mo neighbour.
  - Loewdin charges / spilling from projwfc.out
"""
import glob, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d, out_png = sys.argv[1], sys.argv[2]

ef = None
for line in open(os.path.join(d, "nscf.out"), errors="ignore"):
    m = re.search(r"the Fermi energy is\s+([-\d.]+)", line)
    if m: ef = float(m.group(1))
assert ef is not None, "no Fermi energy in nscf.out"

def load(pattern):
    tot = None; E = None; mcomp = None
    for f in sorted(glob.glob(os.path.join(d, pattern))):
        a = np.loadtxt(f)
        E = a[:, 0] - ef
        tot = a[:, 1] if tot is None else tot + a[:, 1]
        comp = a[:, 2:]
        mcomp = comp if mcomp is None else mcomp + comp
    return E, tot, mcomp

E, mo_d, mo_d_m = load("MoN.pdos_atm#*(Mo)_wfc#*(d)")
_, mo_s, _ = load("MoN.pdos_atm#*(Mo)_wfc#*(s)")
_, mo_p, _ = load("MoN.pdos_atm#*(Mo)_wfc#*(p)")
_, n_p, _ = load("MoN.pdos_atm#*(N)_wfc#*(p)")
_, n_s, _ = load("MoN.pdos_atm#*(N)_wfc#*(s)")
tot = np.loadtxt(os.path.join(d, "MoN.pdos_tot"))
Et, dos_tot = tot[:, 0] - ef, tot[:, 1]
dE = E[1] - E[0]

def at(y, x0=0.0): return float(np.interp(x0, E, y))
def integ(y, lo, hi):
    m = (E >= lo) & (E < hi); return float(y[m].sum() * dE)

print(f"E_F = {ef:.4f} eV (nscf, tetrahedra_opt)")
print("N(E_F) states/eV/cell: total %.3f | Mo-d %.3f | N-p %.3f | Mo-s+p %.3f | N-s %.3f" % (
    float(np.interp(0, Et, dos_tot)), at(mo_d), at(n_p), at(mo_s) + at(mo_p), at(n_s)))

# locate the N-2p bonding manifold: contiguous region below E_F where N-p is significant
mask = (E < -1.0) & (E > -12.0)
np_max = n_p[mask].max()
sig = mask & (n_p > 0.05 * np_max)
idx = np.where(sig)[0]
lo = E[idx[0]]
# upper edge: the pseudogap (minimum of total DOS) that closes the N-2p manifold, searched in [-6, -2] eV
w = (Et > -6) & (Et < -2)
hi = float(Et[w][np.argmin(dos_tot[w])])
# N-s semicore band
ns_peak = E[np.argmax(np.where(E < -12, n_s, 0))]
print(f"N-2s band peak: {ns_peak:.2f} eV")
print(f"N-2p bonding manifold: {lo:.2f} to {hi:.2f} eV (upper edge = total-DOS minimum, {float(np.interp(hi, Et, dos_tot)):.2f} states/eV/cell)")
for nm, y in [("Mo-d", mo_d), ("N-p", n_p), ("Mo-s+p", mo_s + mo_p), ("N-s", n_s)]:
    print(f"  {nm:7s} electrons in manifold: {integ(y, lo, hi):7.2f} | in [{hi:.2f}, 0): {integ(y, hi, 0.0):7.2f}")
ov = integ(np.minimum(mo_d, n_p), lo, hi)
print(f"  overlap integral min(Mo-d,N-p) in manifold: {ov:.2f} "
      f"(= {100*ov/integ(n_p, lo, hi):.0f}% of N-p weight there)")
md = integ(mo_d, lo, hi); npw = integ(n_p, lo, hi)
print(f"  Mo-d share of (Mo-d + N-p) in manifold: {100*md/(md+npw):.0f}%")

# Mo-d by m (QE order for l=2: dz2, dzx, dzy, dx2-y2, dxy)
names = ["dz2", "dzx", "dzy", "dx2-y2", "dxy"]
print("Mo-d m-resolved (global z || c): N(E_F) | electrons in manifold | electrons in [hi, 0)")
for i, nm in enumerate(names):
    y = mo_d_m[:, i]
    print(f"  {nm:7s} {at(y):6.3f} | {integ(y, lo, hi):6.2f} | {integ(y, hi, 0.0):6.2f}")

# Loewdin
txt = open(os.path.join(d, "projwfc.out"), errors="ignore").read()
blk = txt[txt.find("Lowdin Charges"):]
ch = re.findall(r"Atom #\s*(\d+): total charge =\s*([\d.]+), s =\s*([\d.]+), p =\s*([\d.]+), d =\s*([\d.]+)", blk)
sp = re.findall(r"Spilling Parameter:\s*([\d.]+)", txt)
if ch:
    mo = [c for c in ch if int(c[0]) <= 8]; nn = [c for c in ch if int(c[0]) > 8]
    f = lambda L, k: np.mean([float(c[k]) for c in L])
    print(f"Loewdin (mean per atom): Mo total {f(mo,1):.3f} (s {f(mo,2):.2f} p {f(mo,3):.2f} d {f(mo,4):.2f}); "
          f"N total {f(nn,1):.3f} (s {f(nn,2):.2f} p {f(nn,3):.2f})")
if sp: print("Spilling parameter:", sp[-1])

# figure
fig, ax = plt.subplots(2, 1, figsize=(7, 7.5), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
ax[0].fill_between(Et, dos_tot, color="0.85", label="Total")
ax[0].plot(E, mo_d, color="#1f4e9c", lw=1.4, label="Mo 4$d$")
ax[0].plot(E, n_p, color="#c0392b", lw=1.4, label="N 2$p$")
ax[0].plot(E, n_s, color="#e67e22", lw=1.0, ls="--", label="N 2$s$")
ax[0].axvspan(lo, hi, color="#c0392b", alpha=0.06)
ax[0].set_ylabel("DOS (states eV$^{-1}$ cell$^{-1}$)")
ax[0].legend(frameon=False, loc="upper left")
cols = ["#1f4e9c", "#5dade2", "#5dade2", "#7d3c98", "#7d3c98"]
y = mo_d_m
ax[1].plot(E, y[:, 0], color="#1f4e9c", lw=1.4, label="Mo $d_{z^2}$ ($a_{1g}$, along $c$)")
ax[1].plot(E, y[:, 1] + y[:, 2], color="#5dade2", lw=1.2, label="Mo $d_{xz}+d_{yz}$")
ax[1].plot(E, y[:, 3] + y[:, 4], color="#7d3c98", lw=1.2, label="Mo $d_{x^2-y^2}+d_{xy}$")
ax[1].set_ylabel("Mo $d$ PDOS")
ax[1].legend(frameon=False, loc="upper left", fontsize=9)
for a in ax:
    a.axvline(0, color="k", ls=":", lw=1)
    a.set_xlim(-18, 6); a.set_ylim(bottom=0)
vis = (Et > -18) & (Et < 6)
ax[0].set_ylim(0, 1.1 * dos_tot[vis].max())
ax[1].set_xlabel("$E - E_F$ (eV)")
fig.tight_layout(); fig.savefig(out_png, dpi=300)
print("wrote", out_png)
