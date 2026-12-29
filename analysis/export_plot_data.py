"""Export the raw data behind every plot in main.tex to one plain xlsx."""
import glob, os, re, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"
src = open(ROOT + "analysis/integrated_ashby_analysis.py").read()
data = eval(src[src.index("data = ["):src.index("columns=")].split("=", 1)[1].strip())
cols = ["Compound","Type","Structure","B","G","E","nu","Pugh","Hv","AU","Ecoh","Ef","d_Fer","d_Aus"]
df = pd.DataFrame(data, columns=cols)
# E_coh / E_f from energies/recompute_energies.py
_e = pd.read_csv(ROOT + "energies/energies_final.csv")
_k = lambda s: re.sub(r"[^A-Za-z0-9]", "", s)
_m = {_k(r.Phase): (r.Ecoh, r.Ef) for r in _e.itertuples()}
df["Ecoh"] = [round(_m[_k(c)][0], 2) for c in df.Compound]
df["Ef"] = [round(_m[_k(c)][1], 3) for c in df.Compound]
GM = {"ferrite": 82.7, "austenite": 86.0}
df["Gmis_Fer"] = 100*np.abs(df.G-GM["ferrite"])/GM["ferrite"]
df["Gmis_Aus"] = 100*np.abs(df.G-GM["austenite"])/GM["austenite"]
df["Gmis_Fer"]=df.Gmis_Fer.round(2); df["Gmis_Aus"]=df.Gmis_Aus.round(2)
name = lambda c: {"V2CO":"V2C^O","V2CT":"V2C^T","Fe3CO":"Fe3C^O","Fe3CH":"Fe3C^H"}.get(c, c)
df["Phase"] = df.Compound.map(name)

def topsis(crit):
    X = df[crit].to_numpy(float); X = X/np.sqrt((X**2).sum(0)); X *= 0.25
    ben = [True, True, True, False]
    best = np.array([X[:,i].max() if b else X[:,i].min() for i,b in enumerate(ben)])
    worst = np.array([X[:,i].min() if b else X[:,i].max() for i,b in enumerate(ben)])
    dp = np.sqrt(((X-best)**2).sum(1)); dm = np.sqrt(((X-worst)**2).sum(1))
    out = pd.DataFrame({"Phase": df.Phase, "TOPSIS score": np.round(dm/(dp+dm),4)})
    out = out.sort_values("TOPSIS score", ascending=False).reset_index(drop=True)
    out.insert(0, "Rank", range(1, len(out)+1)); return out

sheets = {}
sheets["Fig2_B_vs_G"] = df[["Phase","Type","Structure","B","G"]].rename(columns={"B":"Bulk modulus B_H (GPa)","G":"Shear modulus G_H (GPa)"})
sheets["Fig6_Ecoh_vs_B"] = df[["Phase","Type","Structure","Ecoh","B"]].rename(columns={"Ecoh":"Cohesive energy (eV/atom)","B":"Bulk modulus B_H (GPa)"})
sheets["Fig7_Interface"] = df[["Phase","Type","Structure","d_Fer","Gmis_Fer","d_Aus","Gmis_Aus"]].rename(columns={
    "d_Fer":"Ferrite lattice mismatch (%)","Gmis_Fer":"Ferrite shear modulus mismatch (%)",
    "d_Aus":"Austenite lattice mismatch (%)","Gmis_Aus":"Austenite shear modulus mismatch (%)"})
sheets["Fig8_DesignMaps"] = df[["Phase","Type","Structure","Gmis_Fer","d_Fer","Gmis_Aus","d_Aus","Ecoh"]].rename(columns={
    "Gmis_Fer":"Ferrite shear modulus mismatch (%)","d_Fer":"Ferrite lattice mismatch (%)",
    "Gmis_Aus":"Austenite shear modulus mismatch (%)","d_Aus":"Austenite lattice mismatch (%)","Ecoh":"Cohesive energy (eV/atom)"})
fr = topsis(["Ecoh","Gmis_Fer","d_Fer","Ef"]); au = topsis(["Ecoh","Gmis_Aus","d_Aus","Ef"])
sheets["Fig9a_TOPSIS_Ferrite"] = fr
sheets["Fig9b_TOPSIS_Austenite"] = au
sheets["TOPSIS_inputs"] = df[["Phase","Ecoh","Ef","G","Gmis_Fer","d_Fer","Gmis_Aus","d_Aus"]].rename(columns={
    "Ecoh":"Cohesive energy (eV/atom)","Ef":"Formation energy (eV/atom)","G":"Shear modulus G_H (GPa)",
    "Gmis_Fer":"Ferrite shear modulus mismatch (%)","d_Fer":"Ferrite lattice mismatch (%)",
    "Gmis_Aus":"Austenite shear modulus mismatch (%)","d_Aus":"Austenite lattice mismatch (%)"})

def fermi(d):
    ef = None
    for line in open(os.path.join(d,"nscf.out"), errors="ignore"):
        m = re.search(r"the Fermi energy is\s+([-\d.]+)", line)
        if m: ef = float(m.group(1))
        m = re.search(r"the spin up/dw Fermi energies are\s+([-\d.]+)\s+([-\d.]+)", line)
        if m: ef = 0.5*(float(m.group(1))+float(m.group(2)))
    return ef
def load(d, prefix, sp, orb, ef, mres=False):
    tot = None; comp = None
    fs = [f for f in glob.glob(os.path.join(d, f"{prefix}.pdos_atm#*({sp}*)_wfc#*({orb})")) if re.search(r"\((%s\d*)\)" % sp, f)]
    for f in sorted(fs):
        a = np.loadtxt(f); h = open(f).readline()
        y = a[:,1]+a[:,2] if ("ldosup" in h and "ldosdw" in h) else a[:,1]
        tot = y if tot is None else tot+y
        if mres: comp = a[:,2:] if comp is None else comp+a[:,2:]
    return a[:,0]-ef, tot, comp
def total(d, prefix, ef):
    t = np.loadtxt(os.path.join(d, f"{prefix}.pdos_tot")); h = open(os.path.join(d, f"{prefix}.pdos_tot")).readline()
    return t[:,0]-ef, (t[:,1]+t[:,2] if "dosup" in h else t[:,1])

dosinfo = []
def dos_sheet(key, d, prefix, metal, nm, ml, nl, extra=False):
    ef = fermi(d); E, md, mc = load(d, prefix, metal, "d", ef, extra); _, npp, _ = load(d, prefix, nm, "p", ef)
    Et, dt = total(d, prefix, ef); assert np.allclose(E, Et)
    w = (E >= -18) & (E <= 6)
    out = {"E - E_F (eV)": E[w], "Total DOS (states/eV/cell)": dt[w], f"{ml} PDOS (states/eV/cell)": md[w], f"{nl} PDOS (states/eV/cell)": npp[w]}
    if extra:
        _, ns, _ = load(d, prefix, nm, "s", ef)
        out[f"{nm} 2s PDOS (states/eV/cell)"] = ns[w]
        out["Mo d_z2 (states/eV/cell)"] = mc[w,0]; out["Mo d_xz + d_yz (states/eV/cell)"] = mc[w,1]+mc[w,2]
        out["Mo d_x2-y2 + d_xy (states/eV/cell)"] = mc[w,3]+mc[w,4]
    sheets[key] = pd.DataFrame(out); dosinfo.append((key, prefix, ef))

dos_sheet("Fig3_MoN_PDOS", ROOT+"dos/MoN", "MoN", "Mo", "N", "Mo 4d", "N 2p", extra=True)
dos_sheet("Fig4_MoC_PDOS", ROOT+"dos/MoC", "MoC", "Mo", "C", "Mo 4d", "C 2p")
dos_sheet("Fig5_MnN_PDOS", ROOT+"dos/MnN", "MnN", "Mn", "N", "Mn 3d", "N 2p")
dos_sheet("Fig5_Mn3N2_PDOS", ROOT+"dos/Mn3N2", "Mn3N2", "Mn", "N", "Mn 3d", "N 2p")
dos_sheet("Fig5_V8N_PDOS", ROOT+"dos/V8N", "V8N", "V", "N", "V 3d", "N 2p")

notes = pd.DataFrame({"Sheet": list(sheets), "Notes": [
 "Figure 2. Hill-averaged moduli.",
 "Figure 6.",
 "Figure 7a,b. Shear modulus mismatch = 100|G_H - G_m|/G_m with G_m = 82.7 GPa (ferrite) and 86.0 GPa (austenite).",
 "Figure 8a,b. x = shear modulus mismatch, y = lattice mismatch, z = cohesive energy.",
 "Figure 9a. Equal weights (0.25); cohesive energy, shear modulus mismatch and lattice mismatch as benefits, formation energy as cost.",
 "Figure 9b. As Figure 9a, austenite matrix.",
 "Criteria used for the TOPSIS scores in Figure 9.",
 "Figure 3. E_F = 0. Lower panel uses the m-resolved Mo d columns.",
 "Figure 4. E_F = 0. Shaded band in the figure: -6.72 to -2.01 eV.",
 "Figure 5 (top). Spin channels summed; E_F = 0.",
 "Figure 5 (middle). Spin channels summed; E_F = 0.",
 "Figure 5 (bottom). E_F = 0."]})
notes = notes.set_index("Sheet")
order = ["Fig2_B_vs_G","Fig3_MoN_PDOS","Fig4_MoC_PDOS","Fig5_MnN_PDOS","Fig5_Mn3N2_PDOS","Fig5_V8N_PDOS","Fig6_Ecoh_vs_B",
         "Fig7_Interface","Fig8_DesignMaps","Fig9a_TOPSIS_Ferrite","Fig9b_TOPSIS_Austenite","TOPSIS_inputs"]
notes = notes.loc[order].reset_index()
sheets = {"Index": notes, **{k: sheets[k] for k in order}}
out = ROOT + "raw_data/raw_data.xlsx"
with pd.ExcelWriter(out, engine="openpyxl") as xw:
    for k, v in sheets.items(): v.to_excel(xw, sheet_name=k, index=False)
print(fr.head(6)); print(au.head(6)); print(dosinfo); print(out)
