"""Bulk vs shear modulus (Fig. 2) and cohesive energy vs bulk modulus (Fig. 6), using the plotting
helper in initial.ipynb (cell 2) and the design-map table in integrated_ashby_analysis.py.
Writes to the current directory."""
import json, os, pandas as pd, matplotlib
matplotlib.use("Agg")
here = os.path.dirname(os.path.abspath(__file__)) + "/"
src = open(here + "integrated_ashby_analysis.py").read()
data = eval(src[src.index("data = ["):src.index("columns=")].split("=", 1)[1].strip())
df = pd.DataFrame(data, columns=["Compound","Type","Structure","B","G","E","nu","Pugh","Hv","AU","Ecoh","Ef","d_Fer","d_Aus"])
nb = json.load(open(here + "initial.ipynb"))
exec("".join(nb["cells"][2]["source"]))
ashby_plot("B", "G", "Bulk Modulus (GPa)", "Shear Modulus (GPa)", "01_B_vs_G.png")
ashby_plot("Ecoh", "B", "Cohesive Energy (eV/atom)", "Bulk Modulus (GPa)", "17_Ecoh_vs_B.png")
