"""Regenerate interface maps 10/11 with shear-modulus mismatch, using the plotting code of initial.ipynb
(cell 2) and the design-map table in integrated_ashby_analysis.py. Writes to the current directory."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import os
here=os.path.dirname(os.path.abspath(__file__))+"/"
src=open(here+"integrated_ashby_analysis.py").read()
data=eval(src[src.index('data = ['):src.index('columns=')].split('=',1)[1].strip())
df=pd.DataFrame(data,columns=["Compound","Type","Structure","B","G","E","nu","Pugh","Hv","AU","Ecoh","Ef","d_Fer","d_Aus"])
Shear_modulus={"ferrite":82.7,"austenite":86.0}   # see integrated_ashby_analysis.py for sources
df["Gmis_Fer"]=100*np.abs(df["G"]-Shear_modulus["ferrite"])/Shear_modulus["ferrite"]
df["Gmis_Aus"]=100*np.abs(df["G"]-Shear_modulus["austenite"])/Shear_modulus["austenite"]
nb=json.load(open(here+"initial.ipynb"))
exec("".join(nb["cells"][2]["source"]))
ashby_plot("d_Fer","Gmis_Fer","Ferrite Lattice Mismatch (%)","Ferrite Shear Modulus Mismatch (%)","10_FerriteMismatch_vs_ShearMismatch.png")
ashby_plot("d_Aus","Gmis_Aus","Austenite Lattice Mismatch (%)","Austenite Shear Modulus Mismatch (%)","11_AusteniteMismatch_vs_ShearMismatch.png")
