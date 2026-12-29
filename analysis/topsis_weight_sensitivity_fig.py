"""One-at-a-time TOPSIS weight sensitivity (SI figure). Each criterion's weight is swept 0-0.7, the
other three share the remainder equally; same TOPSIS model and G_m as topsis_sensitivity.py."""
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os
HERE=os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE,"topsis_sensitivity.py")).read().split("for mat,name")[0])
LAB={"MoN":"MoN","V6C5":r"V$_6$C$_5$","V8C7":r"V$_8$C$_7$","Cr23C6":r"Cr$_{23}$C$_6$","Mn4N":r"Mn$_4$N","Mn5C2":r"Mn$_5$C$_2$"}
COL=["#257de0","#00b894","#008a17","#f2a600","#f47230","#6a4ce2"]; MK=["o","^","P","D","s","X"]
CRIT=["Cohesive energy","Shear-modulus mismatch","Lattice mismatch","Formation energy"]
ws=np.linspace(0,0.7,71)
fig,axs=plt.subplots(2,4,figsize=(13,6.4),sharex=True,sharey=True)
for r,(mat,mname) in enumerate([("Fer","Ferrite"),("Aus","Austenite")]):
    Xm=X(mat,GM[mat])
    for c in range(4):
        ax=axs[r,c]; ax.axhspan(0.5,5.5,color="#f0f0f0",zorder=0); ax.axvline(0.25,color="#9c9c9c",lw=1,ls="--",zorder=1)
        R=[]
        for w in ws:
            W=np.full(4,(1-w)/3); W[c]=w; R.append(rank(topsis(Xm,W)))
        R=np.array(R)
        for k,(cmp,col,mk) in enumerate(zip(LAB,COL,MK)):
            i=int(np.where(df.Compound==cmp)[0][0])
            ax.plot(ws,R[:,i],color=col,lw=2,zorder=3,label=LAB[cmp])
            ax.plot(ws[::10],R[::10,i],ls="none",marker=mk,ms=7,color=col,mec="white",mew=1,zorder=4)
        ax.set_ylim(27.5,0.5); ax.set_yticks([1,5,10,15,20,25]); ax.grid(axis="y",color="#e6e6e6",lw=0.6)
        for s in ("top","right"): ax.spines[s].set_visible(False)
        if r==0: ax.set_title(CRIT[c],fontsize=11)
        if r==1: ax.set_xlabel("Weight of this criterion")
        if c==0: ax.set_ylabel(f"{mname}: TOPSIS rank")
        ax.text(0.02,0.03,f"({'abcdefgh'[4*r+c]})",transform=ax.transAxes,fontsize=10)
h=[plt.Line2D([],[],color=cl,lw=2,marker=m,ms=7,mec="white") for cl,m in zip(COL,MK)]
fig.legend(h,list(LAB.values()),loc="upper center",ncol=6,frameon=False,fontsize=10,bbox_to_anchor=(0.5,1.0))
fig.tight_layout(rect=(0,0,1,0.95))
out="topsis_weight_sensitivity.png"
fig.savefig(out,dpi=300,facecolor="white"); print(out)
