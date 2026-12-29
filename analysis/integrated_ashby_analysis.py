import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import re

# ==========================================================
# Matrix shear moduli (GPa) of pure iron at room temperature (298 K),
# Lindgren & Gyhlesten Back, Materialia 5, 100193 (2019):
#   ferrite  : bcc Fe, 82.7 GPa (room-temperature value fixed in their calibration, Sec. 7)
#   austenite: fcc Fe, 86.0 GPa = g0 + g1*T/T_D, Eq. (21), Table 4 (AISI 316-based calibration,
#              g0 = 94.5, g1 = -11.3 GPa), T_D(298 K) = 396 K from Eqs. (15) and (3); matches their Fig. 5.
#   (previous values: 81 GPa Ledbetter & Reed 1973; 58.0 GPa Fe-25Mn-0.6C, Lee et al. 2017)
# Shear (not bulk) modulus mismatch: modulus-mismatch strengthening scales with |G_p - G_m|.
# ==========================================================
Shear_modulus = {
    "ferrite": 82.7,
    "austenite": 86.0,
}

# ==========================================================
# Database
# Compound,Type,Structure,B,G,E,nu,Pugh,Hv,AU,Ecoh,Ef,d_Fer,d_Aus
# ==========================================================

data = [
["Mn4N","Nitride","Cubic",232.64,168.52,407.24,0.208,1.38,8.5,0.32,4.88,-0.325,0.333,0.102],
["MnN","Nitride","Tetragonal",365.25,129.01,346.27,0.342,2.83,6.35,0.29,5.32,-0.492,0.027,0.163],
["Mn3N2","Nitride","Tetragonal",336.29,124.45,332.35,0.335,2.7,7.93,0.37,5.20,-0.449,0.065,0.049],
["Mn2N","Nitride","Orthorhombic",197.49,123.05,305.66,0.242,1.6,16.04,0.7,5.20,-0.507,0.206,0.153],
["FeN","Nitride","Cubic",347.85,109.21,296.6,0.358,3.19,-0.06,3.28,5.86,-0.436,0.011,0.079],
["Fe2N","Nitride","Orthorhombic",330.43,139.82,367.61,0.315,2.36,0.66,0.48,5.75,-0.239,0.077,0.142],
["Fe3N","Nitride","Hexagonal",192.19,119.35,296.66,0.243,1.61,-0.25,0.31,5.81,-0.251,0.257,0.042],
["MoN","Nitride","Hexagonal",407.17,283.47,678.61,0.197,1.44,31.34,0.08,6.84,-0.749,0.405,0.044],
["Mo2N","Nitride","Tetragonal",337.09,161.56,417.92,0.293,2.09,13.56,0.49,6.92,-0.505,0.19,0.063],
["CrN","Nitride","Cubic",224.2,100.04,261.14,0.305,2.24,8.51,0.89,5.47,-0.621,0.313,0.254],
["V8N","Nitride","Tetragonal",245.76,84.65,227.8,0.346,2.9,1.12,0.21,6.33,-0.407,0.239,0.247],
["Mn5C2","Carbide","Monoclinic",344.31,126.94,334.83,0.319,2.71,7.57,0.57,5.79,-0.182,0.295,0.465],
["Mn3C","Carbide","Orthorhombic",286.22,185.8,458.24,0.233,1.54,22.71,0.21,5.66,-0.195,0.231,0.135],
["Mn6C","Carbide","Cubic",217.71,113.44,289.95,0.278,1.92,9.35,0.05,5.07,-0.017,0.491,0.204],
["Fe2C","Carbide","Orthorhombic",182.63,122.78,300.9,0.225,1.49,-0.53,2.26,6.60,-0.035,0.065,0.048],
["Fe3CO","Carbide","Orthorhombic",255.23,135.76,345.94,0.274,1.88,1.81,0.17,6.39,-0.033,0.332,0.03],
["Fe3CH","Carbide","Hexagonal",267.48,127.09,329.15,0.295,2.1,12.41,0.13,6.24,0.115,0.004,0.098],
["Fe5C2","Carbide","Monoclinic",293.97,146.05,375.89,0.287,2.01,4.84,0.23,6.49,-0.039,0.215,0.24],
["MoC","Carbide","Hexagonal",313.16,240.5,572.92,0.191,1.3,33.15,0.04,7.88,-0.210,0.006,0.08],
["Mo2C","Carbide","Orthorhombic",292.09,137.14,357.05,0.302,2.13,11.69,0.17,7.66,-0.191,0.144,0.099],
["Cr23C6","Carbide","Cubic",320.65,162.98,418.09,0.283,1.97,14.84,0.01,5.47,-0.136,0.51,0.383],
["Cr3C2","Carbide","Orthorhombic",347.24,192.14,486.66,0.266,1.81,18.62,0.15,6.22,-0.171,0.341,0.025],
["Cr3C","Carbide","Orthorhombic",341.69,186.59,473.57,0.269,1.83,17.71,0.16,5.64,-0.150,0.157,0.164],
["V2CO","Carbide","Orthorhombic",269.1,145.98,370.88,0.27,1.84,-1.45,0.09,7.31,-0.527,0.13,0.075],
["V2CT","Carbide","Trigonal",271.59,154.21,389.0,0.261,1.76,18.78,0.67,7.29,-0.511,0.052,0.048],
["V8C7","Carbide","Cubic",312.16,211.09,516.79,0.224,1.48,44.2,0.18,7.69,-0.610,0.066,0.12],
["V6C5","Carbide","Trigonal",302.08,208.38,508.27,0.22,1.45,5.9,0.07,7.68,-0.628,0.084,0.101],
]

columns=["Compound","Type","Structure","B","G","E","nu","Pugh","Hv","AU","Ecoh","Ef","d_Fer","d_Aus"]

df=pd.DataFrame(data,columns=columns)

df["Gmis_Fer"]=100*np.abs(df["G"]-Shear_modulus["ferrite"])/Shear_modulus["ferrite"]
df["Gmis_Aus"]=100*np.abs(df["G"]-Shear_modulus["austenite"])/Shear_modulus["austenite"]

TYPE_COLORS={"Nitride":"#1f77b4","Carbide":"#d62728"}
STRUCTURE_MARKERS={"Cubic":"o","Tetragonal":"s","Orthorhombic":"^","Hexagonal":"D","Trigonal":"P","Monoclinic":"X"}


def format_label(name):
    m=re.match(r"^(.*C)([OT])$",name)
    if m:
        b,t=m.groups()
        return rf"${b}^{{{t}}}$"
    return name


def autocrop(path, pad=20):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    arr = np.array(im.convert("L"))
    mask = arr < 250
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        return
    top, bottom = max(rows.min() - pad, 0), min(rows.max() + pad, arr.shape[0])
    left, right = max(cols.min() - pad, 0), min(cols.max() + pad, arr.shape[1])
    im.crop((left, top, right, bottom)).save(path)


def ashby_plot_3d(bulk, lattice, ecoh, title, outfile):
    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_axes(
        [0.03, 0.07, 0.72, 0.86],
        projection="3d"
    )

    for _, r in df.iterrows():
        if pd.isna(r[bulk]) or pd.isna(r[lattice]) or pd.isna(r[ecoh]):
            continue

        ax.scatter(
            r[bulk],
            r[lattice],
            r[ecoh],
            s=140,
            marker=STRUCTURE_MARKERS[r["Structure"]],
            c=TYPE_COLORS[r["Type"]],
            edgecolors="black",
            linewidths=0.8,
            depthshade=False
        )

        ax.text(
            r[bulk],
            r[lattice],
            r[ecoh] + 0.05,
            format_label(r["Compound"]),
            fontsize=7.5,
            ha="left",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.65)
        )

    ax.set_xlabel("Shear modulus mismatch (%)", fontsize=12, labelpad=14)
    ax.set_ylabel("Lattice mismatch (%)", fontsize=12, labelpad=14)

    ax.zaxis.set_rotate_label(False)
    ax.set_zlabel("Cohesive energy (eV/atom)", fontsize=12, labelpad=20, rotation=90)
    ax.tick_params(axis='z', pad=6)
    ax.tick_params(axis='x', pad=2)
    ax.tick_params(axis='y', pad=2)

    ax.set_title(title, fontsize=15, pad=12)

    ax.view_init(elev=28, azim=-60)
    ax.set_box_aspect((1.25, 1.0, 1.0))

    fig.savefig(outfile, dpi=600, facecolor="white")
    plt.close(fig)

    autocrop(outfile, pad=25)


def topsis(df, criteria, weights, benefit, name):
    X = df[criteria].copy()
    valid = ~X.isna().any(axis=1)
    X = X.loc[valid]
    compounds = df.loc[valid, "Compound"]

    X = X.to_numpy(dtype=float)
    X = X / np.sqrt((X**2).sum(axis=0))

    weights = np.asarray(weights)
    weights = weights / weights.sum()

    X *= weights

    ideal_best = np.zeros(len(criteria))
    ideal_worst = np.zeros(len(criteria))

    for i in range(len(criteria)):
        if benefit[i]:
            ideal_best[i] = X[:, i].max()
            ideal_worst[i] = X[:, i].min()
        else:
            ideal_best[i] = X[:, i].min()
            ideal_worst[i] = X[:, i].max()

    d_plus = np.sqrt(((X - ideal_best)**2).sum(axis=1))
    d_minus = np.sqrt(((X - ideal_worst)**2).sum(axis=1))

    score = d_minus / (d_plus + d_minus)

    ranking = pd.DataFrame({
        "Compound": compounds.values,
        f"{name}_TOPSIS": score
    })

    ranking = ranking.sort_values(
        f"{name}_TOPSIS",
        ascending=False
    ).reset_index(drop=True)

    ranking["Rank"] = np.arange(1, len(ranking)+1)

    return ranking


def plot_topsis(rank_df, score_col, title, filename):
    rank_df = rank_df.sort_values(score_col)

    formatted_labels = [format_label(c) for c in rank_df["Compound"]]

    plt.figure(figsize=(8, 6))

    bars = plt.barh(
        range(len(rank_df)),
        rank_df[score_col]
    )

    plt.yticks(range(len(rank_df)), formatted_labels, fontsize=10)

    plt.xlabel("TOPSIS Score", fontsize=12)
    plt.title(title, fontsize=14)

    plt.tight_layout()
    plt.savefig(filename, dpi=600)
    plt.show()


# ==========================================================
# Generate 3D Ashby plots
# ==========================================================

ashby_plot_3d(
    "Gmis_Fer",
    "d_Fer",
    "Ecoh",
    "Ferrite Matrix",
    "Ashby3D_Ferrite.png",
)

ashby_plot_3d(
    "Gmis_Aus",
    "d_Aus",
    "Ecoh",
    "Austenite Matrix",
    "Ashby3D_Austenite.png",
)

# ==========================================================
# TOPSIS analysis
# ==========================================================

ferrite_rank = topsis(
    df,
    criteria=[
        "Ecoh",
        "Gmis_Fer",
        "d_Fer",
        "Ef"
    ],
    weights=[  # equal weights (previously 0.30/0.25/0.25/0.20, no documented rationale)
        0.25,
        0.25,
        0.25,
        0.25,
    ],
    benefit=[
        True,
        True,
        True,
        False,
    ],
    name="Ferrite"
)

print("Ferrite matrix TOPSIS ranking:")
print(ferrite_rank)

austenite_rank = topsis(
    df,
    criteria=[
        "Ecoh",
        "Gmis_Aus",
        "d_Aus",
        "Ef"
    ],
    weights=[  # equal weights (previously 0.30/0.25/0.25/0.20, no documented rationale)
        0.25,
        0.25,
        0.25,
        0.25,
    ],
    benefit=[
        True,
        True,
        True,
        False,
    ],
    name="Austenite"
)

print("\nAustenite matrix TOPSIS ranking:")
print(austenite_rank)

# ==========================================================
# TOPSIS bar charts with formatted labels
# ==========================================================

plot_topsis(
    ferrite_rank,
    "Ferrite_TOPSIS",
    "Ferrite Strengthening Ranking",
    "Ferrite_TOPSIS.png"
)

plot_topsis(
    austenite_rank,
    "Austenite_TOPSIS",
    "Austenite Strengthening Ranking",
    "Austenite_TOPSIS.png"
)
