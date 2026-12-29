# Physics-Informed Design Maps for Nitride and Carbide Precipitate Selection in Tool and Hadfield Steels

Data and scripts behind the manuscript. All calculations use Quantum ESPRESSO 6.8 with the PBEsol
functional and PSLibrary PAW datasets (`pseudo/`).

## Contents

| Folder | Contents |
|---|---|
| `structures/` | Relaxed structures of the 27 phases (POSCAR). Superscripts O, H, T in the paper are `_O`, `_H`, `_T` here (orthorhombic, hexagonal, trigonal). |
| `matrix/` | Ferrite (bcc Fe) and austenite (fcc Fe) cells used for interface matching. |
| `elastic/` | Stress–strain data of the strained cells (`*.raw`: cell and stress of each run), the fitting scripts and the elastic constants of all phases (`cij_final.csv`). |
| `energies/` | Compound total energies, elemental reference energies and the script that gives formation energy, cohesive energy and distance to the convex hull. |
| `references/` | Quantum ESPRESSO inputs and outputs of the elemental references (bulk elements, N₂ and isolated atoms), one folder per cutoff group. |
| `dos/` | SCF, NSCF and projwfc inputs and outputs for MoN, MoC, MnN, Mn₃N₂ and V₈N, and the PDOS analysis scripts. |
| `interface/` | Zur–McGill lattice matching (pymatgen `SubstrateAnalyzer`). |
| `analysis/` | Design maps, TOPSIS ranking, sensitivity analysis, convex hulls and the raw-data export. |
| `raw_data/` | `raw_data.xlsx`: the values plotted in every figure of the main text. |

## Cutoff groups

Each compound and its elemental references were computed at the same plane-wave cutoffs
(wavefunction/charge density, Ry):

| Group | Cutoffs | Phases |
|---|---|---|
| `e50` | 50/200 | Mn₄N |
| `e60r560` | 60/560 | MnN |
| `e70r560` | 70/560 | Mn₃N₂ |
| `e70` | 70/280 | Mn₂N, Mn₅C₂, Mn₃C, Mn₆C |
| `e80` | 80/320 | all other phases |

## Reproducing the results

Requirements: Python 3 with numpy, pandas, scipy, matplotlib and openpyxl; pymatgen for `interface/`.

```bash
# formation and cohesive energies, distance to the hull  -> energies/energies_final.csv
python3 energies/recompute_energies.py

# elastic constants from the stress–strain data           -> elastic/final_results.json, fe3c_refit.json
cd elastic && python3 final.py && python3 refit_fe3c.py && cd ..

# figures (written to the current directory)
cd analysis
python3 plot_maps_2d.py                    # Fig. 2 (B vs G), Fig. 6 (E_coh vs B)
python3 regen_interface_gmis.py            # Fig. 7 (interface descriptors)
python3 integrated_ashby_analysis.py       # Fig. 8 (design maps), Fig. 9 (TOPSIS)
python3 hull_plots.py                      # SI convex hulls
python3 topsis_weight_sensitivity_fig.py   # SI weight sensitivity
python3 topsis_sensitivity.py              # weight and matrix-modulus sensitivity (text)
python3 export_plot_data.py                # raw_data/raw_data.xlsx
cd ..

# PDOS metrics and plots (Figs. 3–5)
python3 dos/analyze_mon_v2.py dos/MoN MoN_pdos.png
python3 dos/analyze_dos_generic.py dos/MoC MoC Mo C MoC_pdos.png -6.72
python3 dos/analyze_dos_generic.py dos/MnN MnN Mn N MnN_pdos.png
python3 dos/analyze_dos_generic.py dos/Mn3N2 Mn3N2 Mn N Mn3N2_pdos.png
python3 dos/analyze_dos_generic.py dos/V8N V8N V N V8N_pdos.png
```

Shear-modulus mismatch uses matrix shear moduli of 82.7 GPa (ferrite) and 86.0 GPa (austenite).
TOPSIS uses equal weights (0.25) with cohesive energy, shear-modulus mismatch and lattice mismatch
as benefit criteria and formation energy as a cost criterion.
