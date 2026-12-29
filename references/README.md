# Elemental references

One folder per cutoff group (see the main README). Each calculation has its pw.x input (`.in`) and
output (`.out`); the energies used are collected in `../energies/elemental_references.json` (Ry/atom).

| Reference | Structure and settings |
|---|---|
| `Fe_bcc` | bcc Fe, ferromagnetic, variable-cell relaxation |
| `Cr_bcc`, `V_bcc`, `Mo_bcc` | bcc, variable-cell relaxation |
| `Mn_fcc` | fcc Mn, variable-cell relaxation (relaxes to a non-magnetic state) |
| `C_graphite` | graphite (AB stacking) at the experimental lattice, a = 2.464 Å, c = 6.711 Å; energy per atom = total / 4 |
| `N2` | N₂ molecule, bond length 1.10 Å, in a 12 Å cubic box; energy per atom = first SCF energy / 2. For the 70/560 and 80/320 groups the 60/560 value is used. |
| `*_atom` | isolated spin-polarised atom in a vacuum box with the Hund's-rule moment (Fe 4, Mn 5, Cr 6, Mo 6, V 3, N 3, C 2 μB) |
