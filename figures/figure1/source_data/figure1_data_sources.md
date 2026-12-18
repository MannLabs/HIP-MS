# Figure 1 — provenance for `source_data/figure1_data.csv`

Per-study basis for the input value and expression-system call.
Kept out of the source-data CSV so the supplementary table stays clean.

## Gavin et al. 2006
- Input: 25,000 µg | SPD: 8 | expression: stable
- Expression: yeast TAP tag integrated at native locus [NOT re-verified — confirm]

## Krogan et al. 2006
- Input: 15,000 µg | SPD: 6 | expression: stable
- Estimate; main paper references Supp. Info for MS methods (not in Downloads) Expression: yeast TAP tag integrated at native locus [NOT re-verified — confirm]

## Hubner et al. 2010
- Input: 10,000 µg | SPD: 11 | expression: stable
- Mann lab QUBIC. Verified: 105-min gradient on LTQ-Orbitrap (1440/130-min cycle = 11 SPD); ~10^8 HeLa cells per pulldown (~10 mg total protein). DOI 10.1083/jcb.200911091 Expression: BAC TransgeneOmics GFP line (note: QUBIC) [NOT re-verified — confirm]

## Jäger et al. 2011
- Input: 3,000 µg | SPD: 12 | expression: transient
- 2xStrep-3xFlag tagged HIV proteins "transiently transfected into HEK293 cells" (Nature Methods section); a parallel Jurkat arm used stable tet-inducible lines, so the study is mixed - the HEK293 arm is the one plotted. Companion protocol paper (Methods 53:13-19, PMC3076283) states "Two plates of (3x10^7) HEK293 cells or 5x10^8 Jurkat cells (500 ml culture), respectively"; 2.5x10^6 cells seeded per 150 cm2 dish, 5 ug plasmid, lysed in 2 ml. Protein mass not stated; 3 mg derived from 3x10^7 cells using the same 10^8 cells = 10 mg conversion applied to Hubner et al. 2010 and Frommelt et al. 2024. (Jurkat arm would be ~50 mg.) Verified 2026-09-17. DOI 10.1038/nature10719 Expression: transient transfection, HEK293

## Smits et al. 2013
- Input: 1,000 µg | SPD: 10 | expression: stable
- Vermeulen lab. Verified: 120-min gradient on LTQ-Orbitrap-Velos (1440/150-min cycle = 10 SPD); 1 mg nuclear extract per pulldown. DOI 10.1093/nar/gks941 Expression: GFP-BAC line, nuclear extract [NOT re-verified — confirm]

## Keilhauer et al. 2015
- Input: 5,000 µg | SPD: 11 | expression: stable
- Mann lab AE-MS foundational. Verified: 134-min gradient (1440/134 = 10.7 SPD); YEAST 50 OD-units culture ~5-10 mg total protein per pulldown (flag in caption — yeast input not directly comparable to mammalian). DOI 10.1074/mcp.M114.041012 Expression: yeast GFP knock-in at native locus [NOT re-verified — confirm]

## Hein et al. 2015
- Input: 4,000 µg | SPD: 15 | expression: stable
- Expression: BAC GFP line [NOT re-verified — confirm]

## Huttlin et al. 2015 (BioPlex 1.0)
- Input: 5,000 µg | SPD: 21 | expression: stable
- Verified: 70-min cycle from companion 2017 methods (BioPlex 1.0 raw data reanalyzed in 2.0); 5x10-cm HEK293T dishes per bait (~5 mg). 2594 baits. DOI 10.1016/j.cell.2015.06.043 Expression: lentiviral HA-FLAG ORFeome, puromycin selection

## Huttlin et al. 2017 (BioPlex 2.0)
- Input: 5,000 µg | SPD: 21 | expression: stable
- Verified: 70-min cycle ('Data acquisition methods were approximately 70 minutes long Expression: lentiviral HA-FLAG ORFeome, puromycin selection

## Furlan et al. 2019 (on-chip)
- Input: 4 µg | SPD: 24 | expression: stable
- Microfluidic "on-chip AP-MS", the nearest low-input comparator. Verified from the full text: "We purified
  SMC1A-GFP from a range of input lysates starting from 500 μg of whole cell extract down to
  4 μg", and "all core SMC1A interactors starting from ~12 x 10^3 input cells, roughly
  equivalent to 4 µg of whole-cell extract, per affinity purification". Complexes purified at
  that input: Cohesin, CCC, Mediator.
- SPD is an ESTIMATE. The paper gives "The linear gradient was formed over 33 min" but no
  total cycle time; 24 SPD assumes ~27 min overhead, the same convention applied to Hubner
  (105 min gradient -> 130 min cycle) and Smits (120 -> 150). Throughput was not an aim of
  the study, so this point is included for its input axis.
- Furlan C, Dirks RAM, Thomas PC, Jones RC, Wang J, Lynch M, Marks H, Vermeulen M.
  Nat Commun 2019;10:1525. DOI 10.1038/s41467-019-09533-y
- Expression: BAC GFP lines (HeLa Kyoto), i.e. stable

## Gordon et al. 2020
- Input: 2,000 µg | SPD: 20 | expression: transient
- Expression: transient transfection of 2xStrep ORFs in HEK293T

## Stukalov et al. 2021
- Input: 3,000 µg | SPD: 15 | expression: stable
- 90-min gradient Q Exactive HF verified; 2x 15-cm A549 ~3 mg input Expression: A549 doxycycline-inducible lentiviral lines [NOT re-verified — confirm]

## BioPlex 3.0 (Huttlin et al. 2021)
- Input: 5,000 µg | SPD: 20 | expression: stable
- 70-min LC runs verified (main methods) Expression: lentiviral HA-FLAG ORFeome, puromycin selection

## Cho et al. 2022
- Input: 1,500 µg | SPD: 60 | expression: stable
- 21-min Evosep verified (supplement) Expression: OpenCell CRISPR split-mNeonGreen knock-in [NOT re-verified — confirm]

## Michaelis et al. 2023
- Input: 425 µg | SPD: 60 | expression: stable
- Expression: yeast endogenous tagging [NOT re-verified — confirm]

## Huuskonen et al. 2024
- Input: 15,000 µg | SPD: 60 | expression: stable
- 21-min Evosep verified; MAC-tag TAP with 5x 15-cm dishes ~15 mg input Expression: MAC-tag TAP, Flp-In T-REx 293 inducible line [NOT re-verified — confirm]

## Frommelt et al. 2024 (DIP-MS)
- Input: 60,000 µg | SPD: 60 | expression: stable
- DIP-MS. Methods: "30 confluent 150 mm plates (6x10^8 HEK293 cells)" per replicate, lysate split over 4 Strep-Tactin captures, BN-PAGE gel cut into ~70 slices (~210 MS runs/bait at 3 reps). Protein mass not stated; 60 mg derived from 6x10^8 cells using the same 10^8 cells = 10 mg conversion applied to Hubner et al. 2010. Pre-fractionation input per panel-b definition. DOI 10.1038/s41592-024-02211-y Expression: Flp-In HEK293 T-REx, strep-HA, 1 ug/mL dox 24 h

## Frommelt et al. 2025 (SLC)
- Input: 1,000 µg | SPD: 10 | expression: stable
- Solute carrier superfamily interactome, 405 SLCs acquired / 396 retained after scoring.
  Added 2026-10-13: the most recent proteome-scale AP-MS screen built specifically for
  transmembrane proteins, and therefore the closest comparator for the membrane-complex
  claims in this paper.
- Methods state "Cell lines were grown in 10 cm cell culture dishes until confluent"; protein
  mass per pulldown is not given. 1 mg derived from one confluent 10-cm dish using the same
  conversion applied to Huttlin et al. 2015 (5x 10-cm HEK293T dishes ~ 5 mg).
- SPD derived from "a 120 min gradient" at 230 nL/min plus the stated 18 min re-equilibration
  (~138 min cycle -> 10 SPD).
- Frommelt F, Ladurner R, Goldmann U, Wolf G, Ingles-Prieto A, et al.
  Mol Syst Biol 2025;21:632-675. DOI 10.1038/s44320-025-00109-1
- NOTE: same first author as "Frommelt et al. 2024 (DIP-MS)" above but a different study.
  The two are distinguished by year and by the parenthetical in the plot label.

## Serrano et al. 2025
- Input: 1,000 µg | SPD: 178 | expression: stable
- Expression: recombinant vaccinia virus-driven expression in A549, 24 h infection (22 housekeeping baits instead by plasmid transfection into VACV-infected cells); classified non-transient

## This work
- Input: 1.25 µg | SPD: 500 | expression: transient
- Lowest input at which EMC subunits remained significantly enriched in the EMC2 titration (Fig. 4a); bait alone still captured at 312 ng. Routine per-pulldown input for the HEK293T 96-well workflow is ~10 ug. Expression: transient plasmid transfection, ALFA tag, 24-48 h

