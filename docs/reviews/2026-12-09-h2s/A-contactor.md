# Group A review: gas side and contactor (H2S / CO2 scrubber)

Scope: `units/gas_liquid_contactor.py`, `units/scrubber_column.py`, `chemistry/reactive_absorption.py`, `scenarios/gas_source.py`, plus benchmark call sites and the plant pins in `projects/process-control-baselines/process_control_baselines/h2s_plant.py`. Read-only. Paths are relative to `core/domains/process-control/src/process_control/` unless marked.

Status key: SOURCED (paper value checked), FITTED, DESIGN CHOICE, UNSOURCED, WRONG.

Zotero sources checked (collection GJFFNN5J):
- Onda, Takeuchi & Okumoto 1968 (TPANV2H8): Eq (1)-(3) read in text.
- Versteeg & van Swaaij 1988 (VRIETLB7): eq 4, eq 8, Table VIII read.
- Azizi, Biard, Couvert & Ben Amor 2014 (L9KAH9VT, DOI 10.1080/09593330.2014.931470): sections 1-2.5 read.
- Azizi et al. 2015 (K27W7VBJ, DOI 10.1016/j.cherd.2014.07.023): abstract and p.1-6 read.
- Trimeric AM-14-48 (YWI2SQLL): pp.1-10 read; no transfer-unit numbers.
- Vilmain et al. 2014 (T65TF9Z8): PDF fails to parse ("invalid content stream"); not verified directly.
- Pohorecki & Moniuk 1988 (2WBPSELN): the attached PDF is Graaf et al. 1988 on methanol synthesis, not Pohorecki. Not verified.
- Not in library: Lewis & Whitman 1924 (search returned nothing). Seader/Henley (I4RPZ3T3) exists but was not read. Sander/Burkholder compilation (ZSNNWD53) exists but the H2S/CO2 rows were not extracted. DeCoursey 1974 (AZLLXFV9) and Billet & Schultes 1999 (L792WK4Z) exist but were not read.

## 1. Item table

| file:line | item (equation or constant, value) | status | source / evidence | note |
|---|---|---|---|---|
| gas_liquid_contactor.py:19-25 | NTU form: NTU = ntu_ref (G/G_nom)^-0.3 (L/L_nom)^0.3 E/(E+r) | DESIGN CHOICE (structure is standard) | Two-film 1/K_OG = 1/k_G + H/(E k_L) gives NTU ∝ k_G a V/G · E/(E+r) with r = H k_G/k_L. Structure is correct. Lewis & Whitman not in library. | The E and L terms are ad hoc (see below). |
| gas_liquid_contactor.py:69 | ntu_ref = 3.0 | DESIGN CHOICE (placeholder); plant b3 = 5.1658 (FITTED) | h2s_plant.py:44 "fit with the pH responses" | Docstring "transfer units at nominal flows, without reaction limits" is wrong. At E=1 the NTU is ntu_ref/(1+r) = 2.0. ntu_ref is the E→∞ limit. |
| gas_liquid_contactor.py:70 | nominal_gas_flow = 500 m3/h | UNSOURCED (synthetic) | fidelity plan row 3-5: gas defaults are "synthetic". Plant b3 uses 52,119.7 m3/h (h2s_plant.py:38); blower design 55,220 m3/h (fidelity plan row 3-5). | Default is ~100x below plant. |
| gas_liquid_contactor.py:71 | gas_flow_exponent = -0.3 | SOURCED | Onda 1968 Eq (3): k_G RT/(a_t D_G) = 5.23 (G/(a_t μ_G))^0.7 ... so k_G a ∝ G^0.7 and NTU ∝ G^-0.3. Code matches. | Onda's k_G is per wetted area; treating a as constant in G is correct. |
| gas_liquid_contactor.py:72 | nominal_recirc = 50 m3/h | DESIGN CHOICE, inconsistent | Benchmark runs recirc_flow = 118 (h2s_scrubber.py:~309) and never passes nominal_recirc, so the default 50 is always used. | Silent factor (118/50)^0.3 = 1.29 on NTU in every benchmark run. |
| gas_liquid_contactor.py:73 | liquid_flow_exponent = +0.3 | UNSOURCED | Onda Eq (1)-(2) imply aw ∝ L^~0.1 (Re_L^0.1) and kL·aw ∝ L^~0.7 ((L/aw)^(2/3) times aw^(0.4) times aw). Neither equals 0.3. | Not derivable from Onda; replace with the Onda closure (section 2). |
| gas_liquid_contactor.py:74 | liquid_resistance r = 0.5 | DESIGN CHOICE | r should be H·k_G/k_L at reference flows. No source for 0.5. | Value not justified in fidelity plan. |
| gas_liquid_contactor.py:75 | oxidant_enhancement_conc = 3.0 mg/L, E term 1 + oxidant/3 | WRONG (functional form) | Azizi 2015 p.6: HS- + HOCl is fast (apparent k ~1.2e9 L/(mol s) at 25 °C, abstract; Biard 2010 range 1e6-1e9). At 0.1 mol/m3 HOCl the Hatta number is O(10-1e4), so E ≫ 1 (fast regime). A linear E = 2 at 3 mg/L is not the fast regime. | See defect D5. |
| gas_liquid_contactor.py:76 | alkalinity_enhancement_conc = 2.0 meq/L, E term 1 + alk/2 | UNSOURCED, WRONG (form) | Azizi 2014 §2.4 computes E from reversible OH-/CO3/HCO3/HS- reactions (eq 26-27, Biard & Couvert appendix Table A.3). A linear sum is not that. | Replace with Azizi 2014 E. |
| gas_liquid_contactor.py:77 | pressure_pa = 101325 Pa | DESIGN CHOICE | Standard atmosphere. Benchmark does not pass pressure; sump uses SCRUBBER_PRESSURE_PA (not checked). | Check that the two match. |
| gas_liquid_contactor.py:80 | co2_liquid_film = 1e-4 m/s | DESIGN CHOICE (placeholder) | Comment says "first-principles placeholders, to be fitted". Onda Eq (2) would give kL from L, a_w, packing. Not computed. | Replace with Onda kL. |
| gas_liquid_contactor.py:81 | co2_transfer = 720 m3/h (kL·a·V) | DESIGN CHOICE; plant b3 = 397.4 (FITTED) | Arithmetic checked: 1e-4 m/s × a 100 m2/m3 × V 20 m3 = 0.2 m3/s = 720 m3/h. a and V are not sourced. | h2s_plant.py:42 is fitted. Units consistent. |
| gas_liquid_contactor.py:117 | E_H2S = 1 + oxidant/3 + alk/2 | UNSOURCED, WRONG (form) | See rows 75-76. | Replace. |
| gas_liquid_contactor.py:118-119 | floors gas_ratio, liquid_ratio ≥ 0.01 | DESIGN CHOICE | Numerical guard. | Fine. |
| gas_liquid_contactor.py:128-129 | density_mg_per_h = M/22.414·273.15/T (mg/h per ppmv·m3/h) | SOURCED (ideal gas) | Hand check: 1 ppmv·m3 at STP = 1e-6 m3 / 0.02241 m3/mol × 34.08 g/mol = 1.52 mg. Code gives 1.52 at 0 °C. Correct. | Pressure is not used here (assumes 1 atm). |
| gas_liquid_contactor.py:131 | slope = y*/x: H2S equilibrium at gas inlet T | DESIGN CHOICE, questionable | Henry and pKa are evaluated at the gas inlet temperature, not the interface/liquid temperature. The comment "film at the gas temperature" is not a standard argument. | Hcp B = 2100 K: a 10 K error changes back-pressure by ~28%. Plant liquid reaches ~3 °C (physics review line 88). Defect D3. |
| gas_liquid_contactor.py:133-134 | S = m·G/L, S = 0 if any oxidant > 0 | S = m·G/L is SOURCED form (checked by hand, see note). The oxidant switch is WRONG (discontinuous, no inventory bound). | Hand check: m (mole) = 1.89·slope where x is mg/L, and G_molar/L_molar gives S = slope·G·1.52e-3·(273/T)/L. The code's capacity_ratio matches. | Defect D1. |
| gas_liquid_contactor.py:138-139 | efficiency = 1 - out/in; sulfide_load = (in - out)·G·density/60 (mg/min) | SOURCED (arithmetic) | Units checked: ppm·m3/h·mg/h per ppm·m3/h gives mg/h, /60 gives mg/min. Consistent with the comment. | Fine. |
| gas_liquid_contactor.py:145 | equilibration_flow = fraction·S·L | DESIGN CHOICE (ad hoc) | Used as the sump approach rate in scrubber_sump.py:106 via relaxation_average. Bounded by L (checked: fraction·S ≤ 1 for all S, NTU). | Not a derived time constant. Defect D1. |
| gas_liquid_contactor.py:149-159 | kremser_fraction: (1-u)/(1-Su) for S<1, (1-u)/(S-u) for S>1, u = exp(-NTU|1-S|); NTU/(1+NTU) at S=1 | SOURCED (standard continuous Kremser), algebra checked | Hand check: S=2, NTU=1 gives 0.387 from both (1-u)/(S-u) and the general (1-e^{-N(1-S)})/(1-S e^{-N(1-S)}). S→1 limit NTU/(1+NTU). S=0 gives 1-e^{-NTU}. Seader & Henley (I4RPZ3T3) not read to confirm the book equation number. | Correct. |
| gas_liquid_contactor.py:162-176 | h2s_equilibrium_ppmv: unionized fraction, C_H2S/Hcp → ppmv | SOURCED (units and form) | Units: mg/L = g/m3, /M gives mol/m3. Hcp in mol/(m3·Pa) gives Pa. Hand check: 1 mg/L total sulfide gives 145 ppmv at pH 7 and 2.9 ppmv at pH 9, 25 °C. Ka1 pKa 7.0 at 25 °C matches Azizi 2015 p.2 text. Registry internals (Hershey/Millero) not checked here (group B). | Correct. |
| gas_liquid_contactor.py:179-204 | CO2 uptake: NTU = kLaV·E·Hcp·RT/G; absorbed = G_mol·(y_in - y*)·(1-e^{-NTU}) | SOURCED (form), units checked | Dimensional check: kLaV [m3/h] × Hcp·RT [dimensionless] / G [m3/h]. Form is the standard well-mixed-liquid result. Hand numeric check at 420 ppm, 500 m3/h gives NTU ≈ 5 at 30 °C. | Liquid-film NTU with E from OH- only (see D6). |
| gas_liquid_contactor.py:192 | CO2 Henry at gas T | DESIGN CHOICE (see row 131) | Same issue as the H2S Henry. | Defect D3. |
| gas_liquid_contactor.py:201 | NTU_CO2 uses E(Ha) | see reactive_absorption rows | | |
| reactive_absorption.py:283-289 | k(CO2+OH-) = 10^(11.895 - 2382/T) L/(mol s), /1000 to m3/(mol s) | UNSOURCED (cited, not verified) | Cited as Pohorecki & Moniuk 1988 (doi 10.1016/0009-2509(88)85159-5). The Zotero PDF attached to that item is Graaf et al. 1988 (methanol synthesis). Units checked: 8.0e3 L/(mol s) at 298 K, i.e. 8.0 m3/(mol s), the right order. | Reattach the correct PDF and check the coefficients. |
| reactive_absorption.py:292-297 | D_CO2 = 2.35e-6 exp(-2119/T) m2/s | SOURCED | Versteeg & van Swaaij 1988 eq (8) (VRIETLB7). OCR garbles the exponent; Table VIII gives 1.74-2.05e-9 m2/s at 298 K, and the formula gives 1.91e-9. | Correct. |
| reactive_absorption.py:300-308 | Ha = sqrt(k2 [B] D)/kL | SOURCED (film theory, pseudo-first order) | Standard Hatta number; Azizi 2014 §2.4 uses the same definitions (not checked equation by equation). | Valid only when E_inf ≫ Ha. |
| reactive_absorption.py:311-315 | E = Ha/tanh(Ha) (1+Ha²/3 for Ha<1e-4) | SOURCED (film theory, pseudo-first-order irreversible) | Small-Ha series checked by hand. Azizi 2014 §2.4 says reversible alkaline reactions need eq 27 instead. | Validity limit: E_inf = 1 + (D_B/D_A)[B]/C_Ai ≫ Ha. See D6. |
| reactive_absorption.py:280 | _SMALL_HATTA = 1e-4 | DESIGN CHOICE (numerical) | | Fine. |
| scrubber_column.py:223 | _NAOCL_G_PER_MOL = 74.44 | SOURCED (molar mass) | Basis of "free_chlorine" in the liquid schema not checked. If it is Cl2-equivalent the factor is 70.9. | Check the species basis (group B). |
| scrubber_column.py:249-262 | oxidant = free Cl × 74.44 (mg/L), alkalinity in meq/L, sulfide = total sulfide × 34.08 (mg/L) | SOURCED (units) | mol/m3 × g/mol = mg/L; charge mol/m3 = meq/L. | Correct subject to the Cl basis. |
| scrubber_column.py:268-269 | relaxation_average(x) = (1-e^{-x})/x, 1 for x→0 | DESIGN CHOICE (exact average of an exponential approach, with an ad hoc rate x) | Used in scrubber_sump.py:106, 114. | With S = 0, equilibration_flow = 0 and the average returns 1. Defect D1. |
| scenarios/gas_source.py:23 | mean_gas_flow = 500 m3/h | UNSOURCED (synthetic) | fidelity plan row 3-5 says synthetic. Plant FI-0872 median ~118 m3/h recirc, blower 55,220 m3/h design. Plant b3 gas 52,119.7 m3/h (h2s_plant.py:38) is FITTED. | Not plant-representative. |
| gas_source.py:24-26 | gas amplitude 100, min 200, max 800 m3/h | UNSOURCED (synthetic) | No source. | Replace with historian data. |
| gas_source.py:27 | gas noise 10 m3/h per 5-min step | UNSOURCED | No source. | |
| gas_source.py:28 | gas drift scale 0.05 m3/h per step | UNSOURCED | drift.py: value + N(0,1)·scale. Std after 1 day ≈ 0.05·√288 ≈ 0.85 m3/h. Clip at ±amplitude. No mean reversion. | |
| gas_source.py:31 | mean H2S = 50 ppmv | UNSOURCED (synthetic) | Plant H2S not checked here. | |
| gas_source.py:32-35 | H2S amplitude 20, min 5, max 200 ppmv; noise 3 ppmv | UNSOURCED | No source. | |
| gas_source.py:36 | H2S drift scale 0.1 ppmv/step | UNSOURCED | As above. | |
| gas_source.py:39 | steps_per_day = 288 | SOURCED (arithmetic) | 5-min steps, matching the plant 5-min loop (fidelity plan items 1-2). | Correct. |
| gas_source.py:103 | phase = (step mod 288)/288 · 2π | SOURCED (arithmetic) | One cycle per day; sin peaks at 06:00 (step 72). | "high-activity hours" comment has no citation. |
| gas_source.py:137-139 | load shift multiplies h2s_ppm only (not gas flow) | Review claim WRONG (stale) | Review (docs/reviews/2026-12-09-process-control.md:73) says the multiplier hits both flow and ppm (m²). The current code scales ppm only (line 139), as the docstring says. | Benchmark line 925 also scales initial free chlorine by the multiplier (not in this group). |
| gas_source.py:139 | h2s_ppm *= multiplier after clipping to [min, max] | DESIGN CHOICE (minor defect) | Clipping happens in channel_step, then the multiplier is applied, so ppm can exceed max_h2s_ppm (200). | Defect D7. |
| benchmarks/h2s_scrubber.py:305-311 | defaults ntu_ref 3.0, nominal gas 500, exponents -0.3/+0.3, r 0.5, co2 film 1e-4, co2 transfer 720 | as rows above | | |
| benchmarks/h2s_scrubber.py:324 | inlet_co2_ppm = 420 | SOURCED (ambient) | NOAA global-mean CO2 cited in the code. Plant b3 fit = 4538.9 ppm (h2s_plant.py:40). | Ambient is not plant-representative; the code comment says so. |
| h2s_plant.py:38-44 (plant pins) | gas 52,119.7; CO2 4538.9 ppm; co2_transfer 397.4; ntu_ref 5.1658 | FITTED (per the file comment, pH-buffering search) | Recorded in analysis/015_joint_search.py and the 015 diary (not read). | Fitted with pH responses only; not validated against outlet H2S in this group. |
| h2s_plant.py:190 | regime NTU scales 1.607 (before outlet change), 0.783 (after acid clean) | FITTED | Fitted per regime (analysis/015_contactor_ntu.py). | A regime multiplier on NTU absorbs unmodelled physics (packing change, acid clean). |

## 2. Ad hoc forms and proposed replacements

Answers to the specific questions:
- Is the contactor a standard form? The gas-film Kremser (`kremser_fraction`) and the CO2 1-exp(-NTU) are standard. The NTU closure is standard in structure (two-film) but uses ad hoc inputs: E = linear sum, liquid exponent 0.3, r = 0.5, and an unsourced ntu_ref. The oxidant switch S = 0 is ad hoc.
- Is stripping bounded by liquid inventory? Only partly. With no oxidant, the Kremser S > 1 branch plus the relaxation factor gives an approximate bound. With any oxidant (S = 0) there is no bound (D1).
- Does CO2 use a proper rate form? No. It uses pseudo-first-order OH- only. Carbonate and bicarbonate reactions are missing, and at pH below ~10.5 they control CO2 uptake (Azizi 2014 §1, eq 3-4 and 27).

A. Liquid-side closure (E sum, liquid exponent, r, ntu_ref). Replace with the two-film closure and Onda packing correlations:
- Equation: 1/K_OG = 1/k_G + H/(E·k_L), NTU_OG = K_OG·a·Z·A_c/G_m (molar gas flux). k_G, k_L, a from Onda 1968 (verified):
  - a_w/a_t = 1 − exp{−1.45 (σ_c/σ)^0.75 (L/(a_t μ_L))^0.1 (L²/(ρ_L² g a_t))^−0.05 (ρ_L L²/(a_t σ))^0.2}, Eq (1)
  - k_L (ρ_L/(μ_L g))^{1/3} = 0.0051 (L/(a_w μ_L))^{2/3} (μ_L/(ρ_L D_L))^{−1/2} (a_w d_p)^{0.4}, Eq (2) (Onda reports m/h)
  - k_G RT/(a_t D_G) = 5.23 (G/(a_t μ_G))^{0.7} (μ_G/(ρ_G D_G))^{1/3} (a_t d_p)^{−2.0}, Eq (3)
- Parameters: packing type and d_p, a_t, void fraction (Onda is for random packing; Billet & Schultes L792WK4Z for structured/random, not read), column area and packed height Z (plant: "plastic media, type and dimensions unknown", fidelity plan row 13), H = Hcp(T_interface), D_H2S, D_CO2 (Versteeg eq 8 for CO2). Source for the plant: the packing vendor or a measured k_L·a from plant data. Use the plant's fitted ntu_ref only as a check.
- Onda's correlations are for water at 20-30 °C; apply temperature corrections or fit a plant multiplier with a reason.

B. Oxidant enhancement (linear E, S = 0 switch). Replace with a reaction-regime E:
- Rate: HS- + HOCl. Azizi 2015 abstract: apparent k = 1.2×10^9 L/(mol s) at 25 °C (OCR superscripts; the exponent is read from the text). Azizi 2015 p.6 states that Vilmain 2014 values are apparent and probably overestimated. The Vilmain PDF did not parse, so its numbers are not verified.
- Pseudo-first-order Hatta for H2S: k' = k·[HOCl]·K_a1/[H+] (valid for fast acid-base equilibrium, but reversibility is needed: Azizi 2014 eq 27 with Biard & Couvert appendix Table A.3).
- Ha = sqrt(k'·D_H2S)/k_L. In the fast regime use E_inst = 1 + (D_B/D_A)·[B]_bulk/C_Ai (Danckwerts; DeCoursey 1974 AZLLXFV9 is the Zotero item, not read, so the formula is not verified against it).
- Parameters: [HOCl] from the free-chlorine state (basis check), D_H2S (no source in library yet), k_L from A.

C. Stripping factor S = 0 under oxidant. Replace the switch with a liquid balance: keep y* = slope·x for all states and treat oxidation as an irreversible liquid sink (k_ox·[HOCl] as in Azizi 2015). Bound the transfer rate by the sump inventory over dt. Source: Azizi 2015 (sink kinetics), Azizi 2014 (column structure).

D. Relaxation factor (scrubber_sump.py:106, 114, and equilibration_flow). Replace with an explicit sump mass balance using the column liquid flow as the exchange rate, and drop relaxation_average. No time constant is then assumed.

E. CO2 closure (pseudo-first-order OH-). Replace E with Azizi 2014 §2.4 eq 26-27 (Ca*, reversible OH-/CO3/HCO3/HS- reactions, Biard & Couvert appendix Table A.3, not read). Validate against Onda, Sada & Takeuchi's CO2-NaOH packed-column data, which are in the Onda 1968 PDF (TPANV2H8, second paper, pp.62+; only the first pages were read).

F. Gas source (synthetic diurnal sine plus random walk). Replace the parameters with a fit to the two-year plant historian (h2s_plant.py notes it exists). The current defaults are not sourced.

## 3. Defects

Each item has a concrete failure scenario. Numbers are from hand calculations or short numeric checks with the code's formulas, at 25 °C, pH 9 (slope 2.87 ppmv per mg/L), G = 500 m3/h, L = 118 m3/h, NTU = 2.59 or 2.82.

- D1 (WRONG, real bug): liquid inventory is not enforced when oxidant is present. `gas_liquid_contactor.py:133-134` sets S = 0 for any oxidant > 0. Then `equilibration_flow = 0` (line 145), so `relaxation_average` returns 1 (`scrubber_column.py:268-269`). The full gas-side rate is applied every step.
  - Scenario: sump total sulfide 30 mg/L, pH 9, free chlorine 1 mg/L. y* = 2.87 × 30 = 86 ppmv > 50 ppmv inlet. Outlet ≈ 84 ppmv. Load ≈ −431 mg/min (≈ −26 g/h), applied at full rate each step. The sump holds 4.6 m3 × 30 mg/L ≈ 138 g, so it empties in ~5 h. Without a clip in the holdup (not in this group; check VariableHoldup), sulfide goes negative. Even with a clip, the outlet stays enriched (84 ppmv, removal −68%) for the whole period.
  - Without oxidant, the same inventory bounds the transfer through the relax factor; the bound is approximate.
- D2 (WRONG, physics): ratio of oxidant form in the NTU. `gas_liquid_contactor.py:117, 125`. At 3 mg/L HOCl, E = 2 and the NTU factor E/(E+0.5) = 0.80. At 30 mg/L, E = 11 and the factor is 0.96. In the fast regime (Azizi 2015 k), E ≫ 1 and the factor is ~1 at any chlorine ≥ 0.1 mol/m3. The code therefore predicts a 20% NTU change between 3 and 30 mg/L that the chemistry does not support, and gets the trend wrong at low chlorine.
- D3 (WRONG, likely): interface equilibrium at gas temperature. `gas_liquid_contactor.py:131, 192`. Henry's law B = 2100 K for H2S. Scenario: liquid at 3 °C (plant, physics review line 88), gas at 25 °C. Hcp at 3 °C is higher by exp(2100 (1/276 − 1/298)) ≈ 1.75. The code gives back-pressure 43% too low, so outlet H2S is too low and removal is overstated. CO2 has the same issue, with the CO2 rate constant also T-dependent (k2 is 8.0e3 vs 4.1e3 L/mol/s at 25 vs 14.6 °C, my calculation).
- D4 (WRONG, documentation and semantics): `contactor.py:69` docstring. ntu_ref is the E→∞ NTU, not the unreacted NTU. At E = 1 and defaults the NTU is 2.0, not 3.0. The benchmark comment (`h2s_scrubber.py:306`) repeats the wrong claim.
- D5 (INCONSISTENT default): nominal_recirc = 50 (`gas_liquid_contactor.py:72`) is never overridden, while the benchmark runs at 118. Every benchmark run carries NTU × 1.29 silently.
- D6 (WRONG, CO2 kinetics): `reactive_absorption.py:300-315` uses only OH- as the reagent. At pH 9 ([OH-] = 0.01 mol/m3) I get Ha = 0.12 and E = 1.005, so there is no enhancement. Azizi 2014 says carbonate and bicarbonate reactions enhance CO2 uptake at pH 9-10 (eq 3-4, 27). The code under-predicts CO2 uptake there. At plant CO2 (4539 ppm, C_Ai ≈ 0.16 mol/m3), E_inf = 1 + 4.7·[OH-]: at [OH-] = 1 mol/m3 I get Ha = 1.5 and E_inf ≈ 6, so the pseudo-first-order E is marginal (10-20% error). Its validity needs an explicit check.
- D7 (minor defect): `gas_source.py:139` applies the load multiplier after the clip in `channel_step` (`sinusoidal_channel.py:49-53`). With load_shift_multiplier > 1, h2s_ppm can exceed max_h2s_ppm = 200 ppmv. Example: 200 × 2 = 400 ppmv.
- D8 (STALE finding): the review's claim that LOAD_SHIFT scales flow and ppm (m²) does not apply to this file. Current code scales ppm only (`gas_source.py:137-139`). The benchmark separately scales initial free chlorine (`h2s_scrubber.py:925`), which is outside this group.
- D9 (citation): Pohorecki & Moniuk 1988 is not verified. The Zotero item 2WBPSELN has the wrong PDF attached. The Lewis & Whitman citation in the docstring has no library item.
- D10 (citation, minor): the CO2 Henry B = 2300 K (`sander_2023.py`, Burkholder row) differs from Versteeg eq 4 (B = 2044 K, giving Hcp = 3.36e-4 at 298 K, which matches the code's 3.4e-4). The Sander row was not extracted, so the discrepancy is not resolved. Effect at 288-298 K is ~3%.
- D11 (not verified): H2S Hcp = 1.0e-3 mol/(m3·Pa), B = 2100 K. This matches the fidelity-plan recap of Sander but the Burkholder/Sander PDF was not extracted. Registry pKa1 internals were not checked (group B).
