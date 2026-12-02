# Process-Control AvN Nitrogen Benchmark

A BSM1-layout activated-sludge benchmark where adaptive aeration control can beat
every constant setpoint, built on ASMG1 two-step nitrification and four-step
denitrification with N₂O. This spec fixes the biology, its sources, the generic
modules it needs, and the acceptance experiments that must pass before any RL.

The source transcriptions behind every number here, with page and table
references, are in
`projects/process-control-baselines/docs/notes/2026-11-29-avn-biology-validation.md`.

## Why not ASM1, and why not raw ASMN

ASM1 lumps nitrite and nitrate and nitrifies in one step, so in BSM1 total N barely
responds to aeration (BSM1 constant-action sweep, 167 days, 5 seeds: mean daily TN
spans only 15.1–16.3 g N/m³ across DO 1–2 mg/L and nitrate setpoints 1–5).

Hiatt & Grady's ASMN (2008a) adds AOB, NOB, nitrite and NO/N₂O, but used verbatim
it is wrong for this plant:

- It was built and validated on industrial (BASF) wastewater at 30 d SRT. At
  15 °C it produces no nitrite accumulation at steady state and essentially none
  at any DO under dynamic load (H&G 2008b, p. 2137). Its Ratkowsky constants
  (H&G 2008b, Table 3) give NOB faster growth than AOB at 15 °C (0.68 vs 0.58 d⁻¹).
- Mixotrophic NOB growth (R11, β_g = 6), ANRA (R6–R7) and the industrial
  inhibitor/pollutant processes (R17–R18) are outside a municipal benchmark.
- With default parameters in BSM2, 6.42 % of influent N leaves as N₂O, against
  0.36 % after municipal calibration (Guo & Vanrolleghem 2014, Table 2).
- The printed paper has errors that silently break a literal transcription:
  FNA Eqs. 4–5, the R3 oxygen term (K_OH → K_OH3), the missing minus signs on
  every S_O coefficient in Table 4, and k_a printed per hour instead of per day.

## Biology: modified ASMG1

ASMG1 (Guo & Vanrolleghem 2014; Guo 2014, Appendices D–F) is ASMN recalibrated for
municipal wastewater in BSM2 at 15 °C. It drops R6–R7, R11, R17–R18, adds S_N2 so
nitrogen closes, and adds two AOB denitrification processes (nitrifier
denitrification, Mampaey et al. 2013) that produce N₂O at low and intermediate DO.
The benchmark uses the **modified** ASMG1, whose AOB denitrification has a
normalised Haldane DO term (G&V 2014, Eqs. 1–5).

- **States (18):** S_O, S_S, S_I, S_NH4, S_NO3, S_NO2, S_NO, S_N2O, S_N2, S_ND,
  S_Alk, X_I, X_S, X_H, X_AOB, X_NOB, X_P, X_ND (Guo 2014, Appendices D, F).
- **Processes (15):** hydrolysis of X_S and X_ND, ammonification, aerobic
  heterotrophic growth, four heterotrophic denitrification steps, heterotroph
  decay, AOB and NOB growth on free ammonia and free nitrous acid, two AOB
  denitrification steps, AOB and NOB decay (Guo 2014, Appendix E).
- **Parameters:** the calibrated ASMG1 values at 15 °C (G&V 2014, Tables 3–4),
  the untuned values from Guo 2014 Table 4.2 ("Value in ASMG1"), and H&G 2008a
  Table 2 for anything ASMG1 inherits unchanged. Each parameter field cites its
  table and row. Where G&V Table 3 and Guo Table 4.2 disagree, G&V Table 3 (the
  published calibration) wins; Table 4.2 copied some default values.
- **Temperature:** Ratkowsky growth for heterotrophs, AOB and NOB (Guo 2014,
  Eq. 2.4; H&G 2008b, Table 3), and Arrhenius at 15 °C reference for hydrolysis
  (θ 1.041), heterotroph decay (θ 1.072) and nitrifier decay (θ 1.116) (Guo 2014,
  Appendix E notes 2–3, Table 4.2).
- **Free ammonia and free nitrous acid:** Anthonisen et al. (1976), Eqs. A1–A4,
  in mg N/L as Guo 2014 Eqs. 2.1–2.2 use them:
  S_FA = S_NH4 · 10^pH / (exp(6344/(273.15+T)) + 10^pH),
  S_FNA = S_NO2 / (1 + exp(−2300/(273.15+T)) · 10^pH).

### Source corrections

Each is a documented typo, fixed so every process row conserves COD, nitrogen
and charge. The continuity checker (module 5) enforces this in tests.

| Where | Printed | Used | Evidence |
|---|---|---|---|
| Guo 2014 App. E, P5–P8 | ρ_P4 · (K_OH1+S_O)/S_O · … | direct anoxic rate μ_H · η_Hi · S_S/(K_Si+S_S) · K_OHi/(K_OHi+S_O) · … · X_H | printed form is 0/0 at S_O = 0; algebraically equal elsewhere |
| Guo 2014 App. E, P8 | (K_F1+S_F)/(K_F5+S_F) | (K_S1+S_S)/(K_S5+S_S) | ASMG2d symbols copied into ASMG1 |
| Guo 2014 App. E, P11 | S_FNA²/K_IFA,2 | S_FNA²/K_IFNA,2 | Andrews term inhibits on its own substrate |
| Guo 2014 App. E, P12–P13 | S_FA/(K_FA,AOBden + S_O); P13 S_NO/(K_NO,AOBden + S_FNA) | S_FA/(K_FA,AOBden + S_FA); S_NO/(K_NO,AOBden + S_NO) | Monod form |
| Guo 2014 App. D, P6 S_Alk | 7/64 · (1−Y_H η_YH)/(Y_H η_YH) | 1/8 · … | charge continuity |
| Guo 2014 App. F COD of NO₃, NO₂, NO, N₂O, N₂ | +64/14, +48/14, +40/14, +31/14, +24/14 | −64/14, −48/14, −40/14, −32/14, −24/14 | COD continuity |

### Gaps the sources leave, and how they are filled

| Gap | Fill | Source of the fill |
|---|---|---|
| f_P, i_N,XP | 0.08, 0.06 | H&G 2008a Table 2 (f'_D, i_N/XD); identical to BSM1 |
| K_O,Hyd, K_NOx,Hyd | K_OH1, K_NO3 | ASMN R15 (H&G 2008a, Table 3) uses these |
| θ for ammonification | 1.03 | H&G 2008b, p. 2136 |
| K_NH for AOB denitrification (G&V Eq. 5) | not used: Guo 2014 App. E uses S_FA with K_FA,AOBden 0.0027 | Guo 2014 Table 4.2 |
| pH | fixed per run, configurable; **default to decide** | neither G&V 2014 nor Guo 2014 states one |
| NO and N₂ diffusivity and Henry constants | from a cited physical-property compilation | open: Sander (2015) Henry compilation, already the basis of `chemistry/aqueous.py` |

## What the benchmark can and cannot show

At 15 °C a stable nitrite shunt is not supported by any of the seven sources, so
it is not the benchmark's premise. The mechanisms the model does carry:

1. **Time-shared anoxic volume.** Intermittent aeration of the aerobic zones lets
   heterotrophs denitrify during rest periods (ASMG1 P5–P8 switch on as S_O falls).
   Floc-scale simultaneous nitrification–denitrification is not modelled: the
   reactors are homogeneous.
2. **Aeration energy.** Not over-nitrifying during low load saves blower energy.
3. **Carbon on demand.** External carbon lifts denitrification when influent COD
   runs short. H&G 2008b warns that carbon-starved denitrification emits up to
   35–40 % of denitrified N as NO + N₂O at COD/N ≤ 3.5, so this is a real trade-off.
4. **N₂O.** AOB denitrification raises N₂O at low and intermediate DO, so
   low-DO operation is penalised through CO₂-equivalent emissions.
5. **Warm-season nitrite.** H&G 2008b found nitrite accumulation at 25 °C and
   DO 0.4 mg/L; a seasonal-temperature variant can test whether a shunt pays in
   summer.

## Plant, actions, observations, reward

- **Plant:** the BSM1 layout and settler (Alex et al. 2008), ASMG1 biology,
  sludge flows fixed at the BSM1 defaults (SRT ≈ 9 d) or on a slow PI.
- **Influent:** the BSM1 dry, rain and storm profiles mapped onto ASMG1: S_NO → S_NO3;
  S_NO2 = S_NO = S_N2O = 0; S_N2 = 13.32 g N/m³ (saturated, Guo 2014 Fig. 4.10);
  X_BA → 0 (BSM1 influent carries none).
- **Actions (hourly):** one shared aerobic-zone DO setpoint for separate PIs in
  reactors 3–5, aerated fraction of a 24-minute aerate/rest cycle, and external
  carbon flow into reactor 1. The flow bound is 0–5 m³/d (Alex et al. 2008,
  Table 15, p. 28); the feed has 400 kg COD/m³ of readily biodegradable
  substrate (Alex et al. 2008, §7, p. 18). Internal recycle stays on the BSM1
  nitrate PI.
- **Observations:** NH4, NO2, NO3 and DO in the last aerobic reactor, NO3 in
  reactor 2, influent flow and NH4, running 24-h effluent NH4 and TN, time of day,
  realised actions.
- **Reward:** negative cost in euros per one-hour agent step. Integrate energy,
  carbon and N₂O flow costs over the hour; add the full AbwAG levy increment on
  the step when a compliance composite closes. Price the unchanged BSM1 COD
  feed using Methanex methanol €/kg COD as a cost proxy.
- **Permits:** German AbwV Anhang 1 is the default in-episode regime. The dry
  BSM1 profile's mean raw BOD₅ load is 3,569.93 kg/d, selecting size class 4
  (600–6,000 kg/d): NH₄-N 10 mg/L and N_ges 18 mg/L, where N_ges = NH₄-N +
  NO₂-N + NO₃-N. Assess non-overlapping, flow-weighted two-hour composites
  only while reactor-5 temperature is at least 12 °C. Assess the AbwAG levy
  from permit N_ges and annual flow, applying the compliant half-rate and
  §4(4) exceedance schedule. Do not apply a 5 mg/L threshold or multiplier.
  Report TN and rolling 24-hour signals separately; EU directive limits are
  annual-mean context and are not priced.
- **Episodes:** weeks long, starting from states pre-run for at least three
  sludge ages, because AOB/NOB populations shift over 3–6 weeks at 9 d SRT.

## Modules

**One module, one source.** A leaf module implements exactly one paper section,
correlation, datasheet, regulation or price series, cites it in its docstring,
and is tested against numbers taken from that source. Shared physics is organised
by concept and serves every process (the same temperature laws serve the H₂S
scrubber and the bioreactors). Assembly modules (plants, benchmark presets) wire
leaves together and contain no physics.

Paths are under `process_control/`. "Consolidates" means existing copies move onto
the leaf in the same change, with no parallel implementation left behind.

| Module | Implements (one source) | Replaces or extends |
|---|---|---|
| `temperature/theta_correction.py` | empirical k·θ^(T−T_ref) | consolidates `asm1.apply_arrhenius`, `anaerobic_digester._temp_correction`, the kLa correction in `units/exchange.py` |
| `temperature/arrhenius.py` | k·exp(−(Ea/R)(1/T − 1/T_ref)) | consolidates the hypochlorite decay correction in `units/scrubber_liquid.py` |
| `temperature/ratkowsky.py` | Ratkowsky et al. (1983) square-root growth model | new |
| `rate_laws/monod.py` | Monod saturation | consolidates copies in `asm1`, `asm2d`, `anaerobic_digester`, `chemistry/precipitation` |
| `rate_laws/noncompetitive_inhibition.py` | K/(K + S) | same consolidation |
| `rate_laws/andrews.py` | Andrews (1968) substrate inhibition | new |
| `rate_laws/normalized_haldane.py` | Guo & Vanrolleghem (2014) Eqs. 1–4 | new |
| `chemistry/constants/anthonisen_1976.py` | NH₄⁺ and HNO₂ dissociation as Anthonisen Eqs. A1–A4 | new; free ammonia and free nitrous acid go through the existing speciation code |
| `gas_transfer/higbie_scaling.py` | kLa_i = kLa_O₂·√(D_i/D_O₂) (Foley et al. 2010 Eq. 10) | new |
| `gas_transfer/diffusivity_*.py` | one module per diffusivity source (e.g. Tamimi et al. 1994 for N₂O) | new |
| Henry constants for N₂O, NO, N₂ | rows in the existing `chemistry/aqueous.py` Henry table (Sander compilation) | extends |
| `units/exchange.py` dissolved-gas exchange | one exchange model for any gas, built from the leaves above | the BSM1 oxygen transfer is its O₂ instance |
| `conservation/continuity.py` | COD, element and charge continuity of a Petersen matrix | new; checks ASM1, ASM2d and ASMG1 |
| `conservation/aggregates.py` | stream totals (COD, TN, TKN, TSS) from a composition matrix | replaces per-model `compute_tkn`, `compute_tn`, `compute_cod` |
| `units/asmg1/schema.py` | ASMG1 components (Guo 2014 App. F) | new |
| `units/asmg1/composition.py` | COD, N and charge content per component (Guo 2014 App. F, corrected) | new |
| `units/asmg1/parameters.py` | G&V 2014 Tables 3–4; Guo 2014 Table 4.2; H&G 2008a Table 2 for inherited values | new |
| `units/asmg1/heterotrophs.py` | P1–P9 (Guo 2014 App. E, corrected) | new |
| `units/asmg1/nitrifiers.py` | P10, P11, P14, P15 | new |
| `units/asmg1/aob_denitrification.py` | P12–P13 (Mampaey et al. 2013 as modified by G&V 2014) | new |
| `units/asmg1/stoichiometry.py` | Guo 2014 App. D, corrected | new |
| `interfaces/asm1_to_asmg1.py` | one mapping between two component sets | new; used for the BSM1 influent |
| `feeds/bsm1_external_carbon.py` | the BSM1 carbon source (Alex et al. 2008) | new, on a generic flowsheet feed inlet |
| `actuators/duty_cycle.py` | on/off within a cycle at a commanded fraction | new |
| `compliance/rolling_average.py` | windowed average held in env state | new |
| `permits/eu_uwwtd.py` | EU urban wastewater directive N limits | new |
| `economics/gwp_ipcc_ar6.py` | N₂O global warming potential | new |
| `economics/<price series>.py` | one module per cited price series | new; replaces per-benchmark price constants over time |
| `controllers/ratio.py`, `controllers/cascade.py` | generic ratio and cascade control on the existing PI | new |
| `strategies/avn_regmi_2014.py` | AvN control law (Regmi et al. 2014) | new |
| `strategies/nh4_do_cascade.py` | ammonia-based aeration control | new |
| `sensors/<product>.py` | one module per sensor datasheet, parameterising `sensors/response_time.py` | future |

Assembly: the BSM1 benchmark becomes generic over its biology (stream qualities
through `conservation/aggregates`, influent through an interface), and
`benchmarks/bsm1_avn.py` wires ASMG1, the carbon feed, the duty cycle, the
compliance windows and the cost terms with a registry entry.

## Acceptance before any RL

- **E0, model checks.** Every ASMG1 row closes COD, N and charge (module 5). The
  FA/FNA functions reproduce Anthonisen's worked values. Under the BSM default
  control, the N₂O emission factor lands in the range G&V 2014 report for
  calibrated ASMG1 (order 0.1–1 % of influent N), and effluent NH4/TN are within
  BSM-plausible ranges.
- **E1, constant-action sweep.** DO setpoint × aerated fraction × carbon dose,
  each point pre-run three sludge ages, 5 seeds × dry/rain/storm. Report cost,
  daily NH4 and TN (mean and peak), violation days, N₂O emission factor, and the
  nitrite share of oxidised N. Shows whether the safe region is reachable.
- **E2, feedback controllers.** NH4→DO cascade, AvN on the aerated fraction, AvN
  with a carbon rule. Pass: the best constant setpoint costs at least X % more
  than the best controller at equal compliance, and AvN beats the best constant
  setpoint by a margin fixed in the experiment plan before running. Repeat at
  15 °C and at 25 °C.

If AvN does not beat the best constant setpoint at 15 °C, the diary records that,
and the benchmark's claim narrows to what E1/E2 support.

## Open decisions

- **Resolved: pH.** Use configurable pH fixed within each run, default 7.0. E0/E1
  also get a 6.8–7.5 sensitivity arm in Phase I; Phase G only adds the parameter.
- **Resolved: NO/N₂ diffusivities.** Use measured liquid values: N₂
  2.01×10⁻⁹ m²/s at 25 °C (Ferrell & Himmelblau 1967, Table II, p. 112), and NO
  (2.21±0.02)×10⁻⁹ m²/s at 25 °C (Zacharia & Deen 2005, p. 214). Use separate
  source modules and the 25 °C Ferrell O₂ value as their Higbie reference.
- **Resolved: gas stripping floor.** For N₂O, NO and N₂ use
  `kLa_gas = max(higbie_ratio * kLa_O2, rest_kla)` in every reactor, including
  anoxic reactors 1–2. Set configurable `rest_kla=3.5 d⁻¹` (zero is allowed), the
  midpoint of Foley et al.’s indicative 3–4 d⁻¹ for quiescent zones, which include
  anoxic zones (2010, p. 837). O₂ retains the BSM1 kLa convention without a floor.
- **Resolved: gas-side equilibrium.** Use dry-air N₂ at 0.780848 mole fraction
  (Picard et al. 2008, as published by NIST), N₂O at 339.1 ppb from the Japan
  Meteorological Agency's "Nitrous Oxide (N₂O)" page, Global average section
  (WDCGG 2025 global mean annual mole fraction), and zero NO partial pressure
  as a trace-gas stripping boundary.
  Convert the Sander Hcp rows to g N/m³ at the BSM1 pressure.
- **Resolved: permits.** Default to German AbwV Anhang 1, size class 4 from the
  pinned dry-weather raw BOD₅ load of 3,569.93 kg/d. The limits are NH₄-N
  10 mg/L and N_ges 18 mg/L, with N_ges = NH₄-N + NO₂-N + NO₃-N. Use
  non-overlapping, flow-weighted two-hour composites; assess only at reactor-5
  temperature ≥12 °C. AbwAG levy = permit N_ges × annual flow / 25 kg N per SE
  × 35.79 €/SE-year, halved while compliant, with the §4(4) max-exceedance
  increase (half the percentage after one violation, full percentage after
  repeated violations). EU limits remain annual-mean context; TN and rolling
  24-hour values are reported but are not permit signals.
- **Resolved: prices.** Electricity 0.1559 €/kWh (Eurostat `nrg_pc_205`, EU27,
  band ID, excluding recoverable taxes, 2026-S1); methanol 875 €/t (Methanex
  European Posted Contract Price, Q4 2026); EUA 74 €/t CO₂e (ESMA 2026 report,
  2025 annual average); N₂O GWP-100 273 (IPCC AR6 WG1 Ch. 7, Table 7.15).
  Methanol's COD content is 1.5 g O₂/g by stoichiometry, yielding 0.583 €/kg
  COD. This prices the BSM1 generic COD feed as a proxy; it does not change the
  feed substance.
- **Resolved: external carbon.** q_EC1 is bounded 0–5 m³/d into reactor 1
  (Alex et al. 2008, Table 15, p. 28); COD_EC = 400,000 g COD/m³ (Alex et al.
  2008, §7, p. 18).
- **Resolved: AvN transcription.** Regmi et al. (2014) is the control-law
  origin; use Sadowski (2015), §3.2.3 p. 74 and §4.2.3.3 p. 85, for the
  transcription. Mark the PI tuning as a gap-fill unless a matching published
  tuning is verified.
- **Open source conflict:** Foley et al. (2010, Eq. 10, p. 838) gives the N₂O/O₂
  diffusivity pair 1.84×10⁻⁹/1.98×10⁻⁹ m²/s at 20 °C; Guo (2014, App. B, p. 180)
  gives 1.77×10⁻⁹/2.12×10⁻⁹. Phase G keeps the already adopted Foley pair.

## References

- Alex, J. et al. (2008). Benchmark Simulation Model no. 1 (BSM1). Lund University.
- Andrews, J. F. (1968). Biotechnol. Bioeng. 10:707.
- Anthonisen, A. C. et al. (1976). J. Water Pollut. Control Fed. 48(5):835–852.
- Foley, J. et al. (2010). Water Res. 44(3):831–844.
- Guo, L. (2014). PhD thesis, Université Laval.
- Guo, L. & Vanrolleghem, P. A. (2014). Bioprocess Biosyst. Eng. 37(2):151–163.
- Hiatt, W. C. & Grady, C. P. L. (2008a). Water Environ. Res. 80(11):2145–2156.
- Hiatt, W. C. & Grady, C. P. L. (2008b). Water Environ. Res. 80(11):2134–2144.
- Mampaey, K. E. et al. (2013). Water Res. 47(14):5160 (cited via G&V 2014).
- Picard, A. et al. (2008). Revised formula for the density of moist air (CIPM-2007), Metrologia 45:149–155.
- Ratkowsky, D. A. et al. (1983). J. Bacteriol. 154(3):1222.
- Regmi, P. et al. (2014). Water Res. 57:162–171.
- Japan Meteorological Agency / WDCGG (2025). Global mean atmospheric N₂O mole fraction.
- Snip, L. (2015). PhD thesis, Technical University of Denmark.
