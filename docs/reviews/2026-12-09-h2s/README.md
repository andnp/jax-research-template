# H₂S scrubber review and rearchitecture plan (2026-12-09)

**Goal:** every H₂S equation and constant either cites a paper (checked against the PDF), is labelled as fitted (with a link to the fit), or is labelled as a design choice. The code is restructured to follow the AvN layout so that a module confirmed once is reused rather than re-checked.

**Decisions (owner, 2026-12-09):**
- Ad hoc model forms are replaced wherever a published form fits. The b3 plant fit is then redone and the H₂S baselines re-run.
- Scope is core plus the project calibration (`h2s_plant.py`, b3).
- The corrections and the rearchitecture are done together. H₂S should look like AvN: "this is all one project".

**Evidence:** the group tables in this folder.
- [A](A-contactor.md): contactor, column, gas source.
- [B](B-liquid-chemistry.md): equilibrium chemistry.
- [C](C-oxidation-redox.md): oxidation, decay, ORP, stocks.
- [D](D-sump-actuators-sensors.md): sump, holdup, weir, actuators, sensors.
- [E](E-benchmark-calibration.md): benchmark, objective, b3 pins.

The groups were reviewed by Haiku agents. The PM checked the findings marked ✔ below against the code.

## Corrections to the group reports

- **A D1, "oxidant > 0 removes the inventory bound": not a defect.** ✔ `process_column` runs the fast oxidation closure before `compute_removal`, so free chlorine and sulfide cannot both be present at the contactor. The invariant should be stated and tested.
- **C, thiosulfate "net charge −2": not a defect.** ✔ pH comes from a strong-ion charge balance, so the 2 OH⁻ consumed are implicit.
- **D, BSM1 sensor class D, "WRONG": not a defect.** ✔ It is the §7.3.2 vs Table 11 ambiguity already logged in `../2026-12-09-process-control.md`.
- **A, load shift scales flow: stale.** The review line refers to code before `94e72eeb`, which scales ppm only.

## Findings by severity

### Model forms to replace (each a published replacement)

| # | Now | Replacement | Source | Effect |
|---|---|---|---|---|
| F1 | `sulfate_fraction` fixed (default 1.0; b3 pins 0.0 at the fit bound ✔) | S⁰/SO₄²⁻ split as a function of pH from equivalent ratio r(pH): Y = (r − 1)/3; oxidant-excess endpoint at 4 equivalents | Choppin & Faulkenberry 1937, Table V; Azizi et al. 2015, eqs 5–6 | Bleach demand per sulfide at pH ≈ 9.8 changes by +1/3 against b3 and −2.7× against the default |
| F2 | First-order "hypochlorite decay" (b3 0.290 h⁻¹, Ea/R about 1,283 K) | Second-order self-decomposition 3 OCl⁻ → ClO₃⁻ + 2 Cl⁻, plus an explicit, labelled chlorine-demand sink that absorbs the fitted part | Gordon, Adam & Bubnis 1995; Adam & Gordon 1999 | Self-decomposition is about 10⁻⁶ h⁻¹, so almost all of the current pin is demand, not decay |
| F3 | Linear enhancement E = 1 + c/3 + alk/2 | Hatta number and instantaneous-reaction E∞ for HS⁻ + HOCl; carbonate and OH⁻ enhancement for CO₂ | DeCoursey 1974; Azizi et al. 2014, eqs 26–27; k ≈ 1.2 × 10⁹ L mol⁻¹ s⁻¹ (Azizi 2015) | Removal response to oxidant becomes saturating, not linear |
| F4 | NTU from ntu_ref × flow-ratio powers (liquid exponent +0.3 unsourced) | Onda closure for k_G, k_L and a_w from packing geometry | Onda et al. 1968, eqs 1–3 (k_G verified) | Removal follows packing and flows, with no reference point |
| F5 | ORP: E⁰ folded into a fitted offset × slope, hard switch between couples, 10⁻⁹ floor | Nernst couples with sourced E⁰ and a mixed-potential electrode (or the spec-03 surrogate), with fitted terms only for the electrode | Bard et al. 1985; Victorin et al. 1972; Zimmermann et al. 2018 | ORP near exhaustion is no longer set by the floor |
| F6 | Henry equilibrium at the gas inlet temperature | Interface or liquid temperature | Physics: Henry's constant depends on liquid T | At 3 °C liquor against 25 °C gas, back-pressure is 43 % low and removal overstated |

### Defects

| # | Defect | Where |
|---|---|---|
| D1 | pH and ORP used without checking `converged` or `model_ph_in_range` | `scrubber_liquid_chemistry.py:90`, `scrubber_column.py:45` |
| D2 | One RNG key (`k9`) seeds both the initial state and analyzer B | `h2s_scrubber.py` L954/958 |
| D3 | Reset observation reports gas flow 0 and removal 1.0 ✔ | `h2s_scrubber.py` L969 |
| D4 | LOAD_SHIFT multiplies the initial free chlorine at reset ✔, which confounds the load step | `h2s_scrubber.py` L925 |
| D5 | Analyzer `end_tolerance = 0`, so clipped averages are never flagged as censored | sensors / benchmark |
| D6 | Load multiplier applied after clipping, so ppm can exceed the analyzer range | `gas_source.py:139` |
| D7 | Outlet analyzer clips at 20 ppm, so reward efficiency floors at 0.6 for a 50 ppm inlet (flat reward in upsets) | benchmark |
| D8 | Bleach OPEX priced on pump A, about 39 % low when pump B runs | benchmark |
| D9 | Default ORP drift is an unbounded random walk (about ±160 mV per year) | sensor default |
| D10 | Dead `WORKING_ORP = −450` and stale comments | benchmark |
| D11 | Observation docstring units wrong (all scaled) | benchmark |

### Sourcing and labelling (no behaviour change)

- Henry rows: check against Sander 2023. CO₂ B is 2,300 K against Versteeg's 2,044 K.
- Carbonate constants: check against Plummer & Busenberg 1982.
- Citation fixes:
  - Giggenbach 1971 (not "Ellis &");
  - Kw is Harned & Owen;
  - decay cites Adam & Gordon 1999;
  - the Zotero item "Pohorecki & Moniuk 1988" holds the wrong PDF.
- Hypochlorite strength: 150 g/L av. Cl₂ = 15 trade % (w/v), not "12.5 %". The Ag/AgCl sign wording is wrong.
- Unsourced, to be sourced or labelled:
  - prices;
  - the 1 ppm limit and the 85/90/95 % targets;
  - sump geometry and weir C_d;
  - pump calibrations;
  - gas-source defaults (synthetic, about 100× below the plant);
  - `nominal_recirc`;
  - analyzer noise;
  - the 50-minute bleach mixing lag;
  - the action ranges (wider than the deployed setpoint limits).
- Molar masses come from the species registry only. Remove the inline 34.08 and 74.44.

### b3 plausibility (project)

These are fitted pins outside physical or diary bounds. They are expected to move once F1–F6 are in, because each currently absorbs missing physics.
- Makeup alkalinity 40 mol/m³ is outside the diary's [8, 24] and about 2,000 mg/L as CaCO₃.
- r = 0.95 is at the edge of the search box.
- D = 0.486 is above the diary's own ≤ 0.32.
- `sulfate_fraction` 0.0 is at the bound.
- Bleach pump ratio B/A is 1.63, against 0.86 before the outlet change.
- The regime NTU multipliers are 1.607 and 0.783.

## Target layout, after AvN

| AvN | H₂S |
|---|---|
| `units/asmg1/` (schema, parameters, kinetics, stoichiometry, one file per process) | `units/h2s_scrubber/`: schema, parameters, speciation, sulfide_oxidation (F1), hypochlorite_decay (F2), chlorine_demand (F2), thiosulfate_oxidation, orp (F5), stocks |
| `gas_transfer/diffusivity_foley_2010.py`, `higbie_scaling.py` | `gas_transfer/onda_1968.py` (F4), `kremser.py`, `enhancement_decoursey_1974.py` (F3), `co2_absorption_azizi_2014.py`, `diffusivity_versteeg_1988.py` |
| `rate_laws/` | reused as they are |
| `economics/<source>.py`, `permits/<regulation>.py` | `economics/<supplier>_caustic_<period>.py`, `.../hypochlorite_...`; a permit module or a labelled design target for the outlet limit |
| `compliance/rolling_average.py` | reused if the odour permit is a rolling or exceedance rule |
| `plants/activated_sludge.py` (layout + flowsheet) | `plants/h2s_scrubber.py`: ScrubberLayout + flowsheet (column, recirculation splitter, variable-holdup sump, makeup, weir) |
| `benchmarks/bsm1.py` engine: drives, measurement catalogue, `Observation`, scorer and extension protocols | a shared plant-benchmark engine extracted from `bsm1.py`, used by both |
| `benchmarks/bsm1_avn.py` + `bsm1_avn_cost.py` | `benchmarks/h2s_scrubber.py` (thin config) + `h2s_scrubber_cost.py` |
| sensors, controllers, control_slots, temperature | shared already; only H₂S parameter values need sources |

`scenarios/gas_source.py` replay merges into the tabular-replay module that `tabular_influent` uses.

## Commit sequence (core, after the 028 RL run ends)

0. **Characterisation traces:** add `tests/fixtures/control_slot_legacy/bsm1.json` and `bsm1_avn.json`, recorded from the current code, plus `assert_legacy_trace` tests. H₂S already has `h2s_scrubber.json`, checked at `test_process_control_h2s_scrubber.py:1017`. Every later refactor commit must pass all three unchanged.
1. **Engine extraction:** move the plant-agnostic machinery out of `bsm1.py`, as shared building blocks rather than a single generic plant protocol. `_make_bsm1_benchmark` hardcodes BSM1 handles, lagged kLa actuators, settler state and BSM1 metrics, so a full plant protocol would be speculative. The blocks:
   - **`benchmarks/engine/observations.py`:** `Observation(quantity, scale, sensor)`, the measurement-catalogue lookup, and the reset and step of observation sensors, with extension-observation overrides.
   - **`benchmarks/engine/control.py`:** controller-sensor reset and step, PI output tracking at reset, `step_controls` wiring, and the open-action latch for a step.
   - **`benchmarks/engine/protocols.py`:** `Scorer` and `StateExtension`, generic over the state type.
   - **`benchmarks/engine/stepping.py`:** the scan over control intervals with latched actions, the `unless_failed` hold, and the float32 observation encoding.
   - **`benchmarks/engine/exogenous.py`:** the temperature models (influent, seasonal, recorded); the H₂S gas temperature replay uses the same models.

   AvN must stay bit-identical: the step-0 traces, the small tests, and the 028 reference metrics for one Edmonton and one London run.
2. **H₂S onto the layout, behaviour-preserving:**
   - units → `units/h2s_scrubber/`;
   - correlations → `gas_transfer/`;
   - plant → `plants/h2s_scrubber.py` flowsheet;
   - benchmark → thin config on the engine.

   H₂S must stay bit-identical: small tests and the `control_slot_legacy` golden fixture. D2 is the one deliberate exception, deferred to step 3.
3. **Defects D1–D11,** one commit each.
4. **Model forms F1–F6,** one module per commit, each with a test against the paper value.
5. **Labels and sources** for the remaining constants.
6. **Project:** refit b3 under the new model, re-run the H₂S baselines, and add a diary entry.

**Step 2 design note:** the flowsheet already has stateless units (`Mixer`, `Splitter`: `stateful = False`, phase-typed ports, evaluation groups). A packed column with gas and liquid ports fits this pattern, so no framework change is expected.

The column is the one step that cannot be bit-identical. Today it is evaluated once per control step, and the sump is then integrated with that column result held fixed. In a flowsheet the column is re-evaluated at every RHS stage. Step 2 therefore splits in two:
- **(a)** pure moves, bit-identical;
- **(b)** a separate commit that turns the plant into a flowsheet, validated against the pre-move trajectory within a stated numerical tolerance and recorded as a numerical change.
