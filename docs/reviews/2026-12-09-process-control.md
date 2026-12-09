# Process-control package review, 2026-12-09

## Scope and method

**Scope:** all of `domains/process-control/src/process_control/` (about 200 files, 21k lines), plus `rl_envs/process_control_bridge.py`.

**Method:**
1. **Inventory.** Seven read-only passes recorded, for every module: each equation, constant and stated source; dead-code candidates, by searching the whole monorepo; duplicated logic; and unit statements.
2. **Literature check.** I checked the items that drive the BSM1/AvN benchmarks against the sources in the Zotero library:
   - Alex et al. 2008 (BSM1);
   - Henze et al. 1987 (ASM1);
   - Hiatt & Grady 2008 (ASMN);
   - Guo & Vanrolleghem 2014 (ASMG1);
   - Takács et al. 1991;
   - Anthonisen et al. 1976;
   - Vanrolleghem, Batstone & Pons 2009;
   - Sander (Henry's law).

   For the regulatory and chemistry constants I relied on the cited documents' known values.
3. **Spot checks.** Every finding below was confirmed by reading the code, not taken from the inventory alone.

**What was not verified against a source:**
- Guo (2014), the ASMG1 thesis, is not in the library. Values the code attributes only to it (Table 4.2 and Appendices D–F) are checked for internal consistency only.
- The uncited constants were afterwards searched for sources, module by module; see "Sourcing results". Most of those outside BSM1/AvN are plant- or scenario-specific settings with no published source.
- The Methanex Q4 2026 methanol price was not found online. The Eurostat 2026-S1 electricity price (€0.1559/kWh) was re-checked and matches.

## Verified correct

- **ASM1 rate matrix and kinetics** (`units/asm1_rates.py`) match Henze et al. 1987 and BSM1 term for term: processes ρ1–ρ8, all 11 stoichiometric rows, and the alkalinity coefficients.
- **ASMG1 calibrated parameters** match Guo & Vanrolleghem 2014: Table 3 (the ASMN submodel) and Table 4 (the modified, Haldane AOB-denitrification model).
  - The AOB growth (R9) and NOB growth (R10) rate structures match Hiatt & Grady 2008, Table 3.
  - So do Ratkowsky growth and θ-corrected decay.
- **ASMG1 COD weights for oxidized N** (−64, −48, −40, −32 and −24, each over 14, on an NH₃ basis) are the correct electron balances. The code's correction of the printed +31/14 for N₂O is right.
- **Free ammonia and free nitrous acid** (Anthonisen 1976, Eqs. A2 and A4) are correct. Leaving out the 17/14 and 46/14 factors keeps them on the mg N/L basis that the ASMN constants use.
- **Equilibrium and Henry constants:**
  - NH₄⁺ Ka and Kw (Bates & Pinching 1949), and H₂S Ka1 (Millero et al. 1988, Eq. 4) are correct. The `−15.0455·ln 10` factor converts a ln T term to a log₁₀ T term.
  - NO Henry solubility (Sander) is correct.
- **BSM1 O₂ saturation** (`units/bsm1_oxygen.py`): `0.09521660204 = 0.9997743214/10.5`, as in Vanrolleghem et al. 2009, Eqs. 12–13.
- **Takács settler parameters** (v₀′ = 250 m/d, v₀ = 474 m/d, r_h, r_p, f_ns, X_t = 3,000) match BSM1.
- **BSM1 energy** (aeration, pumping, mixing; Alex et al. 2008, §6) is correct.
- **Gas transfer:** Higbie √(D/D_O₂) scaling of KLa, at consistent temperatures.
- **Cost constants:**
  - AbwAG: €35.79 and 25 kg N per Schadeinheit; §4(4) surcharge of half the exceedance for one violation and the full exceedance for more than one; §9(5) 50 % reduction when compliant.
  - AbwV Annex 1: class 4 at 600–6,000 kg BOD₅/d; N_ges 18 mg/L inorganic N; 12 °C gate.
  - IPCC AR6 N₂O GWP-100 of 273.
  - Methanol COD of 1.5 kg O₂/kg.
  - 44/28 for N₂O-N.

## Findings

Severity:
- **S1:** a model value or behaviour is wrong. Fixing it changes simulation results.
- **S2:** a numerical or logic defect with a bounded effect.
- **S3:** a documentation, citation or clean-up issue. Fixing it does not change results.

### S1: changes benchmark numbers

1. **The calibrated NOB free-ammonia inhibition is never applied** (`units/asmg1/nitrifiers.py` L42–48, `units/asmg1/parameters.py` L34–35, L59–60).
   - In ASMN process R10, NOB growth is inhibited by free ammonia with `K_I10,FA`. Guo & Vanrolleghem calibrate it to 0.5 (ASMN default 0.2).
   - The code stores that 0.5 as `k_i10_fa`, and a test pins it, but the rate uses `k_ifa2 = 0.1`, the untuned thesis default.
   - `k_i10_fna = 0.1` likewise duplicates `k_ifna2 = 0.1`; the values agree, so that one has no effect.
   - **Effect:** stronger NOB inhibition at high ammonia than the calibrated model has. At pH 7 and 15 °C, 30 mg NH₄-N/L gives free ammonia of about 0.08 mg N/L, so the factor is 0.55, against 0.86 with the calibrated value. At 2 mg NH₄-N/L it is 0.95 against 0.99.
   - **Fix:** use one parameter per constant with the calibrated value, and delete the duplicate.
   - **Consequence:** this changes the AvN plant behind experiments 022–027.

### S2: numerical or logic defects

2. **`sysid/comparison_metrics.py` loses precision in variance and covariance** (L92–99, L167–169).
   - It uses the uncentered form `Σx² − (Σx)²/n` in float32.
   - Signals with a large mean and small spread lose R² and correlation accuracy. For example, temperature in K with a 0.5 K spread over 10⁴ samples carries an error of a few percent.
   - **Fix:** use centered (two-pass or Welford) sums, or float64.
3. **One RNG key feeds two consumers** (`benchmarks/h2s_scrubber.py` L919, L954, L958). `k9` seeds both `initial_state` and the `orp_analyzer_b` sensor reset, so their randomness is correlated.
4. **The LOAD_SHIFT scenario scales the H₂S load by the multiplier squared** (`scenarios/gas_source.py` L136–139). It multiplies both gas flow and H₂S ppm, so a "load ×m" shift is really ×m² on mass load. One of the two multiplications is probably unintended.
5. **The anaerobic digester applies the hydrolysis θ to biomass decay** (`units/anaerobic_digester.py` L295). It uses `theta_hyd` for `k_dec`, and no decay θ exists. A dead `ph` assignment follows at L305, overwritten at L308.
6. **Unguarded divisions:**
   - `plants/activated_sludge.py` L169: `feed / schema.tss(feed)`, which fails when TSS is 0;
   - `benchmarks/combined_np.py` L360: divides by `diurnal_amplitude`.

### S3: documentation and citations

7. **Docstrings that disagree with the code:**
   - `benchmarks/h2s_scrubber.py` L27–29: the reward formula; the code's `max(inlet, limit)` form is the correct one.
   - `h2s_scrubber.py` L15: sump level is given in m³, but the observation is in m.
   - `units/membrane.py` L13: flux is given in m/s, but the code uses m/h.
   - `benchmarks/bsm1.py` L7–11: info is said to keep per-day units, but the flows are per hour.
   - `scenarios/temperature.py` L11–12 against L66: a 364-day against a 365-day year.
   - `units/thiosulfate_oxidation.py` L35: `[Cl2]` against the Cl-basis total.
8. **Hypochlorite strength is ambiguous** (`benchmarks/h2s_scrubber.py` L280). "12.5 % trade strength, about 150 g/L available Cl₂ at 1.2 kg/L" mixes conventions:
   - trade percent means g available Cl₂ per 100 mL, which is 125 g/L;
   - 150 g/L would be 12.5 % by weight.

   Pick one convention and cite it.
9. **Atomic-weight rounding** (`chemistry/constants/iupac_atomic_weights.py` L19, L29). HSO₄⁻ is given as 97.07 (computed 97.064) and S₂O₃²⁻ as 112.13 (computed 112.117).
10. **Uncited constants on the AvN path**, each needing a source or an explicit "design choice" label:
    - the ASMG1 rest-period KLa of 3.5 d⁻¹ (`units/asmg1/gas_exchange.py` L46);
    - atmospheric N₂O at 339.1 ppb (L35);
    - ASMG1 pH 7.0 (labelled unspecified);
    - θ_KLa 1.024 (`plants/activated_sludge.py` L92, `units/exchange.py`, "BSM2" only), which is Vanrolleghem et al. 2009;
    - ASM1 stoichiometric literals 2.86 and 4.57 (Henze 1987);
    - the AvN benchmark's design constants (`bsm1_avn.py`, `bsm1_avn_cost.py` `REWARD_SCALE`, `bsm1_avn_initial_state.py`);
    - `permits/eu_uwwtd.py` limits, cited by directive name only.
11. **Uncited constants elsewhere** (listed, not verified):
    - most of `benchmarks/h2s_scrubber.py`;
    - `units/gas_liquid_contactor.py` defaults;
    - `units/scrubber_*`;
    - `units/anaerobic_digester.py` L86–166;
    - `units/membrane.py` operating parameters;
    - `units/dewatering.py`, two of which are marked unverified, and whose WEF MOP 8 link no longer resolves;
    - `chemistry/coagulation.py`;
    - `chemistry/demand_model.py`, where the values are labelled placeholders;
    - the ASM2d PAO constants (`units/asm2d.py` L82–103, plus a literal 0.2 at L246 that duplicates `y_pha`);
    - `disturbances/types.py`, `scenarios/diurnal_source.py`;
    - the sysid tolerances and penalties;
    - `controllers` `simc_pi` factor 4.
12. **ASM2d PAO processes have no temperature correction** (`units/asm2d_kinetics.py` L41), while ASM1 does. This is undocumented.
13. **Regmi et al. 2014,** cited by `strategies/avn_regmi_2014.py`, is not in the Zotero library.

### S3: clean-up

14. **Dead code, with no reference anywhere in core, projects or tests:**
    - `benchmarks/h2s_scrubber.py` `H2S_OBJECTIVE_PROFILES`;
    - `chemistry/speciation.py` `IONIC_STRENGTH_APPLICABILITY`;
    - `benchmarks/bsm1_measurements.py` `measurement()`;
    - `units/scrubber_liquid_chemistry.py` row constants L40–43;
    - `kinetics.py` `KineticSource.signals` (never read);
    - `units/asm2d.py` `_s_alk`;
    - `combined_np` `last_q_in` and three unused flowsheet outlets;
    - the unused `direct_setpoint` argument in `h2s_scrubber.controller_record`.
15. **Duplicated truths worth one source:**
    - the BSM1 constants `18446/24` (4 copies), `385/24` (6 copies) and `5/24` (4 copies);
    - the free-chlorine and chloride row constants (4 copies);
    - the H₂S molar mass and 101,325 Pa literals;
    - the contactor and gas-source defaults repeated in `h2s_scrubber.py`;
    - the AR(1) noise process in three scenario files;
    - the `_tree_where`/`_select` and non-finite checks in `integration.py`/`flowsheet.py`;
    - the `Hydraulics` name used for two different classes (`transport.py`, `units/holdup.py`).
16. **Test-only public API**, to keep or drop deliberately:
    - `integration.advance_ode`, `ledger.fast_extent_ledger`, `units/contract.unit_outlets`;
    - the BSM1 presets (`bsm1_long_term`, `bsm1_supervisory_control`, etc.);
    - the H2S `direct_*` and `feedforward_*` dosing helpers;
    - the `permits` presets.

### Inventory claims checked and dismissed

- **`DisturbanceSchedule` is unused:** false. It is used by the chlorine, pH-neutralization and equalization-tank benchmarks.
- **The O₂ diffusivities disagree:** false. They are at 20 °C and 25 °C.
- **The AbwAG "inorganic-N" levy is applied against total N:** false. AbwV's N_ges is inorganic N.

## Proposed fix order

1. **S1 #1 (NOB inhibition), behind a dated note.**
   - It changes AvN results, so experiments 022–027 would need re-running, or stay valid only for the current model version.
   - This is the owner's decision.
2. **S2 #2–6:** small, independent commits. #3–#5 change H2S and digester results only.
3. **S3 docstring and citation fixes (#7–10, #12):** these do not change results.
4. **S3 clean-up (#14–15):** these do not change results.
5. **Uncited constants (#11):** source each one or label it as a design choice. This is the longest item, best done per benchmark.

## Sourcing results

For each uncited constant, a search of the Zotero library and then the web either found a source, or recorded the value as a design choice or as having no source. This section lists only what changes the findings above. Each source was opened and quoted. The per-module tables are in the session notes, not in the repository.

**Corrections to the findings above:**
- **#8, hypochlorite:** the Olin Sodium Hypochlorite Manual, Table 1, lists 15 trade % as 150 g/L available Cl₂ at 1.199 kg/L. So the code's 150 g/L and 1.2 kg/L are correct for a 15 trade % product, and only the "12.5 %" label is wrong.
- **#11, chlorine decay:** `chemistry/demand_consumption.py` L11–14 and `units/contact_basin.py` L17 cite Powell et al. (2000) for a bulk-decay range of 0.02–0.2 h⁻¹. Powell, Table 1, gives 0.02–0.74 h⁻¹. `drinking_water_train.py`'s 0.3 h⁻¹ is inside the published range, but outside the range as cited.
- **#10, BSM1 PI controllers:** the comment at `controllers/pi_controller.py` L228 credits Alex et al. 2008 Appendix 3 for K, Tᵢ, T_t and the offsets. Appendix 3 is a performance summary, and none of these values appear in the pages read. The comment needs a correct source, which is probably the BSM1 reference implementation.

**New findings, S2 candidates (they change results if acted on):**
- **H₂S sulfate fraction** (`benchmarks/h2s_scrubber.py` L285, `sulfate_fraction = 1.0`):
  - The batch study the scrubber chemistry follows gives NaOCl:Na₂S equivalent ratios of 1.50 at pH 10.0 and 3.71 at pH 13.8. With 1 equivalent for sulfur and 4 for sulfate, that implies sulfate fractions of about 0.17 and 0.90.
  - The sump runs at pH 9.8, so 1.0 overstates hypochlorite demand per sulfide by about 2.7× (4 against 1.5 equivalents per sulfide).
  - The source is a 25 °C batch study, so this needs a decision rather than a substitution.
- **Hypochlorite self-decay order** (`units/hypochlorite_decay.py`): the code is first order. Adam & Gordon (1999) report second-order decomposition in basic solution. The cited 1995 AWWARF report could not be checked.
- **Digester kinetics** (`units/anaerobic_digester.py` L114–147):
  - μ_max 0.30 d⁻¹, K_S 200 mg COD/L and kLa 200 d⁻¹ do not match AM2 (Bernard et al. 2001, Table III: 0.74 d⁻¹, Haldane; 9.28 mmol/L; 19.8 d⁻¹).
  - The code cites ADM1/BSM2 instead, and that source was not verified.
  - The docstring's "AM2-style" covers only the alkalinity model.

**New findings, S3 (no result change):**
- **BSM1 KLa bound:** Alex et al. 2008 contradicts itself. §5.1 gives 0–10 h⁻¹, and Table 15 gives 360 d⁻¹ (15 h⁻¹). The code follows Table 15; say so.
- **BSM1 sensor class D** (`sensors/response_time.py` L52): T90 = 0 matches §7.3.2 ("delay negligible"), but not Table 11 (30 min). State which reading is used.
- **ASM2d:**
  - the influent S_PO4 of 6.0 g P/m³ is Henze et al. (2000) Table 4.1's total P; its S_PO4 is 3.6;
  - the reference temperature of 15 °C is not one of the book's tabulated 10 °C and 20 °C.
- **H₂S inlet CO₂:** 420 ppm, citing NOAA, against NOAA's August 2026 value of 424.68 ppm. The comment marks the value as "to be fitted".
- **Membrane resistance:** 1×10¹² m⁻¹ is about 20× below the 2.2–9.0×10¹³ m⁻¹ range quoted beside it. The cited source was unreachable.
- **Centrifuge polymer dose:** 8–15 kg/t against 4–15 kg/t for digested solids (EPA 832-F-00-053, Table 1).
- **Still without a source:**
  - the ASMG1 rest-period KLa of 3.5 d⁻¹;
  - the H₂S pump calibrations and analyzer ranges, which are plant-specific and need data sheets;
  - methanol Q4 2026;
  - EU ETS €74/t.

## Status

**Fixed** (core, on `main`):
- `55ae0a81`: #1, NOB inhibition. The AvN static baselines are being re-measured in project experiment 028.
- `94e72eeb`: #4, load shift. It scales H₂S ppm only, so the mass load is ×m.
- `5ab18c1d`: #5. Digester decay has its own `theta_dec`, numerically equal to the hydrolysis value.
- `fc9d4f51`: #6. A zero-TSS feed now settles to zero.

**Deferred:**
- **#2, sysid precision.** Centering the sums in `comparison_metrics.py` is not enough. `resampling._mean` differences float32 prefix sums, and at magnitudes near 10⁶ that quantizes the aligned values. Both need fixing together.
- **#3, RNG key.** The fix changes the ORP analyzer draws, so it fails the control-slot golden fixture. That fixture needs regenerating, which is the owner's decision.
- **#5, the dead `ph` line.** Removing it leaves `ph` possibly unbound for the type checker. It stays.
- **#6, `combined_np` amplitude.** Zero amplitude is an invalid configuration, not an edge case. Rejecting it would be config validation, which is out of scope here.
