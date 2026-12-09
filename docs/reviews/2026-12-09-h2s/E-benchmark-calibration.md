# E: H2S benchmark constants, objective, and b3 calibration provenance

Read-only review. Scope: `core/domains/process-control/src/process_control/benchmarks/h2s_scrubber.py` (all 1367 lines), `projects/process-control-baselines/process_control_baselines/h2s_plant.py` (b3), `h2s_chemistry_fit.py`, 015 plan and diary (diary headings and the entries behind each pin), and the deployed `~/Projects/rlcore/monorepo/projects/epcor_scrubber/configs/scrubber4.yaml` as the plant reference. Zotero collection GJFFNN5J searched; Adam & Gordon 1999, Choppin & Faulkenberry 1937 read in full text; Victorin 1972 read in part; Trimeric AFPM 2014 read in part; Vilmain 2014 PDF unreadable (not verified). Memory searched at start; nothing written to memory.

Line refs are `benchmarks/h2s_scrubber.py` unless prefixed `plant:` (h2s_plant.py) or `fit:` (h2s_chemistry_fit.py). "Diary" means 015-diary.md, cited by date and title.

## 1. Provenance table (benchmark defaults not owned by unit modules)

| file:line | item (value) | status | source / evidence | note |
|---|---|---|---|---|
| :129-135 | ARC0879C_OBJECTIVE target 0.85 | UNSOURCED | source string "Benchmark objective profile with an 85% threshold" | scrubber4.yaml comment says "efficiency > 90%"; ARC0879C_OUT value is not in any config in the repo (not verified). Name and value conflict with the deployed comment. |
| :136-142 | DEPLOYMENT_OBJECTIVE target 0.90 | UNSOURCED | "Public case study", no citation | not verified |
| :143-149 | HISTORICAL_OBJECTIVE target 0.95 | UNSOURCED | self-described "not a verified operating target" | used only by tests |
| :129-149 | outlet_h2s_limit_ppm 1.0 (all profiles) | SOURCED to deployed reward | scrubber4.yaml reward: `AI0879B down_to 1000 ppb OR AI0879C up_to ARC0879C_OUT` | this is the plant's compliance expression, not a regulation. No regulatory limit traced (not verified). |
| :129-149 | efficiency_penalty_weight 100 (all) | DESIGN CHOICE | none | undocumented; see D5 |
| :155-158 | LOAD_SHIFT step 2000, multiplier 2.0 | DESIGN CHOICE | none | see D3 |
| :161-164 | caustic 1.008, bleach 1.632 L/h per rpm (pump A) | UNSOURCED | "PDP-65322" datasheet named, not in repo | 1.008 is also the basis of the OPEX coefficient 0.4536 (= 1.008 x 0.45) |
| :171-172 | dt = 1/12 h; supervisory 0.5 h | SOURCED | scrubber4.yaml timing `obs_period`/`action_period` 00:30:00; 5-min historian grid (015 plan) | ok |
| :175-176 | inlet analyzer 0-100 ppm | SOURCED | scrubber4 input AI0879A range [0, 100] | plant overrides to 50 |
| :177-178 | outlet analyzer 0-30 ppm | SOURCED | scrubber4 AI0879B range [0, 30000] ppb | plant overrides to 20 ppm (plant:118-121) |
| :179-180 | end tolerance 0; censors_low True | DESIGN CHOICE | none | plant sets 0.005 and False |
| :181-184 | loop codes remote 32, local 16; selector modes 32 | SOURCED | scrubber4 `op_mode_val: 16`, `ai_mode_val: 32` | ok |
| :185-186 | analyzer selection AVERAGE | DESIGN CHOICE | none | |
| :187-189 | operator SP 9.8, 670 mV, 19 L/min | UNSOURCED | none | |
| :192-194 | pH action 9.4-10.0 (default 9.8) | SOURCED | scrubber4 DEP_AIC3730_SP range [9.4, 10.0]; AIC3730_SPRL [9.4, 10.0] | default is DESIGN |
| :196-198 | ORP action 650-750 (default 700) | WRONG vs plant | scrubber4 AIC3731_SPRL range [650, 700]; ORP write bounds are `min(max(DEP-20, 650), 680)` to `max(min(DEP+20, 700), 670)` | 750 is unreachable on the plant. See D6. |
| :200-202 | makeup action 10-30 L/min (default 20) | SOURCED | scrubber4 FIC3734_SPRL range [10, 30] | default is DESIGN |
| :205-218 | caustic PI: kp 5/16.8 = 0.298 rpm/pH, ki 1/16.8, ff 15/16.8 = 0.893 rpm, setpoint weight 1.0; pump max 125 rpm | DESIGN CHOICE (arithmetic checked) | 5 and 15 mL/min are not sourced | max 125 SOURCED to scrubber4 AIC3730_OUT range [0, 125]. Plant overrides all of these. |
| :209-210 | caustic sensor t90 1.1807 h, drift 0.00346 | DESIGN CHOICE | arithmetic verified: -ln10 x (1/12)/ln(0.85) = 1.1807; sigma/sqrt(dt) | legacy discrete-filter conversion; t90 is 90 % time (response_time.py:43) |
| :212-214 | caustic sensor noise 0.05 pH | UNSOURCED | none | plant 0.00155 |
| :217-221 | caustic stop 0, ramp inf | DESIGN CHOICE | comment cites plant behaviour | plant:88-89 agrees |
| :224-233 | bleach pump B default 1.632 (= A); bleach kp 0.1/27.2, ki 0.02/27.2, ff 20/27.2 rpm; noise 5 mV; t90 0.860 h; drift 1.732 | UNSOURCED (B) / DESIGN CHOICE (rest) | arithmetic verified | default B equals A; plant uses ratio 1.63 (see b3 table). Pump max 125 SOURCED to AIC3731_OUT [0, 125]. |
| :236, :239, :242 | bleach stop 0; mixing tau 0; ramp inf | DESIGN CHOICE | comments | plant: stop 1.0 rpm, tau 50 min |
| :246-248 | makeup noise 0.02 L/min; t90 0.538 h; drift 0.00173 | UNSOURCED (noise) / DESIGN CHOICE (t90, drift arithmetic) | arithmetic verified | |
| :249-251 | makeup kp 5, ki 2, ff 47.5 % | DESIGN CHOICE | 47.5 % = 19 L/min on the illustrative linear curve (comment) | plant ff 45 % |
| :252-255 | valve knots 0-100 % -> 0-40 L/min | DESIGN CHOICE | "illustrative linear curve" | replaced by plant table |
| :256-257 | valve close 695 mm, reopen 600 mm | UNSOURCED | none | level span 0-700 mm (scrubber4 LI3734 [0, 700]) SOURCED. Close point is 99 % of span. |
| :258 | makeup max 40 L/min | DESIGN CHOICE | | plant 49.99 (plant:54) |
| :262 | tower 2.896 m, sump area pi x 2.896^2/4 | UNSOURCED | diameter stated, no drawing | sump 3.92 m^3 at nominal level; turnover 2.0 min at 118 m^3/h recirc |
| :263-264 | level floor 0.05 m; max 0.7 m | DESIGN CHOICE / SOURCED | scrubber4 LI3734 [0, 700] mm | ok |
| :265-268 | nominal level 0.595 m; crest 0.585 m; pipe 0.075 m; Cd 0.6 | UNSOURCED | Cd 0.6 not verified (not in Zotero) | "1 cm head at 23 L/min" check not re-derived (other reviewer) |
| :270 | sump substeps 10 | DESIGN CHOICE | | |
| :272-274 | initial FCl 2.7 mol/m^3, chloride 30, excess base 0.1 | DESIGN CHOICE | 2.7 mmol/L x 74.44 g/mol = 201 mg/L NaOCl (arithmetic ok) | no grab sample exists (diary 2026-11-08 "Correction") |
| :278-279 | caustic 50 wt %, 1.515 kg/L | UNSOURCED | URL cited (laboratorynotes), not fetched | fit:20 uses 1.02 + x (CRC cited, not verified) |
| :280-282 | hypochlorite "12.5 %, about 150 g/L available Cl2, 1.2 kg/L" | WRONG (label) | 0.125 x 1200 g/L = 150 g/L NaOCl = 143 g/L as Cl2 (x 70.9/74.44) | label and unit conflated; see D8 |
| :283 | excess NaOH 0 | DESIGN CHOICE | | |
| :285 | sulfate_fraction 1.0 | WRONG for plant pH | Choppin & Faulkenberry 1937 (Zotero 2G4KP4YJ): with r = eq OCl- per eq sulfide, sulfate share Y = (r-1)/3. Table V/Table II give Y ~0.17 at pH 10 (r 1.50), ~0.21 at pH 8.4, Y ~0.90 only at pH 13.8 (r 3.71). | 1.0 matches pH >~14 only. Lab data at 25 C, not plant conditions. |
| :287-288 | decay 0 /h, Ea/R 0 | DESIGN CHOICE | comment calls it "first-order self-decomposition" | model form conflicts with Adam & Gordon 1999; see b3 decay row and D9 |
| :291-292 | gas oxidant demand 0; half-saturation 0.1 mol/m^3 | DESIGN CHOICE | | |
| :295-296 | retained fraction 0; pool k 0 | DESIGN CHOICE (off) | | |
| :301-302 | ORP offset -400 mV (placeholder), slope 1.0 | UNSOURCED | comment: Ag/AgCl -197 mV vs SHE (not verified in Zotero) | b3 pins -404.2 |
| :305-312 | NTU ref 3.0 at 500 m^3/h; gas exponent -0.3; liquid exponent 0.3; resistance 0.5; CO2 film 1e-4 m/s; CO2 transfer 720 m^3/h | DESIGN CHOICE / UNSOURCED | none | -0.3 exponent sets plant NTU (b3 table). Contactor belongs to another reviewer. |
| :312 | recirc 118 m^3/h | UNSOURCED | none | scrubber4 FI0872 range [0, 4000] only |
| :315-321 | gas mean 500, amp 100, min 200, max 800 m^3/h; H2S 50 +/- 20 ppm; gas T 25 C | DESIGN CHOICE (synthetic) | | plant overrides |
| :323-324 | inlet CO2 420 ppm | CITED, not verified | NOAA global mean URL in comment, not fetched | placeholder; plant pin 4539 ppm |
| :327, :329 | humidity gain 0; makeup alkalinity 0 | DESIGN CHOICE | | off by default |
| :330 | steps/day 288 | SOURCED (arithmetic) | 1440 / 5 min | |
| :333 | cost_weight 0.12 | UNSOURCED | "preserves the prior tradeoff" with no derivation | 0.12 is not 1/12 (dt), so the comment's scaling is not evident |
| :334 | caustic cost 0.4536 $/h per rpm | SOURCED (coefficient) | scrubber4 computed tag OPEX = `0.4536*AIC3730_OUT + 1.355*AIC3731_OUT + 0.084*FIC3734_PV` | implied price $0.45/L (0.4536 / 1.008), not verified |
| :335 | bleach cost 1.355 $/h per rpm | SOURCED (coefficient) | same tag; comment arithmetic 1.632 x 0.83 = 1.3546 ok | $0.83/L not verified; pump-A basis (D4) |
| :336 | makeup cost 0.084 $/h per L/min | SOURCED (coefficient) | same tag | |
| :861-866 | observation scales: pH 0.6, ORP 100 mV, level 0.7 m, H2S 2 x mean, flow = mean gas | DESIGN CHOICE | | scaled, not centred (D7) |
| :919, :954-958, :978 | RNG: split into 8, k2 unused, k9 used twice (control init and ORP analyzer B); step uses subkey [0] only | DESIGN CHOICE (hygiene) | | D1 |
| plant:17 | `plant_config` sets ntu_ref x (gas/500)^-0.3 and nominal = gas | derived | | effective plant NTU = 5.1658 x (52,119.7/500)^-0.3 = 1.28 |
| plant:29 | WORKING_ORP_OFFSET_MV -450 | STALE | overwritten by PLANT_OXIDANT in plant_scrubber_config (plant:154) | comments plant:29-36 and 63-68 describe -450 as the adopted chemistry. D10. |
| plant:47 | resting point 14.6 C, caustic 11.62 rpm, bleach 8.79 rpm | FITTED / SOURCED to historian | diary 2026-10-30 "Plant-scale scrubber configuration" and "Replay inputs" | ok |
| plant:50 | manual codes 8, 4, 2, 0 | SOURCED | diary 2026-10-30 "Replay inputs" | |
| plant:110-164 | makeup_ff 45 % (overrides 47.5) | FITTED | valve table gives 17.85 L/min at 45 % | |
| plant:118-124 | analyzer clips 50 ppm inlet, 20 ppm outlet, end tolerance 0.005, no low censoring | SOURCED to historian observation | plant:118-119 cites 19,970-20,000 ppb pile-up | scrubber4 says 30,000 ppb range; the clip is an observed behaviour |
| plant:127 | caustic pump B 1.041 L/h per rpm | FITTED | diary 015_pump_b (2026-10-30 "Oxidant identification" section, line 629) | plausible (3 % over A) |
| plant:128 | bleach pump B = A x 1.63 (after_nozzles, all times) | FITTED | diary 2026-11-08 "Bleach pump B per regime" (line 3973) | see b3 table |
| plant:51-58 | makeup valve table; step share 0.86; gain 0.52 L/min per % | FITTED | historian medians (plant:51-52) | 0 % knot is outside the logged range (min logged 25 %) |
| plant:60 | blower 35 or 50 Hz around 42.6 Hz mean | SOURCED to plant data (as cited) | diary line 385 | not independently verified |
| plant:169-186 | period dates; acid clean 2026-03-17..24, media 2026-06-15, nozzles 2026-07-09 | SOURCED to plant maintenance dates | maintenance log not in repo | |
| plant:190-223 | regime pins (NTU x1.607 / x0.783; pH SP weight 1.54 / 1.72; pump B 0.86 / 1.63) | FITTED | diary 2026-11-01 "Outlet regimes" (1136); 2026-11-03 "pH disturbance and per-regime kick" (2665); 2026-11-08 (3973) | see b3 table |

## 2. b3 pin plausibility

Adopted in diary 2026-11-12 "b3 adopted". Gate 5/5 spans; scorecard 58 passes vs 51 (one break: after-acid-clean ORP |PV-SP| median, plant 3.44, old 4.34, b3 5.21 mV). Joint-search box: r 0-0.95; k 1e-3..1 (log); CO2 scale 0.4-1.0; ORP offset -440..-340; slope 0.8-1.05; D 0-1.3; K 0.005-1 (log); decay 0.05-1.5 (log); Cl 160-192; NTU scale 0.5-1.5; sulfate grid {0, 0.05, 0.1, 0.2} (diary 2026-11-11 "Joint search"). DR table (diary 2026-11-12) lists "not identified" for decay, D and K.

| pin | value | fit evidence | literature range / source | plausible? |
|---|---|---|---|---|
| gas flow (m^3/h) | 52,119.7 | chemistry fit at resting point; blower range from historian (diary 2026-10-30 "Plant-scale") | no source. Superficial velocity in 2.896 m tower = 2.2 m/s (arithmetic) | plausible; basis (actual vs normal) unstated; unverified |
| inlet CO2 (ppm) | 4,538.9 | fitted at -450 mV (diary 2026-10-30 "Replay inputs", line 579). AI0897B proxy tried and reverted (diary 2026-10-31, lines 1039, 1061) | ambient 420 ppm (NOAA, not verified). Trimeric 2014 says CO2 absorbs more slowly than H2S, no numbers. | questionable. About 10x ambient. 52,120 m^3/h x 4539 ppm = 236 m^3/h, about 1.0e4 mol/h (STP basis assumed) vs about 1.0e3 mol/h at 420 ppm. Effective fit, not measurement. |
| caustic mass fraction | 0.3535 | chemistry fit, prior 0.35, bounds 0.2-0.5, interior | 35 wt % NaOH is a common trade strength; density 1.02 + x = 1.37 kg/L (CRC, not verified) | plausible |
| sulfate fraction | 0.0 | joint search grid, lowest batch value (diary 2026-11-11 "pH buffering": "sulfate fraction 0") | Choppin & Faulkenberry 1937: Y about 0.17 at pH 10, 25 C | **AT BOUND** (grid and fit lower edge). Implausible: oxidant factor (1 + 3s) in fit:chlorinating_rpm is 1.0 vs about 1.5 from Choppin at pH 10. Partly carried by retained pool r. D9. |
| contactor CO2 transfer (m^3/h) | 397.4 | CO2 uptake refit (diary 2026-11-11 "CO2 uptake refit", line 4962); 0.600 x 662.85 | none in Zotero | interior of box (0.4-1.0); at lower edge of 16-set spread (0.60-0.69). Unverified. |
| NTU ref (500 m^3/h reference) | 5.1658 | 1.001 x old 5.1604 (diary b3 table) | none | effective NTU at plant gas = 1.28. Depends on undocumented -0.3 exponent (contactor default). Uncertain. |
| hypochlorite (g/L as Cl2) | 172.4 | joint search, interior of 160-192; prior 176 | label mismatch (row above) | = 181 g/L NaOCl, about 15 wt % at 1.2 kg/L. Plausible as a fit; label wrong. |
| ORP offset (mV) | -404.2 | joint fit; DR near-optimal spread -423...-403 | Ag/AgCl -197 mV vs SHE (code comment, not verified). Victorin 1972: Pt vs calomel 305-530 mV at pH 7 (calomel +244 mV vs SHE) | not contradicted; pin is at the top of its own spread. Coupled with slope (next row). |
| ORP slope factor | 1.022 | joint fit; DR 0.97-1.03; box 0.8-1.05 (interior) | Nernst, HOCl + H+ + 2e- (chemistry/redox.py:HYPOCHLOROUS_CHLORIDE, n = 2): RT ln10 / 2F = 29.6 mV per decade (log ratio) and 29.6 mV per pH unit at 25 C (arithmetic). Factor 1.022 gives 30.2 mV per decade. | plausible (2.2 % above ideal). The factor multiplies (E - E0), so at the plant reading (about 690 mV) it moves readings by about -8.5 mV vs factor 1. Offset and slope are identified only as a pair (diary 2026-11-02 "Per-regime ORP", "reduced apparent slope"). |
| decay (/h) | 0.290 | joint fit; DR: "not identified" (0.08-0.42) | Adam & Gordon 1999 (Zotero D6TN6BET): OCl- decomposition is second order, k2 about 5-6e-8 M^-1 s^-1 at 25 C, I about 4.8 M (Table 3 and eq 8 agree). Effective first-order rate = k2 x [OCl-]: 5.7e-7 /h at 2.7 mM FCl, 4.2e-4 /h at 2 M. Diary's own literature decay 0.002 /h (stop analysis, diary 2026-11-05 entries). | **IMPLAUSIBLE as self-decomposition**: 700 to 5e5 times the literature rate. It is an effective sink (plant:65 says so). Half-life 2.4 h at 0.29 /h vs 14 d at 0.002 /h. D10. |
| D (mmol/m^3) | 0.486 | joint fit; DR "not identified" (0.23-0.77) | diary 2026-11-04 "Reserve against sink with a fast electrode" (line 3179-3215): D <= 0.32 from the lowest load tercile; 0.25-0.64 from the median | **exceeds the diary's own tercile bound (<= 0.32)**. Questionable. |
| K (mol/m^3) | 0.0308 | joint fit; DR 0.008-0.16 | none | interior; unverified |
| sulfur retention r | 0.95 | joint fit | none | **AT BOUND** (box upper edge). Diary 2026-11-11 "Next: extend the retained fraction's bound above 0.95". Adoption is provisional. |
| pool oxidation k (m^3/mol/h) | 0.539 | joint fit; box log 1e-3..1 | Vilmain 2014 (H2S in aqueous chlorine) is in Zotero but its PDF could not be read; not verified | interior; unverified |
| makeup alkalinity (mol/m^3) | 40.05 = 15 x 2.67 | pH buffering stage (diary 2026-11-11 "pH buffering"). The pH-path identification gave 15 [8, 24] (diary 2026-11-04 "pH path speed") | softened water: 40 mmol/L HCO3- = 2,440 mg/L HCO3- = about 2,000 mg/L as CaCO3 (arithmetic). Literature not in Zotero. Diary calls scale 2.7 "physically doubtful". | **IMPLAUSIBLE**; outside its own [8, 24] interval. Trades with humidity (rank corr +0.66). |
| humidity gain (g/m^3) | 2.85 | jointly with alkalinity; not separately identified (diary 2026-11-11) | saturation about 9 g/m^3 at 10 C and 17 at 20 C (diary; psychrometric, not verified in Zotero) | plausible magnitude. 2.85 x 52,120 = 0.15 m^3/h = 2.5 L/min, about 11 % of makeup (diary). |
| ORP PI kc (rpm/mV), ti (h), b | 0.1249, 0.706, 0.87 | velocity regression on automatic samples (diary 2026-11-01 "ORP PI re-identified", line 1438; kick spill 2026-11-02, line 2253) | none | kc 34x default 0.00368 rpm/mV; ti 42 min. Plausible for a supervisory PI; unverified. |
| pH PI kc (rpm/pH), ti (h), b | 5.76, 0.614, 1.65 | identification (diary 2026-11-01 "The plant's pH PI", line 1730); kick (diary 2026-11-02 "caustic speed gap", line 2193) | none | kc 19x default. **b = 1.65 > 1** is non-standard; diary says only Kc x b = 9.5 rpm/pH is identified and the split is trimmed. Questionable. |
| pH setpoint weight by regime | 1.54, 1.72 | kick per regime (diary 2026-11-03, line 2665) | none | both > 1; used only by historian replays (h2s_historian.py:70) |
| ORP analyzer t90 (h), noise (mV) | 0.2875 h (tau 7.5 min), 0.21 | diary 2026-11-04 "Where the ORP lag sits" (line 3076) | none | t90 convention checks out (tau = t90/ln10, response_time.py:43), so 7.5 min is consistent. Noise 0.21 mV is pre-filter, re-referred, and far below typical Pt scatter (not verified). Questionable. |
| pH analyzer t90 (h), noise (pH) | 0.4454 h (tau 11.6 min), 0.00155 | diary 2026-11-01 "Fidelity scorecard ... analyzer timing" (lines 1606, 1655) | none | lag consistent with "12 minutes". Noise 0.00155 pH is about 10x below typical electrode accuracy (not verified). Questionable. |
| bleach mixing tau (h) | 0.8348 (50 min) | diary 2026-11-04 "Where the ORP lag sits" | none | sump turnover V/Q = 3.92 / 118 = 2 min. A 50 min lag is 25x turnover, so it absorbs unmodelled dynamics rather than mixing. Questionable. |
| bleach pump B / A (flow per rpm) | 1.63 after outlet change; 0.86 before | diary 2026-11-08 "Dose bookkeeping" (3894) and "Bleach pump B per regime" (3973) | pump datasheets not in repo | **IMPLAUSIBLE** as hardware: a metering pump's flow per rpm does not change about 1.9x at a maintenance event. The switch coincides with the outlet change (confounded). Plant uses 1.63 at all times. |
| caustic pump B (L/h per rpm) | 1.041 (A 1.008) | diary 015_pump_b (line 629) | historian: B runs 4-33 % above A at matched setpoints (mem-15314) | plausible; pin is at the low end of that range |
| pump stop, bleach | 1.0 rpm | diary 2026-11-03 "Bleach per pH" (2889) and 2026-11-10 "Stop audit" (4557) | none | plausible |
| contactor NTU regime scales | x1.607 before outlet change; x0.783 after acid clean | diary 2026-10-31 (782-897); 2026-11-01 "Outlet regimes" (1136) | none | pinned only where second half improved; plausible as fouling; unverified |
| makeup valve table, closure | 0.86 per 5 min; 0.52 L/min per % | historian medians (plant:51-58) | none | monotone; 0 % knot not in data |

## 3. Defects (with failure scenarios)

**D1. RNG key reuse (hygiene, low).** `reset` (line 919) splits the reset key into 8 and uses k9 twice: for `initial_state` (line 954, which splits k9 again for loop controllers) and for `orp_analyzer_b` (line 958). Failure scenario: none in practice, since JAX split streams are not statistically correlated. The defect is that one key has two consumers. Also k2 is unused, and `step` (line 978) discards 7 of 8 subkeys each call. Fix: split once and name each consumer.

**D2. Reset observation is not a real state (medium).** Line 969 calls `_build_obs(plant, 0, 0, 0, 1.0)`: inlet 0, outlet 0, gas flow 0, removal efficiency 1.0. Failure scenario: the first policy input reports zero gas flow and 100 % removal, a state that never recurs. Every later step reports real values, so the first transition is off-distribution.

**D3. LOAD_SHIFT confounds initial chemistry (medium).** Line 925 multiplies the initial free chlorine by `load_shift_multiplier` (2.0) at reset. The load step is at step 2000 (line 157). Failure scenario: LOAD_SHIFT starts with twice the NOMINAL hypochlorite inventory, so the early transient is attributed to the load step. Any NOMINAL vs LOAD_SHIFT comparison is confounded from t = 0.

**D4. Bleach OPEX is priced on pump A (medium, active for plant B-pump runs).** Line 858/1264 charges 1.355 $/h per rpm (basis 1.632 L/h per rpm). When pump B runs at 1.63x (plant:128, 2.66 L/h per rpm), the true cost per rpm is 2.66 x 0.83 = 2.21 $/h. Failure scenario: a plant replay or a benchmark configured with `bleach_pump_device = "B"` underprices bleach by 39 % (1 - 1.355/2.21). The reward then favours bleach dosing relative to caustic and makeup. Caustic has the same issue at 3 % (1.041 vs 1.008).

**D5. The 1 ppm limit never binds on the benchmark's inlets (medium, reward semantics).** Lines 1256-1259: `effective_target = min(target, 1 - limit/inlet)`. The ppm term binds only when inlet < limit/(1 - target): 6.7 ppm at 85 %, 10 ppm at 90 %, 20 ppm at 95 %. Default inlets are 30-70 ppm and plant inlets clip at 50 ppm. Failure scenario: at 50 ppm inlet and 85 % target, an outlet of 7.5 ppm carries zero penalty, while the docstring (lines 26-28) reads as "outlet < 1 ppm". The deployed reward (scrubber4) has the same OR, so the benchmark is faithful to it, but the docstring overstates the limit. The penalty is also soft: weight 100 per unit of efficiency (1 reward unit per percentage point) against a full-step OPEX of about 0.19 (0.12 x 18.9 $/h / 12). A one-point shortfall for one step costs about five steps of OPEX. The deployed reward is lexicographic (compliance, then min OPEX), not a weighted sum, so the optima differ.

**D6. Action space is wider than the plant's (medium, sim-to-real).** Lines 196-198 give ORP 650-750 mV. scrubber4 `AIC3731_SPRL` is [650, 700], and its write bounds are DEP +/- 20 clipped to [650, 680] or [670, 700]. The pH and makeup bounds are DEP +/- 0.5 pH and +/- 10 L/min (scrubber4 `action_bounds`). The benchmark's `supervisory_*` sources (lines 379, 407) are absolute boxes with no per-step move limit, and scrubber4's bounds are state-dependent through `low_cost x low_eff` (scrubber4 computed tags). Failure scenario: a policy commands ORP 750 (not writable on the plant) or moves pH 9.4 to 10.0 in one 30-min step (not allowed on the plant).

**D7. Observation docs and mapping (medium).** The units in the docstring (lines 13-24) are wrong. Every entry is scaled by a constant (lines 1352-1364): pH/0.6 (16.3 at pH 9.8), ORP/100 (6.7 at 670 mV), level/0.7 (m, not m^3), H2S/100, flow/mean gas, pumps/max, temperature/50. Failure scenario: policy inputs for pH and ORP have magnitude about 16 and 7 while others are at most 1, which can hurt learning. Also obs[10] is labelled "sump temperature", but scrubber4's temperature input is TI0880 "scrubber inlet temp" (input_tags). The gas-flow tag is not in scrubber4 input_tags.

**D8. Hypochlorite strength label (low).** Lines 280-282 call 150 g/L "12.5 %, available Cl2". 12.5 % NaOCl at 1.2 kg/L is 150 g/L NaOCl, or 143 g/L Cl2. The fit prior is 176 (fit:37) and the b3 pin 172.4 g/L Cl2 (about 15 wt % NaOCl). Failure scenario: anyone reading the label gets a stock about 5 % too weak in Cl2 terms and mislabelled by about 3 percentage points of strength.

**D9. Sulfate share is wrong at plant pH (high).** Line 285 defaults to 1.0 (matches pH above about 14). The b3 pin is 0 at the search grid edge and the fit bound. Choppin & Faulkenberry 1937 give Y about 0.17 at pH 10, so the oxidant factor (1 + 3 s) in fit:chlorinating_rpm is 1.0 instead of about 1.5, a 33 % under-prediction of hypochlorite demand per absorbed sulfide. Failure scenario: the calibrated dose is matched by compensating sink terms (D, K, decay), which the diary already reports as unidentified. The pins are compensating for a wrong structure, not identifying it.

**D10. Stale -450 mV chemistry and comments (low).** plant:29 WORKING_ORP_OFFSET_MV = -450 is overwritten by PLANT_OXIDANT (-404.2) in plant_scrubber_config (plant:154). plant:29-36 and 63-68 still describe the -450 fit as adopted. Failure scenario: a caller of `plant_config(PLANT_CHEMISTRY, ...)` directly gets -450 and a different chemistry. The only caller in the repo is plant_scrubber_config, so the constant is effectively dead.

**D11. Decay model form and pin (high).** `units/hypochlorite_decay.py:1` cites Gordon, Adam & Bubnis (1995). That Zotero item (APZXXPK9) is the chlorate-minimisation article. The kinetics source is Adam & Gordon 1999, which gives second-order OCl- loss, not first-order. The model is first-order in free chlorine (hypochlorite_decay.py:52-60). The b3 pin 0.290 /h is 700 to 5e5 times the literature rate and 145 times the diary's own 0.002 /h. Failure scenario: a 2-hour bleach outage empties the simulated sump's free chlorine (half-life 2.4 h), while the plant and the literature keep it for days. The agent learns that outages are cheap or costly for the wrong reason. Calling it "self-decomposition" (line 287) is wrong; it is an effective sink.

**D12. Pins at search bounds and out-of-interval (medium).** r = 0.95 sits at the box edge (diary 2026-11-11). sulfate = 0 sits at the grid edge. D = 0.486 exceeds the diary's lowest-tercile bound (<= 0.32). Makeup alkalinity 40 is outside the pH-path interval [8, 24]. The diary says the b3 choice is provisional on extending r's bound. Failure scenario: the adopted set is not an interior optimum and is not stable under the stated bound change.

**D13. Reward saturates in the regime that matters most (medium).** Outlet analyzer clips at 20 ppm (plant:121). With 50 ppm inlet, measured efficiency floors at 0.6 for any true outlet >= 20 ppm (line 1172). The penalty is computed on that value (line 1261). Failure scenario: a true removal of 30 % and one of 60 % give the same reward, so the agent gets no gradient out of an upset worse than about 60 % removal.

**D14. Makeup alkalinity and humidity are a ridge, not two parameters (medium).** The diary says they trade carbonate and are not separately identified (Spearman 0.66). The b3 pins fix both at points on the ridge. Failure scenario: any calibration using one of them alone (for example, replacing the 2.85 humidity with a measured value) will move the pH response without a fit to offset it. The DR table already draws them as pairs for this reason.

**D15. Cost weight and penalty undocumented (low).** cost_weight 0.12 (line 333) and penalty 100 (line 129) have no derivation. The reward formula matches its docstring (line 1266: `-(eff_penalty + cost_w x opex_rate x dt)`, docstring lines 26-29). The docstring phrase "minimize OPEX subject to compliance" describes a hard constraint that is actually a soft penalty.

**D16. Dead or test-only code.** Production never calls these; they are referenced only by tests (tests/small/test_process_control_h2s_scrubber.py) or by stale copies:
- `H2S_OBJECTIVE_PROFILES`, `DEPLOYMENT_OBJECTIVE`, `HISTORICAL_OBJECTIVE` (lines 136-158).
- `direct_caustic_dosing`, `direct_bleach_dosing`, `direct_makeup_dosing`, `feedforward_*_dosing` (lines 459-525).
- `H2SObjectiveProfile.source` is prose only.
- `WORKING_ORP_OFFSET_MV` (plant:29), see D10.
- Duplicate benchmark copies on disk: `core/.claude/h2s_scrubber.final.py`, `core/.claude/h2s_scrubber_test.final.py`, and `core/.claude/worktrees/agent-ab71883ef267c0ec1/...`. Tracking status not checked.
- `supervisory_makeup_dosing` hard-codes setpoint weight 1.0 (lines 455, 523) and ignores config.

**D17. Other notes (low).** The historian's two pH PI setpoint weights are both > 1. The sump volume (3.92 m^3) used in the diary's "3.92 m^3" statements is consistent with pi x 2.896^2/4 x 0.595. The plant-scale NTU at 52,120 m^3/h is 1.28, which depends on an undocumented -0.3 exponent (line 307). Max-NTU and gas-exponent sensitivity was not tested.

## Not verified

- Regulatory basis of 1 ppm; ARC0879C_OUT numeric value; any price ($0.45/L NaOH, $0.83/L hypochlorite); NaOH and hypochlorite strength tables; softened-water alkalinity; psychrometric saturation values; NOAA CO2; Cd 0.6; Ag/AgCl -197 mV; pump datasheets (PDP-65322); Vilmain 2014 (PDF unreadable).
- ORP slope and offset against a literature Nernst-plus-electrode calibration: Zotero has only Victorin 1972 (pH 7, Pt vs calomel).
- No Zotero source for CO2 transfer, NTU referral, humidity, or the pH and ORP PI gains.
