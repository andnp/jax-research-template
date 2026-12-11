# 10 — H2S column transfer from packed-column correlations and reactive enhancement

Status: accepted design, 2026-12-10. Replaces findings F3 and F4 of the H2S review
(`docs/reviews/2026-12-09-h2s/`).

## Problem

`units/h2s_scrubber/contactor.py` sets the column's H2S transfer units with an invented form:

    NTU = ntu_ref · (G/G_nom)^-0.3 · (L/L_nom)^0.3 · E/(E + liquid_resistance),
    E = 1 + oxidant/3 mg/L + alkalinity/2 meq/L

Neither the flow exponents, the resistance ratio nor the two "doubling" concentrations come from a
paper. CO2 uses two placeholders (`co2_liquid_film_m_per_s`, `co2_transfer_m3_per_h`). Billet &
Schultes (1999) at plant conditions (3 m of 50 mm plastic Pall rings, 6.59 m², 52 000 m³/h,
132 m³/h, 14.6 °C) gives β_V·a = 6.8 s⁻¹ and β_L·a = 0.011 s⁻¹. That is a gas-film NTU of 9.2, and a
physical liquid-side resistance about 200 times the gas side (m ≈ 0.37). So the column is
gas-film-controlled only through reaction enhancement, and enhancement has to be modelled together
with the hydrodynamics. Changing either one alone would make the fitted plant NTU (5.17) meaningless.

## Model

The column stays a lumped counter-current Kremser stage fed with the sump liquor (unchanged:
`kremser_fraction`, back-pressure y* = m·x, stripping factor, equilibration flow).

    NTU_OG = η · Z / HTU_OG
    HTU_OG = u_V / (β_V a_Ph) + m · u_V / (E · β_L a_Ph)        (Billet & Schultes 1999 eq 13; Azizi 2014 eq 18)

- **Hydrodynamics.** `gas_transfer/billet_schultes_1999.py`, from the column area A, packed height Z,
  packing, and liquid and gas properties (`fluids/`). D_V(H2S–air) comes from Fuller (1966), and
  D_L(H2S) from Tamimi et al. (1994), with K refit from their Table 1.
- **m** is the dimensionless gas/liquid ratio of molecular H2S, from the registry Henry constant at
  the liquid temperature.
- **η** is a labelled plant transfer multiplier (default 1). It absorbs maldistribution and the
  lumped-stage approximation, and is fitted per plant. It replaces `ntu_ref` and carries the meaning
  of the existing `contactor_ntu_scale` operation signal.
- **E** is evaluated at the column-feed liquor (the bulk) and at the interface concentration C*. It
  has two parts:
  - **Acid-base, instantaneous and reversible.** Azizi et al. (2014) eq 27 and Table A.3, after Biard
    & Couvert (2013): E_ab = E_HO⁻ + E_H2O + E_CO3²⁻ + E_HCO3⁻ − 3.
  - **Oxidation by free chlorine, two irreversible parallel reactions.** Vilmain et al. (2014)
    eqs 42–45, using Onda et al.'s (1970) approximate film solution, with k6 (H2S + ClO⁻) =
    6.75e6 L mol⁻¹ s⁻¹ and k7 (H2S + ClOH) = 1.62e5 L mol⁻¹ s⁻¹ at 293 K.
  - **Combination.** E = E_ab + E_Cl − 1, the sum-minus-one rule for parallel instantaneous reactions
    (Chang & Rochelle 1982, as used by Vilmain 2014 eq 31). Applying it across acid-base and
    oxidation is our extension and is flagged as an assumption.
- **C\*** comes from Azizi (2014) eq 26:
  C* = C_L + k_G (C_G − H C_L) / (H k_G + E k_L). It is implicit through E and is solved by bisection
  on [C_L, C_G/H] with a fixed iteration count, so it is jit-able. C_G is the inlet gas. That gives
  the largest C*, and so the smallest E over the column: a conservative lumping, flagged.
- **Diffusivities:**
  - OH⁻ and H⁺: free ions, D = RTλ/F² (Biard & Couvert eq 47), with Azizi Table A.2's conductances and
    viscosity temperature factor. Biard & Couvert §3.1: with an excess of salt, as in scrubber liquor, the H⁺
    and OH⁻ crossing the film diffuse as free ions. Azizi's NaOH-electrolyte form would give about a third of
    the OH⁻ value.
  - CO3²⁻ and HCO3⁻: Zeebe (2011) Table 2.
  - Dissolved CO2 (Azizi's "H2CO3"): Versteeg & van Swaaij (1988), the one CO2 diffusivity in the package.
  - ClO⁻ and ClOH: Chao (1968), as transcribed in Vilmain Table A.1: D = 10^(−5.40 − 1060/T) and
    10^(−5.72 − 945/T) m²/s.
  - HS⁻: equal to molecular H2S. Biard & Couvert (2013) Table 3 state that no HS⁻ conductivity or diffusivity
    is published and use the H2S value.

## Temperature

The acid-base terms carry temperature through the pKa, pKw and diffusivities. k6 and k7 are reported
only at 293 K and stay constant, which is flagged. A paper-backed activation energy can replace that
later.

## CO2

β_L for CO2 comes from the same Billet–Schultes call, with D_L from Versteeg & van Swaaij (1988),
which already lives in `chemistry/reactive_absorption.py`. k_L = β_L a_Ph / a_Ph for the Hatta number,
and k_L a V = β_L a_Ph · A · Z. This replaces both CO2 placeholders.

## Defaults

`ContactorParams` defaults to Azizi (2014) Table 2's central case (A = 1.24 m² from his eq 14); the
benchmark scales its area to its 800 m³/h maximum gas flow and its liquor to L/G = 3 at the 500 m³/h mean:
- plastic Pall rings, 50 mm;
- Z = 3 m;
- gas 10 000 m³/h at U_G/U_flood = 0.70;
- 293.15 K, pH 10;
- L/G = 3 by mass;
- alkalinity 100 mg CO2/L.

The project's plant geometry is A = 6.59 m², Z = 3.0 m (fit bounds 2.0–4.3 m), plastic Pall 50 mm,
with η fitted.

## Validation

1. Each primitive is tested against the paper it transcribes, at the paper's stated values (Tables
   A.2 and A.3, Vilmain's reported E ranges where the conditions are stated).
2. Azizi's central case reproduces his qualitative findings: removal rises with pH, L/G, alkalinity
   and temperature (Figs 4–7). Values are read off his figures only where legible.
3. The H2S trace fixture is regenerated in the switch commit, with the change explained.
4. The project refit (sulfate, bulk decay, ORP bS/C_scale, Z and η) follows in the project.

## Findings during implementation (2026-12-10)

- **Sources.** Biard & Couvert (2013), Zeebe (2011) and Chang & Rochelle (1982) are now in hand.
- **Zeebe CO2 constant.** Zeebe's Table 2 prints D0(CO2) = 14.6836e-9 m²/s. Azizi's Table A.2 copies it as
  14.3836e-9, a typo.
- **Sum-minus-one rule.** Chang & Rochelle's eq 12 makes it exact in film theory for noninteracting instantaneous
  reversible reactions. They do not treat irreversible reactions, so combining acid-base and chlorine
  enhancement this way remains our assumption.
- **Stable enhancement forms.** Biard & Couvert eqs 16, 19 and 22 are implemented in a stable form, using bulk
  equilibrium so that no expression divides by C* − C_A. Each equals the printed equation.
  - Fig. 3a (OH⁻ recombination) and Fig. 2 (dissociation) are reproduced with their Table 3 diffusivities.
  - Fig. 2's scenarios 3–4 are reproduced only with C_A* = 8.1e-8 mol/L, which is also the equilibrium value
    for 1 mg/m³ of gas. Table 2's printed 8.1e-7 is therefore a misprint.
  - Fig. 5 (carbonate) is not reproduced under any reading of "TAC", so it is not used as a test.
- **Vilmain gap.** Eqs 42–45 with the printed k6 and k7 reproduce Vilmain's Table 4 interface ratios y to
  within about 3 points, and x stays within the footnote's 0.98–1.00. E, however, comes out 20–45 % below
  Table 4's E_theo, which came from a numerical procedure in supplementary material we do not have.
  - Refitting k6 and k7 to E_theo reproduces E (2.4 % rms) but misses y by up to 28 points.
  - So the printed constants are kept, and E_Cl is likely conservative.
- **Float32 solve.** The chlorine film is solved on the depletions 1 − x and 1 − y, because float32 cannot
  resolve x within 1e-6 of 1.
- **Fuller diffusion volumes.** They come from the module's cited Table 7.2-1: S 17.0, H 1.98, so
  H2S = 20.96; air 20.1. Azizi used older increments.
- **Plant transfer multiplier.** At plant conditions (pH 9.8, 1 mol/m³ free chlorine) the model gives about
  2.7 transfer units per unit η, against the old fitted 5.17. A refit should land η near 2.
- **Benchmark flows.** The old flows (500 m³/h gas, 118 m³/h liquid, L/G about 200 by mass) cannot run in a
  packed tower. The benchmark keeps its 500 m³/h gas source and takes Azizi's central-case column scaled to it:
  sized so its 800 m³/h maximum runs at his 0.70 of flooding (A = 0.0992 m²), with L/G = 3 by mass at the
  mean (1.8 m³/h). Sized at the mean, the diurnal peaks would approach flooding, outside Billet–Schultes' range.
- **CO2 shares the column.** CO2 uses the same films, HTU form and η, so η and Z enter both solutes only as η·Z.
  A plant refit therefore fixes Z and fits η alone.

## Milestones (core, one or more commits each)

1. `fluids/ionic_diffusivity.py`: OH⁻, H⁺, CO3²⁻, HCO3⁻, H2CO3, ClO⁻, ClOH (and HS⁻ once sourced).
2. `chemistry/acid_base_enhancement.py`: Azizi Table A.3.
3. `chemistry/chlorine_enhancement.py`: Vilmain eqs 42–45.
4. Interface closure and combined E.
5. Contactor switch: Billet–Schultes plus E, with the old parameters removed, the fixture
   regenerated and the project callers updated.
6. CO2 film from Billet–Schultes.
