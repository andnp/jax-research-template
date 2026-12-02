"""Methanex European posted contract price for Q4 2026, with COD derived by oxidation stoichiometry."""


METHANOL_EUR_PER_KG = 0.875
COD_KG_O2_PER_KG_METHANOL = 1.5
METHANOL_EUR_PER_KG_COD = METHANOL_EUR_PER_KG / COD_KG_O2_PER_KG_METHANOL
