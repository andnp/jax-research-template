"""Buswell stoichiometry follows:

Buswell & Mueller (1952), Ind. Eng. Chem. 44(3):550–552, doi:10.1021/ie50507a033.
Symons & Buswell (1933), J. Am. Chem. Soc. 55(5):2028–2036, doi:10.1021/ja01332a039.
"""
from process_control.citations import Citation

SUBSTRATE_C = 10.0
SUBSTRATE_H = 19.0
SUBSTRATE_O = 3.0
SUBSTRATE_N = 1.0
METHANE_MOL_PER_MOL = SUBSTRATE_C / 2.0 + SUBSTRATE_H / 8.0 - SUBSTRATE_O / 4.0 - 3.0 * SUBSTRATE_N / 8.0
CARBON_DIOXIDE_MOL_PER_MOL = SUBSTRATE_C / 2.0 - SUBSTRATE_H / 8.0 + SUBSTRATE_O / 4.0 + 3.0 * SUBSTRATE_N / 8.0
THEORETICAL_OXYGEN_DEMAND_G_PER_MOL = 8.0 * (4.0 * SUBSTRATE_C + SUBSTRATE_H - 2.0 * SUBSTRATE_O - 3.0 * SUBSTRATE_N)
NITROGEN_RELEASE_MG_PER_MG_COD = SUBSTRATE_N * 14.0 / THEORETICAL_OXYGEN_DEMAND_G_PER_MOL
CO2_CH4_MOLAR_RATIO = CARBON_DIOXIDE_MOL_PER_MOL / METHANE_MOL_PER_MOL

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Buswell', 'Mueller'),
        year=1952,
        title='Mechanism of methane fermentation',
        venue='Industrial & Engineering Chemistry 44(3), 550–552',
        doi='10.1021/ie50507a033',
    ),
)
