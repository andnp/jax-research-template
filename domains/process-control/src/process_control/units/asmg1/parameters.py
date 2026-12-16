"""ASMG1 values from Guo & Vanrolleghem (2014), Guo (2014), and Hiatt & Grady (2008)."""

from process_control._jax_dataclass import jax_dataclass
from process_control.citations import Citation


@jax_dataclass
class ASMG1Params:
    """Gap fills: f_p/i_n_xp (H&G 2008a Table 2), hydrolysis Ks (ASMN R15),
    theta_ka (H&G 2008b p. 2136, with ≈1.072 unresolved), pH (unspecified).
    """

    i_n_bm: float = 0.086
    i_n_xp: float = 0.06
    f_p: float = 0.08
    mu_h_b: float = 0.0625
    mu_h_c: float = 0.3
    mu_h_t_min: float = -20.0
    mu_h_t_max: float = 50.0
    mu_aob_b: float = 0.0255
    mu_aob_c: float = 0.15
    mu_aob_t_min: float = -15.0
    mu_aob_t_max: float = 50.0
    mu_nob_b: float = 0.0235
    mu_nob_c: float = 0.05
    mu_nob_t_min: float = -25.0
    mu_nob_t_max: float = 57.0
    b_h: float = 0.3
    b_aob: float = 0.028
    b_nob: float = 0.028
    k_a: float = 0.07
    k_h: float = 2.89
    k_fa: float = 0.004
    k_fna: float = 1e-6
    k_i10_fa: float = 0.5
    k_i10_fna: float = 0.1
    k_i5_no: float = 0.2
    k_n2o: float = 0.02
    k_no: float = 0.04
    k_no2: float = 0.3
    k_no3: float = 1.5
    k_oh1: float = 0.2
    k_oh2: float = 0.2
    k_oh3: float = 0.2
    k_oh4: float = 0.2
    k_oh5: float = 0.2
    k_o_hyd: float = 0.2
    k_nox_hyd: float = 1.5
    k_s1: float = 15.0
    k_s2: float = 20.0
    k_s3: float = 20.0
    k_s4: float = 20.0
    k_s5: float = 30.0
    k_x: float = 0.1
    eta_h2: float = 0.3
    eta_h3: float = 0.3
    eta_h4: float = 0.6
    eta_h5: float = 0.8
    eta_hyd: float = 0.8
    eta_yh: float = 0.9
    y_h: float = 0.67
    k_i3_no_h: float = 0.5
    k_i4_no_h: float = 0.3
    y_aob: float = 0.18
    y_nob: float = 0.06
    eta_y_aob: float = 0.83
    k_ifa1: float = 1.0
    k_ifna1: float = 0.1
    k_oa1: float = 0.6
    k_oa2: float = 1.2
    k_fna_aobden: float = 0.0006
    k_fa_aobden: float = 0.0027
    k_no_aobden: float = 1.0
    k_so_mod_aobden: float = 11.4
    k_io_mod_aobden: float = 0.035
    eta_aobden1: float = 0.5
    eta_aobden2: float = 0.5
    theta_kh: float = 1.041
    theta_bh: float = 1.072
    theta_baob: float = 1.116
    theta_bnob: float = 1.116
    theta_ka: float = 1.03
    t_ref: float = 15.0
    ph: float = 7.0
CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Guo', 'Vanrolleghem'),
        year=2014,
        title='Calibration and validation of an activated sludge model for greenhouse gases no. 1 (ASMG1): prediction of temperature-dependent N2O emission dynamics',
        venue='Bioprocess and Biosystems Engineering',
        doi='10.1007/s00449-013-0978-3',
        note='ASMG1 model parameter values.',
    ),
    Citation(
        authors=('Hiatt', 'Grady'),
        year=2008,
        title='Application of the Activated Sludge Model for Nitrogen to Elevated Nitrogen Conditions',
        venue='Water Environment Research',
        doi='10.2175/106143008X304767',
        note='ASMN parameter sources identified in the module comments; unresolved pH and listed gap fills remain repository assumptions.',
    ),
    Citation(
        authors=('Guo',),
        year=2014,
        title='ASMG1 dissertation parameter source',
        venue='Doctoral dissertation',
        note='Additional ASMG1 parameter values; no complete field-by-field mapping was present in the source comments.',
    ),
)
