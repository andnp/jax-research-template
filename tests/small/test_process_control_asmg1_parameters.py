from process_control.units.asmg1.parameters import ASMG1Params


def test_calibrated_rates_and_affinities_match_guo_vanrolleghem_tables():
    """
    G&V (2014), Tables 3–4, pp. 156–157, provide these calibrated ASMG1 values.
    """
    params = ASMG1Params()

    assert (params.b_h, params.b_aob, params.b_nob, params.k_a, params.k_h) == (0.3, 0.028, 0.028, 0.07, 2.89)
    assert (params.k_fa, params.k_fna, params.k_no2, params.k_no3) == (0.004, 1e-6, 0.3, 1.5)
    assert (params.k_n2o, params.k_no) == (0.02, 0.04)
    assert (params.k_i10_fa, params.k_i10_fna, params.k_i5_no) == (0.5, 0.1, 0.2)
    assert (params.k_oh1, params.k_oh2, params.k_oh3, params.k_oh4, params.k_oh5) == (0.2, 0.2, 0.2, 0.2, 0.2)
    assert (params.k_s1, params.k_s5, params.k_x) == (15.0, 30.0, 0.1)
    assert (params.eta_h2, params.eta_h3, params.eta_h4, params.eta_h5) == (0.3, 0.3, 0.6, 0.8)
    assert (params.eta_hyd, params.y_h) == (0.8, 0.67)
    assert (params.k_fna_aobden, params.eta_aobden1, params.eta_aobden2) == (0.0006, 0.5, 0.5)
    assert (params.k_so_mod_aobden, params.k_io_mod_aobden) == (11.4, 0.035)


def test_untuned_values_match_guo_table_4_2():
    """
    Guo (2014), Table 4.2, pp. 118–122, supplies the untuned ASMG1 defaults.
    """
    params = ASMG1Params()

    assert params.i_n_bm == 0.086
    assert (params.y_aob, params.y_nob, params.eta_y_aob) == (0.18, 0.06, 0.83)
    assert (params.k_s2, params.k_s3, params.k_s4) == (20.0, 20.0, 20.0)
    assert (params.k_i3_no_h, params.k_i4_no_h) == (0.5, 0.3)
    assert (params.k_ifa1, params.k_ifna1, params.k_ifa2, params.k_ifna2) == (1.0, 0.1, 0.1, 0.1)
    assert (params.k_oa1, params.k_oa2) == (0.6, 1.2)
    assert params.eta_yh == 0.9
    assert (params.k_fa_aobden, params.k_no_aobden) == (0.0027, 1.0)


def test_ratkowsky_and_theta_values_match_guo_tables():
    """
    Guo (2014), Eq. 2.4, p. 19, Table 4.2, pp. 118–121, supplies these temperature values.
    """
    params = ASMG1Params()

    assert (params.mu_h_b, params.mu_h_c, params.mu_h_t_min, params.mu_h_t_max) == (0.0625, 0.3, -20.0, 50.0)
    assert (params.mu_aob_b, params.mu_aob_c, params.mu_aob_t_min, params.mu_aob_t_max) == (
        0.0255,
        0.15,
        -15.0,
        50.0,
    )
    assert (params.mu_nob_b, params.mu_nob_c, params.mu_nob_t_min, params.mu_nob_t_max) == (
        0.0235,
        0.05,
        -25.0,
        57.0,
    )
    assert (params.theta_kh, params.theta_bh, params.theta_baob, params.theta_bnob) == (
        1.041,
        1.072,
        1.116,
        1.116,
    )
    assert params.t_ref == 15.0


def test_gap_fills_match_their_stated_bases():
    """
    H&G (2008a), Table 2 and R15; H&G (2008b), p. 2136; pH is unspecified in Guo (2014) and G&V (2014).
    """
    params = ASMG1Params()

    assert (params.f_p, params.i_n_xp) == (0.08, 0.06)
    assert (params.k_o_hyd, params.k_nox_hyd) == (0.2, 1.5)
    assert params.theta_ka == 1.03
    assert params.ph == 7.0
