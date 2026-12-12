from process_control.permits.eu_uwwtd import DIRECTIVE_91_271, DIRECTIVE_2024_3019


def test_directive_91_271_nitrogen_presets_are_annual_means() -> None:
    """
    Council Directive 91/271/EEC Annex I Table 2 sets 15 and 10 mg/L annual-mean total-N values.
    """
    assert tuple(preset.total_n_mg_l for preset in DIRECTIVE_91_271) == (15.0, 10.0)
    assert all(preset.annual_mean for preset in DIRECTIVE_91_271)
    assert tuple(preset.alternative_reduction_percent for preset in DIRECTIVE_91_271) == (70.0, 70.0)


def test_directive_2024_3019_presets_are_report_only_annual_means() -> None:
    """
    Directive (EU) 2024/3019 Annex I Table 2 reports 10 and 8 mg/L annual-mean nitrogen values.
    """
    assert tuple(preset.total_n_mg_l for preset in DIRECTIVE_2024_3019) == (10.0, 8.0)
    assert all(preset.annual_mean for preset in DIRECTIVE_2024_3019)
    assert tuple(preset.alternative_reduction_percent for preset in DIRECTIVE_2024_3019) == (80.0, 80.0)
