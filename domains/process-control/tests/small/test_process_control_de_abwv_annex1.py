import jax.numpy as jnp
from process_control.feeds.bsm1_profiles import bsm1_influent_profiles
from process_control.permits.de_abwv_annex1 import (
    ABWV_CLASS_4,
    ABWV_CLASS_5,
    MIN_NITROGEN_ASSESSMENT_TEMPERATURE_C,
    size_class_from_raw_bod5_kg_d,
)
from process_control.plants.activated_sludge import BSM1_LAYOUT


def test_abwv_class_and_limits_follow_raw_bsm1_bod5_load() -> None:
    """
    Alex et al. (2008), LTH-IEA-7229 §6 and Table 15 p. 28, place dry BSM1 influent in AbwV class 4.
    """
    profile = bsm1_influent_profiles()["dry"]
    biology = BSM1_LAYOUT.biology
    components = jnp.asarray(profile.components)
    params = biology.kinetics_params
    raw_bod5_in = 0.65 * (
        components[:, 1]
        + components[:, 3]
        + (1.0 - params.f_p) * (components[:, 4] + components[:, 5])
    )
    raw_bod5_load = jnp.mean(jnp.asarray(profile.flow) * raw_bod5_in) * 24.0 / 1000.0

    assert jnp.allclose(raw_bod5_load, 3569.9, rtol=1e-4)
    assert size_class_from_raw_bod5_kg_d(float(raw_bod5_load)) == 4
    assert ABWV_CLASS_4.ammonium_n_mg_l == 10.0
    assert ABWV_CLASS_4.total_n_mg_l == 18.0
    assert ABWV_CLASS_5.total_n_mg_l == 13.0
    assert MIN_NITROGEN_ASSESSMENT_TEMPERATURE_C == 12.0


def test_abwv_class_five_begins_above_six_thousand_kg_bod5_per_day() -> None:
    """
    AbwV Anhang 1 Part C(1) assigns class 5 above 6,000 kg O₂/d raw BOD5.
    """
    assert size_class_from_raw_bod5_kg_d(6000.0) == 4
    assert size_class_from_raw_bod5_kg_d(6000.1) == 5
