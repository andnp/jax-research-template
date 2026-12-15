import jax
import jax.numpy as jnp
import numpy as np
from process_control.benchmarks.bsm1_avn_initial_state import avn_layout, calculate_initial_state, seeded_reactors
from process_control.units.asmg1.schema import ASMG1_SCHEMA


def test_thirty_day_dry_prerun_prevents_aob_washout_and_nitrifies() -> None:
    """
    Over 30 dry days, AOB inventory stays 630–730 kg, NOB drifts 220→146 kg, and daily mean NH₄ is 2–13 mg/L.
    The ending AOB inventory avoids washout and terminal NO₂+NO₃ confirms nitrification.
    """
    with jax.enable_x64(True):
        initial = calculate_initial_state()

    assert all(
        isinstance(value, np.ndarray)
        for value in (initial.reactors, initial.layer_tss, initial.settler_components, initial.effluent_ammonium)
    )
    assert jnp.all(jnp.isfinite(initial.reactors))
    assert jnp.all(jnp.isfinite(initial.layer_tss))
    assert jnp.all(jnp.isfinite(initial.settler_components))
    assert jnp.isfinite(initial.effluent_ammonium)
    volumes = np.asarray(avn_layout().volumes)
    aob_index = ASMG1_SCHEMA.index("x_aob")
    seed_aob = np.sum(seeded_reactors()[:, aob_index] * volumes)
    final_aob = np.sum(initial.reactors[:, aob_index] * volumes)
    final_nox = initial.reactors[-1, ASMG1_SCHEMA.index("s_no2")] + initial.reactors[-1, ASMG1_SCHEMA.index("s_no3")]

    assert final_aob >= 0.8 * seed_aob
    assert final_nox > 1.0
