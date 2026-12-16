from importlib.resources import files

import jax
import numpy as np
from process_control_benchmarks.bsm1_avn.config import BSM1AvNConfig
from process_control_benchmarks.bsm1_avn.environment import _calculate_initial_state


def test_packaged_default_initial_state_matches_regeneration() -> None:
    """The packaged default stays bitwise equal to its 30-day pre-run.

    Regenerate it from the core root with:

        uv run python - <<'PY'
        from pathlib import Path
        import jax
        import numpy as np
        from process_control_benchmarks.bsm1_avn.config import BSM1AvNConfig
        from process_control_benchmarks.bsm1_avn.environment import _calculate_initial_state

        jax.config.update("jax_enable_x64", True)
        state = _calculate_initial_state(BSM1AvNConfig())
        np.savez_compressed(
            Path("domains/process-control/src/process_control_benchmarks/bsm1_avn/default_initial_state.npz"),
            reactors=state.reactors,
            layer_tss=state.layer_tss,
            settler_components=state.settler_components,
            effluent_ammonium=state.effluent_ammonium,
        )
        PY
    """
    with jax.enable_x64(True):
        generated = _calculate_initial_state(BSM1AvNConfig())

    resource = files("process_control_benchmarks.bsm1_avn").joinpath("default_initial_state.npz")
    with resource.open("rb") as data, np.load(data) as packaged:
        for field in ("reactors", "layer_tss", "settler_components", "effluent_ammonium"):
            generated_array = np.asarray(getattr(generated, field))
            packaged_array = packaged[field]
            assert generated_array.dtype == packaged_array.dtype
            assert generated_array.shape == packaged_array.shape
            assert generated_array.tobytes() == packaged_array.tobytes()
