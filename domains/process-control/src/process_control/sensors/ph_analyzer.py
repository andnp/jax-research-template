from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control.chemistry.speciation import (
    DEFAULT_CONTROLS,
    SolveControls,
    SpeciationResult,
    SpeciationSystem,
    evaluate_constants,
    solve_ideal_charge_balance,
    strong_ion_charge_for_ph,
)


@dataclass(frozen=True)
class CarbonatePHAnalyzer:
    """Ideal pH measurement from strong-ion charge and total carbonate.

    The invariant model follows Gustafsson & Waller (1983), https://doi.org/10.1016/0009-2509(83)80157-2,
    and Henson & Seborg (1994), https://doi.org/10.1109/87.317975.
    """

    system: SpeciationSystem
    controls: SolveControls = DEFAULT_CONTROLS

    def analyze(self, invariants: jax.Array, temperature_k: jax.Array) -> SpeciationResult:
        values = jnp.asarray(invariants)
        if values.ndim == 0 or values.shape[-1] != 2:
            raise ValueError(f"carbonate invariants must have trailing shape (2,) in [S, Ct] order, got {values.shape}")
        constants = evaluate_constants(self.system, temperature_k)
        return solve_ideal_charge_balance(self.system, values[..., 1:2], values[..., 0], constants, self.controls)

    def strong_ion_charge(self, totals_mol_per_m3: jax.Array, target_ph: jax.Array, temperature_k: jax.Array) -> jax.Array:
        constants = evaluate_constants(self.system, temperature_k)
        return strong_ion_charge_for_ph(self.system, totals_mol_per_m3, constants, target_ph)
