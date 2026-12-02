"""Default ASM2d influent from the BSM1 feed plus its phosphorus and PAO channels."""

import jax.numpy as jnp

from process_control.feeds.bsm1_influent import BSM1_INFLUENT

ASM2D_INFLUENT = jnp.concatenate(
    (
        jnp.asarray(BSM1_INFLUENT),
        jnp.array(
            [
                6.0,  # S_PO4 — typical municipal P
                0.0,  # X_PAO
                0.0,  # X_PHA
                0.0,  # X_PP
            ]
        ),
    )
)
