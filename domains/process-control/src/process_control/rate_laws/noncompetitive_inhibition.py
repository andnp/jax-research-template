"""K/(K + I) switching function, following Henze et al. (1987), IAWPRC STR 1."""

import jax


def noncompetitive_inhibition(inhibitor: jax.Array | float, constant: jax.Array | float):
    return constant / (constant + inhibitor)
