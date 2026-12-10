"""Water surface tension against air, IAPWS R1-76(2014), http://www.iapws.org/relguide/Surf-H2O.html.

Valid from the triple point to the critical point (647.096 K).
"""

import jax


def water_surface_tension(temp_c: jax.Array | float):
    """Water surface tension (N/m) from temperature (°C)."""
    tau = 1.0 - (temp_c + 273.15) / 647.096
    return 235.8e-3 * tau**1.256 * (1.0 - 0.625 * tau)
