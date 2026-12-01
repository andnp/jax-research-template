"""Sander et al. (2011), JPL Evaluation No. 17: https://jpldataeval.jpl.nasa.gov."""

from process_control.chemistry.species import HenrySolubility

NO_HENRY = HenrySolubility(
    "NO",
    1.9e-5,
    1600.0,
    278.15,
    308.15,
    (
        "Sander 2023 (Henry's Law Constants v5.0.0), https://doi.org/10.5194/acp-23-10901-2023",
        "Sander et al. 2011, JPL Evaluation No. 17, https://jpldataeval.jpl.nasa.gov",
    ),
)
