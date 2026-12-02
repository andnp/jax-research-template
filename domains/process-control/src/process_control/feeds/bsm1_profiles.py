"""BSM1 influent profiles from Alex et al. (2008), report LTH-IEA-7229."""

import dataclasses
from collections.abc import Mapping
from functools import cache
from importlib.resources import files

import numpy as np

from process_control.feeds.bsm1_influent import BSM1_INFLUENT
from process_control.plants.biology import ActivatedSludgeBiology
from process_control.scenarios.tabular_influent import DEFAULT_RANDOMIZATION, InfluentProfile, InfluentRandomization, TabularInfluentParams
from process_control.units.bsm1_oxygen import BSM1_PRESSURE_PA


@cache
def bsm1_influent_profiles() -> Mapping[str, InfluentProfile]:
    """The constant stabilization influent and dry, rain and storm weather files."""
    profiles = {
        "constant": InfluentProfile(
            times=np.zeros(1),
            components=BSM1_INFLUENT[None, :],
            flow=np.array([18446.0 / 24.0]),
            temperature=np.array([15.0]),
            period=24.0,
        )
    }
    for weather in ("dry", "rain", "storm"):
        with (files("process_control") / "data" / "bsm1" / f"{weather}influent.csv").open() as handle:
            table = np.loadtxt(handle, delimiter=",")
        times = table[:, 0] * 24.0
        profiles[weather] = InfluentProfile(
            times=times,
            components=table[:, 1:14],
            flow=table[:, 15] / 24.0,
            temperature=table[:, 16],
            period=float(times[-1] + times[1] - times[0]),
        )
    return profiles


def bsm1_influent[P](biology: ActivatedSludgeBiology[P], randomization: InfluentRandomization = DEFAULT_RANDOMIZATION) -> TabularInfluentParams:
    """Map the BSM1 source profiles into a biology schema, in constant, dry, rain, storm order."""
    profiles = {
        name: dataclasses.replace(profile, components=biology.influent_mapping(profile.components))
        for name, profile in bsm1_influent_profiles().items()
    }
    return TabularInfluentParams(schema=biology.schema, profiles=profiles, pressure_pa=BSM1_PRESSURE_PA, randomization=randomization)
