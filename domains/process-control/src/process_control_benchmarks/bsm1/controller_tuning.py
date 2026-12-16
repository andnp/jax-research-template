"""Published closed-loop tunings for the BSM1 reference benchmark."""

from process_control.controllers.pi_controller import standard_form

# Alex et al. (2008), Appendix 3; gains and times are converted from days to hours.
BSM1_OXYGEN_CONTROLLER = standard_form(
    gain=25.0 / 24.0,
    integral_time=0.002 * 24.0,
    tracking_time=0.001 * 24.0,
    offset=144.0 / 24.0,
    output_min=0.0,
    output_max=360.0 / 24.0,
)
BSM1_NITRATE_CONTROLLER = standard_form(
    gain=10000.0 / 24.0,
    integral_time=0.025 * 24.0,
    tracking_time=0.015 * 24.0,
    offset=18500.0 / 24.0,
    output_min=0.0,
    output_max=92230.0 / 24.0,
)
