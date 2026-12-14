from process_control.components import ComponentBasis, ComponentSchema, Quantity


def chlorine_schema() -> ComponentSchema:
    return ComponentSchema(
        names=("free_chlorine", "demand", "ammonia_n", "turbidity", "organics"),
        particulate=(False, False, False, False, False),
        tss_factor=(0.0, 0.0, 0.0, 0.0, 0.0),
        bases=(
            ComponentBasis("mg/L as Cl2", Quantity.PROXY, "Cl2"),
            ComponentBasis("mg/L as Cl2", Quantity.PROXY, "Cl2-demand"),
            ComponentBasis("mg/L as N", Quantity.PROXY, "N"),
            ComponentBasis("NTU", Quantity.PROXY, "NTU"),
            ComponentBasis("mg/L", Quantity.PROXY, "organics"),
        ),
    )
