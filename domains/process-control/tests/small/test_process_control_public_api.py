import process_control
from process_control import authoring, measurements, model
from process_control.acceptance import adapter, bound_model, faults, heldout, report, suite


def test_package_root_exports_match_their_implementation_modules() -> None:
    """Package-root names resolve to their defining modules.

    The deleted adapter paths stay private while the supported API remains importable.
    """
    assert process_control.Action is authoring.Action
    assert process_control.Equipment is authoring.Equipment
    assert process_control.EquipmentInput is authoring.EquipmentInput
    assert process_control.EquipmentPort is authoring.EquipmentPort
    assert process_control.Exogenous is authoring.Exogenous
    assert process_control.Fitted is authoring.Fitted
    assert process_control.Inlet is authoring.Inlet
    assert process_control.Measurement is authoring.Measurement
    assert process_control.PIDLoop is authoring.PIDLoop
    assert process_control.Plant is authoring.Plant
    assert process_control.Setting is authoring.Setting
    assert process_control.Transfer is authoring.Transfer
    assert process_control.TransferTiming is authoring.TransferTiming
    assert process_control.convert_unit is authoring.convert_unit

    assert process_control.ActuatorOutput is measurements.ActuatorOutput
    assert process_control.ConstantReference is measurements.ConstantReference
    assert process_control.DiagnosticReference is measurements.DiagnosticReference
    assert process_control.IndexReference is measurements.IndexReference
    assert process_control.IntervalIntegral is measurements.IntervalIntegral
    assert process_control.MeasurementReference is measurements.MeasurementReference
    assert process_control.RatioReference is measurements.RatioReference
    assert process_control.ScaleReference is measurements.ScaleReference
    assert process_control.SignalReference is measurements.SignalReference
    assert process_control.StateReference is measurements.StateReference
    assert process_control.StreamLocation is measurements.StreamLocation
    assert process_control.StreamReference is measurements.StreamReference
    assert process_control.SumReference is measurements.SumReference
    assert process_control.TotalSolidsReference is measurements.TotalSolidsReference
    assert process_control.TupleReference is measurements.TupleReference
    assert process_control.inlet_component_reference is measurements.inlet_component_reference
    assert process_control.inlet_flow_reference is measurements.inlet_flow_reference
    assert process_control.input_signal_reference is measurements.input_signal_reference
    assert process_control.outlet_component_reference is measurements.outlet_component_reference
    assert process_control.outlet_flow_reference is measurements.outlet_flow_reference
    assert process_control.port_component_reference is measurements.port_component_reference
    assert process_control.port_flow_reference is measurements.port_flow_reference
    assert process_control.total_solids_reference is measurements.total_solids_reference

    assert process_control.BoundModel is model.BoundModel
    assert process_control.AcceptanceConfig is suite.AcceptanceConfig
    assert process_control.AcceptanceReport is suite.AcceptanceReport
    assert process_control.AccountingInput is suite.AccountingInput
    assert process_control.BatchedInput is suite.BatchedInput
    assert process_control.BoundaryInput is suite.BoundaryInput
    assert process_control.ClosureInput is suite.ClosureInput
    assert process_control.DelayInput is suite.DelayInput
    assert process_control.FaultInput is suite.FaultInput
    assert process_control.HeldoutInput is suite.HeldoutInput
    assert process_control.SpillInput is suite.SpillInput
    assert process_control.Build is adapter.Build
    assert process_control.Coordinate is adapter.Coordinate
    assert process_control.ParameterVector is adapter.ParameterVector
    assert process_control.PyTree is adapter.PyTree
    assert process_control.Step is adapter.Step
    assert process_control.FaultMutation is faults.FaultMutation
    assert process_control.sensor_gain is faults.sensor_gain
    assert process_control.sensor_offset is faults.sensor_offset
    assert process_control.transfer_sign is faults.transfer_sign
    assert process_control.drop_spill is faults.drop_spill
    assert process_control.sensor_to_action is faults.sensor_to_action
    assert process_control.shift_sensor_boundary is faults.shift_sensor_boundary
    assert process_control.SensorThreshold is heldout.SensorThreshold
    assert process_control.GateResult is report.GateResult
    assert process_control.Verdict is report.Verdict
    assert process_control.run_acceptance is suite.run_acceptance
    assert process_control.BoundModelBuild is bound_model.BoundModelBuild
    assert process_control.BoundModelState is bound_model.BoundModelState
    assert process_control.InventorySpec is bound_model.InventorySpec
    assert process_control.InventoryTerm is bound_model.InventoryTerm
    assert process_control.TransferRoute is bound_model.TransferRoute

    deleted_names = (
        "Instrumentation",
        "InputSignalSpec",
        "SensorBinding",
        "ActuatorBinding",
        "LoopBinding",
        "bind",
        "ActuatorPort",
        "LoopSetpoint",
        "PassthroughActuator",
        "PILevelLoop",
        "actuator_output_signal",
    )
    assert not set(deleted_names).intersection(vars(process_control))
