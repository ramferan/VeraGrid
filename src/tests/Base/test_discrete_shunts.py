# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
import VeraGridEngine.api as vge
from VeraGridEngine import SolverType, ShuntControlMode, ConverterControlType
import numpy as np

def test_discrete_shunt():

    grid = vge.MultiCircuit()

    # ------------------------------------------------------------------------------------------------------------------
    #   Buses
    # ------------------------------------------------------------------------------------------------------------------
    bus_slack = vge.Bus(name='Slack Bus', xpos=0, ypos=0)
    bus_slack.is_slack = True
    grid.add_bus(obj=bus_slack)

    bus_shunt = vge.Bus(name='Shunt Bus', xpos=-500, ypos=500)
    grid.add_bus(obj=bus_shunt)

    bus_load = vge.Bus(name='Load Bus', xpos=500, ypos=500)
    grid.add_bus(obj=bus_load)

    # ------------------------------------------------------------------------------------------------------------------
    #   Generator
    # ------------------------------------------------------------------------------------------------------------------
    gen = vge.Generator()
    grid.add_generator(bus=bus_slack, api_obj=gen)

    # ------------------------------------------------------------------------------------------------------------------
    #   Lines
    # ------------------------------------------------------------------------------------------------------------------
    Ub = 10e3
    Sb = 100e6
    Zb = Ub ** 2 / Sb

    line_slack_shunt = vge.Line(name='Line Slack-Shunt',
                                bus_from=bus_slack,
                                bus_to=bus_shunt,
                                r=0.1 / Zb,
                                x=1 / Zb)
    grid.add_line(obj=line_slack_shunt)

    line_slack_load = vge.Line(name='Line Slack-Load',
                               bus_from=bus_slack,
                               bus_to=bus_load,
                               r=0.2 / Zb,
                               x=2 / Zb)
    grid.add_line(obj=line_slack_load)

    line_shunt_load = vge.Line(name='Line Shunt-Load',
                               bus_from=bus_shunt,
                               bus_to=bus_load,
                               r=0.1 / Zb,
                               x=1 / Zb)
    grid.add_line(obj=line_shunt_load)

    # ------------------------------------------------------------------------------------------------------------------
    #   Shunt
    # ------------------------------------------------------------------------------------------------------------------
    shunt = vge.ControllableShunt(name='Shunt',
                                  number_of_steps=3,
                                  step=0,
                                  g_per_step=0.0,
                                  b_per_step=2.0,
                                  vmin=0.95,
                                  vmax=1.05,
                                  control_mode=ShuntControlMode.Discrete)
    grid.add_controllable_shunt(bus=bus_shunt, api_obj=shunt)

    # ------------------------------------------------------------------------------------------------------------------
    #   Load
    # ------------------------------------------------------------------------------------------------------------------
    load = vge.Load(name='Load',
                    P=18,
                    Q=9)
    grid.add_load(bus=bus_load, api_obj=load)

    # ------------------------------------------------------------------------------------------------------------------
    #   Run Power Flow
    # ------------------------------------------------------------------------------------------------------------------
    res = vge.power_flow(grid=grid, options=vge.PowerFlowOptions(solver_type=SolverType.NR,
                                                                 retry_with_other_methods=False))

    # Two steps of 2.0 MVAr each (B = 4.0 MVAr total) raise V(Shunt Bus) from 0.921871 to
    # 0.952956, which is inside [0.95, 1.05] (the old 0.96921 value came from a buggy 2+4=6 MVAr
    # cumulative double-count in control_discrete_shunts).
    expected_v = np.array([1.0, 0.952956, 0.876785])

    assert np.allclose(np.abs(res.voltage), expected_v, atol=1e-5)
    assert np.allclose(res.shunt_q, [-4.0 * expected_v[1] ** 2], atol=1e-4)


def test_discrete_shunt_parse_powerfactory():

    grid = vge.open_file('data/grids/discrete_shunts.dgs')

    # ------------------------------------------------------------------------------------------------------------------
    #   Selecting the slack bus and adding there the generator
    # ------------------------------------------------------------------------------------------------------------------
    grid.buses[2].is_slack = True
    grid.add_generator(bus=grid.buses[2], api_obj=vge.Generator())

    # ------------------------------------------------------------------------------------------------------------------
    #   Run Power Flow
    # ------------------------------------------------------------------------------------------------------------------
    res = vge.power_flow(grid=grid, options=vge.PowerFlowOptions(solver_type=SolverType.NR,
                                                                 retry_with_other_methods=False))

    expected_v = np.array([0.876785, 0.952956, 1.0])

    assert np.allclose(np.abs(res.voltage), expected_v, atol=1e-5)
    assert np.allclose(res.shunt_q, [-4.0 * expected_v[1] ** 2], atol=1e-4)


def test_discrete_shunt_acdc():

    grid = vge.open_file('data/grids/discrete_shunts.dgs')

    # ------------------------------------------------------------------------------------------------------------------
    #   Selecting the slack bus and adding there the generator
    # ------------------------------------------------------------------------------------------------------------------
    grid.buses[2].is_slack = True
    grid.add_generator(bus=grid.buses[2], api_obj=vge.Generator())

    # ------------------------------------------------------------------------------------------------------------------
    #   Replacing the load by a VSC in order to verify the correct implementation
    #   of discrete shunts into the AC/DC power flow
    # ------------------------------------------------------------------------------------------------------------------
    grid.delete_load(grid.loads[0])

    dc_bus = vge.Bus(name='Load DC Bus',
                     is_slack=True,
                     is_dc=True)
    grid.add_bus(obj=dc_bus)

    vsc = vge.VSC(name='Load VSC',
                  bus_from=dc_bus,
                  bus_to=grid.buses[0],
                  rate=25.0,
                  alpha1=0.0,
                  alpha2=0.0,
                  alpha3=0.0,
                  control1=ConverterControlType.Pac,
                  control2=ConverterControlType.Qac,
                  control1_val=18.0,
                  control2_val=9.0)
    grid.add_vsc(obj=vsc)

    # ------------------------------------------------------------------------------------------------------------------
    #   Run AC/DC Power Flow
    # ------------------------------------------------------------------------------------------------------------------
    res = vge.power_flow(grid=grid, options=vge.PowerFlowOptions(solver_type=SolverType.NR,
                                                                 retry_with_other_methods=False))

    expected_v = np.array([0.876785, 0.952956, 1.0, 1.0])

    assert np.allclose(np.abs(res.voltage), expected_v, atol=1e-5)
    assert np.allclose(res.shunt_q, [-4.0 * expected_v[1] ** 2], atol=1e-4)


def _build_two_bus_shunt_grid(
        *,
        p_load: float,
        q_load: float,
        b_fixed_shunt: float | None = None,
        discrete_shunt: vge.ControllableShunt | None = None,
        with_remote_bus: bool = False,
) -> vge.MultiCircuit:
    grid = vge.MultiCircuit()
    b0 = vge.Bus(name='Slack', is_slack=True)
    b1 = vge.Bus(name='Target')
    grid.add_bus(b0)
    grid.add_bus(b1)
    grid.add_generator(bus=b0, api_obj=vge.Generator(name='Gen'))
    grid.add_line(vge.Line(name='Line_0_1', bus_from=b0, bus_to=b1, r=0.02, x=0.12))
    grid.add_load(bus=b1, api_obj=vge.Load(name='Load_1', P=p_load, Q=q_load))

    target_bus = b1
    if with_remote_bus:
        b2 = vge.Bus(name='Remote')
        grid.add_bus(b2)
        grid.add_line(vge.Line(name='Line_1_2', bus_from=b1, bus_to=b2, r=0.02, x=0.15))
        grid.add_load(bus=b2, api_obj=vge.Load(name='Load_2', P=p_load, Q=q_load))
        target_bus = b2

    if b_fixed_shunt is not None:
        grid.add_shunt(bus=b1, api_obj=vge.Shunt(name='Fixed', B=b_fixed_shunt))
    if discrete_shunt is not None:
        if with_remote_bus and discrete_shunt.control_bus is None:
            discrete_shunt.control_bus = target_bus
        grid.add_controllable_shunt(bus=b1, api_obj=discrete_shunt)

    return grid


def test_discrete_capacitor_steps_down_to_zero_without_double_counting():
    # Step up from 0 (capacitive) under heavy Q load, then step all the way down to 0 under high V.
    opts = vge.PowerFlowOptions(solver_type=SolverType.NR, retry_with_other_methods=False)

    cap_up = vge.ControllableShunt(
        name='CapUp',
        number_of_steps=3,
        step=0,
        b_per_step=15.0,
        vmin=0.95,
        vmax=1.05,
        control_mode=ShuntControlMode.Discrete,
    )
    g_up = _build_two_bus_shunt_grid(p_load=10.0, q_load=60.0, discrete_shunt=cap_up)
    res_up = vge.power_flow(g_up, opts)

    # Compare against equivalent fixed shunts across all possible steps to ensure exact discrete match
    g_ref2 = _build_two_bus_shunt_grid(p_load=10.0, q_load=60.0, b_fixed_shunt=30.0)
    res_ref2 = vge.power_flow(g_ref2, opts)
    assert res_up.converged
    assert 0.95 <= np.abs(res_up.voltage[1]) <= 1.05
    assert np.allclose(np.abs(res_up.voltage), np.abs(res_ref2.voltage), atol=1e-6)
    assert np.allclose(res_up.shunt_q, [-30.0 * np.abs(res_up.voltage[1]) ** 2], atol=1e-5)

    # Now start fully connected at step 3 with surplus reactive generation -> must step back down to step 0 (B=0)
    cap_down = vge.ControllableShunt(
        name='CapDown',
        number_of_steps=3,
        step=3,
        b_per_step=15.0,
        vmin=0.95,
        vmax=1.01,
        control_mode=ShuntControlMode.Discrete,
    )
    g_down = _build_two_bus_shunt_grid(p_load=0.0, q_load=-20.0, discrete_shunt=cap_down)
    res_down = vge.power_flow(g_down, opts)
    g_ref0 = _build_two_bus_shunt_grid(p_load=0.0, q_load=-20.0, b_fixed_shunt=0.0)
    res_ref0 = vge.power_flow(g_ref0, opts)
    assert res_down.converged
    assert np.allclose(np.abs(res_down.voltage), np.abs(res_ref0.voltage), atol=1e-6)
    assert np.allclose(res_down.shunt_q, [0.0], atol=1e-6)


def test_discrete_reactor_overvoltage_and_undervoltage():
    opts = vge.PowerFlowOptions(solver_type=SolverType.NR, retry_with_other_methods=False)

    # Overvoltage case (capacitive load raises V above 1.02): reactor (b_per_step < 0) starts at step 0 and steps IN.
    rea_in = vge.ControllableShunt(
        name='ReactorIn',
        number_of_steps=3,
        step=0,
        b_per_step=-25.0,
        vmin=0.97,
        vmax=1.02,
        control_mode=ShuntControlMode.Discrete,
    )
    g_in = _build_two_bus_shunt_grid(p_load=0.0, q_load=-50.0, discrete_shunt=rea_in)
    res_in = vge.power_flow(g_in, opts)

    # Step 1 (B=-25) gives |V|=1.0276 (> 1.02), so it advances to step 2 (B=-50 MVAr) -> |V[1]| = 1.0 inside [0.97, 1.02].
    g_ref = _build_two_bus_shunt_grid(p_load=0.0, q_load=-50.0, b_fixed_shunt=-50.0)
    res_ref = vge.power_flow(g_ref, opts)
    assert res_in.converged
    assert 0.97 <= np.abs(res_in.voltage[1]) <= 1.02
    assert np.allclose(np.abs(res_in.voltage), np.abs(res_ref.voltage), atol=1e-6)
    # Inductive shunt consumes Q -> positive shunt_q in VeraGrid convention.
    assert np.allclose(res_in.shunt_q, [50.0 * np.abs(res_in.voltage[1]) ** 2], atol=1e-5)

    # Undervoltage case (inductive load drops V below 0.96): reactor starts at step 2 (-50 MVAr) and steps OUT to 0.
    rea_out = vge.ControllableShunt(
        name='ReactorOut',
        number_of_steps=2,
        step=2,
        b_per_step=-25.0,
        vmin=0.96,
        vmax=1.05,
        control_mode=ShuntControlMode.Discrete,
    )
    g_out = _build_two_bus_shunt_grid(p_load=0.0, q_load=25.0, discrete_shunt=rea_out)
    res_out = vge.power_flow(g_out, opts)
    g_ref0 = _build_two_bus_shunt_grid(p_load=0.0, q_load=25.0, b_fixed_shunt=0.0)
    res_ref0 = vge.power_flow(g_ref0, opts)
    assert res_out.converged
    assert np.allclose(np.abs(res_out.voltage), np.abs(res_ref0.voltage), atol=1e-6)
    assert np.allclose(res_out.shunt_q, [0.0], atol=1e-6)


def test_discrete_shunt_inactive_does_not_switch():
    opts = vge.PowerFlowOptions(solver_type=SolverType.NR, retry_with_other_methods=False)
    sh = vge.ControllableShunt(
        name='InactiveCap',
        number_of_steps=3,
        step=0,
        b_per_step=15.0,
        vmin=0.98,
        vmax=1.02,
        active=False,
        control_mode=ShuntControlMode.Discrete,
    )
    g = _build_two_bus_shunt_grid(p_load=10.0, q_load=60.0, discrete_shunt=sh)
    res = vge.power_flow(g, opts)
    g_base = _build_two_bus_shunt_grid(p_load=10.0, q_load=60.0)
    res_base = vge.power_flow(g_base, opts)
    assert res.converged
    assert np.allclose(np.abs(res.voltage), np.abs(res_base.voltage), atol=1e-6)
    assert np.allclose(res.shunt_q, [0.0], atol=1e-6)

    # Also verify PowerFlowOptions(control_shunts=False) freezes an active discrete shunt
    sh_active = vge.ControllableShunt(
        name='ActiveCap',
        number_of_steps=3,
        step=0,
        b_per_step=15.0,
        vmin=0.98,
        vmax=1.02,
        active=True,
        control_mode=ShuntControlMode.Discrete,
    )
    g_frozen = _build_two_bus_shunt_grid(p_load=10.0, q_load=60.0, discrete_shunt=sh_active)
    res_frozen = vge.power_flow(
        g_frozen,
        vge.PowerFlowOptions(solver_type=SolverType.NR, control_shunts=False, retry_with_other_methods=False),
    )
    assert res_frozen.converged
    assert np.allclose(np.abs(res_frozen.voltage), np.abs(res_base.voltage), atol=1e-6)
    assert np.allclose(res_frozen.shunt_q, [0.0], atol=1e-6)


def test_discrete_shunt_remote_control_bus_and_flag():
    sh_remote = vge.ControllableShunt(
        name='RemoteCap',
        number_of_steps=3,
        step=0,
        b_per_step=15.0,
        vmin=0.95,
        vmax=1.05,
        control_mode=ShuntControlMode.Discrete,
    )
    # Build grid with b1 at ~0.955 (inside [0.95, 1.05]) and b2 below 0.90 (outside [0.95, 1.05])
    g = _build_two_bus_shunt_grid(p_load=5.0, q_load=18.0, discrete_shunt=sh_remote, with_remote_bus=True)

    # With control_remote_voltage=False, b1 is already inside [0.95, 1.05] -> shunt stays at step 0.
    res_local = vge.power_flow(
        g,
        vge.PowerFlowOptions(
            solver_type=SolverType.NR,
            control_remote_voltage=False,
            retry_with_other_methods=False,
        ),
    )
    assert res_local.converged
    assert np.abs(res_local.voltage[1]) >= 0.95
    assert np.abs(res_local.voltage[2]) < 0.95
    assert np.allclose(res_local.shunt_q, [0.0], atol=1e-6)

    # With control_remote_voltage=True, shunt monitors remote bus b2 (< 0.95) and switches in to raise b2.
    res_remote = vge.power_flow(
        g,
        vge.PowerFlowOptions(
            solver_type=SolverType.NR,
            control_remote_voltage=True,
            retry_with_other_methods=False,
        ),
    )
    assert res_remote.converged
    assert np.abs(res_remote.voltage[2]) >= 0.95
    assert res_remote.shunt_q[0] < -1.0


def test_discrete_shunt_nr_and_helm_agree():
    sh = vge.ControllableShunt(
        name='Cap',
        number_of_steps=3,
        step=0,
        b_per_step=15.0,
        vmin=0.95,
        vmax=1.05,
        control_mode=ShuntControlMode.Discrete,
    )
    g = _build_two_bus_shunt_grid(p_load=10.0, q_load=60.0, discrete_shunt=sh)

    res_nr = vge.power_flow(g, vge.PowerFlowOptions(solver_type=SolverType.NR, retry_with_other_methods=False))
    res_helm = vge.power_flow(g, vge.PowerFlowOptions(solver_type=SolverType.HELM, retry_with_other_methods=False))

    assert res_nr.converged and res_helm.converged
    assert np.allclose(np.abs(res_nr.voltage), np.abs(res_helm.voltage), atol=1e-5)
    assert np.allclose(res_nr.shunt_q, res_helm.shunt_q, atol=1e-4)
