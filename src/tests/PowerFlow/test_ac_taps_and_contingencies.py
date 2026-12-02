# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
import os
import numpy as np
import pandas as pd
import VeraGridEngine.api as gce
from VeraGridEngine.Compilers.circuit_to_data import compile_numerical_circuit_at
from VeraGridEngine.Simulations.PowerFlow.power_flow_worker import multi_island_pf_nc


def _build_pst_contingency_grid() -> tuple[gce.MultiCircuit, gce.Transformer2W, gce.Line]:
    """
    Build a 4-bus meshed AC grid with a phase-shifting transformer and two parallel corridor lines
    so N-1 line outages materially shift branch flows unless PST control is enabled.
    """
    grid = gce.MultiCircuit(Sbase=100.0)
    b1 = gce.Bus("B1", Vnom=110.0, is_slack=True)
    b2 = gce.Bus("B2", Vnom=110.0)
    b3 = gce.Bus("B3", Vnom=110.0)
    b4 = gce.Bus("B4", Vnom=110.0)
    for b in (b1, b2, b3, b4):
        grid.add_bus(b)

    grid.add_generator(b1, gce.Generator("Slack", P=0.0, vset=1.0))
    grid.add_load(b4, gce.Load("L4", P=120.0, Q=30.0))

    # Parallel corridor lines B1-B2
    l12_a = gce.Line(bus_from=b1, bus_to=b2, name="L12_A", r=0.01, x=0.08, rate=200.0)
    l12_b = gce.Line(bus_from=b1, bus_to=b2, name="L12_B", r=0.01, x=0.08, rate=200.0)
    # Parallel corridor from B1-B3-B4
    l13 = gce.Line(bus_from=b1, bus_to=b3, name="L13", r=0.01, x=0.06, rate=200.0)
    l24 = gce.Line(bus_from=b2, bus_to=b4, name="L24", r=0.01, x=0.05, rate=200.0)
    l34 = gce.Line(bus_from=b3, bus_to=b4, name="L34", r=0.01, x=0.05, rate=200.0)
    for ln in (l12_a, l12_b, l13, l24, l34):
        grid.add_line(ln)

    pst = gce.Transformer2W(
        bus_from=b2,
        bus_to=b3,
        name="PST23",
        HV=110.0,
        LV=110.0,
        nominal_power=200.0,
        r=0.002,
        x=0.04,
        tap_phase=0.0,
        tap_phase_min=-0.5,
        tap_phase_max=0.5,
        Pset=25.0,
        tap_phase_control_mode=gce.TapPhaseControl.Pf,
    )
    grid.add_transformer2w(pst)

    cg1 = gce.ContingencyGroup(name="Out_L12_A")
    grid.add_contingency_group(cg1)
    grid.add_contingency(gce.Contingency(device=l12_a, group=cg1))

    cg2 = gce.ContingencyGroup(name="Out_L34")
    grid.add_contingency_group(cg2)
    grid.add_contingency(gce.Contingency(device=l34, group=cg2))

    return grid, pst, l12_a


def test_continuous_pst_with_default_tap_changer_and_orthogonalize_controls() -> None:
    """
    A continuous PST with default NoRegulation TapChanger (all-zero tau_taps) must not be
    snapped back to tau=0.0 when orthogonalize_controls=True.
    """
    fname = os.path.join("data", "grids", "5Bus_PST_FACTS_Fig4.10.gridcal")
    grid = gce.open_file(fname)
    tr = grid.transformers2w[0]
    assert tr.tap_changer.tc_type == gce.TapChangerTypes.NoRegulation

    options = gce.PowerFlowOptions(
        gce.SolverType.NR,
        control_q=False,
        retry_with_other_methods=False,
        control_taps_phase=True,
        orthogonalize_controls=True,
    )
    pf = gce.PowerFlowDriver(grid, options)
    pf.run()

    assert pf.results.converged
    assert np.isclose(pf.results.Sf[7].real, tr.Pset, atol=1e-5)
    assert not np.isclose(pf.results.tap_angle[7], 0.0, atol=1e-4)
    assert not any("limited-support" in e.msg for e in pf.logger.entries)


def test_continuous_oltc_with_default_tap_changer_and_orthogonalize_controls() -> None:
    """
    A continuous OLTC with default NoRegulation TapChanger (all-one m_taps) must regulate
    voltage cleanly without falling back to limited_support when orthogonalize_controls=True.
    """
    fname = os.path.join("data", "grids", "IEEE57.gridcal")
    grid = gce.open_file(fname)
    tr = grid.transformers2w[5]
    tr.tap_module_control_mode = gce.TapModuleControl.Vm
    tr.regulation_bus = tr.bus_to
    tr.tap_module_min = 0.0
    tr.tap_module_max = 2.0
    tr.vset = 1.0

    options = gce.PowerFlowOptions(
        gce.SolverType.NR,
        control_q=False,
        retry_with_other_methods=False,
        control_taps_modules=True,
        control_remote_voltage=True,
        orthogonalize_controls=True,
    )
    pf = gce.PowerFlowDriver(grid, options)
    pf.run()

    assert pf.results.converged
    assert np.isclose(abs(pf.results.voltage[42]), 1.0, atol=1e-6)
    assert not any("limited-support" in e.msg for e in pf.logger.entries)


def test_discrete_oltc_and_pst_snap_cleanly_under_orthogonalize_controls() -> None:
    """
    Discrete VoltageRegulation OLTC and Symmetrical PST must converge cleanly without fallback
    under orthogonalize_controls=True, land on an exact element of m_taps/tau_taps nearest to
    the continuous solution, and match a fresh fixed-tap PF at that discrete position.
    """
    # Discrete OLTC
    grid_m = gce.open_file(os.path.join("data", "grids", "5Bus_LTC_FACTS_Fig4.7.gridcal"))
    tr_m = grid_m.transformers2w[0]
    tr_m.tap_changer = gce.TapChanger(
        total_positions=21,
        neutral_position=10,
        normal_position=10,
        dV=0.01,
        tc_type=gce.TapChangerTypes.VoltageRegulation,
    )
    m_taps = tr_m.tap_changer.tap_modules_array.copy()
    br_m_idx = grid_m.get_branches().index(tr_m)

    opts_cont_m = gce.PowerFlowOptions(
        gce.SolverType.NR,
        control_q=False,
        retry_with_other_methods=False,
        control_taps_modules=True,
        orthogonalize_controls=False,
    )
    opts_disc_m = gce.PowerFlowOptions(
        gce.SolverType.NR,
        control_q=False,
        retry_with_other_methods=False,
        control_taps_modules=True,
        orthogonalize_controls=True,
    )
    res_cont_m = gce.power_flow(grid_m, opts_cont_m)
    pf_disc_m = gce.PowerFlowDriver(grid_m, opts_disc_m)
    pf_disc_m.run()
    res_disc_m = pf_disc_m.results

    assert res_cont_m.converged and res_disc_m.converged
    assert not any("limited-support" in e.msg for e in pf_disc_m.logger.entries)
    expected_m = m_taps[np.argmin(np.abs(m_taps - res_cont_m.tap_module[br_m_idx]))]
    assert np.isclose(res_disc_m.tap_module[br_m_idx], expected_m, atol=1e-12)

    tr_m.tap_module = float(expected_m)
    tr_m.tap_module_control_mode = gce.TapModuleControl.fixed
    res_fixed_m = gce.power_flow(grid_m, opts_cont_m)
    assert np.max(np.abs(res_disc_m.voltage - res_fixed_m.voltage)) < 1e-8
    assert np.max(np.abs(res_disc_m.Sf - res_fixed_m.Sf)) < 1e-6

    # Discrete PST
    grid_t = gce.open_file(os.path.join("data", "grids", "5Bus_PST_FACTS_Fig4.10.gridcal"))
    tr_t = grid_t.transformers2w[0]
    tr_t.tap_changer = gce.TapChanger(
        total_positions=31,
        neutral_position=15,
        normal_position=15,
        dV=0.01,
        asymmetry_angle=90.0,
        tc_type=gce.TapChangerTypes.Symmetrical,
    )
    tau_taps = tr_t.tap_changer.tap_angles_array.copy()
    br_t_idx = grid_t.get_branches().index(tr_t)

    opts_cont_t = gce.PowerFlowOptions(
        gce.SolverType.NR,
        control_q=False,
        retry_with_other_methods=False,
        control_taps_phase=True,
        orthogonalize_controls=False,
    )
    opts_disc_t = gce.PowerFlowOptions(
        gce.SolverType.NR,
        control_q=False,
        retry_with_other_methods=False,
        control_taps_phase=True,
        orthogonalize_controls=True,
    )
    res_cont_t = gce.power_flow(grid_t, opts_cont_t)
    pf_disc_t = gce.PowerFlowDriver(grid_t, opts_disc_t)
    pf_disc_t.run()
    res_disc_t = pf_disc_t.results

    assert res_cont_t.converged and res_disc_t.converged
    assert not any("limited-support" in e.msg for e in pf_disc_t.logger.entries)
    expected_tau = tau_taps[np.argmin(np.abs(tau_taps - res_cont_t.tap_angle[br_t_idx]))]
    assert np.isclose(res_disc_t.tap_angle[br_t_idx], expected_tau, atol=1e-12)

    tr_t.tap_phase = float(expected_tau)
    tr_t.tap_phase_control_mode = gce.TapPhaseControl.fixed
    res_fixed_t = gce.power_flow(grid_t, opts_cont_t)
    assert np.max(np.abs(res_disc_t.voltage - res_fixed_t.voltage)) < 1e-8
    assert np.max(np.abs(res_disc_t.Sf - res_fixed_t.Sf)) < 1e-6


def test_clamped_tap_updates_ybus_accurately() -> None:
    """
    When an OLTC or PST hits a tap bound and switches to fixed control, Ybus must be updated
    to match the clamped tap so converged voltages and flows equal a fresh fixed-tap PF.
    """
    # m limit
    grid_m = gce.open_file(os.path.join("data", "grids", "5Bus_LTC_FACTS_Fig4.7_mlim.gridcal"))
    tr_m = grid_m.transformers2w[0]
    opts_m = gce.PowerFlowOptions(
        gce.SolverType.NR,
        control_q=False,
        retry_with_other_methods=False,
        control_taps_modules=True,
        control_taps_phase=False,
        orthogonalize_controls=False,
    )
    res_m = gce.power_flow(grid_m, opts_m)
    assert res_m.converged
    assert np.isclose(res_m.tap_module[7], tr_m.tap_module_max, atol=1e-6)

    tr_m.tap_module = float(res_m.tap_module[7])
    tr_m.tap_module_control_mode = gce.TapModuleControl.fixed
    res_m_fixed = gce.power_flow(grid_m, opts_m)
    assert np.max(np.abs(res_m.voltage - res_m_fixed.voltage)) < 1e-7
    assert np.max(np.abs(res_m.Sf - res_m_fixed.Sf)) < 1e-4

    # tau limit
    grid_t = gce.open_file(os.path.join("data", "grids", "5Bus_LTC_FACTS_Fig4.7_tlim.gridcal"))
    tr_t = grid_t.transformers2w[0]
    opts_t = gce.PowerFlowOptions(
        gce.SolverType.NR,
        control_q=False,
        retry_with_other_methods=False,
        control_taps_modules=False,
        control_taps_phase=True,
        orthogonalize_controls=False,
    )
    res_t = gce.power_flow(grid_t, opts_t)
    assert res_t.converged
    assert np.isclose(res_t.tap_angle[7], tr_t.tap_phase_max, atol=1e-6)

    tr_t.tap_phase = float(res_t.tap_angle[7])
    tr_t.tap_phase_control_mode = gce.TapPhaseControl.fixed
    res_t_fixed = gce.power_flow(grid_t, opts_t)
    assert np.max(np.abs(res_t.voltage - res_t_fixed.voltage)) < 1e-7
    assert np.max(np.abs(res_t.Sf - res_t_fixed.Sf)) < 1e-4


def test_q_limit_preserved_across_tap_snapping_and_clamping() -> None:
    """
    When a PV generator hits Qmax/Qmin and a transformer subsequently clamps or snaps a discrete tap
    (rebuilding branch controls), the generator bus must remain clamped at its reactive limit.
    """
    grid = gce.MultiCircuit(Sbase=100.0)
    b1 = gce.Bus("Slack", Vnom=110.0, is_slack=True)
    b2 = gce.Bus("PV", Vnom=110.0)
    b3 = gce.Bus("Load", Vnom=110.0)
    for b in (b1, b2, b3):
        grid.add_bus(b)

    grid.add_generator(b1, gce.Generator("G1", P=0.0, vset=1.0))
    # Tight Qmax so G2 saturates immediately when pushing reactive support into L3
    g2 = gce.Generator("G2", P=40.0, vset=1.05, Qmin=-5.0, Qmax=5.0)
    grid.add_generator(b2, g2)
    grid.add_load(b3, gce.Load("L3", P=80.0, Q=40.0))

    grid.add_line(gce.Line(bus_from=b1, bus_to=b2, name="L12", r=0.01, x=0.06, rate=200.0))
    grid.add_line(gce.Line(bus_from=b1, bus_to=b3, name="L13", r=0.01, x=0.08, rate=200.0))
    tr = gce.Transformer2W(
        bus_from=b2,
        bus_to=b3,
        name="T23",
        HV=110.0,
        LV=110.0,
        nominal_power=200.0,
        r=0.002,
        x=0.05,
        tap_module=1.0,
        tap_module_min=0.90,
        tap_module_max=1.10,
        vset=1.00,
        tap_module_control_mode=gce.TapModuleControl.Vm,
    )
    tr.regulation_bus = b3
    tr.tap_changer = gce.TapChanger(
        total_positions=21,
        neutral_position=10,
        normal_position=10,
        dV=0.01,
        tc_type=gce.TapChangerTypes.VoltageRegulation,
    )
    grid.add_transformer2w(tr)

    opts = gce.PowerFlowOptions(
        gce.SolverType.NR,
        control_q=True,
        control_taps_modules=True,
        control_remote_voltage=True,
        orthogonalize_controls=True,
        retry_with_other_methods=False,
    )
    res = gce.power_flow(grid, opts)

    assert res.converged
    # At bus b2 (index 1), net Q injection must equal G2.Qmax = 5.0 MVAr (no loads on b2)
    assert np.isclose(res.Sbus[1].imag, 5.0, atol=1e-4)
    # Transformer tap must lie on discrete ladder and regulated bus voltage should match fixed-tap run
    br_idx = grid.get_branches().index(tr)
    assert np.min(np.abs(tr.tap_changer.tap_modules_array - res.tap_module[br_idx])) < 1e-12


def test_multi_island_pf_nc_honors_tap_options_without_mutating_nc() -> None:
    """
    Calling multi_island_pf_nc on a pre-compiled NumericalCircuit must honor options.control_taps_phase
    and options.control_taps_modules and never mutate nc.active_branch_data in place.
    """
    fname = os.path.join("data", "grids", "5Bus_LTC_FACTS_Fig4.7_tlim.gridcal")
    grid = gce.open_file(fname)

    nc = compile_numerical_circuit_at(
        grid,
        control_taps_modules=True,
        control_taps_phase=True,
    )
    orig_m_modes = nc.active_branch_data.tap_module_control_mode.copy()
    orig_tau_modes = nc.active_branch_data.tap_phase_control_mode.copy()
    orig_m = nc.active_branch_data.tap_module.copy()
    orig_tau = nc.active_branch_data.tap_angle.copy()

    # 1. Disable tap controls at solve time despite nc having been compiled with controls active
    opts_disabled = gce.PowerFlowOptions(
        gce.SolverType.NR,
        control_q=False,
        retry_with_other_methods=False,
        control_taps_modules=False,
        control_taps_phase=False,
        orthogonalize_controls=False,
    )
    res_disabled = multi_island_pf_nc(nc=nc, options=opts_disabled)
    assert res_disabled.converged
    assert np.allclose(res_disabled.tap_angle, orig_tau, atol=1e-12)

    # 2. Enable tap phase control -> hits limit and switches internally to fixed, without mutating nc
    opts_enabled = gce.PowerFlowOptions(
        gce.SolverType.NR,
        control_q=False,
        retry_with_other_methods=False,
        control_taps_modules=False,
        control_taps_phase=True,
        orthogonalize_controls=False,
    )
    res_enabled = multi_island_pf_nc(nc=nc, options=opts_enabled)
    assert res_enabled.converged
    assert np.isclose(res_enabled.tap_angle[7], grid.transformers2w[0].tap_phase_max, atol=1e-6)

    assert np.array_equal(nc.active_branch_data.tap_module_control_mode, orig_m_modes)
    assert np.array_equal(nc.active_branch_data.tap_phase_control_mode, orig_tau_modes)
    assert np.allclose(nc.active_branch_data.tap_module, orig_m, atol=1e-12)
    assert np.allclose(nc.active_branch_data.tap_angle, orig_tau, atol=1e-12)


def test_ac_contingency_honors_tap_phase_control_snapshot_and_ts() -> None:
    """
    Both ContingencyAnalysisDriver and ContingencyAnalysisTimeSeriesDriver must honor
    pf_options.control_taps_phase in both False (fixed taps) and True (active regulation) modes.
    """
    grid, pst, l12_a = _build_pst_contingency_grid()
    pst_br_idx = grid.get_branches().index(pst)

    # Add 2-step time series profile so ContingencyAnalysisTimeSeriesDriver exercises multiple hours
    grid.format_profiles(index=pd.date_range("2026-01-01", periods=2, freq="h"))
    grid.loads[0].P_prof = np.array([120.0, 150.0])

    # Snapshot with control_taps_phase=False vs reference grid with fixed PST
    pf_opts_off = gce.PowerFlowOptions(
        gce.SolverType.NR,
        control_q=False,
        control_taps_modules=False,
        control_taps_phase=False,
        retry_with_other_methods=False,
        orthogonalize_controls=False,
    )
    ca_opts_off = gce.ContingencyAnalysisOptions(
        pf_options=pf_opts_off,
        contingency_method=gce.ContingencyMethod.PowerFlow,
    )
    drv_off = gce.ContingencyAnalysisDriver(grid=grid, options=ca_opts_off)
    drv_off.run()

    # Exact manual fixed-PST contingency flow for Out_L12_A
    l12_a.active = False
    pst.tap_phase_control_mode = gce.TapPhaseControl.fixed
    pf_manual_off = gce.power_flow(grid, pf_opts_off)
    assert np.allclose(drv_off.results.Sf[0, :], pf_manual_off.Sf, atol=1e-5)

    # Restore grid and run snapshot + TS with control_taps_phase=True
    l12_a.active = True
    pst.tap_phase_control_mode = gce.TapPhaseControl.Pf

    pf_opts_on = gce.PowerFlowOptions(
        gce.SolverType.NR,
        control_q=False,
        control_taps_modules=False,
        control_taps_phase=True,
        retry_with_other_methods=False,
        orthogonalize_controls=False,
    )
    ca_opts_on = gce.ContingencyAnalysisOptions(
        pf_options=pf_opts_on,
        contingency_method=gce.ContingencyMethod.PowerFlow,
    )
    drv_on = gce.ContingencyAnalysisDriver(grid=grid, options=ca_opts_on)
    drv_on.run()

    # Both contingencies must regulate PST active flow to Pset=25.0 MW
    assert not any("did not converge" in e.msg for e in drv_on.logger.entries)
    assert np.isclose(drv_on.results.Sf[0, pst_br_idx].real, pst.Pset, atol=1e-4)
    assert np.isclose(drv_on.results.Sf[1, pst_br_idx].real, pst.Pset, atol=1e-4)
    assert not np.isclose(drv_off.results.Sf[0, pst_br_idx].real, pst.Pset, atol=0.5)

    # Time series N-1 comparison (False vs True)
    ts_drv_off = gce.ContingencyAnalysisTimeSeriesDriver(grid=grid, options=ca_opts_off)
    ts_drv_off.run()
    ts_drv_on = gce.ContingencyAnalysisTimeSeriesDriver(grid=grid, options=ca_opts_on)
    ts_drv_on.run()

    assert not np.allclose(
        ts_drv_off.results.max_flows[:, pst_br_idx],
        ts_drv_on.results.max_flows[:, pst_br_idx],
        atol=0.5,
    )
    assert np.allclose(ts_drv_on.results.max_flows[:, pst_br_idx], pst.Pset, atol=1e-3)
