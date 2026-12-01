# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
import os
import numpy as np
import pandas as pd
import pytest
import VeraGridEngine.api as gce
from VeraGridEngine.Simulations.PowerFlow.power_flow_worker import multi_island_pf_nc
from VeraGridEngine.enumerations import (
    ContingencyMethod,
    ContingencyOperationTypes,
    SolverType,
)


def _run_linear_contingency(grid: gce.MultiCircuit, distributed_slack: bool = False):
    pf_opts = gce.PowerFlowOptions(
        solver_type=SolverType.Linear,
        distributed_slack=distributed_slack,
    )
    opts = gce.ContingencyAnalysisOptions(
        contingency_method=ContingencyMethod.Linear,
        pf_options=pf_opts,
        lin_options=gce.LinearAnalysisOptions(distribute_slack=distributed_slack),
    )
    drv = gce.ContingencyAnalysisDriver(grid=grid, options=opts)
    drv.run()
    return drv


def test_n1_radial_bridge_islanding_uses_dc_pf_fallback():
    """
    A radial feeder Bus0 (Slack) --L01--> Bus1 --L12 (bridge)--> Bus2 (Load 50 MW).
    Tripping L12 islands Bus2; upstream L01 flow must drop from 50 MW to 0 MW.
    """
    grid = gce.MultiCircuit()
    b0 = gce.Bus("B0", is_slack=True)
    b1 = gce.Bus("B1")
    b2 = gce.Bus("B2")
    grid.add_bus(b0)
    grid.add_bus(b1)
    grid.add_bus(b2)

    grid.add_generator(b0, gce.Generator("G0", P=50.0))
    grid.add_load(b2, gce.Load("L2", P=50.0))

    l01 = gce.Line(b0, b1, name="L01", r=0.01, x=0.1, rate=200.0)
    l12 = gce.Line(b1, b2, name="L12", r=0.01, x=0.1, rate=200.0)
    grid.add_line(l01)
    grid.add_line(l12)

    cg = gce.ContingencyGroup(name="Trip_L12")
    grid.add_contingency_group(cg)
    grid.add_contingency(
        gce.Contingency(device=l12, prop=ContingencyOperationTypes.Active, value=0, group=cg)
    )

    lin = gce.LinearAnalysis(nc=gce.compile_numerical_circuit_at(grid))
    assert lin.is_bridge.tolist() == [True, True]

    drv = _run_linear_contingency(grid)
    assert len(drv.linear_multiple_contingencies.multi_contingencies) == 1
    mc = drv.linear_multiple_contingencies.multi_contingencies[0]
    assert mc.causes_islanding is True
    assert mc.needs_dc_pf_fallback is False
    np.testing.assert_allclose(drv.results.Sf[0, :].real, [0.0, 0.0], atol=1e-6)


def test_n2_load_isolating_cutset_returns_zero_flows():
    """
    4-bus grid: B0 (Slack) --L01--> B1 ==(L12a, L12b)==> B2 (Load 50) --L23--> B3 (Load 20).
    Neither L12a nor L12b is a single bridge, but losing both together isolates {B2, B3}
    which has no generation, so all branch flows must drop to [0, 0, 0, 0].
    """
    grid = gce.MultiCircuit()
    b0 = gce.Bus("B0", is_slack=True)
    b1 = gce.Bus("B1")
    b2 = gce.Bus("B2")
    b3 = gce.Bus("B3")
    for b in (b0, b1, b2, b3):
        grid.add_bus(b)

    grid.add_generator(b0, gce.Generator("G0", P=70.0))
    grid.add_load(b2, gce.Load("Ld2", P=50.0))
    grid.add_load(b3, gce.Load("Ld3", P=20.0))

    l01 = gce.Line(b0, b1, name="L01", r=0.01, x=0.1, rate=200.0)
    l12a = gce.Line(b1, b2, name="L12a", r=0.01, x=0.1, rate=200.0)
    l12b = gce.Line(b1, b2, name="L12b", r=0.01, x=0.2, rate=200.0)
    l23 = gce.Line(b2, b3, name="L23", r=0.01, x=0.1, rate=200.0)
    for br in (l01, l12a, l12b, l23):
        grid.add_line(br)

    cg = gce.ContingencyGroup(name="Trip_L12_double")
    grid.add_contingency_group(cg)
    grid.add_contingency(
        gce.Contingency(device=l12a, prop=ContingencyOperationTypes.Active, value=0, group=cg)
    )
    grid.add_contingency(
        gce.Contingency(device=l12b, prop=ContingencyOperationTypes.Active, value=0, group=cg)
    )

    lin = gce.LinearAnalysis(nc=gce.compile_numerical_circuit_at(grid))
    assert lin.is_bridge.tolist() == [True, False, False, True]

    drv = _run_linear_contingency(grid)
    mc = drv.linear_multiple_contingencies.multi_contingencies[0]
    assert mc.causes_islanding is True
    assert mc.needs_dc_pf_fallback is False
    np.testing.assert_allclose(drv.results.Sf[0, :].real, [0.0, 0.0, 0.0, 0.0], atol=1e-6)


def test_n2_generator_island_cutset_matches_exact_dc_pf():
    """
    When an N-2 cut-set splits the grid into two islands that each contain generation
    and load, the linear contingency fallback must solve both islands cleanly via DC PF.
    """
    grid = gce.MultiCircuit()
    b0 = gce.Bus("B0", is_slack=True)
    b1 = gce.Bus("B1")
    b2 = gce.Bus("B2")
    b3 = gce.Bus("B3")
    for b in (b0, b1, b2, b3):
        grid.add_bus(b)

    # Island 1 post-cutset: G0 at B0, Load 30 MW at B1 -> L01 carries 30 MW
    # Island 2 post-cutset: G2 at B2 (40 MW), Load 10 MW at B2, Load 40 MW at B3 -> L23 carries 40 MW
    grid.add_generator(b0, gce.Generator("G0", P=40.0))
    grid.add_load(b1, gce.Load("Ld1", P=30.0))
    grid.add_generator(b2, gce.Generator("G2", P=40.0))
    grid.add_load(b2, gce.Load("Ld2", P=10.0))
    grid.add_load(b3, gce.Load("Ld3", P=40.0))

    l01 = gce.Line(b0, b1, name="L01", r=0.01, x=0.1, rate=200.0)
    l12a = gce.Line(b1, b2, name="L12a", r=0.01, x=0.1, rate=200.0)
    l12b = gce.Line(b1, b2, name="L12b", r=0.01, x=0.1, rate=200.0)
    l23 = gce.Line(b2, b3, name="L23", r=0.01, x=0.1, rate=200.0)
    for br in (l01, l12a, l12b, l23):
        grid.add_line(br)

    cg = gce.ContingencyGroup(name="Split_islands")
    grid.add_contingency_group(cg)
    grid.add_contingency(
        gce.Contingency(device=l12a, prop=ContingencyOperationTypes.Active, value=0, group=cg)
    )
    grid.add_contingency(
        gce.Contingency(device=l12b, prop=ContingencyOperationTypes.Active, value=0, group=cg)
    )

    drv = _run_linear_contingency(grid)

    mc = drv.linear_multiple_contingencies.multi_contingencies[0]
    assert mc.causes_islanding is True
    assert mc.needs_dc_pf_fallback is True
    # Exact DC PF check after deactivating L12a and L12b
    l12a.active = False
    l12b.active = False
    pf_drv = gce.PowerFlowDriver(grid, gce.PowerFlowOptions(solver_type=SolverType.Linear))
    pf_drv.run()

    np.testing.assert_allclose(drv.results.Sf[0, :].real, pf_drv.results.Sf.real, atol=1e-6)
    np.testing.assert_allclose(drv.results.Sf[0, :].real, [30.0, 0.0, 0.0, 40.0], atol=1e-6)


def test_non_islanding_meshed_contingency_does_not_trigger_fallback():
    """
    A meshed 3-bus ring N-1 contingency must have is_bridge=False and causes_islanding=False.
    """
    grid = gce.MultiCircuit()
    b0 = gce.Bus("B0", is_slack=True)
    b1 = gce.Bus("B1")
    b2 = gce.Bus("B2")
    for b in (b0, b1, b2):
        grid.add_bus(b)

    grid.add_generator(b0, gce.Generator("G0", P=60.0))
    grid.add_load(b1, gce.Load("Ld1", P=30.0))
    grid.add_load(b2, gce.Load("Ld2", P=30.0))

    l01 = gce.Line(b0, b1, name="L01", r=0.01, x=0.1, rate=200.0)
    l12 = gce.Line(b1, b2, name="L12", r=0.01, x=0.1, rate=200.0)
    l02 = gce.Line(b0, b2, name="L02", r=0.01, x=0.1, rate=200.0)
    for br in (l01, l12, l02):
        grid.add_line(br)

    cg = gce.ContingencyGroup(name="Trip_L12_ring")
    grid.add_contingency_group(cg)
    grid.add_contingency(
        gce.Contingency(device=l12, prop=ContingencyOperationTypes.Active, value=0, group=cg)
    )

    lin = gce.LinearAnalysis(nc=gce.compile_numerical_circuit_at(grid))
    assert not np.any(lin.is_bridge)

    drv = _run_linear_contingency(grid)
    mc = drv.linear_multiple_contingencies.multi_contingencies[0]
    assert mc.causes_islanding is False
    assert mc.needs_dc_pf_fallback is False
    # Base: B0->B1=30, B1->B2=0, B0->B2=30 -> tripping L12 leaves [30, 0, 30]
    np.testing.assert_allclose(drv.results.Sf[0, :].real, [30.0, 0.0, 30.0], atol=1e-6)


@pytest.mark.parametrize("distributed_slack", [False, True])
def test_n1_radial_generator_stepup_with_and_without_distributed_slack(distributed_slack: bool):
    """
    Tripping a radial generator step-up link (B1 --L13--> B3(G3)) on an imbalanced
    grid must use the exact analytical islanding operator (needs_dc_pf_fallback=False)
    and match exact DC PF both with fixed slack and distributed slack (with unequal Snom).
    """
    grid = gce.MultiCircuit()
    b0 = gce.Bus("B0", Vnom=220.0, is_slack=True)
    b1 = gce.Bus("B1", Vnom=220.0)
    b2 = gce.Bus("B2", Vnom=220.0)
    b3 = gce.Bus("B3", Vnom=220.0)
    for b in (b0, b1, b2, b3):
        grid.add_bus(b)

    # Unequal Snom across surviving buses B0 (100) and B1 (300), plus disconnected B3 (200)
    grid.add_generator(b0, gce.Generator("G0", P=40.0, Snom=100.0))
    grid.add_generator(b1, gce.Generator("G1", P=30.0, Snom=300.0))
    grid.add_generator(b3, gce.Generator("G3", P=25.0, Snom=200.0))
    grid.add_load(b2, gce.Load("Ld2", P=85.0))  # 10 MW shortfall even before outage

    l01 = gce.Line(b0, b1, name="L01", x=0.08, rate=500.0)
    l12 = gce.Line(b1, b2, name="L12", x=0.10, rate=500.0)
    l02 = gce.Line(b0, b2, name="L02", x=0.12, rate=500.0)
    l13 = gce.Line(b1, b3, name="L13_radial_gen", x=0.05, rate=500.0)
    for br in (l01, l12, l02, l13):
        grid.add_line(br)

    cg = gce.ContingencyGroup("Trip_L13")
    grid.add_contingency_group(cg)
    grid.add_contingency(
        gce.Contingency(device=l13, prop=ContingencyOperationTypes.Active, value=0, group=cg)
    )

    drv = _run_linear_contingency(grid, distributed_slack=distributed_slack)
    mc = drv.linear_multiple_contingencies.multi_contingencies[0]
    assert mc.causes_islanding is True
    assert mc.needs_dc_pf_fallback is False

    l13.active = False
    pf_drv = gce.PowerFlowDriver(
        grid,
        gce.PowerFlowOptions(solver_type=SolverType.Linear, distributed_slack=distributed_slack),
    )
    pf_drv.run()
    np.testing.assert_allclose(drv.results.Sf[0, :].real, pf_drv.results.Sf.real, atol=1e-6)


def test_radial_bridge_with_active_pmode3_vsc_droop_matches_exact_dc_pf():
    """
    Tripping a radial load bridge on an AC/DC grid with an active P-mode 3 droop VSC
    must use the analytical operator (needs_dc_pf_fallback=False) and include exact
    closed-loop VSC droop response matching PowerFlow(Linear).
    """
    fname = os.path.join("data", "grids", "NTC_8_bus_2pmode3_dc_bottleneck.veragrid")
    grid = gce.open_file(fname)
    grid.generators[0].P = 100.0
    grid.loads[0].P = 100.0

    ac_attach = next(b for b in grid.buses if not b.is_dc and not b.is_slack)
    b_rad = gce.Bus("B_rad_load", Vnom=ac_attach.Vnom)
    grid.add_bus(b_rad)
    grid.add_load(b_rad, gce.Load("Ld_rad", P=25.0))
    l_rad = gce.Line(ac_attach, b_rad, name="L_rad_droop", x=0.05, rate=500.0)
    grid.add_line(l_rad)

    cg = gce.ContingencyGroup("Trip_L_rad_droop")
    grid.add_contingency_group(cg)
    grid.add_contingency(
        gce.Contingency(device=l_rad, prop=ContingencyOperationTypes.Active, value=0, group=cg)
    )

    drv = _run_linear_contingency(grid)
    ic_rad = len(drv.linear_multiple_contingencies.multi_contingencies) - 1
    mc = drv.linear_multiple_contingencies.multi_contingencies[ic_rad]
    assert mc.causes_islanding is True
    assert mc.needs_dc_pf_fallback is False

    l_rad.active = False
    nc_post = gce.compile_numerical_circuit_at(grid)
    pf_post = multi_island_pf_nc(
        nc=nc_post, options=gce.PowerFlowOptions(solver_type=SolverType.Linear)
    )
    np.testing.assert_allclose(drv.results.Sf[ic_rad, :].real, pf_post.Sf.real, atol=1e-5)


def test_linear_analysis_ts_clustering_time_indices_and_hvdc_vsc_states():
    """
    With non-zero-based / clustered time_indices=[2, 3], LinearAnalysisTs must compile
    the true circuit snapshots at t=2 and t=3 (not t=0!) and detect varying HVDC active_prof.
    """
    grid = gce.MultiCircuit()
    grid.time_profile = pd.date_range("2025-01-01", periods=4, freq="h")

    b0 = gce.Bus("B0", Vnom=220.0, is_slack=True)
    b1 = gce.Bus("B1", Vnom=220.0)
    b2 = gce.Bus("B2", Vnom=220.0)
    for b in (b0, b1, b2):
        grid.add_bus(b)

    grid.add_generator(b0, gce.Generator("G0", P=60.0))
    grid.add_load(b2, gce.Load("Ld2", P=60.0))

    l01 = gce.Line(b0, b1, name="L01", x=0.1, rate=200.0)
    l12 = gce.Line(b1, b2, name="L12", x=0.1, rate=200.0)
    l02 = gce.Line(b0, b2, name="L02", x=0.1, rate=200.0)
    # t=0,1: meshed (L02=1); t=2: L02=0 (radial); t=3: L02=1
    l02.active_prof = np.array([1, 1, 0, 1], dtype=int)
    for br in (l01, l12, l02):
        grid.add_line(br)

    hvdc = gce.HvdcLine(b0, b2, name="H02", Pset=20.0, rate=100.0)
    # t=0,1,2: H02=1; t=3: H02=0 -> only varies at t=3!
    hvdc.active_prof = np.array([1, 1, 1, 0], dtype=int)
    grid.add_hvdc(hvdc)

    cg = gce.ContingencyGroup("Trip_L12")
    grid.add_contingency_group(cg)
    grid.add_contingency(
        gce.Contingency(device=l12, prop=ContingencyOperationTypes.Active, value=0, group=cg)
    )

    time_indices = np.array([2, 3], dtype=int)
    lin_ts = gce.LinearAnalysisTs(grid=grid, time_indices=time_indices)
    assert len(lin_ts.groups) == 2

    # At t=2, L02 is inactive -> L01 and L12 are bridges!
    lin_t2 = lin_ts.get_linear_analysis_at(2)
    assert lin_t2.is_bridge.tolist() == [True, True, False]

    # At t=3, L02 is active (no bridges) and H02 is inactive (still detected as separate group)
    lin_t3 = lin_ts.get_linear_analysis_at(3)
    assert lin_t3.is_bridge.tolist() == [False, False, False]

    # Also verify pure HVDC active_prof change (no AC branch change) splits LinearAnalysisTs states
    l02.active_prof = np.array([1, 1, 1, 1], dtype=int)
    lin_ts_hvdc_only = gce.LinearAnalysisTs(
        grid=grid, time_indices=time_indices, compute_multi_contingencies=False
    )
    assert len(lin_ts_hvdc_only.groups) == 2
    l02.active_prof = np.array([1, 1, 0, 1], dtype=int)

    # Full ContingencyAnalysisTimeSeriesDriver on clustered time_indices=[2, 3]
    opts = gce.ContingencyAnalysisOptions(
        contingency_method=ContingencyMethod.Linear,
        pf_options=gce.PowerFlowOptions(solver_type=SolverType.Linear),
    )
    ca_ts = gce.ContingencyAnalysisTimeSeriesDriver(grid=grid, options=opts, time_indices=time_indices)
    ca_ts.run()

    # At t=2: base L01=40 MW (60 - 20 HVDC), L02=0 MW
    # At t=3: base H02=0 MW -> 60 MW splits 2:1 -> L01=20 MW, L02=40 MW; after L12 trip -> L02=60 MW
    assert np.isclose(ca_ts.results.Sf_base[0, 0], 40.0, atol=1e-5)
    assert np.isclose(ca_ts.results.Sf_base[1, 0], 20.0, atol=1e-5)
    assert np.isclose(ca_ts.results.max_flows[1, 2], 60.0, atol=1e-5)
