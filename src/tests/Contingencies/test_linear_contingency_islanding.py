# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
import numpy as np
import VeraGridEngine.api as gce
from VeraGridEngine.enumerations import ContingencyMethod, ContingencyOperationTypes, SolverType


def _run_linear_contingency(grid: gce.MultiCircuit, distributed_slack: bool = False):
    pf_opts = gce.PowerFlowOptions(
        solver_type=SolverType.Linear,
        distributed_slack=distributed_slack,
    )
    opts = gce.ContingencyAnalysisOptions(
        contingency_method=ContingencyMethod.Linear,
        pf_options=pf_opts,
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
    assert drv.linear_multiple_contingencies.multi_contingencies[0].causes_islanding is True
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
    assert drv.linear_multiple_contingencies.multi_contingencies[0].causes_islanding is True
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

    assert drv.linear_multiple_contingencies.multi_contingencies[0].causes_islanding is True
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
    assert drv.linear_multiple_contingencies.multi_contingencies[0].causes_islanding is False
    # Base: B0->B1=30, B1->B2=0, B0->B2=30 -> tripping L12 leaves [30, 0, 30]
    np.testing.assert_allclose(drv.results.Sf[0, :].real, [30.0, 0.0, 30.0], atol=1e-6)
