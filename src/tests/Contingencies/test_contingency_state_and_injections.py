# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
import numpy as np
import VeraGridEngine.api as gce


def _build_3bus_mesh_with_two_gens_on_b2() -> tuple[gce.MultiCircuit, gce.Generator, gce.Generator, gce.Load]:
    """Build a 3-bus meshed grid with two generators on bus B2 and a load on B3."""
    grid = gce.MultiCircuit()
    b1 = gce.Bus("B1", is_slack=True)
    b2 = gce.Bus("B2")
    b3 = gce.Bus("B3")
    grid.add_bus(b1)
    grid.add_bus(b2)
    grid.add_bus(b3)

    grid.add_line(gce.Line(b1, b2, "L12", x=0.1, rate=200.0))
    grid.add_line(gce.Line(b2, b3, "L23", x=0.1, rate=200.0))
    grid.add_line(gce.Line(b1, b3, "L13", x=0.1, rate=200.0))

    g1 = gce.Generator("G1", P=40.0)
    g2a = gce.Generator("G2a", P=30.0)
    g2b = gce.Generator("G2b", P=20.0)
    ld3 = gce.Load("LD3", P=90.0)
    grid.add_generator(b1, g1)
    grid.add_generator(b2, g2a)
    grid.add_generator(b2, g2b)
    grid.add_load(b3, ld3)
    return grid, g2a, g2b, ld3


def test_linear_contingency_generator_active_zero_matches_dc_pf() -> None:
    """Total generator outage (Active=0) in ContingencyMethod.Linear must match PowerFlow(Linear)."""
    grid, g2a, _, _ = _build_3bus_mesh_with_two_gens_on_b2()
    cg = gce.ContingencyGroup("Outage G2a")
    grid.add_contingency_group(cg)
    grid.add_contingency(
        gce.Contingency(
            device=g2a,
            name="G2a out",
            prop=gce.ContingencyOperationTypes.Active,
            value=0.0,
            group=cg,
        )
    )

    pf_opt = gce.PowerFlowOptions(solver_type=gce.SolverType.Linear)
    drv_lin = gce.ContingencyAnalysisDriver(
        grid, gce.ContingencyAnalysisOptions(pf_options=pf_opt, contingency_method=gce.ContingencyMethod.Linear)
    )
    drv_lin.run()

    drv_pf = gce.ContingencyAnalysisDriver(
        grid, gce.ContingencyAnalysisOptions(pf_options=pf_opt, contingency_method=gce.ContingencyMethod.PowerFlow)
    )
    drv_pf.run()

    assert np.allclose(drv_lin.results.Sf[0].real, drv_pf.results.Sf[0].real, atol=1e-6)


def test_linear_contingency_load_active_zero_and_percentage_match_dc_pf() -> None:
    """Load Active=0 and PowerPercentage=50% outages in Linear must have the right sign and match DC-PF."""
    grid, _, _, ld3 = _build_3bus_mesh_with_two_gens_on_b2()

    cg_off = gce.ContingencyGroup("Load off")
    grid.add_contingency_group(cg_off)
    grid.add_contingency(
        gce.Contingency(
            device=ld3,
            name="LD3 off",
            prop=gce.ContingencyOperationTypes.Active,
            value=0.0,
            group=cg_off,
        )
    )

    cg_half = gce.ContingencyGroup("Load 50%")
    grid.add_contingency_group(cg_half)
    grid.add_contingency(
        gce.Contingency(
            device=ld3,
            name="LD3 50%",
            prop=gce.ContingencyOperationTypes.PowerPercentage,
            value=50.0,
            group=cg_half,
        )
    )

    pf_opt = gce.PowerFlowOptions(solver_type=gce.SolverType.Linear)
    drv_lin = gce.ContingencyAnalysisDriver(
        grid, gce.ContingencyAnalysisOptions(pf_options=pf_opt, contingency_method=gce.ContingencyMethod.Linear)
    )
    drv_lin.run()

    drv_pf = gce.ContingencyAnalysisDriver(
        grid, gce.ContingencyAnalysisOptions(pf_options=pf_opt, contingency_method=gce.ContingencyMethod.PowerFlow)
    )
    drv_pf.run()

    assert np.allclose(drv_lin.results.Sf[0].real, drv_pf.results.Sf[0].real, atol=1e-6)
    assert np.allclose(drv_lin.results.Sf[1].real, drv_pf.results.Sf[1].real, atol=1e-6)


def test_linear_contingency_two_generators_same_bus_no_double_counting() -> None:
    """Two generators on the same bus tripping together must not double-count bus injection deltas."""
    grid, g2a, g2b, _ = _build_3bus_mesh_with_two_gens_on_b2()
    cg = gce.ContingencyGroup("Outage G2a + G2b")
    grid.add_contingency_group(cg)
    grid.add_contingency(
        gce.Contingency(device=g2a, name="G2a out", prop=gce.ContingencyOperationTypes.Active, value=0.0, group=cg)
    )
    grid.add_contingency(
        gce.Contingency(device=g2b, name="G2b out", prop=gce.ContingencyOperationTypes.Active, value=0.0, group=cg)
    )

    pf_opt = gce.PowerFlowOptions(solver_type=gce.SolverType.Linear)
    drv_lin = gce.ContingencyAnalysisDriver(
        grid, gce.ContingencyAnalysisOptions(pf_options=pf_opt, contingency_method=gce.ContingencyMethod.Linear)
    )
    drv_lin.run()

    drv_pf = gce.ContingencyAnalysisDriver(
        grid, gce.ContingencyAnalysisOptions(pf_options=pf_opt, contingency_method=gce.ContingencyMethod.PowerFlow)
    )
    drv_pf.run()

    assert np.allclose(drv_lin.results.Sf[0].real, drv_pf.results.Sf[0].real, atol=1e-6)


def test_repeated_power_percentage_and_zero_percentage_revert_cleanly() -> None:
    """Repeated PowerPercentage=50% and PowerPercentage=0% must not mutate or NaN-corrupt later groups."""
    grid, g2a, _, _ = _build_3bus_mesh_with_two_gens_on_b2()

    cg0 = gce.ContingencyGroup("G2a 0%")
    cg1 = gce.ContingencyGroup("G2a 50% #1")
    cg2 = gce.ContingencyGroup("G2a 50% #2")
    for cg in (cg0, cg1, cg2):
        grid.add_contingency_group(cg)

    grid.add_contingency(
        gce.Contingency(device=g2a, name="G2a 0%", prop=gce.ContingencyOperationTypes.PowerPercentage, value=0.0, group=cg0)
    )
    grid.add_contingency(
        gce.Contingency(device=g2a, name="G2a 50% 1", prop=gce.ContingencyOperationTypes.PowerPercentage, value=50.0, group=cg1)
    )
    grid.add_contingency(
        gce.Contingency(device=g2a, name="G2a 50% 2", prop=gce.ContingencyOperationTypes.PowerPercentage, value=50.0, group=cg2)
    )

    pf_opt = gce.PowerFlowOptions(solver_type=gce.SolverType.Linear)
    for method in (gce.ContingencyMethod.Linear, gce.ContingencyMethod.PowerFlow):
        drv = gce.ContingencyAnalysisDriver(
            grid, gce.ContingencyAnalysisOptions(pf_options=pf_opt, contingency_method=method)
        )
        drv.run()

        assert np.all(np.isfinite(drv.results.Sf.real))
        assert np.allclose(drv.results.Sf[1].real, drv.results.Sf[2].real, atol=1e-6)


def test_already_inactive_branch_remains_inactive_after_contingency_revert() -> None:
    """A branch already inactive in the base case must stay inactive after its contingency reverts."""
    grid = gce.MultiCircuit()
    b1 = gce.Bus("B1", is_slack=True)
    b2 = gce.Bus("B2")
    grid.add_bus(b1)
    grid.add_bus(b2)

    l1 = gce.Line(b1, b2, "L1", x=0.1, rate=200.0, active=True)
    l2 = gce.Line(b1, b2, "L2_maint", x=0.1, rate=200.0, active=False)
    l3 = gce.Line(b1, b2, "L3", x=0.1, rate=200.0, active=True)
    grid.add_line(l1)
    grid.add_line(l2)
    grid.add_line(l3)
    grid.add_generator(b1, gce.Generator("G1", P=100.0))
    grid.add_load(b2, gce.Load("LD2", P=100.0))

    cg1 = gce.ContingencyGroup("L2 already out")
    cg2 = gce.ContingencyGroup("L3 out")
    grid.add_contingency_group(cg1)
    grid.add_contingency_group(cg2)
    grid.add_contingency(gce.Contingency(device=l2, name="L2", prop=gce.ContingencyOperationTypes.Active, value=0.0, group=cg1))
    grid.add_contingency(gce.Contingency(device=l3, name="L3", prop=gce.ContingencyOperationTypes.Active, value=0.0, group=cg2))

    drv = gce.ContingencyAnalysisDriver(
        grid,
        gce.ContingencyAnalysisOptions(
            pf_options=gce.PowerFlowOptions(solver_type=gce.SolverType.Linear),
            contingency_method=gce.ContingencyMethod.PowerFlow,
        ),
    )
    drv.run()

    assert np.allclose(drv.results.Sf_base.real, [50.0, 0.0, 50.0], atol=1e-6)
    assert np.allclose(drv.results.Sf[0].real, [50.0, 0.0, 50.0], atol=1e-6)
    assert np.allclose(drv.results.Sf[1].real, [100.0, 0.0, 0.0], atol=1e-6)
