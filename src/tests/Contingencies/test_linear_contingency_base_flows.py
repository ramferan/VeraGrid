# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
import os
import numpy as np
import VeraGridEngine.api as gce


def _ensure_single_branch_contingency(grid: gce.MultiCircuit) -> None:
    """
    Ensure the grid has at least one contingency group so ContingencyAnalysisDriver runs.

    :param grid: MultiCircuit instance to inspect/update in place.
    """
    if len(grid.get_contingency_groups()) == 0:
        br = grid.get_branches(add_hvdc=False, add_vsc=False, add_switch=False)[0]
        group = gce.ContingencyGroup(name=f"Outage {br.name}")
        grid.add_contingency_group(group)
        grid.add_contingency(gce.Contingency(device=br, name=br.name, group=group))


def test_linear_contingency_base_flow_ignores_inactive_hvdc() -> None:
    """
    Inactive HVDC lines with non-zero Pset must not inject spurious power
    into the linear contingency base flows.
    """
    fname = os.path.join("data", "grids", "NTC_8_bus_2pmode3_dc_bottleneck.veragrid")
    grid = gce.open_file(fname)
    _ensure_single_branch_contingency(grid)

    opts = gce.ContingencyAnalysisOptions(
        pf_options=gce.PowerFlowOptions(solver_type=gce.SolverType.Linear),
        lin_options=gce.LinearAnalysisOptions(),
        contingency_method=gce.ContingencyMethod.Linear,
        contingency_groups=grid.get_contingency_groups()[:1],
    )
    drv = gce.ContingencyAnalysisDriver(grid=grid, options=opts)
    drv.run()

    assert np.allclose(drv.results.Sf_base.real, 0.0, atol=1e-6)


def test_linear_contingency_base_flow_matches_linear_analysis_with_active_hvdc_and_zip() -> None:
    """
    With active HVDC and ZIP loads, linear contingency base flows (SolverType.Linear)
    must match LinearAnalysisDriver.results.Sf.
    """
    fname = os.path.join("data", "grids", "IEEE14 - ntc areas_voltages_hvdc_shifter_l10free.gridcal")
    grid = gce.open_file(fname)
    grid.hvdc_lines[0].Pset = 50.0
    grid.hvdc_lines[0].active = True
    grid.loads[0].Ir = 5.0
    grid.loads[0].G = 5.0
    _ensure_single_branch_contingency(grid)

    lin_drv = gce.LinearAnalysisDriver(grid=grid, options=gce.LinearAnalysisOptions())
    lin_drv.run()

    con_opts = gce.ContingencyAnalysisOptions(
        pf_options=gce.PowerFlowOptions(solver_type=gce.SolverType.Linear),
        lin_options=gce.LinearAnalysisOptions(),
        contingency_method=gce.ContingencyMethod.Linear,
        contingency_groups=grid.get_contingency_groups()[:1],
    )
    con_drv = gce.ContingencyAnalysisDriver(grid=grid, options=con_opts)
    con_drv.run()

    assert np.allclose(con_drv.results.Sf_base.real, lin_drv.results.Sf.real, atol=1e-6)


def test_linear_contingency_base_flow_matches_linear_pf_with_vsc() -> None:
    """
    With VSC devices, linear contingency base flows (SolverType.Linear) must
    include converter power transfers and match PowerFlowDriver(SolverType.Linear).
    """
    fname = os.path.join("data", "grids", "test_ieee_14_VSC.veragrid")
    grid = gce.open_file(fname)
    _ensure_single_branch_contingency(grid)

    pf_drv = gce.PowerFlowDriver(
        grid=grid,
        options=gce.PowerFlowOptions(solver_type=gce.SolverType.Linear),
    )
    pf_drv.run()

    con_opts = gce.ContingencyAnalysisOptions(
        pf_options=gce.PowerFlowOptions(solver_type=gce.SolverType.Linear),
        lin_options=gce.LinearAnalysisOptions(),
        contingency_method=gce.ContingencyMethod.Linear,
        contingency_groups=grid.get_contingency_groups()[:1],
    )
    con_drv = gce.ContingencyAnalysisDriver(grid=grid, options=con_opts)
    con_drv.run()

    assert np.allclose(con_drv.results.Sf_base.real, pf_drv.results.Sf.real, atol=1e-6)
