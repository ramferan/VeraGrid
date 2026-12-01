# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
import os
import numpy as np
import VeraGridEngine.api as gce
from VeraGridEngine.enumerations import ConverterControlType


def test_linear_contingency_hvdc_full_and_partial_outage_matches_dc_pf() -> None:
    """HVDC Active=0 matches DC-PF, and PowerPercentage=50% spills excess above surviving capacity."""
    grid = gce.MultiCircuit()
    b1 = gce.Bus("B1", is_slack=True)
    b2 = gce.Bus("B2")
    b3 = gce.Bus("B3")
    grid.add_bus(b1)
    grid.add_bus(b2)
    grid.add_bus(b3)

    grid.add_line(gce.Line(b1, b2, "L12", x=0.1, rate=300.0))
    grid.add_line(gce.Line(b2, b3, "L23", x=0.1, rate=300.0))
    grid.add_line(gce.Line(b1, b3, "L13", x=0.1, rate=300.0))
    hvdc = gce.HvdcLine(b1, b3, "HVDC13", Pset=80.0, rate=100.0, control_mode=gce.HvdcControlType.type_1_Pset)
    grid.add_hvdc(hvdc)
    grid.add_generator(b1, gce.Generator("G1", P=120.0))
    grid.add_load(b3, gce.Load("LD3", P=120.0))

    cg_full = gce.ContingencyGroup("HVDC out")
    cg_half = gce.ContingencyGroup("HVDC 50% capacity loss")
    grid.add_contingency_group(cg_full)
    grid.add_contingency_group(cg_half)
    grid.add_contingency(
        gce.Contingency(device=hvdc, name="HVDC out", prop=gce.ContingencyOperationTypes.Active, value=0.0, group=cg_full)
    )
    grid.add_contingency(
        gce.Contingency(
            device=hvdc, name="HVDC 50%", prop=gce.ContingencyOperationTypes.PowerPercentage, value=50.0, group=cg_half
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

    # Full outage matches PowerFlow(Linear) directly
    assert np.allclose(drv_lin.results.Sf[0].real, drv_pf.results.Sf[0].real, atol=1e-6)

    # 50% capacity loss on rate=100 MW leaves R_surv=50 MW; 80 MW flow spills 30 MW -> 70 MW on AC network
    hvdc.Pset = 50.0
    pf_50 = gce.PowerFlowDriver(grid, pf_opt)
    pf_50.run()
    assert np.allclose(drv_lin.results.Sf[1].real, pf_50.results.Sf.real, atol=1e-6)


def test_linear_contingency_vsc_2terminal_outage_matches_dc_pf() -> None:
    """Outage of a converter in a 2-terminal VSC corridor in Linear must balance both AC ends."""
    grid = gce.MultiCircuit()
    ac1 = gce.Bus("AC1", Vnom=100.0, is_slack=True)
    ac2 = gce.Bus("AC2", Vnom=100.0)
    ac3 = gce.Bus("AC3", Vnom=100.0)
    dc1 = gce.Bus("DC1", Vnom=100.0, is_dc=True)
    dc2 = gce.Bus("DC2", Vnom=100.0, is_dc=True)
    for b in (ac1, ac2, ac3, dc1, dc2):
        grid.add_bus(b)

    grid.add_line(gce.Line(ac1, ac2, "L12", x=0.1, rate=300.0))
    grid.add_line(gce.Line(ac2, ac3, "L23", x=0.1, rate=300.0))
    grid.add_line(gce.Line(ac1, ac3, "L13", x=0.1, rate=300.0))
    grid.add_dc_line(gce.DcLine(dc1, dc2, "DC12", r=0.01, rate=200.0))

    vsc1 = gce.VSC(
        bus_from=dc1,
        bus_to=ac1,
        name="VSC1",
        rate=100.0,
        control1=ConverterControlType.Vm_dc,
        control1_val=1.0,
        control2=ConverterControlType.Qac,
        control2_val=0.0,
    )
    vsc2 = gce.VSC(
        bus_from=dc2,
        bus_to=ac3,
        name="VSC2",
        rate=100.0,
        control1=ConverterControlType.Pac,
        control1_val=80.0,
        control2=ConverterControlType.Qac,
        control2_val=0.0,
    )
    grid.add_vsc(vsc1)
    grid.add_vsc(vsc2)

    grid.add_generator(ac1, gce.Generator("G1", P=120.0))
    grid.add_load(ac3, gce.Load("LD3", P=120.0))

    cg_vsc2 = gce.ContingencyGroup("VSC2 out")
    cg_vsc2_half = gce.ContingencyGroup("VSC2 50% capacity loss")
    grid.add_contingency_group(cg_vsc2)
    grid.add_contingency_group(cg_vsc2_half)
    grid.add_contingency(
        gce.Contingency(device=vsc2, name="VSC2 out", prop=gce.ContingencyOperationTypes.Active, value=0.0, group=cg_vsc2)
    )
    grid.add_contingency(
        gce.Contingency(
            device=vsc2, name="VSC2 50%", prop=gce.ContingencyOperationTypes.PowerPercentage, value=50.0, group=cg_vsc2_half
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

    is_ac = np.array([not isinstance(br, gce.DcLine) for br in grid.get_branches(add_hvdc=False, add_vsc=False, add_switch=True)])
    assert np.allclose(drv_lin.results.Sf[0, is_ac].real, drv_pf.results.Sf[0, is_ac].real, atol=1e-4)

    # 50% capacity loss on rate=100 MW leaves R_surv=50 MW; 80 MW transfer spills 30 MW -> 50 MW on VSC
    vsc2.control1_val = 50.0
    pf_50 = gce.PowerFlowDriver(grid, pf_opt)
    pf_50.run()
    assert np.allclose(drv_lin.results.Sf[1, is_ac].real, pf_50.results.Sf[is_ac].real, atol=1e-4)


def test_linear_contingency_pmode3_droop_and_dc_cable_outage() -> None:
    """P-mode 3 droop response and DC cable outage in Linear must work when nc is wired through."""
    fname = os.path.join("data", "grids", "NTC_8_bus_2pmode3_dc_bottleneck.veragrid")
    grid = gce.open_file(fname)
    # Give the grid an actual power transfer so base flows and droop responses are non-zero
    grid.generators[0].P = 100.0
    grid.loads[0].P = 100.0

    pf_opt = gce.PowerFlowOptions(solver_type=gce.SolverType.Linear)
    drv_lin = gce.ContingencyAnalysisDriver(
        grid, gce.ContingencyAnalysisOptions(pf_options=pf_opt, contingency_method=gce.ContingencyMethod.Linear)
    )
    drv_lin.run()

    drv_pf = gce.ContingencyAnalysisDriver(
        grid, gce.ContingencyAnalysisOptions(pf_options=pf_opt, contingency_method=gce.ContingencyMethod.PowerFlow)
    )
    drv_pf.run()

    is_ac = np.array([not isinstance(br, gce.DcLine) for br in grid.get_branches(add_hvdc=False, add_vsc=False, add_switch=True)])
    # Compare AC branch flows across all contingency groups (AC lines and DC cables)
    assert np.allclose(drv_lin.results.Sf[:, is_ac].real, drv_pf.results.Sf[:, is_ac].real, atol=1.0)
