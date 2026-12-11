# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
import numpy as np
import VeraGridEngine.api as gce
from VeraGridEngine.Compilers.circuit_to_data import compile_numerical_circuit_at
from VeraGridEngine.Simulations.ContingencyAnalysis.contingencies_report import (
    _compute_psdf_matrix,
    _get_controllable_psts,
)
from VeraGridEngine.Simulations.LinearFactors.linear_analysis import LinearAnalysis, LinearMultiContingencies
from VeraGridEngine.enumerations import (
    ContingencyMethod,
    ContingencyOperationTypes,
    EngineType,
    SolverType,
    TapPhaseControl,
)


def _build_parallel_pst_grid(
    *,
    pst_max_deg: float = 20.0,
    rate_l1: float = 120.0,
    rate_pst: float = 300.0,
    srap_rate_pst: float | None = None,
    with_third_corridor: bool = False,
    rate_l3: float = 200.0,
    b2_srap: bool = False,
):
    """Build a 2-bus/3-bus parallel grid with a controllable PST for deterministic N-1 tests."""
    grid = gce.MultiCircuit()
    b0 = gce.Bus("B0", Vnom=110.0, is_slack=True)
    b1 = gce.Bus("B1", Vnom=110.0)
    grid.add_bus(b0)
    grid.add_bus(b1)

    grid.add_generator(b0, gce.Generator("G0", P=0.0, srap_enabled=False))
    grid.add_generator(b1, gce.Generator("G1", P=150.0, srap_enabled=True))

    l1 = gce.Line(b0, b1, name="L_1", r=0.0, x=0.05, rate=rate_l1, contingency_factor=1.0, protection_rating_factor=2.0)
    l2 = gce.Line(b0, b1, name="L_2_trip", r=0.0, x=0.05, rate=300.0, contingency_factor=1.0, protection_rating_factor=2.0)
    grid.add_line(l1)
    grid.add_line(l2)

    pst = gce.Transformer2W(
        bus_from=b0,
        bus_to=b1,
        name="PST_01",
        r=0.0,
        x=0.05,
        rate=rate_pst,
        contingency_factor=1.0,
        protection_rating_factor=(srap_rate_pst / rate_pst) if srap_rate_pst is not None else 2.0,
        tap_phase=0.0,
        tap_phase_min=np.deg2rad(-pst_max_deg),
        tap_phase_max=np.deg2rad(pst_max_deg),
        tap_phase_control_mode=TapPhaseControl.Pt,
    )
    grid.add_transformer2w(pst)

    if with_third_corridor:
        b2 = gce.Bus("B2", Vnom=110.0)
        grid.add_bus(b2)
        grid.add_generator(b2, gce.Generator("G2", P=40.0, srap_enabled=b2_srap))
        grid.add_line(gce.Line(b0, b2, name="L_02", r=0.0, x=0.05, rate=300.0, contingency_factor=1.0))
        grid.add_line(gce.Line(b2, b1, name="L_21_sec", r=0.0, x=0.05, rate=rate_l3, contingency_factor=1.0))

    cg = gce.ContingencyGroup(name="Trip_L2")
    grid.add_contingency_group(cg)
    grid.add_contingency(
        gce.Contingency(device=l2, name="Trip_L2", prop=ContingencyOperationTypes.Active, value=0.0, group=cg)
    )
    return grid, l1, l2, pst


def test_psdf_matches_dc_power_flow_including_self_term() -> None:
    """Post-contingency PSDF from PTDFc matches DC power flow finite differences on all branches including the PST."""
    grid, l1, l2, pst = _build_parallel_pst_grid(pst_max_deg=20.0, rate_l1=60.0)
    nc = compile_numerical_circuit_at(grid)
    lin = LinearAnalysis(nc=nc, distributed_slack=False, correct_values=True, converters_as_setpoint=True)
    lmc = LinearMultiContingencies(grid=grid, contingency_groups_used=grid.contingency_groups)
    lmc.compute(lin=lin, ptdf_threshold=1e-4, lodf_threshold=1e-4, nc=nc)
    mc = lmc.multi_contingencies[0]

    pst_indices, pst_F, pst_T, pst_K, _, _ = _get_controllable_psts(nc, mc)
    rows = np.arange(nc.nbr, dtype=int)
    psdf = _compute_psdf_matrix(rows, pst_indices, pst_F, pst_T, pst_K, mc, lin.PTDF)

    # Compare against DC PF with L_2_trip outaged and tau shifted by +5 deg
    dc_opts = gce.PowerFlowOptions(solver_type=SolverType.Linear)
    l2.active = False
    pf0 = gce.PowerFlowDriver(grid, dc_opts)
    pf0.run()
    dtau = np.deg2rad(5.0)
    pst.tap_phase = dtau
    pf1 = gce.PowerFlowDriver(grid, dc_opts)
    pf1.run()
    l2.active = True
    pst.tap_phase = 0.0

    dp_dc = (pf1.results.Sf.real - pf0.results.Sf.real) / dtau
    assert np.allclose(psdf[:, 0], dp_dc, atol=1e-4)


def test_pst_solves_overload_free_without_srap_and_respects_toggle() -> None:
    """Free PST relieves overload completely with zero SRAP; use_pst_corrective=False disables PST movement."""
    grid, _, _, _ = _build_parallel_pst_grid(pst_max_deg=20.0, rate_l1=60.0, rate_pst=200.0)

    opts_pst = gce.ContingencyAnalysisOptions(
        contingency_method=ContingencyMethod.Linear,
        use_srap=True,
        srap_max_power=500.0,
        srap_simultaneous=True,
        use_pst_corrective=True,
    )
    drv_pst = gce.ContingencyAnalysisDriver(grid=grid, options=opts_pst, engine=EngineType.VeraGrid)
    drv_pst.run()

    e_l1 = [e for e in drv_pst.results.report.entries if e.base_name == "L_1"][0]
    assert e_l1.post_contingency_flow > 60.0
    assert e_l1.solved_by_pst
    assert not e_l1.solved_by_srap
    assert e_l1.msg_ov == "Overload acceptable"
    assert e_l1.pst_power > 10.0
    assert np.isclose(e_l1.srap_power, 0.0, atol=1e-6)
    assert np.isclose(e_l1.post_srap_flow, 60.0, atol=1e-3)
    assert np.allclose(drv_pst.results.srap_used_power, 0.0)

    # Disabling use_pst_corrective falls back to pure SRAP
    opts_nopst = gce.ContingencyAnalysisOptions(
        contingency_method=ContingencyMethod.Linear,
        use_srap=True,
        srap_max_power=500.0,
        srap_simultaneous=True,
        use_pst_corrective=False,
    )
    drv_nopst = gce.ContingencyAnalysisDriver(grid=grid, options=opts_nopst, engine=EngineType.VeraGrid)
    drv_nopst.run()
    e_nopst = [e for e in drv_nopst.results.report.entries if e.base_name == "L_1"][0]
    assert not e_nopst.solved_by_pst
    assert e_nopst.solved_by_srap
    assert np.isclose(e_nopst.pst_power, 0.0)
    assert drv_nopst.results.srap_used_power.sum() > 0.0


def test_pst_saturation_uses_srap_only_for_residual() -> None:
    """When PST hits tap_phase_max before fully relieving L_1, SRAP covers only the remaining overload."""
    # Post-con flow on L_1 = 75 MW, rate = 50 MW -> need 25 MW relief.
    # PST PSDF on L_1 = -1000 MW/rad (-17.45 MW/deg). Max 0.8 deg -> 13.96 MW relief, leaving 11.04 MW for SRAP.
    grid, _, _, _ = _build_parallel_pst_grid(pst_max_deg=0.8, rate_l1=50.0, rate_pst=200.0)

    opts_pst = gce.ContingencyAnalysisOptions(
        contingency_method=ContingencyMethod.Linear,
        use_srap=True,
        srap_max_power=500.0,
        srap_simultaneous=True,
        use_pst_corrective=True,
    )
    drv_pst = gce.ContingencyAnalysisDriver(grid=grid, options=opts_pst, engine=EngineType.VeraGrid)
    drv_pst.run()

    opts_nopst = gce.ContingencyAnalysisOptions(
        contingency_method=ContingencyMethod.Linear,
        use_srap=True,
        srap_max_power=500.0,
        srap_simultaneous=True,
        use_pst_corrective=False,
    )
    drv_nopst = gce.ContingencyAnalysisDriver(grid=grid, options=opts_nopst, engine=EngineType.VeraGrid)
    drv_nopst.run()

    e_pst = [e for e in drv_pst.results.report.entries if e.base_name == "L_1"][0]
    assert e_pst.solved_by_srap
    assert e_pst.msg_ov == "Overload acceptable"
    assert e_pst.pst_power > 10.0
    assert e_pst.srap_power > 5.0
    assert np.isclose(e_pst.post_srap_flow, 50.0, atol=1e-3)
    assert drv_pst.results.srap_used_power.sum() < drv_nopst.results.srap_used_power.sum() - 10.0


def test_pst_respects_secondary_guard_and_cooperates_with_srap() -> None:
    """Secondary guard blocks PST from overloading L_21_sec; joint LP cooperates with SRAP when needed."""
    # With 3rd corridor B0-B2-B1 (x_total=0.10) in parallel with L_1 (x=0.05) and PST (x=0.05):
    # Pushing flow off L_1 via PST increases flow on L_21_sec!
    grid_nosrap, _, _, _ = _build_parallel_pst_grid(
        pst_max_deg=20.0, rate_l1=55.0, rate_pst=200.0, with_third_corridor=True, rate_l3=50.0, b2_srap=False
    )
    # Without SRAP, PST alone cannot overload L_21_sec beyond 50 MW
    drv_only_pst = gce.ContingencyAnalysisDriver(
        grid=grid_nosrap,
        options=gce.ContingencyAnalysisOptions(
            contingency_method=ContingencyMethod.Linear,
            use_srap=False,
            use_pst_corrective=True,
        ),
        engine=EngineType.VeraGrid,
    )
    drv_only_pst.run()
    # L_21_sec must not appear as a newly created overload; L_1 is partially relieved up to L_21_sec's headroom
    sec_entries = [e for e in drv_only_pst.results.report.entries if e.base_name == "L_21_sec"]
    assert len(sec_entries) == 0

    # With SRAP enabled on G1 and G2, joint LP solves L_1 while respecting L_21_sec <= 50 MW
    grid_srap, _, _, _ = _build_parallel_pst_grid(
        pst_max_deg=20.0, rate_l1=55.0, rate_pst=200.0, with_third_corridor=True, rate_l3=50.0, b2_srap=True
    )
    drv_joint = gce.ContingencyAnalysisDriver(
        grid=grid_srap,
        options=gce.ContingencyAnalysisOptions(
            contingency_method=ContingencyMethod.Linear,
            use_srap=True,
            srap_max_power=500.0,
            srap_simultaneous=True,
            use_pst_corrective=True,
        ),
        engine=EngineType.VeraGrid,
    )
    drv_joint.run()
    e_l1 = [e for e in drv_joint.results.report.entries if e.base_name == "L_1"][0]
    assert e_l1.msg_ov == "Overload acceptable"
    assert np.isclose(e_l1.post_srap_flow, 55.0, atol=1e-3)


def test_pst_relieves_ov_status_4_without_srap_leakage_and_updates_summary() -> None:
    """PST relieves an ov_status==4 branch (srap_rate < con_rate) with 0 SRAP and summary reflects post-PST loading."""
    # Make PST itself overloaded (post_con = 75 MW > rate_pst = 60 MW) with srap_rate_pst = 50 MW -> ov_status == 4
    grid, _, _, _ = _build_parallel_pst_grid(
        pst_max_deg=20.0, rate_l1=200.0, rate_pst=60.0, srap_rate_pst=50.0
    )
    drv = gce.ContingencyAnalysisDriver(
        grid=grid,
        options=gce.ContingencyAnalysisOptions(
            contingency_method=ContingencyMethod.Linear,
            use_srap=True,
            srap_max_power=500.0,
            srap_simultaneous=True,
            use_pst_corrective=True,
        ),
        engine=EngineType.VeraGrid,
    )
    drv.run()

    e_pst = [e for e in drv.results.report.entries if e.base_name == "PST_01"][0]
    assert e_pst.msg_srap == "SRAP not applicable"
    assert e_pst.solved_by_pst
    assert not e_pst.solved_by_srap
    assert e_pst.msg_ov == "Overload acceptable"
    assert e_pst.pst_power > 10.0
    assert np.isclose(e_pst.srap_power, 0.0)
    assert np.isclose(e_pst.post_srap_flow, 60.0, atol=1e-3)
    assert np.allclose(drv.results.srap_used_power, 0.0)

    summary = drv.results.report.get_summary_table(time_array=None)
    row = summary[summary["Monitored"] == "PST_01"].iloc[0]
    assert np.isclose(float(row["Overload max (pu)"]), 1.0, atol=1e-3)


def test_outaged_pst_is_excluded_from_corrective_control() -> None:
    """A PST tripped by the contingency must not be used as a corrective control."""
    grid, l1, _, pst = _build_parallel_pst_grid(pst_max_deg=20.0, rate_l1=60.0, rate_pst=200.0)
    cg_pst = gce.ContingencyGroup(name="Trip_PST")
    grid.add_contingency_group(cg_pst)
    grid.add_contingency(
        gce.Contingency(device=pst, name="Trip_PST", prop=ContingencyOperationTypes.Active, value=0.0, group=cg_pst)
    )

    drv = gce.ContingencyAnalysisDriver(
        grid=grid,
        options=gce.ContingencyAnalysisOptions(
            contingency_method=ContingencyMethod.Linear,
            use_srap=False,
            use_pst_corrective=True,
            contingency_groups=[cg_pst],
        ),
        engine=EngineType.VeraGrid,
    )
    drv.run()

    e_l1 = [e for e in drv.results.report.entries if e.base_name == "L_1"][0]
    assert not e_l1.solved_by_pst
    assert np.isclose(e_l1.pst_power, 0.0)
    assert e_l1.msg_ov == "Overload not acceptable"
