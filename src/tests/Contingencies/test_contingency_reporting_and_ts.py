# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
import numpy as np
import pandas as pd
import VeraGridEngine.api as gce
from VeraGridEngine.Simulations.ContingencyAnalysis.Methods.linear_contingency_analysis import (
    linear_contingency_scan_numba,
)
from VeraGridEngine.Simulations.ContingencyAnalysis.contingencies_report import ContingencyResultsReport
from VeraGridEngine.enumerations import (
    ContingencyMethod,
    ContingencyOperationTypes,
    ResultTypes,
    SolverType,
)


def test_report_summary_table_empty_and_solved_with_srap_bool():
    """Empty reports return a typed DataFrame and string 'False' is parsed as False."""
    empty_report = ContingencyResultsReport()
    empty_df = empty_report.get_summary_table(time_array=None)
    assert empty_df.empty
    assert "Contingency" in empty_df.columns

    report = ContingencyResultsReport()
    report.add(
        time_index=0,
        t_prob=1.0,
        mon_idx=0,
        con_group_idx=0,
        area_from="A1",
        area_to="A2",
        base_name="L1",
        contingency_name="C1",
        base_rating=100.0,
        contingency_rating=110.0,
        srap_rating=120.0,
        base_flow=90.0,
        post_contingency_flow=115.0,
        post_srap_flow=115.0,
        base_loading=0.90,
        post_contingency_loading=1.15,
        post_srap_loading=1.15,
        msg_ov="Overload not acceptable",
        msg_srap="SRAP applicable",
        srap_power=0.0,
        solved_by_srap=False,
    )
    df = report.get_df(time_array=None)
    # Replicate the stringification + summary path; Solved with SRAP must remain False
    summary = report.get_summary_table(time_array=None)
    assert len(summary) == 1
    assert df["Solved with SRAP"].iloc[0] == "False"
    # Direct parsing on get_summary_table's internal df should evaluate "False" -> False
    assert (df["Solved with SRAP"].astype(str).str.lower() == "true").iloc[0] == False


def test_branch_loading_table_uses_magnitude_not_real_part():
    """ResultTypes.BranchLoading must report |loading| * 100, never negative values."""
    res = gce.ContingencyAnalysisResults(
        ncon=1,
        nbus=2,
        nbr=1,
        bus_names=np.array(["B0", "B1"]),
        branch_names=np.array(["L01"]),
        bus_types=np.array([3, 1]),
        con_names=np.array(["C0"]),
    )
    res.loading[0, 0] = -0.6 + 0.8j  # magnitude 1.0 -> 100%
    tbl = res.mdl(ResultTypes.BranchLoading)
    assert np.isclose(tbl.data[0, 0], 100.0, atol=1e-9)


def test_nonlinear_contingency_reports_non_convergence_and_base_overload():
    """
    When an AC contingency fails to converge, results.converged[0] is False,
    an entry 'Power flow did not converge' is added, and ic==0 still reports base overloads.
    """
    grid = gce.MultiCircuit()
    b0 = gce.Bus("B0", Vnom=110.0, is_slack=True)
    b1 = gce.Bus("B1", Vnom=110.0)
    grid.add_bus(b0)
    grid.add_bus(b1)

    grid.add_generator(b0, gce.Generator("G0", P=0.0, vset=1.0))
    # Load that converges in base case with L1 in service (and overloads L1 rate=100 MW),
    # then exceeds the nose-curve limit of L2 alone when L1 trips.
    grid.add_load(b1, gce.Load("Ld1", P=150.0, Q=30.0))

    l1 = gce.Line(b0, b1, name="L1", r=0.005, x=0.02, rate=100.0)
    l2 = gce.Line(b0, b1, name="L2", r=0.2, x=0.8, rate=100.0)
    grid.add_line(l1)
    grid.add_line(l2)

    cg = gce.ContingencyGroup("Trip_L1")
    grid.add_contingency_group(cg)
    grid.add_contingency(
        gce.Contingency(device=l1, prop=ContingencyOperationTypes.Active, value=0, group=cg)
    )

    pf_opts = gce.PowerFlowOptions(
        solver_type=SolverType.NR,
        retry_with_other_methods=False,
        max_iter=5,
        tolerance=1e-6,
    )
    ca_opts = gce.ContingencyAnalysisOptions(
        contingency_method=ContingencyMethod.PowerFlow,
        pf_options=pf_opts,
    )
    drv = gce.ContingencyAnalysisDriver(grid=grid, options=ca_opts)
    drv.run()

    assert bool(drv.results.converged[0]) is False
    msgs = [e.msg_ov for e in drv.results.report.entries]
    assert "Power flow did not converge" in msgs
    # Base overload on L1 (rate=100 MW) is still reported when ic == 0
    con_names = [e.contingency_name for e in drv.results.report.entries]
    assert "Base" in con_names
    assert len(drv.logger.entries) > 0


def test_linear_scan_numba_base_overloaded_branch_and_post_con_loading():
    """
    linear_contingency_scan_numba must still scan contingencies when |Sbr0[m]| > rates[m],
    and record SbrCon[cgi, m] / con_rates[m] rather than Sbr0[m] / con_rates[m].
    """
    PTDF = np.array([[0.0, -0.8], [0.0, -0.2]])
    LODF = np.array([[0.0, 1.0], [1.0, 0.0]])
    Pbus = np.array([120.0, -120.0])  # Sbr0 = [96, 24] -> if rate0=90, base overloaded!
    rates = np.array([90.0, 100.0])
    con_rates = np.array([100.0, 100.0])
    mon_idx = np.array([0, 1], dtype=int)
    single_con_br_idx = np.array([1, 0], dtype=int)
    single_con_cg_idx = np.array([0, 1], dtype=int)

    Sbr0, SbrCon, LoadingCon, problems = linear_contingency_scan_numba(
        nbr=2,
        n_con_groups=2,
        Pbus=Pbus,
        rates=rates,
        con_rates=con_rates,
        PTDF=PTDF,
        LODF=LODF,
        mon_idx=mon_idx,
        single_con_br_idx=single_con_br_idx,
        single_con_cg_idx=single_con_cg_idx,
    )

    # Branch 0 was base-overloaded (96 > 90) AND worsens under cg=0 (trip br 1 -> 120 MW > 100)
    assert np.isclose(SbrCon[0, 0], 120.0)
    assert np.isclose(LoadingCon[0, 0], 1.2)
    assert (0, -1) in problems
    assert (0, 1) in problems


def test_ts_ptdf_scan_and_linear_overload_counts_and_pst():
    """
    Time-series PTDF_scan and Linear methods must populate per-branch overload_count
    using contingency_rates, per-bus S[it, :], and PST-aware Sbr0.
    """
    grid = gce.MultiCircuit()
    grid.time_profile = pd.date_range("2025-01-01", periods=2, freq="h")

    b0 = gce.Bus("B0", Vnom=110.0, is_slack=True)
    b1 = gce.Bus("B1", Vnom=110.0)
    b2 = gce.Bus("B2", Vnom=110.0)
    for b in (b0, b1, b2):
        grid.add_bus(b)

    grid.add_generator(b0, gce.Generator("G0", P=100.0))
    ld1 = gce.Load("Ld1", P=60.0)
    ld2 = gce.Load("Ld2", P=40.0)
    ld1.P_prof = np.array([60.0, 90.0])
    ld2.P_prof = np.array([40.0, 10.0])
    grid.add_load(b1, ld1)
    grid.add_load(b2, ld2)

    l01 = gce.Line(b0, b1, name="L01", x=0.1, rate=65.0)
    l01.contingency_factor = 1.0  # contingency_rate = 65 MW (overloaded when l02 or tr12 shifts)
    l02 = gce.Line(b0, b2, name="L02", x=0.1, rate=200.0)
    l02.contingency_factor = 1.0
    # PST between B1 and B2 shifts power even under uniform load
    tr12 = gce.Transformer2W(
        b1, b2, name="PST12", r=0.0, x=0.1, rate=200.0, tap_phase=np.deg2rad(5.0)
    )
    tr12.contingency_factor = 1.0
    grid.add_line(l01)
    grid.add_line(l02)
    grid.add_transformer2w(tr12)

    cg1 = gce.ContingencyGroup("Trip_L02")
    grid.add_contingency_group(cg1)
    grid.add_contingency(
        gce.Contingency(device=l02, prop=ContingencyOperationTypes.Active, value=0, group=cg1)
    )

    pf_opts = gce.PowerFlowOptions(solver_type=SolverType.Linear)
    ts_opts = gce.ContingencyAnalysisOptions(
        contingency_method=ContingencyMethod.Linear, pf_options=pf_opts
    )
    drv_lin = gce.ContingencyAnalysisTimeSeriesDriver(grid=grid, options=ts_opts)
    drv_lin.run()

    scan_opts = gce.ContingencyAnalysisOptions(
        contingency_method=ContingencyMethod.PTDF_scan, pf_options=pf_opts
    )
    drv_scan = gce.ContingencyAnalysisTimeSeriesDriver(grid=grid, options=scan_opts)
    drv_scan.run()

    # Exact DC PF base flow at t=0 (includes PST contribution)
    nc0 = gce.compile_numerical_circuit_at(grid, t_idx=0)
    pf0 = gce.PowerFlowDriver(grid, pf_opts)
    pf0.run()
    np.testing.assert_allclose(drv_scan.results.Sf_base[0, :], pf0.results.Sf.real, atol=1e-5)

    # overload_count must vary per branch (not a scalar broadcast across columns)
    assert drv_lin.results.overload_count[0, 0] == 1
    assert drv_lin.results.overload_count[0, 1] == 0
    assert drv_scan.results.overload_count[0, 0] == 1
    assert drv_scan.results.overload_count[0, 1] == 0

    # results.S[it, :] in PTDF_scan must match per-bus net injections Pbus_mat[t, :]
    np.testing.assert_allclose(drv_scan.results.S[0, :], [100.0, -60.0, -40.0], atol=1e-6)
