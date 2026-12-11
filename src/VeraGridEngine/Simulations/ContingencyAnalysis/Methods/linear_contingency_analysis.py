# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
from __future__ import annotations
from typing import Callable, List
import hashlib
import numpy as np
import numba as nb
from VeraGridEngine.DataStructures.numerical_circuit import NumericalCircuit
from VeraGridEngine.Simulations.PowerFlow.power_flow_options import PowerFlowOptions
from VeraGridEngine.Simulations.PowerFlow.power_flow_worker import multi_island_pf_nc
from VeraGridEngine.Simulations.ContingencyAnalysis.contingency_analysis_results import ContingencyAnalysisResults
from VeraGridEngine.Simulations.ContingencyAnalysis.contingencies_report import compute_base_pst_psdf
from VeraGridEngine.Simulations.LinearFactors.linear_analysis import LinearAnalysis, LinearMultiContingencies
from VeraGridEngine.Simulations.ContingencyAnalysis.contingency_analysis_options import ContingencyAnalysisOptions
from VeraGridEngine.basic_structures import Logger, CxVec, IntVec, StrVec, Mat, Vec
from VeraGridEngine.enumerations import SolverType, TapPhaseControl


def _compute_linear_base_state(nc: NumericalCircuit,
                               options: ContingencyAnalysisOptions,
                               linear_analysis: LinearAnalysis) -> tuple[Vec, Vec | None, Vec | None]:
    """
    Compute the DC base-case branch flows, HVDC flows, and VSC powers (MW)
    consistently with LinearAnalysisDriver / linear power flow.

    :param nc: NumericalCircuit
    :param options: ContingencyAnalysisOptions
    :param linear_analysis: Precomputed LinearAnalysis
    :return: Tuple of (branch_flows_mw, hvdc_flows_mw, vsc_powers_mw)
    """
    if nc.vsc_data.nelm > 0:
        # Solve the linear AC/DC power flow directly so VSC P-mode 3 droop,
        # converter saturation, and DC subgrids are modelled without
        # double-counting droop admittances in linear_analysis.PTDF.
        base_res = multi_island_pf_nc(nc=nc, options=options.pf_options)
        hvdc_flow = base_res.Pf_hvdc.real if nc.nhvdc > 0 else None
        return base_res.Sf.real, hvdc_flow, base_res.Pfp_vsc.real

    # Pure AC (+ optional HVDC) fast path re-using the precomputed PTDF/HvdcDF.
    Sbus: Vec = nc.get_linear_power_injections().real  # MW (includes ZIP at 1.0 p.u.)
    if nc.hvdc_data.nelm > 0:
        _, _, Pf_hvdc, _, _, _ = nc.hvdc_data.get_power(
            Sbase=nc.Sbase,
            theta=np.zeros(nc.nbus)
        )
        P_hvdc: Vec | None = -Pf_hvdc * nc.Sbase
    else:
        P_hvdc = None

    return linear_analysis.get_flows(Sbus=Sbus, P_hvdc=P_hvdc), P_hvdc, None


def _compute_linear_base_flows(nc: NumericalCircuit,
                               options: ContingencyAnalysisOptions,
                               linear_analysis: LinearAnalysis) -> Vec:
    """
    Compute the DC base-case branch active power flows (MW) consistently
    with LinearAnalysisDriver / linear power flow.

    :param nc: NumericalCircuit
    :param options: ContingencyAnalysisOptions
    :param linear_analysis: Precomputed LinearAnalysis
    :return: Branch active power flows (MW)
    """
    flows_n, _, _ = _compute_linear_base_state(
        nc=nc,
        options=options,
        linear_analysis=linear_analysis,
    )
    return flows_n


def _nc_ptdf_state_key(nc: NumericalCircuit, distribute_slack: bool) -> bytes:
    """Hash the compiled NumericalCircuit arrays that determine LinearAnalysis.PTDF."""
    h = hashlib.blake2b(digest_size=16)
    h.update(nc.bus_data.bus_types.tobytes())
    h.update(nc.passive_branch_data.active.tobytes())
    h.update(nc.active_branch_data.tap_module.tobytes())
    if nc.nvsc > 0:
        h.update(nc.vsc_data.active.tobytes())
    if nc.nhvdc > 0:
        h.update(nc.hvdc_data.active.tobytes())
    if distribute_slack:
        h.update(nc.bus_data.installed_power.tobytes())
    return h.digest()


def _compute_post_contingency_ptdf(
        nc: NumericalCircuit,
        options: ContingencyAnalysisOptions,
        c_flow: Vec,
        mon_idx: IntVec,
        default_ptdf: Mat,
        multi_contingency,
        post_con_ptdf_cache: dict | None = None,
):
    """Compute direct post-contingency PTDF when islanding fallback encounters contingency-rate overloads."""
    if np.any(np.abs(c_flow[mon_idx]) > nc.passive_branch_data.contingency_rates[mon_idx]):
        cache_key = (
            _nc_ptdf_state_key(nc, options.lin_options.distribute_slack)
            if post_con_ptdf_cache is not None
            else None
        )
        if cache_key is not None and cache_key in post_con_ptdf_cache:
            return post_con_ptdf_cache[cache_key], None
        ptdf = LinearAnalysis(
            nc=nc,
            distributed_slack=options.lin_options.distribute_slack,
            correct_values=options.lin_options.correct_values,
            converters_as_setpoint=True,
            use_jacobian_ptdf=options.lin_options.use_jacobian_ptdf,
        ).PTDF
        if cache_key is not None:
            post_con_ptdf_cache[cache_key] = ptdf
        return ptdf, None
    return default_ptdf, multi_contingency


def linear_contingency_analysis(nc: NumericalCircuit,
                                options: ContingencyAnalysisOptions,
                                linear_analysis: LinearAnalysis,
                                linear_multiple_contingencies: LinearMultiContingencies,
                                area_names: StrVec | List[str],
                                bus_area_indices: IntVec,
                                F: IntVec,
                                T: IntVec,
                                report_text: Callable[[str], None] | None,
                                report_progress2: Callable[[int, int], None] | None,
                                is_cancel: Callable[[], bool] | None,
                                t: int | None = None,
                                t_prob=1.0,
                                logger: Logger | None = None,
                                report_progress: bool = False,
                                post_con_ptdf_cache: dict | None = None) -> ContingencyAnalysisResults:
    """
    Run N-1 simulation in series with HELM, non-linear solution
    :param nc: NumericalCircuit
    :param options: ContingencyAnalysisOptions
    :param linear_analysis: LinearAnalysis
    :param linear_multiple_contingencies: LinearMultiContingencies
    :param area_names:
    :param bus_area_indices:
    :param F:
    :param T:
    :param report_text:
    :param report_progress2;
    :param is_cancel:
    :param t: time index, if None the snapshot is used
    :param t_prob: probability of te time
    :param logger: logger instance
    :param report_progress
    :return: returns the results
    """

    if report_text is not None:
        report_text('Analyzing outage distribution factors in a non-linear fashion...')

    # declare the results
    results = ContingencyAnalysisResults(
        ncon=len(linear_multiple_contingencies.contingency_groups_used),
        nbr=nc.nbr,
        nbus=nc.nbus,
        branch_names=nc.passive_branch_data.names,
        bus_names=nc.bus_data.names,
        bus_types=nc.bus_data.bus_types,
        con_names=np.array(linear_multiple_contingencies.get_contingency_group_names())
    )

    # run 0
    if options.pf_options.solver_type == SolverType.Linear:
        flows_n, hvdc_flow, vsc_flow = _compute_linear_base_state(
            nc=nc,
            options=options,
            linear_analysis=linear_analysis
        )
        results.Sf_base = flows_n
    else:
        # Run a proper base power flow
        base_res = multi_island_pf_nc(nc=nc, options=options.pf_options)
        flows_n = base_res.Sf.real
        hvdc_flow = base_res.Pf_hvdc.real if nc.nhvdc > 0 else None
        vsc_flow = base_res.Pfp_vsc.real if nc.nvsc > 0 else None
        results.Sf_base = base_res.Sf

    # get the contingency branch indices
    mon_idx = nc.passive_branch_data.get_monitor_enabled_indices()
    Pbus = nc.get_power_injections().real

    loadings_n = flows_n / (nc.passive_branch_data.rates + 1e-9)
    dc_pf_options = PowerFlowOptions(
        solver_type=SolverType.Linear,
        distributed_slack=options.pf_options.distributed_slack,
        ignore_single_node_islands=options.pf_options.ignore_single_node_islands,
    )

    if report_text is not None:
        report_text('Computing loading...')

    has_controllable_pst = options.use_pst_corrective and bool(np.any(
        (nc.active_branch_data.tap_phase_control_mode == TapPhaseControl.Pf.idx())
        | (nc.active_branch_data.tap_phase_control_mode == TapPhaseControl.Pt.idx())
    ))
    base_pst_data = compute_base_pst_psdf(nc=nc, PTDF=linear_analysis.PTDF) if has_controllable_pst else None

    # for each contingency group
    for ic, multi_contingency in enumerate(linear_multiple_contingencies.multi_contingencies):

        if multi_contingency.enabled:

            con_available_power = nc.bus_data.srap_available_power
            mc_for_report = multi_contingency
            ptdf_for_report = linear_analysis.PTDF
            post_con_active = None

            if multi_contingency.needs_dc_pf_fallback:
                contingency_group = linear_multiple_contingencies.contingency_groups_used[ic]
                contingencies = linear_multiple_contingencies.contingency_group_dict[contingency_group.idtag]
                if logger is not None and t is None:
                    logger.add_warning(
                        "Contingency causes islanding; using DC power flow fallback",
                        value=contingency_group.name
                    )
                nc.set_con_or_ra_status(event_list=contingencies)
                try:
                    dc_res = multi_island_pf_nc(nc=nc, options=dc_pf_options, logger=logger)
                    c_flow = dc_res.Sf.real
                    c_sbus = dc_res.Sbus.real
                    if options.use_srap or has_controllable_pst:
                        post_con_active = nc.passive_branch_data.active.astype(bool).copy()
                        if options.use_srap:
                            con_available_power = nc.get_srap_available_power()
                        ptdf_for_report, mc_for_report = _compute_post_contingency_ptdf(
                            nc=nc,
                            options=options,
                            c_flow=c_flow,
                            mon_idx=mon_idx,
                            default_ptdf=linear_analysis.PTDF,
                            multi_contingency=multi_contingency,
                            post_con_ptdf_cache=post_con_ptdf_cache,
                        )
                finally:
                    nc.set_con_or_ra_status(event_list=contingencies, revert=True)
            else:
                if multi_contingency.has_injection_contingencies():
                    contingency_group = linear_multiple_contingencies.contingency_groups_used[ic]
                    contingencies = linear_multiple_contingencies.contingency_group_dict[contingency_group.idtag]
                    injections = nc.set_con_or_ra_status(event_list=contingencies)
                    try:
                        if options.use_srap:
                            con_available_power = nc.get_srap_available_power()
                    finally:
                        nc.set_con_or_ra_status(event_list=contingencies, revert=True)
                else:
                    injections = None

                c_flow = multi_contingency.get_contingency_flows(
                    base_branches_flow=flows_n,
                    injections=injections,
                    hvdc_flow=hvdc_flow,
                    vsc_flow=vsc_flow,
                    Sbase=nc.Sbase,
                )
                c_sbus = Pbus

            # NOTE: this is accounted for to be in the normal rate base in the analyze method
            c_loading = c_flow / (nc.passive_branch_data.rates + 1e-9)

            results.Sf[ic, :] = c_flow  # already in MW
            results.Sbus[ic, :] = c_sbus
            results.loading[ic, :] = c_loading
            results.report.analyze(t=t,
                                   t_prob=t_prob,
                                   mon_idx=mon_idx,
                                   nc=nc,
                                   base_flow=flows_n,
                                   base_loading=loadings_n,
                                   contingency_flows=c_flow,
                                   contingency_loadings=c_loading,
                                   contingency_group_idx=ic,
                                   contingency_group=linear_multiple_contingencies.contingency_groups_used[ic],
                                   using_srap=options.use_srap,
                                   srap_ratings=nc.passive_branch_data.protection_rates,
                                   srap_max_power=options.srap_max_power,
                                   srap_deadband=options.srap_deadband,
                                   contingency_deadband=options.contingency_deadband,
                                   srap_revert_to_nominal_rating=options.srap_revert_to_nominal_rating,
                                   multi_contingency=mc_for_report,
                                   PTDF=ptdf_for_report,
                                   available_power=con_available_power,
                                   srap_used_power=results.srap_used_power,
                                   F=F,
                                   T=T,
                                   bus_area_indices=bus_area_indices,
                                   area_names=area_names,
                                   top_n=options.srap_top_n,
                                   srap_simultaneous=options.srap_simultaneous,
                                   use_pst_corrective=options.use_pst_corrective,
                                   post_con_active=post_con_active,
                                   base_pst_data=base_pst_data if mc_for_report is not None else None)

        # report progress
        if t is None:
            if report_text is not None and report_progress:
                report_text(
                    f'Contingency group: {linear_multiple_contingencies.contingency_groups_used[ic].name}'
                )

            if report_progress2 is not None and report_progress:
                report_progress2(ic, len(linear_multiple_contingencies.multi_contingencies))

        if is_cancel is not None:
            if is_cancel():
                return results

    return results



def linear_contingency_analysis_old(nc: NumericalCircuit,
                                options: ContingencyAnalysisOptions,
                                linear_multiple_contingencies: LinearMultiContingencies,
                                area_names: StrVec | List[str],
                                bus_area_indices: IntVec,
                                F: IntVec,
                                T: IntVec,
                                report_text: Callable[[str], None] | None,
                                report_progress2: Callable[[int, int], None] | None,
                                is_cancel: Callable[[], bool] | None,
                                t: int | None = None,
                                t_prob=1.0,
                                logger: Logger | None = None, ) -> ContingencyAnalysisResults:
    """
    Run N-1 simulation in series with HELM, non-linear solution
    :param nc: NumericalCircuit
    :param options: ContingencyAnalysisOptions
    :param linear_multiple_contingencies: LinearMultiContingencies
    :param area_names:
    :param bus_area_indices:
    :param F:
    :param T:
    :param report_text:
    :param report_progress2;
    :param is_cancel:
    :param t: time index, if None the snapshot is used
    :param t_prob: probability of te time
    :param logger: logger instance
    :return: returns the results
    """

    if report_text is not None:
        report_text('Analyzing outage distribution factors in a non-linear fashion...')

    # declare the results
    results = ContingencyAnalysisResults(
        ncon=len(linear_multiple_contingencies.contingency_groups_used),
        nbr=nc.nbr,
        nbus=nc.nbus,
        branch_names=nc.passive_branch_data.names,
        bus_names=nc.bus_data.names,
        bus_types=nc.bus_data.bus_types,
        con_names=np.array(linear_multiple_contingencies.get_contingency_group_names())
    )

    linear_analysis = LinearAnalysis(nc=nc,
                                     distributed_slack=options.lin_options.distribute_slack,
                                     correct_values=options.lin_options.correct_values,
                                     converters_as_setpoint=True,
                                     use_jacobian_ptdf=options.lin_options.use_jacobian_ptdf)

    linear_multiple_contingencies.compute(lin=linear_analysis,
                                          ptdf_threshold=options.lin_options.ptdf_threshold,
                                          lodf_threshold=options.lin_options.lodf_threshold,
                                          nc=nc)

    # run 0
    if options.pf_options.solver_type == SolverType.Linear:
        flows_n, hvdc_flow, vsc_flow = _compute_linear_base_state(
            nc=nc,
            options=options,
            linear_analysis=linear_analysis
        )
        results.Sf_base = flows_n
    else:
        # Run a proper base power flow
        base_res = multi_island_pf_nc(nc=nc, options=options.pf_options)
        flows_n = base_res.Sf.real
        hvdc_flow = base_res.Pf_hvdc.real if nc.nhvdc > 0 else None
        vsc_flow = base_res.Pfp_vsc.real if nc.nvsc > 0 else None
        results.Sf_base = base_res.Sf

    # get the contingency branch indices
    mon_idx = nc.passive_branch_data.get_monitor_enabled_indices()
    Pbus = nc.get_power_injections().real

    loadings_n = flows_n / (nc.passive_branch_data.rates + 1e-9)
    dc_pf_options = PowerFlowOptions(
        solver_type=SolverType.Linear,
        distributed_slack=options.pf_options.distributed_slack,
        ignore_single_node_islands=options.pf_options.ignore_single_node_islands,
    )

    if report_text is not None:
        report_text('Computing loading...')

    has_controllable_pst = options.use_pst_corrective and bool(np.any(
        (nc.active_branch_data.tap_phase_control_mode == TapPhaseControl.Pf.idx())
        | (nc.active_branch_data.tap_phase_control_mode == TapPhaseControl.Pt.idx())
    ))
    base_pst_data = compute_base_pst_psdf(nc=nc, PTDF=linear_analysis.PTDF) if has_controllable_pst else None

    # for each contingency group
    for ic, multi_contingency in enumerate(linear_multiple_contingencies.multi_contingencies):

        if multi_contingency.enabled:

            con_available_power = nc.bus_data.srap_available_power
            mc_for_report = multi_contingency
            ptdf_for_report = linear_analysis.PTDF
            post_con_active = None

            if multi_contingency.needs_dc_pf_fallback:
                contingency_group = linear_multiple_contingencies.contingency_groups_used[ic]
                contingencies = linear_multiple_contingencies.contingency_group_dict[contingency_group.idtag]
                if logger is not None and t is None:
                    logger.add_warning(
                        "Contingency causes islanding; using DC power flow fallback",
                        value=contingency_group.name
                    )
                nc.set_con_or_ra_status(event_list=contingencies)
                try:
                    dc_res = multi_island_pf_nc(nc=nc, options=dc_pf_options, logger=logger)
                    c_flow = dc_res.Sf.real
                    c_sbus = dc_res.Sbus.real
                    if options.use_srap or has_controllable_pst:
                        post_con_active = nc.passive_branch_data.active.astype(bool).copy()
                        if options.use_srap:
                            con_available_power = nc.get_srap_available_power()
                        ptdf_for_report, mc_for_report = _compute_post_contingency_ptdf(
                            nc=nc,
                            options=options,
                            c_flow=c_flow,
                            mon_idx=mon_idx,
                            default_ptdf=linear_analysis.PTDF,
                            multi_contingency=multi_contingency,
                            post_con_ptdf_cache=post_con_ptdf_cache,
                        )
                finally:
                    nc.set_con_or_ra_status(event_list=contingencies, revert=True)
            else:
                if multi_contingency.has_injection_contingencies():
                    contingency_group = linear_multiple_contingencies.contingency_groups_used[ic]
                    contingencies = linear_multiple_contingencies.contingency_group_dict[contingency_group.idtag]
                    injections = nc.set_con_or_ra_status(event_list=contingencies)
                    try:
                        if options.use_srap:
                            con_available_power = nc.get_srap_available_power()
                    finally:
                        nc.set_con_or_ra_status(event_list=contingencies, revert=True)
                else:
                    injections = None

                c_flow = multi_contingency.get_contingency_flows(
                    base_branches_flow=flows_n,
                    injections=injections,
                    hvdc_flow=hvdc_flow,
                    vsc_flow=vsc_flow,
                    Sbase=nc.Sbase,
                )
                c_sbus = Pbus

            # NOTE: this is accounted for to be in the normal rate base in the analyze method
            c_loading = c_flow / (nc.passive_branch_data.rates + 1e-9)

            results.Sf[ic, :] = c_flow  # already in MW
            results.Sbus[ic, :] = c_sbus
            results.loading[ic, :] = c_loading
            results.report.analyze(t=t,
                                   t_prob=t_prob,
                                   mon_idx=mon_idx,
                                   nc=nc,
                                   base_flow=flows_n,
                                   base_loading=loadings_n,
                                   contingency_flows=c_flow,
                                   contingency_loadings=c_loading,
                                   contingency_group_idx=ic,
                                   contingency_group=linear_multiple_contingencies.contingency_groups_used[ic],
                                   using_srap=options.use_srap,
                                   srap_ratings=nc.passive_branch_data.protection_rates,
                                   srap_max_power=options.srap_max_power,
                                   srap_deadband=options.srap_deadband,
                                   contingency_deadband=options.contingency_deadband,
                                   srap_revert_to_nominal_rating=options.srap_revert_to_nominal_rating,
                                   multi_contingency=mc_for_report,
                                   PTDF=ptdf_for_report,
                                   available_power=con_available_power,
                                   srap_used_power=results.srap_used_power,
                                   F=F,
                                   T=T,
                                   bus_area_indices=bus_area_indices,
                                   area_names=area_names,
                                   top_n=options.srap_top_n,
                                   srap_simultaneous=options.srap_simultaneous,
                                   use_pst_corrective=options.use_pst_corrective,
                                   post_con_active=post_con_active,
                                   base_pst_data=base_pst_data if mc_for_report is not None else None)

        # report progress
        if t is None:
            if report_text is not None:
                report_text(
                    f'Contingency group: {linear_multiple_contingencies.contingency_groups_used[ic].name}')

            if report_progress2 is not None:
                report_progress2(ic, len(linear_multiple_contingencies.multi_contingencies))

        if is_cancel is not None:
            if is_cancel():
                return results

    # results.lodf = linear_analysis.LODF

    return results



@nb.jit()
def linear_contingency_scan_numba(nbr: int,
                                  n_con_groups: int,
                                  Pbus: Vec,
                                  rates: Vec,
                                  con_rates: Vec,
                                  PTDF: Mat,
                                  LODF: Mat,
                                  mon_idx: IntVec,
                                  single_con_br_idx: IntVec,
                                  single_con_cg_idx: IntVec,
                                  Sbr0_in: Vec | None = None):
    """
    Fast contingency scan using the PTDF
    :param nbr: Number of branches
    :param n_con_groups: Number of contingency groups
    :param Pbus: Buses injection (nbus, in MW)
    :param rates: Rates vector (nbr)
    :param con_rates: Contingency rates vector (nbr)
    :param PTDF: PTDF matrix (nbr, nbus)
    :param LODF: LODF matrix (nbr, nbr)
    :param mon_idx: Monitored branches
    :param single_con_br_idx: array of single contingency branch indices
    :param single_con_cg_idx: array of the matching contingency groups
    :param Sbr0_in: Optional precomputed base-case branch flows (nbr, in MW)
    :return: SbrCon(nconn, nbr), LoadingCon(nconn, nbr), problems(..., (m, c))
    """

    assert len(single_con_br_idx) == len(single_con_cg_idx)

    SbrCon = np.zeros((n_con_groups, nbr))
    LoadingCon = np.zeros((n_con_groups, nbr))

    # base flow
    if Sbr0_in is None:
        Sbr0 = np.dot(PTDF, Pbus)
    else:
        Sbr0 = Sbr0_in

    problems = list()

    for mm in nb.prange(len(mon_idx)):

        # get the actual branch index
        m = mon_idx[mm]

        # set the base loading
        LoadingCon[:, m] = Sbr0[m] / (rates[m] + 1e-9)

        if abs(Sbr0[m]) > rates[m]:
            problems.append((m, -1))

        for c, cgi in zip(single_con_br_idx, single_con_cg_idx):  # for each contingency branch

            # contingency flow
            SbrCon[cgi, m] = Sbr0[m] + LODF[m, c] * Sbr0[c]

            if abs(SbrCon[cgi, m]) > con_rates[m]:
                # actually record the post-contingency loading
                LoadingCon[cgi, m] = SbrCon[cgi, m] / (con_rates[m] + 1e-9)

                problems.append((m, c))

    return Sbr0, SbrCon, LoadingCon, problems
