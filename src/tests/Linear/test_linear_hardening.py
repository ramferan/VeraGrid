# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
import numpy as np
import pandas as pd
import VeraGridEngine.api as gce
from VeraGridEngine.Simulations.PowerFlow.NumericalMethods.common_functions import (
    power_flow_post_process_linear,
)
from VeraGridEngine.Simulations.PowerFlow.NumericalMethods.linearized_power_flow import (
    acdc_lin_pf,
    linear_pf,
)
from VeraGridEngine.Simulations.PowerFlow.power_flow_worker import multi_island_pf_nc
from VeraGridEngine.enumerations import GeneratorControlMode, SolverType


def test_inactive_branch_linear_admittances_and_post_process_zero_x():
    """
    compute_linear_admittances must give exact 0.0 (not 1e20) for inactive branches,
    and power_flow_post_process_linear must not produce NaN when an inactive branch has X == 0.
    """
    grid = gce.MultiCircuit()
    b0 = gce.Bus("B0", Vnom=110.0, is_slack=True)
    b1 = gce.Bus("B1", Vnom=110.0)
    b2 = gce.Bus("B2", Vnom=110.0)
    for b in (b0, b1, b2):
        grid.add_bus(b)

    grid.add_generator(b0, gce.Generator("G0", P=40.0))
    grid.add_load(b1, gce.Load("Ld1", P=40.0))

    l01 = gce.Line(b0, b1, name="L01", r=0.01, x=0.1, rate=200.0)
    l12_off = gce.Line(b1, b2, name="L12_off", r=0.0, x=0.0, rate=200.0, active=False)
    grid.add_line(l01)
    grid.add_line(l12_off)

    nc = gce.compile_numerical_circuit_at(grid)
    lin_adm = nc.get_linear_admittance_matrices(nc.get_simulation_indices())
    assert lin_adm.Bf[1, 1] == 0.0
    assert lin_adm.Bf[1, 2] == 0.0
    assert lin_adm.Bbus[2, 2] == 0.0
    assert lin_adm.Gf[1, 1] == 0.0
    assert lin_adm.Gbus[2, 2] == 0.0

    V = np.ones(nc.nbus, dtype=complex)
    Sfb, Stb, _, _, _, _, _, _ = power_flow_post_process_linear(
        Sbus=nc.get_power_injections_pu(),
        V=V,
        active=nc.passive_branch_data.active,
        X=nc.passive_branch_data.X,
        tap_module=nc.active_branch_data.tap_module,
        tap_angle=nc.active_branch_data.tap_angle,
        F=nc.passive_branch_data.F,
        T=nc.passive_branch_data.T,
        branch_rates=nc.passive_branch_data.rates,
        Sbase=nc.Sbase,
    )
    assert np.all(np.isfinite(Sfb))
    assert np.all(np.isfinite(Stb))
    assert Sfb[1] == 0.0


def test_linear_pf_and_acdc_lin_pf_shift_invariant_under_nonzero_slack_angle_and_vm():
    """
    linear_pf and acdc_lin_pf must be invariant to uniform slack angle shift Va_ref != 0
    even when Vm != 1.0 on V0.
    """
    # Pure AC grid for linear_pf
    grid_ac = gce.MultiCircuit()
    b0 = gce.Bus("B0", Vnom=110.0, is_slack=True)
    b1 = gce.Bus("B1", Vnom=110.0)
    b2 = gce.Bus("B2", Vnom=110.0)
    for b in (b0, b1, b2):
        grid_ac.add_bus(b)
    grid_ac.add_generator(b0, gce.Generator("G0", P=60.0))
    grid_ac.add_load(b1, gce.Load("Ld1", P=25.0))
    grid_ac.add_load(b2, gce.Load("Ld2", P=35.0))
    grid_ac.add_line(gce.Line(b0, b1, name="L01", r=0.01, x=0.1, rate=200.0))
    grid_ac.add_line(gce.Line(b1, b2, name="L12", r=0.01, x=0.1, rate=200.0))
    grid_ac.add_line(gce.Line(b0, b2, name="L02", r=0.01, x=0.1, rate=200.0))

    nc = gce.compile_numerical_circuit_at(grid_ac)
    indices = nc.get_simulation_indices()
    adm = nc.get_admittance_matrices()
    lin_adm = nc.get_linear_admittance_matrices(indices)
    S0 = nc.get_power_injections_pu()
    I0 = nc.get_current_injections_pu()
    Y0 = nc.get_admittance_injections_pu()
    tau = nc.active_branch_data.tap_angle

    V0_zero = np.array([1.05 + 0j, 0.95 + 0j, 1.02 + 0j])
    V0_shift = V0_zero * np.exp(1j * 0.4)

    res0 = linear_pf(
        nc=nc, Ybus=adm.Ybus, Bpqpv=lin_adm.get_Bred(indices.no_slack),
        Bref=lin_adm.get_Bslack(indices.no_slack, indices.vd), Bf=lin_adm.Bf, S0=S0, I0=I0, Y0=Y0,
        V0=V0_zero, tau=tau, vd=indices.vd, no_slack=indices.no_slack, pq=indices.pq, pv=indices.pv,
    )
    res_shift = linear_pf(
        nc=nc, Ybus=adm.Ybus, Bpqpv=lin_adm.get_Bred(indices.no_slack),
        Bref=lin_adm.get_Bslack(indices.no_slack, indices.vd), Bf=lin_adm.Bf, S0=S0, I0=I0, Y0=Y0,
        V0=V0_shift, tau=tau, vd=indices.vd, no_slack=indices.no_slack, pq=indices.pq, pv=indices.pv,
    )
    np.testing.assert_allclose(res0.Sf.real, res_shift.Sf.real, atol=1e-7)

    # AC/DC grid with VSC for acdc_lin_pf
    grid_dc = gce.MultiCircuit()
    ac0 = gce.Bus("AC0", Vnom=110.0, is_slack=True)
    ac1 = gce.Bus("AC1", Vnom=110.0)
    dc0 = gce.Bus("DC0", Vnom=200.0, is_dc=True)
    dc1 = gce.Bus("DC1", Vnom=200.0, is_dc=True)
    for b in (ac0, ac1, dc0, dc1):
        grid_dc.add_bus(b)
    grid_dc.add_generator(ac0, gce.Generator("G0", P=50.0))
    grid_dc.add_load(ac1, gce.Load("Ld1", P=50.0))
    grid_dc.add_line(gce.Line(ac0, ac1, name="AC01", x=0.1, rate=200.0))
    grid_dc.add_dc_line(gce.DcLine(dc0, dc1, name="DC01", r=0.05, rate=200.0))
    grid_dc.add_vsc(gce.VSC(ac0, dc0, name="VSC0", control1_val=1.0, control2_val=20.0,
                            control1=gce.ConverterControlType.Vm_dc, control2=gce.ConverterControlType.Qac))
    grid_dc.add_vsc(gce.VSC(ac1, dc1, name="VSC1", control1_val=20.0, control2_val=0.0,
                            control1=gce.ConverterControlType.Pac, control2=gce.ConverterControlType.Qac))

    nc_dc = gce.compile_numerical_circuit_at(grid_dc)
    idx_dc = nc_dc.get_simulation_indices()
    adm_dc = nc_dc.get_admittance_matrices()
    ladm_dc = nc_dc.get_linear_admittance_matrices(idx_dc)
    V_dc0 = np.array([1.05 + 0j, 0.96 + 0j, 1.0 + 0j, 1.0 + 0j])
    V_dc_shift = V_dc0.copy()
    V_dc_shift[idx_dc.ac] *= np.exp(1j * 0.4)

    r0 = acdc_lin_pf(
        nc=nc_dc,
        Bbus=ladm_dc.Bbus,
        Bf=ladm_dc.Bf,
        Gbus=ladm_dc.Gbus,
        Gf=ladm_dc.Gf,
        ac=idx_dc.ac,
        dc=idx_dc.dc,
        vd=idx_dc.vd,
        pv=idx_dc.pv,
        S0=nc_dc.get_power_injections_pu(),
        I0=nc_dc.get_current_injections_pu(),
        Y0=nc_dc.get_admittance_injections_pu(),
        V0=V_dc0,
        tau=nc_dc.active_branch_data.tap_angle,
    )
    rs = acdc_lin_pf(
        nc=nc_dc,
        Bbus=ladm_dc.Bbus,
        Bf=ladm_dc.Bf,
        Gbus=ladm_dc.Gbus,
        Gf=ladm_dc.Gf,
        ac=idx_dc.ac,
        dc=idx_dc.dc,
        vd=idx_dc.vd,
        pv=idx_dc.pv,
        S0=nc_dc.get_power_injections_pu(),
        I0=nc_dc.get_current_injections_pu(),
        Y0=nc_dc.get_admittance_injections_pu(),
        V0=V_dc_shift,
        tau=nc_dc.active_branch_data.tap_angle,
    )
    np.testing.assert_allclose(r0.Sf.real, rs.Sf.real, atol=1e-7)
    # KCL-consistent Scalc: total real injections sum to zero and slack bus matches flow
    assert np.isclose(np.sum(r0.Scalc.real), 0.0, atol=1e-6)
    assert np.isclose(r0.Scalc[0].real, 50.0, atol=1e-6)
    assert np.isclose(r0.Scalc[1].real, -50.0, atol=1e-6)


def test_acdc_lin_pf_singular_returns_not_converged():
    """A DC subgrid without any DC slack converter makes Ared singular and must return converged=False."""
    grid = gce.MultiCircuit()
    ac0 = gce.Bus("AC0", Vnom=110.0, is_slack=True)
    dc0 = gce.Bus("DC0", Vnom=200.0, is_dc=True)
    dc1 = gce.Bus("DC1", Vnom=200.0, is_dc=True)
    for b in (ac0, dc0, dc1):
        grid.add_bus(b)
    grid.add_generator(ac0, gce.Generator("G0", P=0.0))
    grid.add_load(dc1, gce.Load("Ld_dc", P=10.0))
    grid.add_dc_line(gce.DcLine(dc0, dc1, name="DC01", r=0.05, rate=100.0))

    nc = gce.compile_numerical_circuit_at(grid)
    indices = nc.get_simulation_indices()
    adm = nc.get_admittance_matrices()
    ladm = nc.get_linear_admittance_matrices(indices)
    res = acdc_lin_pf(
        nc=nc,
        Bbus=ladm.Bbus,
        Bf=ladm.Bf,
        Gbus=ladm.Gbus,
        Gf=ladm.Gf,
        ac=indices.ac,
        dc=indices.dc,
        vd=indices.vd,
        pv=indices.pv,
        S0=nc.get_power_injections_pu(),
        I0=nc.get_current_injections_pu(),
        Y0=nc.get_admittance_injections_pu(),
        V0=nc.bus_data.Vbus,
        tau=nc.active_branch_data.tap_angle,
    )
    assert res.converged is False
    assert res.norm_f > 0.0


def test_linear_analysis_includes_transformer_vector_group_clock():
    """LinearAnalysis.get_flows must include vector_group_number clock shift, matching PowerFlow(Linear)."""
    grid = gce.MultiCircuit()
    b0 = gce.Bus("B0", Vnom=132.0, is_slack=True)
    b1 = gce.Bus("B1", Vnom=33.0)
    b2 = gce.Bus("B2", Vnom=33.0)
    for b in (b0, b1, b2):
        grid.add_bus(b)

    grid.add_generator(b0, gce.Generator("G0", P=40.0))
    grid.add_load(b2, gce.Load("Ld2", P=40.0))

    tr = gce.Transformer2W(b0, b1, name="T01", HV=132.0, LV=33.0, r=0.01, x=0.1, rate=200.0)
    tr.vector_group_number = 1  # 30 deg phase shift in a meshed parallel path
    grid.add_transformer2w(tr)
    grid.add_line(gce.Line(b1, b2, name="L12", x=0.1, rate=200.0))
    grid.add_transformer2w(
        gce.Transformer2W(b0, b2, name="T02", HV=132.0, LV=33.0, r=0.01, x=0.1, rate=200.0)
    )

    pf_drv = gce.PowerFlowDriver(grid, gce.PowerFlowOptions(solver_type=SolverType.Linear))
    pf_drv.run()

    lin_drv = gce.LinearAnalysisDriver(grid, gce.LinearAnalysisOptions(distribute_slack=False))
    lin_drv.run()

    np.testing.assert_allclose(lin_drv.results.Sf.real, pf_drv.results.Sf.real, atol=1e-6)


def test_multi_island_corrected_injections_1d_and_2d():
    """
    get_corrected_injections and get_corrected_injections2d must isolate slack absorption
    per island and zero out dead/slackless islands without raising.
    """
    grid = gce.MultiCircuit()
    # Island 1: B0 (slack) -- L01 -- B1
    b0 = gce.Bus("B0", is_slack=True)
    b1 = gce.Bus("B1")
    # Island 2: B2 (slack) -- L23 -- B3
    b2 = gce.Bus("B2", is_slack=True)
    b3 = gce.Bus("B3")
    # Island 3 (dead, no slack): B4 -- L45 -- B5
    b4 = gce.Bus("B4")
    b5 = gce.Bus("B5")
    for b in (b0, b1, b2, b3, b4, b5):
        grid.add_bus(b)

    grid.add_generator(b0, gce.Generator("G0", P=20.0))
    grid.add_load(b1, gce.Load("Ld1", P=30.0))  # mismatch +10 absorbed on B0
    grid.add_generator(b2, gce.Generator("G2", P=50.0))
    grid.add_load(b3, gce.Load("Ld3", P=40.0))  # mismatch -10 absorbed on B2
    grid.add_load(b4, gce.Load("Ld4", P=15.0))
    grid.add_load(b5, gce.Load("Ld5", P=5.0))

    grid.add_line(gce.Line(b0, b1, name="L01", x=0.1))
    grid.add_line(gce.Line(b2, b3, name="L23", x=0.1))
    grid.add_line(gce.Line(b4, b5, name="L45", x=0.1))

    nc = gce.compile_numerical_circuit_at(grid)
    la = gce.LinearAnalysis(nc=nc, distributed_slack=False)

    P1d = np.array([20.0, -30.0, 50.0, -40.0, -15.0, -5.0])
    P_eff_1d = la.get_corrected_injections(P1d)
    np.testing.assert_allclose(P_eff_1d, [30.0, -30.0, 40.0, -40.0, 0.0, 0.0], atol=1e-9)

    P2d = np.vstack([P1d, 2.0 * P1d])
    P_eff_2d = la.get_corrected_injections2d(P2d)
    np.testing.assert_allclose(P_eff_2d[0], [30.0, -30.0, 40.0, -40.0, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(P_eff_2d[1], [60.0, -60.0, 80.0, -80.0, 0.0, 0.0], atol=1e-9)


def test_linear_analysis_ts_tap_profile_states_and_time_varying_rates():
    """
    LinearAnalysisTs must rebuild states when transformer tap_phase_prof or tap_module_prof
    changes across time, and LinearAnalysisTimeSeriesDriver must use time-varying rate_prof.
    """
    grid = gce.MultiCircuit()
    grid.time_profile = pd.date_range("2025-01-01", periods=2, freq="h")

    b0 = gce.Bus("B0", Vnom=110.0, is_slack=True)
    b1 = gce.Bus("B1", Vnom=110.0)
    b2 = gce.Bus("B2", Vnom=110.0)
    for b in (b0, b1, b2):
        grid.add_bus(b)

    grid.add_generator(b0, gce.Generator("G0", P=60.0))
    grid.add_load(b2, gce.Load("Ld2", P=60.0))

    l01 = gce.Line(b0, b1, name="L01", x=0.1, rate=100.0)
    l01.rate_prof = np.array([100.0, 50.0])  # time-varying thermal rating
    l02 = gce.Line(b0, b2, name="L02", x=0.1, rate=100.0)
    tr12 = gce.Transformer2W(b1, b2, name="PST12", r=0.0, x=0.1, rate=100.0)
    tr12.tap_phase_prof = np.array([0.0, np.deg2rad(6.0)])
    grid.add_line(l01)
    grid.add_line(l02)
    grid.add_transformer2w(tr12)

    lin_ts = gce.LinearAnalysisTs(grid=grid, compute_multi_contingencies=False)
    assert len(lin_ts.groups) == 2

    drv = gce.LinearAnalysisTimeSeriesDriver(grid=grid, options=gce.LinearAnalysisOptions())
    drv.run()

    # Compare Sf and loading against exact DC PF at t=0 and t=1
    for t in (0, 1):
        nc_t = gce.compile_numerical_circuit_at(grid, t_idx=t)
        res_t = multi_island_pf_nc(
            nc=nc_t, options=gce.PowerFlowOptions(solver_type=SolverType.Linear)
        )
        np.testing.assert_allclose(drv.results.Sf[t, :].real, res_t.Sf.real, atol=1e-6)
        expected_loading_l01 = res_t.Sf[0].real / l01.rate_prof[t]
        assert np.isclose(drv.results.loading[t, 0].real, expected_loading_l01, atol=1e-6)


def test_distributed_slack_gen_p_uses_p_and_powell_uses_hvdc():
    """
    With distributed_slack=True and distinct generator Q != P on the same bus,
    gen_p must stay proportional to active power P (not Q). And PowellDogLeg
    must match NR on a grid with an HVDC link.
    """
    grid = gce.MultiCircuit()
    b0 = gce.Bus("B0", Vnom=110.0, is_slack=True)
    b1 = gce.Bus("B1", Vnom=110.0)
    grid.add_bus(b0)
    grid.add_bus(b1)

    # Non-controlling G1 on PV/non-slack bus B1 keeps P=80 (must NOT take Q=1);
    # controlling G2 on B1 shares active-power imbalance while B0 slack balances the system.
    g0 = gce.Generator("G0", P=50.0, Q=0.0, vset=1.0, Snom=100.0, Pmin=0.0, Pmax=200.0)
    g1 = gce.Generator(
        "G1", P=80.0, Q=1.0, control_mode=GeneratorControlMode.Q, vset=1.0, Pmin=0.0, Pmax=200.0
    )
    g2 = gce.Generator(
        "G2", P=20.0, Q=50.0, control_mode=GeneratorControlMode.V, vset=1.0, Snom=100.0, Pmin=0.0, Pmax=200.0
    )
    grid.add_generator(b0, g0)
    grid.add_generator(b1, g1)
    grid.add_generator(b1, g2)
    grid.add_load(b1, gce.Load("Ld1", P=150.0, Q=10.0))
    grid.add_line(gce.Line(b0, b1, name="L01", r=0.01, x=0.05, rate=300.0))

    pf_res = gce.power_flow(
        grid,
        gce.PowerFlowOptions(
            solver_type=SolverType.NR,
            distributed_slack=True,
            retry_with_other_methods=False,
        ),
    )
    assert pf_res.converged
    # Before fix, Q0_gen used nc.generator_data.q (=1.0) instead of p (=80.0)
    assert np.isclose(pf_res.gen_p[1], 80.0, atol=1e-6)

    # HVDC + PowellDogLeg vs NR
    grid_h = gce.MultiCircuit()
    hb0 = gce.Bus("HB0", Vnom=110.0, is_slack=True)
    hb1 = gce.Bus("HB1", Vnom=110.0)
    grid_h.add_bus(hb0)
    grid_h.add_bus(hb1)
    grid_h.add_generator(hb0, gce.Generator("HG0", P=0.0, vset=1.0))
    grid_h.add_generator(
        hb1, gce.Generator("HG1", P=0.0, vset=1.0, control_mode=GeneratorControlMode.V)
    )
    grid_h.add_load(hb1, gce.Load("HLd1", P=40.0, Q=5.0))
    grid_h.add_line(gce.Line(hb0, hb1, name="HL01", r=0.01, x=0.1, rate=200.0))
    grid_h.add_hvdc(gce.HvdcLine(hb0, hb1, name="HVDC01", Pset=25.0, rate=100.0))

    res_nr = gce.power_flow(
        grid_h, gce.PowerFlowOptions(solver_type=SolverType.NR, retry_with_other_methods=False)
    )
    res_pw = gce.power_flow(
        grid_h, gce.PowerFlowOptions(solver_type=SolverType.PowellDogLeg, retry_with_other_methods=False)
    )
    assert res_nr.converged and res_pw.converged
    np.testing.assert_allclose(res_pw.Sf.real, res_nr.Sf.real, atol=1e-5)
    np.testing.assert_allclose(res_pw.voltage, res_nr.voltage, atol=1e-6)
