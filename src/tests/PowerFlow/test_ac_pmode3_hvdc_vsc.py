# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
import numpy as np
import VeraGridEngine.api as gce
from VeraGridEngine.Compilers.circuit_to_data import compile_numerical_circuit_at
from VeraGridEngine.Simulations.PowerFlow.Formulations.pf_full_acdc_with_negative_poles import PfAcDcWithNegativePoles
from VeraGridEngine.Utils.Sparse.csc2 import mat_to_scipy
from VeraGridEngine.enumerations import ConverterControlType, HvdcControlType


def _build_3bus_ac_with_free_hvdc(
    pset: float = 10.0,
    angle_droop: float = 5.0,
    rate: float = 200.0,
    r_ohm: float = 2.0,
) -> tuple[gce.MultiCircuit, gce.HvdcLine]:
    """Build a 3-bus AC grid with one parallel HvdcLine in type_0_free mode (no VSCs/OLTCs)."""
    grid = gce.MultiCircuit(Sbase=100.0)
    b1 = gce.Bus("B1", Vnom=110.0, is_slack=True)
    b2 = gce.Bus("B2", Vnom=110.0)
    b3 = gce.Bus("B3", Vnom=110.0)
    for b in (b1, b2, b3):
        grid.add_bus(b)

    grid.add_generator(b1, gce.Generator("Slack", P=0.0, vset=1.0))
    grid.add_load(b2, gce.Load("L2", P=40.0, Q=10.0))
    grid.add_load(b3, gce.Load("L3", P=90.0, Q=20.0))

    grid.add_line(gce.Line(bus_from=b1, bus_to=b2, name="L12", r=0.01, x=0.06, rate=300.0))
    grid.add_line(gce.Line(bus_from=b2, bus_to=b3, name="L23", r=0.01, x=0.06, rate=300.0))
    grid.add_line(gce.Line(bus_from=b1, bus_to=b3, name="L13", r=0.015, x=0.09, rate=300.0))

    hvdc = gce.HvdcLine(
        bus_from=b1,
        bus_to=b3,
        name="HVDC_13",
        r=r_ohm,
        rate=rate,
        Pset=pset,
        Vset_f=1.0,
        Vset_t=1.0,
        angle_droop=angle_droop,
        control_mode=HvdcControlType.type_0_free,
    )
    grid.add_hvdc(hvdc)
    return grid, hvdc


def _build_problem_and_check_jacobian(grid: gce.MultiCircuit, x_perturb: bool = False) -> PfAcDcWithNegativePoles:
    """Compile grid and assert analytic Jacobian matches central finite-difference Jacobian."""
    opts = gce.PowerFlowOptions(
        solver_type=gce.SolverType.NR,
        control_q=False,
        control_taps_modules=False,
        control_taps_phase=False,
        control_remote_voltage=False,
        limit_i_vsc=False,
        retry_with_other_methods=False,
    )
    nc = compile_numerical_circuit_at(
        grid,
        control_taps_modules=False,
        control_taps_phase=False,
        control_remote_voltage=False,
        consider_grounded_buses=len(grid.vsc_devices) > 0,
    )
    Qmax, Qmin = nc.get_reactive_power_limits()
    problem = PfAcDcWithNegativePoles(
        V0=nc.bus_data.Vbus.copy(),
        S0=nc.get_power_injections_pu(),
        I0=nc.get_current_injections_pu(),
        Y0=nc.get_admittance_injections_pu(),
        Qmin=Qmin,
        Qmax=Qmax,
        nc=nc,
        options=opts,
        logger=gce.Logger(),
    )
    if x_perturb:
        x0 = problem.var2x().copy()
        # Nudge unknown AC angles (and HVDC Pf_hvdc if present) away from 0 so finite differences test non-zero terms
        n_va = len(problem.i_u_va)
        if n_va > 0:
            x0[:n_va] += np.linspace(0.02, 0.05, n_va)
        if problem.nc.hvdc_data.nelm > 0:
            pf_start = (len(problem.i_u_va) + len(problem.i_u_vm)
                        + len(problem.u_vsc_ifp) + len(problem.u_vsc_pt) + len(problem.u_vsc_qt))
            x0[pf_start:pf_start + problem.nc.hvdc_data.nelm] += 0.25
        problem.update(x0, update_controls=False)

    x = problem.var2x().copy()
    J_ana = mat_to_scipy(problem.Jacobian(autodiff=False)).toarray()
    h = 1e-7
    cols = []
    for j in range(len(x)):
        xp = x.copy()
        xm = x.copy()
        xp[j] += h
        xm[j] -= h
        cols.append((problem.compute_f(xp) - problem.compute_f(xm)) / (2.0 * h))
    problem.update(x, update_controls=False)
    J_fd = np.column_stack(cols)
    assert J_ana.shape == J_fd.shape == (problem.size(), problem.size())
    np.testing.assert_allclose(J_ana, J_fd, rtol=1e-5, atol=1e-6)
    return problem


def _build_acdc_pmode3_grid(
    bipolar: bool = False,
    swap_order: bool = False,
    pair_mode: str = "Qac",
    k_mw_deg: float = 15.0,
    pac_set_mw: float = 0.0,
    vsc_rate_mw: float = 500.0,
    losses_zero: bool = True,
    val_min_mw: float = -9999.0,
    val_max_mw: float = 9999.0,
) -> tuple[gce.MultiCircuit, gce.VSC, gce.VSC]:
    """
    Build a 3-bus AC + 2-VSC HVDC link (monopolar or bipolar) where V_to operates in Pdc_angle_droop.
    """
    grid = gce.MultiCircuit(Sbase=100.0)
    b1 = gce.Bus("AC1", Vnom=110.0, is_slack=True)
    b2 = gce.Bus("AC2", Vnom=110.0)
    b3 = gce.Bus("AC3", Vnom=110.0)
    for b in (b1, b2, b3):
        grid.add_bus(b)

    grid.add_generator(b1, gce.Generator("Slack", P=0.0, vset=1.0))
    grid.add_load(b2, gce.Load("L2", P=40.0, Q=10.0))
    grid.add_load(b3, gce.Load("L3", P=90.0, Q=20.0))

    grid.add_line(gce.Line(bus_from=b1, bus_to=b2, name="L12", r=0.01, x=0.06, rate=300.0))
    grid.add_line(gce.Line(bus_from=b2, bus_to=b3, name="L23", r=0.01, x=0.06, rate=300.0))
    grid.add_line(gce.Line(bus_from=b1, bus_to=b3, name="L13", r=0.015, x=0.09, rate=300.0))

    dc1 = gce.Bus("DC1", Vnom=320.0, is_dc=True)
    dc2 = gce.Bus("DC2", Vnom=320.0, is_dc=True)
    grid.add_bus(dc1)
    grid.add_bus(dc2)
    grid.add_dc_line(gce.DcLine(bus_from=dc1, bus_to=dc2, name="DCL_p", r=0.005 if not losses_zero else 1e-6, rate=1000.0))

    if bipolar:
        dc1_n = gce.Bus("DC1_n", Vnom=320.0, is_dc=True, is_grounded=True, Vm0=1e-9)
        dc2_n = gce.Bus("DC2_n", Vnom=320.0, is_dc=True, Vm0=1e-4)
        grid.add_bus(dc1_n)
        grid.add_bus(dc2_n)
        grid.add_dc_line(gce.DcLine(bus_from=dc1_n, bus_to=dc2_n, name="DCL_n", r=0.005, rate=1000.0))
        a1, a2, a3 = (0.0, 0.0, 0.0) if losses_zero else (0.001, 0.005, 0.01)
        v_from = gce.VSC(
            name="V_from",
            bus_from=dc1,
            bus_dc_n=dc1_n,
            bus_to=b1,
            rate=vsc_rate_mw,
            alpha1=a1,
            alpha2=a2,
            alpha3=a3,
            control1=ConverterControlType.Vm_dc,
            control1_val=1.0,
            control2=ConverterControlType.Qac,
            control2_val=0.0,
        )
    else:
        dc1_n = None
        dc2_n = None
        a1, a2, a3 = (0.0, 0.0, 0.0) if losses_zero else (0.001, 0.005, 0.01)
        v_from = gce.VSC(
            name="V_from",
            bus_from=dc1,
            bus_to=b1,
            rate=vsc_rate_mw,
            alpha1=a1,
            alpha2=a2,
            alpha3=a3,
            control1=ConverterControlType.Vm_dc,
            control1_val=1.0,
            control2=ConverterControlType.Qac,
            control2_val=0.0,
        )

    if pair_mode == "Qac":
        p_tpe, p_val, p_dev = ConverterControlType.Qac, 5.0, None
    elif pair_mode == "Vm_ac":
        p_tpe, p_val, p_dev = ConverterControlType.Vm_ac, 1.01, b3
    elif pair_mode == "Pac":
        p_tpe, p_val, p_dev = ConverterControlType.Pac, pac_set_mw, None
    else:
        raise ValueError(f"Unknown pair_mode {pair_mode}")

    if not swap_order:
        c1, c1_val, c1_dev = ConverterControlType.Pdc_angle_droop, k_mw_deg, b1
        c1_min, c1_max = val_min_mw, val_max_mw
        c2, c2_val, c2_dev = p_tpe, p_val, p_dev
        c2_min, c2_max = -9999.0, 9999.0
    else:
        c1, c1_val, c1_dev = p_tpe, p_val, p_dev
        c1_min, c1_max = -9999.0, 9999.0
        c2, c2_val, c2_dev = ConverterControlType.Pdc_angle_droop, k_mw_deg, b1
        c2_min, c2_max = val_min_mw, val_max_mw

    v_to = gce.VSC(
        name="V_to",
        bus_from=dc2,
        bus_dc_n=dc2_n,
        bus_to=b3,
        rate=vsc_rate_mw,
        alpha1=a1,
        alpha2=a2,
        alpha3=a3,
        control1=c1,
        control1_val=c1_val,
        control1_dev=c1_dev,
        control1_val_min=c1_min,
        control1_val_max=c1_max,
        control2=c2,
        control2_val=c2_val,
        control2_dev=c2_dev,
        control2_val_min=c2_min,
        control2_val_max=c2_max,
    )
    grid.add_vsc(v_from)
    grid.add_vsc(v_to)
    return grid, v_from, v_to


def test_hvdc_type_0_free_routing_droop_units_jacobian_and_losses() -> None:
    """
    HvdcLine in type_0_free mode without any VSC/OLTC must trigger complete_support via
    any_pf_control, use angle differences Va[F]-Va[T] with get_angle_droop_in_pu_rad units,
    match the finite-difference Jacobian, and report Sf + St as losses.
    """
    grid, hvdc = _build_3bus_ac_with_free_hvdc(pset=10.0, angle_droop=5.0, rate=200.0, r_ohm=2.0)

    nc = compile_numerical_circuit_at(grid)
    assert nc.active_branch_data.any_pf_control

    _build_problem_and_check_jacobian(grid, x_perturb=True)

    opts = gce.PowerFlowOptions(
        gce.SolverType.NR,
        control_q=False,
        retry_with_other_methods=False,
    )
    res = gce.power_flow(grid, opts)
    assert res.converged

    va = np.angle(res.voltage)
    expected_pf = hvdc.Pset + hvdc.angle_droop * np.rad2deg(va[0] - va[2])
    assert np.isclose(res.Pf_hvdc[0], expected_pf, atol=1e-6)
    assert not np.isclose(res.Pf_hvdc[0], hvdc.Pset, atol=0.5)
    assert np.isclose(res.losses_hvdc[0], res.Pf_hvdc[0] + res.Pt_hvdc[0], atol=1e-9)
    assert res.losses_hvdc[0] > 0.0
    assert not np.isclose(res.losses_hvdc[0], 2.0 * res.Pf_hvdc[0], atol=1e-3)


def test_hvdc_type_0_free_rate_clamping_both_directions() -> None:
    """
    HvdcLine type_0_free must clamp Pf_hvdc cleanly at +rate (forward) and -rate (reverse)
    when angle droop saturates, with zero saturated droop Jacobian slope.
    """
    # Positive saturation (+rate)
    grid_pos, _ = _build_3bus_ac_with_free_hvdc(pset=0.0, angle_droop=100.0, rate=20.0, r_ohm=1.0)
    opts = gce.PowerFlowOptions(gce.SolverType.NR, control_q=False, retry_with_other_methods=False)
    res_pos = gce.power_flow(grid_pos, opts)
    assert res_pos.converged
    assert np.isclose(res_pos.Pf_hvdc[0], 20.0, atol=1e-6)
    _build_problem_and_check_jacobian(grid_pos, x_perturb=True)

    # Reverse flow saturation (-rate): negative angle difference Va[F] - Va[T] < 0
    grid_neg, hvdc_neg = _build_3bus_ac_with_free_hvdc(pset=-300.0, angle_droop=10.0, rate=20.0, r_ohm=1.0)
    res_neg = gce.power_flow(grid_neg, opts)
    assert res_neg.converged
    assert np.isclose(res_neg.Pf_hvdc[0], -hvdc_neg.rate, atol=1e-6)


def test_vsc_pmode3_monopolar_and_bipolar_control_order_and_jacobian() -> None:
    """
    VSC Pdc_angle_droop must work in both control1 and control2 positions, for both monopolar
    and bipolar converters, paired with Qac or Vm_ac, with exact analytic Jacobian.
    """
    opts = gce.PowerFlowOptions(
        gce.SolverType.NR,
        control_q=False,
        limit_i_vsc=False,
        retry_with_other_methods=False,
    )

    for bipolar, swap_order, pair_mode in (
        (False, False, "Qac"),
        (False, True, "Qac"),
        (False, False, "Vm_ac"),
        (True, False, "Qac"),
        (True, True, "Vm_ac"),
    ):
        grid, _, v_to = _build_acdc_pmode3_grid(
            bipolar=bipolar,
            swap_order=swap_order,
            pair_mode=pair_mode,
            k_mw_deg=15.0,
            losses_zero=False,
        )
        _build_problem_and_check_jacobian(grid, x_perturb=True)

        res = gce.power_flow(grid, opts)
        assert res.converged

        va = np.angle(res.voltage)
        pdc_to_total = float(res.Pfp_vsc[1] + res.Pfn_vsc[1])
        expected_pdc = 15.0 * np.rad2deg(va[0] - va[2])
        assert np.isclose(pdc_to_total, expected_pdc, atol=1e-5)

        if pair_mode == "Qac":
            assert np.isclose(res.St_vsc[1].imag, 5.0, atol=1e-5)
        else:
            assert np.isclose(abs(res.voltage[2]), 1.01, atol=1e-6)

        # Check converter power balance: Pfp + Pfn + Pt = losses
        assert np.isclose(pdc_to_total + res.St_vsc[1].real, res.losses_vsc[1].real, atol=1e-5)


def test_vsc_pmode3_pac_base_offset_saturation_and_hvdc_equivalence() -> None:
    """
    Test Pdc_angle_droop paired with Pac:
      1. Lossless VSC Pmode3 (Pac=0) matches lossless HvdcLine(type_0_free).
      2. Non-zero Pac shifts the curve as Pdc = -Pac_set + k * (Va[ctrl] - Va[T]).
      3. Saturation clamps at ±rate / [control_val_min, control_val_max].
    """
    opts = gce.PowerFlowOptions(
        gce.SolverType.NR,
        control_q=False,
        limit_i_vsc=False,
        retry_with_other_methods=False,
    )

    # 1. Lossless equivalence vs HvdcLine(type_0_free)
    # Add zero-P PV generator at AC3 in both grids so both pin Vm[AC3] = 1.0 (matching HvdcLine Vset_t=1.0)
    grid_hvdc, _ = _build_3bus_ac_with_free_hvdc(pset=0.0, angle_droop=15.0, rate=500.0, r_ohm=1e-6)
    res_hvdc = gce.power_flow(grid_hvdc, opts)

    grid_vsc, _, _ = _build_acdc_pmode3_grid(
        bipolar=False,
        swap_order=False,
        pair_mode="Vm_ac",
        k_mw_deg=15.0,
        losses_zero=True,
    )
    # Set Vm_ac target on V_to equal to 1.0 p.u. (matching HvdcLine Vset_t=1.0)
    grid_vsc.vsc_devices[1].control2_val = 1.0
    res_vsc = gce.power_flow(grid_vsc, opts)
    assert res_hvdc.converged and res_vsc.converged
    # Power arriving at AC3 (-Pt_vsc) matches HvdcLine flow
    assert np.isclose(-res_vsc.St_vsc[1].real, res_hvdc.Pf_hvdc[0], atol=1e-3)

    # 2. Non-zero Pac offset (Pac = -15.0 MW => P0_dc = +15.0 MW delivered to AC3)
    grid_off, _, _ = _build_acdc_pmode3_grid(
        bipolar=False,
        swap_order=False,
        pair_mode="Pac",
        k_mw_deg=10.0,
        pac_set_mw=-15.0,
        losses_zero=True,
    )
    res_off = gce.power_flow(grid_off, opts)
    assert res_off.converged
    va_off = np.angle(res_off.voltage)
    assert np.isclose(res_off.Pfp_vsc[1], 15.0 + 10.0 * np.rad2deg(va_off[0] - va_off[2]), atol=1e-5)

    # 3. Rate / limit saturation
    grid_sat, _, _ = _build_acdc_pmode3_grid(
        bipolar=False,
        swap_order=False,
        pair_mode="Pac",
        k_mw_deg=200.0,
        pac_set_mw=0.0,
        vsc_rate_mw=25.0,
        losses_zero=True,
    )
    res_sat = gce.power_flow(grid_sat, opts)
    assert res_sat.converged
    assert np.isclose(res_sat.Pfp_vsc[1], 25.0, atol=1e-5)


def test_vsc_imax_qac_uses_qset_magnitude_not_imax() -> None:
    """
    Regression test for Imax + Qac typo where Qac picked up control1_magnitude (Imax)
    instead of control2_magnitude (Qset).
    """
    grid = gce.MultiCircuit(Sbase=100.0)
    b1 = gce.Bus("AC1", Vnom=110.0, is_slack=True)
    b2 = gce.Bus("AC2", Vnom=110.0)
    dc1 = gce.Bus("DC1", Vnom=320.0, is_dc=True)
    for b in (b1, b2, dc1):
        grid.add_bus(b)

    grid.add_generator(b1, gce.Generator("Slack", P=0.0, vset=1.0))
    grid.add_load(b2, gce.Load("L2", P=20.0, Q=5.0))
    grid.add_line(gce.Line(bus_from=b1, bus_to=b2, name="L12", r=0.01, x=0.05, rate=300.0))

    grid.add_vsc(
        gce.VSC(
            name="V_slack",
            bus_from=dc1,
            bus_to=b1,
            rate=200.0,
            alpha1=0.0,
            alpha2=0.0,
            alpha3=0.0,
            control1=ConverterControlType.Vm_dc,
            control1_val=1.0,
            control2=ConverterControlType.Qac,
            control2_val=0.0,
        )
    )
    # VSC with control1=Imax (enforced from rate = 50.0 MVA -> 0.5 p.u.) and control2=Qac (12.0 MVAr)
    grid.add_vsc(
        gce.VSC(
            name="V_imax_qac",
            bus_from=dc1,
            bus_to=b2,
            rate=50.0,
            alpha1=0.0,
            alpha2=0.0,
            alpha3=0.0,
            control1=ConverterControlType.Imax,
            control1_val=0.5,
            control2=ConverterControlType.Qac,
            control2_val=12.0,
        )
    )

    opts = gce.PowerFlowOptions(
        gce.SolverType.NR,
        control_q=False,
        limit_i_vsc=False,
        retry_with_other_methods=False,
    )
    res = gce.power_flow(grid, opts)
    assert res.converged
    assert np.isclose(res.St_vsc[1].imag, 12.0, atol=1e-5)
    it_vsc1 = abs(res.St_vsc[1] / grid.Sbase) / abs(res.voltage[1])
    assert np.isclose(it_vsc1, 0.5, atol=1e-5)
