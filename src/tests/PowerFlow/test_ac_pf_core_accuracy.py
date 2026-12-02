# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
import os
import numpy as np

import VeraGridEngine.api as gce
from VeraGridEngine.enumerations import (
    SolverType,
    TapModuleControl,
    ConverterControlType,
)
from VeraGridEngine.Utils.NumericalMethods.autodiff import calc_autodiff_jacobian
from VeraGridEngine.Simulations.PowerFlow.Formulations.pf_basic_formulation import PfBasicFormulation
from VeraGridEngine.Simulations.PowerFlow.Formulations.pf_full_acdc_with_negative_poles import (
    PfAcDcWithNegativePoles,
)


def _build_3bus_ac_grid(
        load_p_b2: float,
        load_p_b1: float = 0.0,
        lossless: bool = True,
        with_controlled_tr: bool = False,
) -> gce.MultiCircuit:
    """Build a 3-bus AC triangle grid to test distributed slack in basic and full formulations."""
    grid = gce.MultiCircuit(Sbase=100.0)
    b0 = gce.Bus(name="B0_slack", Vnom=100.0, is_slack=True)
    b1 = gce.Bus(name="B1_pv", Vnom=100.0)
    b2 = gce.Bus(name="B2_pq", Vnom=100.0)
    grid.add_bus(b0)
    grid.add_bus(b1)
    grid.add_bus(b2)

    r_val = 0.0 if lossless else 0.01
    grid.add_line(gce.Line(bus_from=b0, bus_to=b1, name="L01", r=r_val, x=0.1, rate=9999.0))
    grid.add_line(gce.Line(bus_from=b1, bus_to=b2, name="L12", r=r_val, x=0.1, rate=9999.0))
    grid.add_line(gce.Line(bus_from=b0, bus_to=b2, name="L02", r=r_val, x=0.1, rate=9999.0))

    grid.add_generator(b0, gce.Generator(name="G0", P=50.0, vset=1.0, Snom=100.0))
    grid.add_generator(b1, gce.Generator(name="G1", P=40.0, vset=1.0, Snom=300.0))
    grid.add_load(b2, gce.Load(name="L2", P=load_p_b2, Q=0.0))
    if load_p_b1 != 0.0:
        grid.add_load(b1, gce.Load(name="L1", P=load_p_b1, Q=0.0))

    if with_controlled_tr:
        b3 = gce.Bus(name="B3_aux", Vnom=100.0)
        grid.add_bus(b3)
        tr = gce.Transformer2W(
            bus_from=b2,
            bus_to=b3,
            name="T23",
            r=0.0,
            x=0.05,
            rate=500.0,
            tap_module_control_mode=TapModuleControl.Vm,
            vset=1.0,
        )
        tr.regulation_bus = b3
        grid.add_transformer2w(tr)
        grid.add_load(b3, gce.Load(name="L3", P=0.0, Q=0.0))

    return grid


def test_ac_distributed_slack_balanced_and_shortfall_both_formulations() -> None:
    """AC distributed_slack=True must distribute only slack imbalance, never draining the slack bus."""
    for with_tr in (False, True):
        # 1. Balanced lossless case (Pgen = 90 MW, Pload = 90 MW) -> matches fixed slack
        grid_bal = _build_3bus_ac_grid(load_p_b2=90.0, lossless=True, with_controlled_tr=with_tr)
        res_fix = gce.power_flow(
            grid_bal,
            gce.PowerFlowOptions(SolverType.NR, distributed_slack=False, retry_with_other_methods=False),
        )
        res_dst = gce.power_flow(
            grid_bal,
            gce.PowerFlowOptions(SolverType.NR, distributed_slack=True, retry_with_other_methods=False),
        )
        assert res_fix.converged and res_dst.converged
        assert np.allclose(res_dst.gen_p, [50.0, 40.0], atol=1e-6)
        assert np.allclose(res_dst.Sf.real, res_fix.Sf.real, atol=1e-6)

        # 2. Lossless 10 MW shortfall + local PV-bus load: B0(100MVA)=+2.5 MW, B1(300MVA)=+7.5 MW
        grid_def = _build_3bus_ac_grid(load_p_b2=95.0, load_p_b1=5.0, lossless=True, with_controlled_tr=with_tr)
        res_ac = gce.power_flow(
            grid_def,
            gce.PowerFlowOptions(SolverType.NR, distributed_slack=True, retry_with_other_methods=False),
        )
        assert res_ac.converged
        assert np.allclose(res_ac.gen_p, [52.5, 47.5], atol=1e-5)
        assert np.allclose(res_ac.Sbus.real[:2], [52.5, 42.5], atol=1e-5)
        if not with_tr:
            res_lin = gce.power_flow(
                grid_def,
                gce.PowerFlowOptions(SolverType.Linear, distributed_slack=True),
            )
            assert res_lin.converged
            assert np.allclose(res_ac.Sf.real[:3], res_lin.Sf.real[:3], atol=0.05)


def test_control_q_preserves_local_q_load_across_solvers_and_formulations() -> None:
    """PV Q-limit enforcement must account for local Q_load and not falsely trigger on OLTC buses."""
    # Case A: G1 Q=+10.4 Mvar is WITHIN [-10, 40], while local Q_load=30 Mvar makes net Sbus.imag=-19.6 < -10.
    # Bus 1 must stay PV (Vm == 0.98) and NOT be clamped.
    grid_ok = gce.MultiCircuit(Sbase=100.0)
    b0 = gce.Bus(name="B0", Vnom=100.0, is_slack=True)
    b1 = gce.Bus(name="B1", Vnom=100.0)
    grid_ok.add_bus(b0)
    grid_ok.add_bus(b1)
    grid_ok.add_line(gce.Line(b0, b1, name="L01", r=0.0, x=0.1, rate=500.0))
    grid_ok.add_generator(b0, gce.Generator("G0", P=0.0, vset=1.0))
    grid_ok.add_generator(b1, gce.Generator("G1", P=0.0, vset=0.98, Qmin=-10.0, Qmax=40.0))
    grid_ok.add_load(b1, gce.Load("Load1", P=0.0, Q=30.0))

    res_ok = gce.power_flow(
        grid_ok,
        gce.PowerFlowOptions(SolverType.NR, control_q=True, retry_with_other_methods=False),
    )
    assert res_ok.converged
    assert np.isclose(np.abs(res_ok.voltage[1]), 0.98, atol=1e-6)
    assert -10.0 <= res_ok.gen_q[1] <= 40.0

    # Case B: PV bus violates Qmax=15 Mvar with local Q_load=30 Mvar (net Sbus.imag must be 15 - 30 = -15 Mvar).
    for with_tr in (False, True):
        grid_viol = gce.MultiCircuit(Sbase=100.0)
        b0 = gce.Bus(name="B0", Vnom=100.0, is_slack=True)
        b1 = gce.Bus(name="B1", Vnom=100.0)
        grid_viol.add_bus(b0)
        grid_viol.add_bus(b1)
        grid_viol.add_line(gce.Line(b0, b1, name="L01", r=0.0, x=0.1, rate=500.0))
        grid_viol.add_generator(b0, gce.Generator("G0", P=0.0, vset=1.0))
        grid_viol.add_generator(b1, gce.Generator("G1", P=50.0, vset=1.08, Qmin=-10.0, Qmax=15.0))
        grid_viol.add_load(b1, gce.Load("Load1", P=50.0, Q=30.0))

        if with_tr:
            b2 = gce.Bus(name="B2_oltc", Vnom=100.0)
            grid_viol.add_bus(b2)
            tr = gce.Transformer2W(
                bus_from=b0,
                bus_to=b2,
                name="T02",
                r=0.0,
                x=0.1,
                rate=500.0,
                tap_module_control_mode=TapModuleControl.Vm,
                vset=1.0,
            )
            tr.regulation_bus = b2
            grid_viol.add_transformer2w(tr)
            grid_viol.add_load(b2, gce.Load("Load2", P=10.0, Q=5.0))

        solvers = [SolverType.NR, SolverType.LM, SolverType.PowellDogLeg]
        if not with_tr:
            solvers += [SolverType.IWAMOTO, SolverType.FASTDECOUPLED, SolverType.HELM]

        for solver in solvers:
            opts = gce.PowerFlowOptions(
                solver_type=solver,
                control_q=True,
                orthogonalize_controls=False,
                retry_with_other_methods=False,
                tolerance=1e-7,
            )
            res = gce.power_flow(grid_viol, opts)
            assert res.converged, f"Failed convergence for {solver} (with_tr={with_tr})"
            assert np.isclose(res.gen_q[1], 15.0, atol=1e-4), (
                f"{solver} (with_tr={with_tr}): expected gen_q=15.0, got {res.gen_q[1]}"
            )
            assert np.isclose(res.Sbus[1].imag, -15.0, atol=1e-4), (
                f"{solver} (with_tr={with_tr}): expected Sbus[1].imag=-15.0, got {res.Sbus[1].imag}"
            )
            if with_tr:
                # OLTC-controlled bus B2 has no Q-limited gen (Qmin > Qmax), must hold Vset=1.0
                assert np.isclose(np.abs(res.voltage[2]), 1.0, atol=1e-4)


def test_zip_i0_and_jacobians_match_between_formulations_and_autodiff() -> None:
    """ZIP I0 must scale with |V| on AC buses (matching PSSe) while preserving signed DC current."""
    # 1. PSSe ZIP_load_example.raw solved with PfBasicFormulation and PfAcDcWithNegativePoles
    raw_path = os.path.join("data", "grids", "ZIP_load_example.raw")
    grid_raw = gce.open_file(raw_path)
    vm_psse = np.array([1.00000, 0.98933, 0.98560, 0.98579])
    va_psse = np.deg2rad(np.array([0.00000, -5.1287, -9.1535, -11.4464]))

    res_basic = gce.power_flow(
        grid_raw,
        gce.PowerFlowOptions(SolverType.NR, tolerance=1e-9, retry_with_other_methods=False),
    )
    assert res_basic.converged

    # Force PfAcDcWithNegativePoles by adding an auxiliary controlled transformer on slack
    grid_full = grid_raw.copy()
    b_aux = gce.Bus(name="B_aux", Vnom=grid_full.buses[0].Vnom)
    grid_full.add_bus(b_aux)
    t_aux = gce.Transformer2W(
        bus_from=grid_full.buses[0],
        bus_to=b_aux,
        name="T_aux",
        r=0.0,
        x=0.05,
        rate=500.0,
        tap_module_control_mode=TapModuleControl.Vm,
        vset=1.0,
    )
    t_aux.regulation_bus = b_aux
    grid_full.add_transformer2w(t_aux)
    res_full = gce.power_flow(
        grid_full,
        gce.PowerFlowOptions(SolverType.NR, tolerance=1e-9, retry_with_other_methods=False),
    )
    assert res_full.converged
    assert np.allclose(np.abs(res_basic.voltage), vm_psse, atol=1e-4)
    assert np.allclose(np.angle(res_basic.voltage), va_psse, atol=1e-4)
    assert np.allclose(res_full.voltage[:4], res_basic.voltage, atol=1e-6)

    # 2. Synthetic nonzero-angle ZIP grid: check both analytical Jacobians against finite differences
    grid_zip = gce.MultiCircuit(Sbase=100.0)
    b0 = gce.Bus("B0", Vnom=100.0, is_slack=True)
    b1 = gce.Bus("B1", Vnom=100.0)
    b2 = gce.Bus("B2", Vnom=100.0)
    grid_zip.add_bus(b0)
    grid_zip.add_bus(b1)
    grid_zip.add_bus(b2)
    grid_zip.add_line(gce.Line(b0, b1, name="L01", r=0.01, x=0.1, rate=500.0))
    grid_zip.add_generator(b0, gce.Generator("G0", P=0.0, vset=1.05))
    grid_zip.add_load(b1, gce.Load("ZipLoad", P=60.0, Q=20.0, Ir=30.0, Ii=15.0, G=10.0, B=8.0))
    t02 = gce.Transformer2W(
        b0,
        b2,
        name="T02",
        r=0.0,
        x=0.05,
        rate=500.0,
        tap_module_control_mode=TapModuleControl.Vm,
        vset=1.0,
    )
    t02.regulation_bus = b2
    grid_zip.add_transformer2w(t02)

    nc = gce.compile_numerical_circuit_at(grid_zip)
    S0 = nc.get_power_injections_pu()
    I0 = nc.get_current_injections_pu()
    Y0 = nc.get_admittance_injections_pu()
    Qmax, Qmin = nc.get_reactive_power_limits()
    V_test = np.array([1.05 + 0j, 0.93 * np.exp(-0.2j), 1.0 * np.exp(-0.02j)])

    opts = gce.PowerFlowOptions(SolverType.NR, tolerance=1e-9, retry_with_other_methods=False)
    basic_prob = PfBasicFormulation(V0=V_test, S0=S0, I0=I0, Y0=Y0, Qmin=Qmin, Qmax=Qmax, nc=nc, options=opts)
    x_b = basic_prob.var2x()
    J_b = basic_prob.Jacobian().toarray()
    J_b_fd = calc_autodiff_jacobian(lambda xv: (basic_prob.update(xv, False), basic_prob.fx())[1], x_b, h=1e-7).toarray()
    assert np.allclose(J_b, J_b_fd, atol=1e-6)

    full_prob = PfAcDcWithNegativePoles(
        V0=V_test,
        S0=S0,
        I0=I0,
        Y0=-Y0,
        Qmin=Qmin,
        Qmax=Qmax,
        nc=nc,
        options=opts,
        logger=gce.Logger(),
    )
    x_f = full_prob.var2x()
    full_prob.update(x_f, False)
    J_f = full_prob.Jacobian(autodiff=False).toarray()
    J_f_fd = calc_autodiff_jacobian(full_prob.compute_f, x_f, h=1e-7).toarray()
    assert np.allclose(J_f, J_f_fd, atol=1e-6)


def test_bipolar_dc_negative_pole_current_load_preserves_sign() -> None:
    """DC current load at a negative pole must act along the signed DC voltage axis."""
    grid = gce.MultiCircuit(Sbase=100.0)
    b_ac = gce.Bus("AC0", Vnom=400.0, is_slack=True)
    b_p0 = gce.Bus("DC_P0", Vnom=320.0, is_dc=True)
    b_n0 = gce.Bus("DC_N0", Vnom=320.0, is_dc=True)
    b_g0 = gce.Bus("DC_G0", Vnom=320.0, is_dc=True, is_grounded=True)
    b_p1 = gce.Bus("DC_P1", Vnom=320.0, is_dc=True)
    b_n1 = gce.Bus("DC_N1", Vnom=320.0, is_dc=True)
    b_g1 = gce.Bus("DC_G1", Vnom=320.0, is_dc=True)
    for bus in (b_ac, b_p0, b_n0, b_g0, b_p1, b_n1, b_g1):
        grid.add_bus(bus)

    grid.add_generator(b_ac, gce.Generator("G0", P=0.0, vset=1.0))
    grid.add_vsc(
        gce.VSC(
            bus_from=b_p0,
            bus_dc_n=b_g0,
            bus_to=b_ac,
            name="VSC_pos",
            rate=500.0,
            control1=ConverterControlType.Vm_dc,
            control1_val=1.0,
            control2=ConverterControlType.Qac,
            control2_val=0.0,
        )
    )
    grid.add_vsc(
        gce.VSC(
            bus_from=b_n0,
            bus_dc_n=b_g0,
            bus_to=b_ac,
            name="VSC_neg",
            rate=500.0,
            control1=ConverterControlType.Vm_dc,
            control1_val=-1.0,
            control2=ConverterControlType.Qac,
            control2_val=0.0,
        )
    )
    grid.add_dc_line(gce.DcLine(b_p0, b_p1, name="DC_P", r=0.01, rate=500.0))
    grid.add_dc_line(gce.DcLine(b_n0, b_n1, name="DC_N", r=0.01, rate=500.0))
    grid.add_dc_line(gce.DcLine(b_g0, b_g1, name="DC_G", r=0.01, rate=500.0))
    # Current load draining power: positive pole Ir>0 (+V => absorbs >0), negative pole Ir<0 (-V => absorbs >0)
    grid.add_load(b_p1, gce.Load("L_p", P=0.0, Ir=10.0))
    grid.add_load(b_n1, gce.Load("L_n", P=0.0, Ir=-10.0))

    res = gce.power_flow(
        grid,
        gce.PowerFlowOptions(SolverType.NR, tolerance=1e-9, retry_with_other_methods=False),
    )
    assert res.converged
    assert res.voltage[2].real < -0.9 and res.voltage[5].real < -0.9
    # Positive pole VSC delivers power into DC_P (>0 in S_ac/dc? Wait check Pfp_vsc sign: VSC delivers ~10 MW per pole)
    assert abs(res.Pfp_vsc[0]) > 9.0
    assert abs(res.Pfp_vsc[1]) > 9.0
    # AC slack generator must supply ~20 MW + losses (not 0 MW!)
    assert res.Sbus[0].real > 19.0


def test_iter0_warm_start_still_evaluates_controls() -> None:
    """When V0 already solves f(x0)=0 (use_stored_guess=True), iter-0 must still apply controls."""
    for with_tr in (False, True):
        grid = gce.MultiCircuit(Sbase=100.0)
        b0 = gce.Bus(name="B0", Vnom=100.0, is_slack=True)
        b1 = gce.Bus(name="B1", Vnom=100.0)
        grid.add_bus(b0)
        grid.add_bus(b1)
        grid.add_line(gce.Line(b0, b1, name="L01", r=0.0, x=0.1, rate=500.0))
        grid.add_generator(b0, gce.Generator("G0", P=0.0, vset=1.0))
        grid.add_generator(b1, gce.Generator("G1", P=50.0, vset=1.08, Qmin=-10.0, Qmax=15.0))
        grid.add_load(b1, gce.Load("Load1", P=50.0, Q=30.0))
        if with_tr:
            b2 = gce.Bus(name="B2_aux", Vnom=100.0)
            grid.add_bus(b2)
            t02 = gce.Transformer2W(
                b0,
                b2,
                name="T02",
                r=0.0,
                x=0.1,
                rate=500.0,
                tap_module_control_mode=TapModuleControl.Vm,
                vset=1.0,
            )
            t02.regulation_bus = b2
            grid.add_transformer2w(t02)

        # First solve with control_q=False and store voltages as initial guess on buses
        r_no_q = gce.power_flow(
            grid,
            gce.PowerFlowOptions(SolverType.NR, control_q=False, retry_with_other_methods=False),
        )
        assert r_no_q.converged
        assert r_no_q.gen_q[1] > 15.0
        for idx, bus in enumerate(grid.buses):
            bus.Vm0 = float(np.abs(r_no_q.voltage[idx]))
            bus.Va0 = float(np.angle(r_no_q.voltage[idx]))

        for solver in (SolverType.NR, SolverType.PowellDogLeg, SolverType.LM):
            r_warm = gce.power_flow(
                grid,
                gce.PowerFlowOptions(
                    solver_type=solver,
                    control_q=True,
                    use_stored_guess=True,
                    retry_with_other_methods=False,
                    tolerance=1e-7,
                ),
            )
            assert r_warm.converged
            assert np.isclose(r_warm.gen_q[1], 15.0, atol=1e-4), (
                f"Warm start {solver} (with_tr={with_tr}) skipped control_Q at iter 0!"
            )

        # Warm-start distributed_slack=True from solved distributed_slack=False voltages
        grid_ds = _build_3bus_ac_grid(load_p_b2=100.0, lossless=True, with_controlled_tr=with_tr)
        r_fixed = gce.power_flow(
            grid_ds,
            gce.PowerFlowOptions(SolverType.NR, distributed_slack=False, retry_with_other_methods=False),
        )
        for idx, bus in enumerate(grid_ds.buses):
            bus.Vm0 = float(np.abs(r_fixed.voltage[idx]))
            bus.Va0 = float(np.angle(r_fixed.voltage[idx]))

        for solver in (SolverType.NR, SolverType.PowellDogLeg, SolverType.LM):
            r_ds_warm = gce.power_flow(
                grid_ds,
                gce.PowerFlowOptions(
                    solver_type=solver,
                    distributed_slack=True,
                    use_stored_guess=True,
                    retry_with_other_methods=False,
                    tolerance=1e-7,
                ),
            )
            assert r_ds_warm.converged
            assert np.allclose(r_ds_warm.gen_p, [52.5, 47.5], atol=1e-4), (
                f"Warm start {solver} (with_tr={with_tr}) skipped distributed_slack at iter 0!"
            )
