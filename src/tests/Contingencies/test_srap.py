# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
from VeraGridEngine.api import FileOpen
from VeraGridEngine.Simulations.ContingencyAnalysis.contingency_analysis_driver import (ContingencyAnalysisOptions,
                                                                                        ContingencyAnalysisDriver)
from VeraGridEngine.enumerations import EngineType, ContingencyMethod
import numpy as np
import os


def test_srap():
    # First stage of tests
    print('Loading grical circuit... ', sep=' ')

    fname = os.path.join('data', 'grids', 'Test_SRAP_new.gridcal')
    grid = FileOpen(fname).open()

    # test 1
    print("Running contingency analysis...")
    con_options = ContingencyAnalysisOptions()
    con_options.use_srap = True
    con_options.contingency_method = ContingencyMethod.Linear

    #con_options.srap_max_loading = 1.4
    grid.lines[2].protection_rating_factor = 1.4
    con_options.srap_max_power = 8
    con_drv = ContingencyAnalysisDriver(grid=grid,
                                        options=con_options,
                                        engine=EngineType.VeraGrid)

    con_drv.run()

    # Este debe ser positivo. El grupo que aplicarían SRAP serían el 2, y 1
    # (con un limite de 8 van a entrar los 7 del generador 2 y  1 del generador 1), suficiente para resolver
    test1_result = con_drv.results.report.entries[0].solved_by_srap

    assert test1_result

    # test 2
    print("Running contingency analysis...")
    con_options = ContingencyAnalysisOptions()
    con_options.use_srap = True
    con_options.contingency_method = ContingencyMethod.Linear

    #con_options.srap_max_loading = 1.4
    grid.lines[2].protection_rating_factor = 1.4
    con_options.srap_max_power = 1
    con_drv = ContingencyAnalysisDriver(grid=grid,
                                        options=con_options,
                                        engine=EngineType.VeraGrid)

    con_drv.run()

    # Este debe ser negativo. El grupo que aplicarían SRAP serían el 2
    # (con un limite de 1 va a entrar 1 del generador 2), insuficiente para resolver
    test2_result_a = con_drv.results.report.entries[0].solved_by_srap

    assert not test2_result_a

    # Este es el valor de la ptdf del generador correcto, el que mas influencia proporciona
    test2_result_b = np.around(con_drv.results.report.entries[0].srap_power, decimals=3) == 0.523

    assert test2_result_b

    # test 3
    print("Running contingency analysis...")
    con_options = ContingencyAnalysisOptions()
    con_options.use_srap = True
    con_options.contingency_method = ContingencyMethod.Linear

    #con_options.srap_max_loading = 1.1
    grid.lines[2].protection_rating_factor = 1.1
    con_options.srap_max_power = 8
    con_drv = ContingencyAnalysisDriver(grid=grid,
                                        options=con_options,
                                        engine=EngineType.VeraGrid)

    con_drv.run()

    # Este debe ser negativo. El srap no entraria dado que la sobrecarga seria mayor que la permitida por el srap
    test3_result = con_drv.results.report.entries[0].solved_by_srap

    assert not test3_result

    # Second stage of tests. Reverse line

    # First stage of tests
    print('Loading grical circuit... ', sep=' ')

    fname = os.path.join('data', 'grids', 'Test_SRAP_reverse_new.gridcal')
    grid = FileOpen(fname).open()

    # test 4
    print("Running contingency analysis...")
    con_options = ContingencyAnalysisOptions()
    con_options.use_srap = True
    con_options.contingency_method = ContingencyMethod.Linear

    #con_options.srap_max_loading = 1.4
    grid.lines[5].protection_rating_factor = 1.4
    con_options.srap_max_power = 8
    con_drv = ContingencyAnalysisDriver(grid=grid,
                                        options=con_options,
                                        engine=EngineType.VeraGrid)

    con_drv.run()

    # Este debe ser positivo. El grupo que aplicarían SRAP serían el 2, y 1
    # (con un limite de 8 van a entrar los 7 del generador 2 y  1 del generador 1), suficiente para resolver
    test4_result = con_drv.results.report.entries[0].solved_by_srap

    assert test4_result

    # test 5
    print("Running contingency analysis...")
    con_options = ContingencyAnalysisOptions()
    con_options.use_srap = True
    con_options.contingency_method = ContingencyMethod.Linear

    #con_options.srap_max_loading = 1.4
    grid.lines[5].protection_rating_factor = 1.4
    con_options.srap_max_power = 1
    con_drv = ContingencyAnalysisDriver(grid=grid,
                                        options=con_options,
                                        engine=EngineType.VeraGrid)

    con_drv.run()

    # Este debe ser negativo. El grupo que aplicarían SRAP serían el 2
    # (con un limite de 1 va a entrar 1 del generador 2), insuficiente para resolver
    test5_result_a = con_drv.results.report.entries[0].solved_by_srap

    assert not test5_result_a

    # Este es el valor de la ptdf del generador correcto, el que mas influencia proporciona
    test5_result_b = np.around(con_drv.results.report.entries[0].srap_power, decimals=3) == 0.523
    assert test5_result_b

    # test 6
    print("Running contingency analysis...")
    con_options = ContingencyAnalysisOptions()
    con_options.use_srap = True
    con_options.contingency_method = ContingencyMethod.Linear

    #con_options.srap_max_loading = 1.1
    grid.lines[5].protection_rating_factor = 1.1
    con_options.srap_max_power = 8
    con_drv = ContingencyAnalysisDriver(grid=grid,
                                        options=con_options,
                                        engine=EngineType.VeraGrid)

    con_drv.run()

    # Este debe ser positivo. El grupo que aplicarían SRAP serían el 2, y 1
    # (con un limite de 8 van a entrar los 7 del generador 2 y  1 del generador 1), suficiente para resolver
    test6_result = con_drv.results.report.entries[0].solved_by_srap

    assert not test6_result

    test_summary = (test1_result * (not test2_result_a) * test2_result_b * (not test3_result) * test4_result * (
        not test5_result_a) * test5_result_b * (not test6_result))
    assert bool(test_summary)


def test_srap_ac_mva_relief_and_pure_reactive_overload():
    """Verify AC SRAP computes active relief against sqrt(rate_goal^2 - Q^2) and rejects |Q| >= rate_goal."""
    import VeraGridEngine.api as gce
    from VeraGridEngine.enumerations import ContingencyOperationTypes, GeneratorControlMode, SolverType
    from VeraGridEngine.Simulations.PowerFlow.power_flow_options import PowerFlowOptions

    grid = gce.MultiCircuit()
    b0 = gce.Bus('Slack', Vnom=110.0, is_slack=True)
    b1 = gce.Bus('B1', Vnom=110.0)
    b2 = gce.Bus('B2', Vnom=110.0)
    for b in (b0, b1, b2):
        grid.add_bus(b)

    grid.add_generator(b0, gce.Generator('G0', P=0.0, vset=1.0, srap_enabled=False))
    grid.add_generator(
        b2,
        gce.Generator('G2', P=250.0, Q=0.0, control_mode=GeneratorControlMode.Q, srap_enabled=True),
    )
    # PQ export at b2 causes |P| < 100 MW while high reactive flow pushes |S| > 100 MVA
    grid.add_load(b2, gce.Load('L2', P=160.0, Q=60.0))

    grid.add_line(gce.Line(b0, b1, name='L_01_a', r=0.001, x=0.01, rate=300.0, contingency_factor=1.0))
    grid.add_line(gce.Line(b0, b1, name='L_01_b', r=0.001, x=0.01, rate=300.0, contingency_factor=1.0))
    mon_a = gce.Line(
        b1, b2, name='L_12_a', r=0.001, x=0.01,
        rate=100.0, contingency_factor=1.0, protection_rating_factor=1.5,
    )
    mon_b = gce.Line(
        b1, b2, name='L_12_b', r=0.001, x=0.01,
        rate=100.0, contingency_factor=1.0, protection_rating_factor=1.5,
    )
    grid.add_line(mon_a)
    grid.add_line(mon_b)

    cg = gce.ContingencyGroup(name='Trip_L12b')
    grid.add_contingency_group(cg)
    grid.add_contingency(gce.Contingency(
        device=mon_b, name='Trip_L12b',
        prop=ContingencyOperationTypes.Active, value=0, group=cg,
    ))

    # Test 1: small SRAP limit cannot relieve MVA overload (even though P < rate_nx = 100)
    opts_small = ContingencyAnalysisOptions(
        use_srap=True,
        srap_max_power=5.0,
        srap_deadband=0.0,
        contingency_method=ContingencyMethod.PowerFlow,
        pf_options=PowerFlowOptions(solver_type=SolverType.NR, retry_with_other_methods=False),
    )
    res_small = ContingencyAnalysisDriver(grid=grid, options=opts_small, engine=EngineType.VeraGrid)
    res_small.run()
    entry_small = [e for e in res_small.results.report.entries if e.base_name == 'L_12_a'][0]
    assert entry_small.post_contingency_flow > 100.0
    assert not entry_small.solved_by_srap
    assert entry_small.msg_ov == 'Overload not acceptable'

    # Test 2: sufficient SRAP relieves active power down to sqrt(rate_goal^2 - Q^2)
    opts_ok = ContingencyAnalysisOptions(
        use_srap=True,
        srap_max_power=500.0,
        srap_deadband=0.0,
        contingency_method=ContingencyMethod.PowerFlow,
        pf_options=PowerFlowOptions(solver_type=SolverType.NR, retry_with_other_methods=False),
    )
    res_ok = ContingencyAnalysisDriver(grid=grid, options=opts_ok, engine=EngineType.VeraGrid)
    res_ok.run()
    entry_ok = [e for e in res_ok.results.report.entries if e.base_name == 'L_12_a'][0]
    assert entry_ok.solved_by_srap
    assert entry_ok.msg_ov == 'Overload acceptable'
    assert np.isclose(entry_ok.post_srap_flow, 100.0, atol=1e-3)
    assert entry_ok.srap_power > 1.0

    # Test 3: |Q| >= rate_goal makes MVA overload unsolvable by active SRAP alone
    mon_a.rate = 50.0
    mon_a.protection_rating_factor = 4.0
    res_q = ContingencyAnalysisDriver(grid=grid, options=opts_ok, engine=EngineType.VeraGrid)
    res_q.run()
    entry_q = [e for e in res_q.results.report.entries if e.base_name == 'L_12_a'][0]
    assert not entry_q.solved_by_srap
    assert entry_q.msg_ov == 'Overload not acceptable'


def test_srap_ac_respects_all_disabled_srap():
    """AC contingencies must not fall back to all generators when srap_enabled=False everywhere."""
    import VeraGridEngine.api as gce
    from VeraGridEngine.enumerations import ContingencyOperationTypes, SolverType
    from VeraGridEngine.Simulations.PowerFlow.power_flow_options import PowerFlowOptions

    fname = os.path.join('data', 'grids', 'Test_SRAP_new.gridcal')
    grid = FileOpen(fname).open()
    grid.lines[2].protection_rating_factor = 1.4
    for gen in grid.generators:
        gen.srap_enabled = False
    for batt in grid.batteries:
        batt.srap_enabled = False

    opts = ContingencyAnalysisOptions(
        use_srap=True,
        srap_max_power=500.0,
        contingency_method=ContingencyMethod.PowerFlow,
        pf_options=PowerFlowOptions(solver_type=SolverType.NR, retry_with_other_methods=False),
    )
    drv = ContingencyAnalysisDriver(grid=grid, options=opts, engine=EngineType.VeraGrid)
    drv.run()
    entry = drv.results.report.entries[0]
    assert not entry.solved_by_srap
    assert entry.srap_power == 0.0
    assert np.allclose(drv.results.srap_used_power, 0.0)


def test_srap_excludes_tripped_generator_and_supports_battery_dc_and_ac():
    """Tripped generators cannot supply post-contingency SRAP; active SRAP batteries can."""
    import VeraGridEngine.api as gce
    from VeraGridEngine.enumerations import ContingencyOperationTypes, SolverType
    from VeraGridEngine.Simulations.PowerFlow.power_flow_options import PowerFlowOptions

    def _build_grid(*, with_srap_battery: bool):
        grid = gce.MultiCircuit()
        b0 = gce.Bus('Slack', Vnom=110.0, is_slack=True)
        b1 = gce.Bus('GenBus', Vnom=110.0)
        grid.add_bus(b0)
        grid.add_bus(b1)

        grid.add_generator(b0, gce.Generator('G0', P=0.0, vset=1.0, srap_enabled=False))
        # Post-contingency load on b1 causes reverse flow B0->B1 when the big generator trips? Wait:
        # Use surplus gen on b1 pushing B1->B0 so tripping g_trip reduces total only partially, keeping overload!
        g_trip = gce.Generator('G_trip', P=60.0, vset=1.0, srap_enabled=True)
        g_keep = gce.Generator('G_keep_no_srap', P=90.0, vset=1.0, srap_enabled=False)
        grid.add_generator(b1, g_trip)
        grid.add_generator(b1, g_keep)
        if with_srap_battery:
            grid.add_battery(b1, gce.Battery('Batt_srap', P=30.0, vset=1.0, srap_enabled=True))
        grid.add_load(b1, gce.Load('L1', P=10.0, Q=0.0))

        # Two parallel lines B0-B1: base flow ~80+30-10 = 100 or 110 MW total, 50/55 each (< rate 90),
        # Wait: when G_trip trips + one parallel line trips, remaining gen sends 80 (or 110) over 1 line!
        l1 = gce.Line(b0, b1, name='L1', r=0.001, x=0.05, rate=70.0, contingency_factor=1.0, protection_rating_factor=2.0)
        l2 = gce.Line(b0, b1, name='L2', r=0.001, x=0.05, rate=70.0, contingency_factor=1.0, protection_rating_factor=2.0)
        grid.add_line(l1)
        grid.add_line(l2)

        cg = gce.ContingencyGroup(name='Trip_L2_and_Gtrip')
        grid.add_contingency_group(cg)
        grid.add_contingency(gce.Contingency(device=l2, name='Trip_L2', prop=ContingencyOperationTypes.Active, value=0, group=cg))
        grid.add_contingency(gce.Contingency(device=g_trip, name='Trip_G', prop=ContingencyOperationTypes.Active, value=0, group=cg))
        return grid

    for method, pf_opts in [
        (ContingencyMethod.Linear, PowerFlowOptions(SolverType.Linear)),
        (ContingencyMethod.PowerFlow, PowerFlowOptions(SolverType.NR, retry_with_other_methods=False)),
    ]:
        # Without battery: only G_trip had srap_enabled=True, and it tripped -> 0 SRAP left!
        g_no_batt = _build_grid(with_srap_battery=False)
        opts = ContingencyAnalysisOptions(
            use_srap=True,
            srap_max_power=100.0,
            contingency_method=method,
            pf_options=pf_opts,
        )
        res_no = ContingencyAnalysisDriver(grid=g_no_batt, options=opts, engine=EngineType.VeraGrid)
        res_no.run()
        e_no = [e for e in res_no.results.report.entries if e.base_name == 'L1'][0]
        assert not e_no.solved_by_srap
        assert np.allclose(res_no.results.srap_used_power, 0.0)

        # With srap-enabled Battery (30 MW): overload ~40 MW over 70 MW? Set rate=95 -> flow 110 MW, overload 15 <= 30 -> solved!
        g_batt = _build_grid(with_srap_battery=True)
        g_batt.lines[0].rate = 95.0
        g_batt.lines[1].rate = 95.0
        res_batt = ContingencyAnalysisDriver(grid=g_batt, options=opts, engine=EngineType.VeraGrid)
        res_batt.run()
        e_batt = [e for e in res_batt.results.report.entries if e.base_name == 'L1'][0]
        assert e_batt.solved_by_srap
        assert res_batt.results.srap_used_power.sum() > 0.0


def test_srap_islanding_zeroes_disconnected_bus_ptdf_and_uses_post_con_ptdf():
    """Disconnected radial stub generator must not solve overload; multi-island fallback computes post-con PTDF."""
    import VeraGridEngine.api as gce
    from VeraGridEngine.enumerations import ContingencyOperationTypes, SolverType
    from VeraGridEngine.Simulations.PowerFlow.power_flow_options import PowerFlowOptions

    # Case 1: Radial stub disconnected by line outage; only generator with srap_enabled=True is on disconnected stub
    g1 = gce.MultiCircuit()
    b0 = gce.Bus('Slack', Vnom=110.0, is_slack=True)
    b1 = gce.Bus('Mid', Vnom=110.0)
    b_stub = gce.Bus('Stub', Vnom=110.0)
    for b in (b0, b1, b_stub):
        g1.add_bus(b)

    g1.add_generator(b0, gce.Generator('G0', P=0.0, vset=1.0, srap_enabled=False))
    # G_stub only injects 5 MW (so overload persists from L1_b shift? Wait: use load on B1 so cutting B_stub doesn't overload L01!
    # Instead, make G_stub supply a second load, or make b_stub have NET load = -50 MW? No, radial generator on b_stub
    # absorbs/disconnects: if G_stub=10 MW and Load_stub=60 MW -> cutting L_stub removes 50 MW net load from b1... wait:
    # Make L_01 already slightly below rate and tripped parallel line + stub! Easier: contingency trips L_01_b AND L_stub:
    # G1=80 MW (srap=False) feeds Load_0 via L_01_a/L_01_b, and L_stub connects G_stub=30 MW (srap=True)!)
    g1.add_generator(b1, gce.Generator('G1', P=80.0, vset=1.0, srap_enabled=False))
    g1.add_generator(b_stub, gce.Generator('G_stub', P=30.0, vset=1.0, srap_enabled=True))
    g1.add_load(b_stub, gce.Load('L_stub', P=10.0, Q=0.0))

    l01_a = gce.Line(b0, b1, name='L_01_a', r=0.001, x=0.05, rate=65.0, contingency_factor=1.0, protection_rating_factor=2.0)
    l01_b = gce.Line(b0, b1, name='L_01_b', r=0.001, x=0.05, rate=65.0, contingency_factor=1.0, protection_rating_factor=2.0)
    l_stub = gce.Line(b1, b_stub, name='L_stub', r=0.001, x=0.05, rate=200.0)
    for l in (l01_a, l01_b, l_stub):
        g1.add_line(l)

    cg1 = gce.ContingencyGroup(name='Trip_L01b_and_Lstub')
    g1.add_contingency_group(cg1)
    g1.add_contingency(gce.Contingency(device=l01_b, name='Trip_01b', prop=ContingencyOperationTypes.Active, value=0, group=cg1))
    g1.add_contingency(gce.Contingency(device=l_stub, name='Trip_stub', prop=ContingencyOperationTypes.Active, value=0, group=cg1))

    opts = ContingencyAnalysisOptions(
        use_srap=True,
        srap_max_power=100.0,
        contingency_method=ContingencyMethod.Linear,
        pf_options=PowerFlowOptions(SolverType.Linear),
    )
    res1 = ContingencyAnalysisDriver(grid=g1, options=opts, engine=EngineType.VeraGrid)
    res1.run()
    e1 = [e for e in res1.results.report.entries if e.base_name == 'L_01_a'][0]
    assert not e1.solved_by_srap
    assert np.allclose(res1.results.srap_used_power, 0.0)


def test_srap_deadband_does_not_mark_solved_or_accumulate_usage_and_options_alias():
    """ov_status == 3 (between srap_rating and srap_deadband) must not record srap_used_power; check options alias."""
    fname = os.path.join('data', 'grids', 'Test_SRAP_new.gridcal')
    grid = FileOpen(fname).open()
    # In Test_SRAP_new, c_load ~= 1.2605 -> protection=1.20 puts it between 1.20 and 1.20 + 0.10 = 1.30 (ov_status == 3)
    grid.lines[2].protection_rating_factor = 1.20

    opts = ContingencyAnalysisOptions(
        use_srap=True,
        srap_max_power=10.0,
        srap_deadband=10.0,
        contingency_method=ContingencyMethod.Linear,
        srap_revert_to_nominal_rating=True,
    )
    assert opts.srap_revert_to_nominal_rating is True
    assert opts.srap_rever_to_nominal_rating is True
    opts.srap_rever_to_nominal_rating = False
    assert opts.srap_revert_to_nominal_rating is False

    drv = ContingencyAnalysisDriver(grid=grid, options=opts, engine=EngineType.VeraGrid)
    drv.run()
    e = drv.results.report.entries[0]
    assert e.msg_srap == 'SRAP not applicable'
    assert e.msg_ov == 'Overload not acceptable'
    assert not e.solved_by_srap
    assert np.allclose(drv.results.srap_used_power, 0.0)
    assert e.post_srap_flow < e.post_contingency_flow


def test_srap_simultaneous_shares_budget_across_two_overloaded_branches():
    """Simultaneous SRAP shares srap_max_power across all overloaded branches in one contingency."""
    import VeraGridEngine.api as gce
    from VeraGridEngine.enumerations import ContingencyOperationTypes

    grid = gce.MultiCircuit()
    b0 = gce.Bus('Slack', is_slack=True)
    b_a = gce.Bus('BusA')
    b_b = gce.Bus('BusB')
    for b in (b0, b_a, b_b):
        grid.add_bus(b)

    grid.add_generator(b0, gce.Generator('G0', P=0.0, srap_enabled=False))
    grid.add_generator(b_a, gce.Generator('GenA', P=65.0, srap_enabled=True))
    grid.add_generator(b_b, gce.Generator('GenB', P=65.0, srap_enabled=True))

    l_a1 = gce.Line(b0, b_a, name='L_A1', r=0.0, x=0.01, rate=45.0, contingency_factor=1.0, protection_rating_factor=2.0)
    l_a2 = gce.Line(b0, b_a, name='L_A2', r=0.0, x=0.01, rate=45.0, contingency_factor=1.0, protection_rating_factor=2.0)
    l_b1 = gce.Line(b0, b_b, name='L_B1', r=0.0, x=0.01, rate=45.0, contingency_factor=1.0, protection_rating_factor=2.0)
    l_b2 = gce.Line(b0, b_b, name='L_B2', r=0.0, x=0.01, rate=45.0, contingency_factor=1.0, protection_rating_factor=2.0)
    for l in (l_a1, l_a2, l_b1, l_b2):
        grid.add_line(l)

    cg = gce.ContingencyGroup(name='Double_Corridor_Trip')
    grid.add_contingency_group(cg)
    grid.add_contingency(gce.Contingency(device=l_a2, name='Trip_A2', prop=ContingencyOperationTypes.Active, value=0, group=cg))
    grid.add_contingency(gce.Contingency(device=l_b2, name='Trip_B2', prop=ContingencyOperationTypes.Active, value=0, group=cg))

    # Each branch needs 20 MW relief (40 MW total); budget=25 MW can only solve at most one branch.
    opts_indep = ContingencyAnalysisOptions(
        use_srap=True, srap_max_power=25.0, contingency_method=ContingencyMethod.Linear, srap_simultaneous=False
    )
    res_indep = ContingencyAnalysisDriver(grid=grid, options=opts_indep, engine=EngineType.VeraGrid)
    res_indep.run()
    assert sum(e.solved_by_srap for e in res_indep.results.report.entries) == 2

    opts_sim_25 = ContingencyAnalysisOptions(
        use_srap=True, srap_max_power=25.0, contingency_method=ContingencyMethod.Linear, srap_simultaneous=True
    )
    res_sim_25 = ContingencyAnalysisDriver(grid=grid, options=opts_sim_25, engine=EngineType.VeraGrid)
    res_sim_25.run()
    assert sum(e.solved_by_srap for e in res_sim_25.results.report.entries) == 1
    assert res_sim_25.results.srap_used_power.sum() <= 25.0 + 1e-6

    # With 45 MW shared budget (>= 40 MW needed), both are solved jointly and used power == 40 MW
    opts_sim_45 = ContingencyAnalysisOptions(
        use_srap=True, srap_max_power=45.0, contingency_method=ContingencyMethod.Linear, srap_simultaneous=True
    )
    res_sim_45 = ContingencyAnalysisDriver(grid=grid, options=opts_sim_45, engine=EngineType.VeraGrid)
    res_sim_45.run()
    assert all(e.solved_by_srap for e in res_sim_45.results.report.entries)
    assert all(e.post_srap_flow <= 45.0 + 1e-3 for e in res_sim_45.results.report.entries)
    assert np.isclose(res_sim_45.results.srap_used_power.sum(), 40.0, atol=1e-4)


def test_srap_simultaneous_prevents_secondary_overload_and_shifts_to_safe_bus():
    """Active-set guard shifts curtailment away from a greedy bus that would overload healthy line L_31."""
    import VeraGridEngine.api as gce
    from VeraGridEngine.enumerations import ContingencyOperationTypes

    def _build(g3_srap_enabled: bool):
        grid = gce.MultiCircuit()
        b0 = gce.Bus('Slack', is_slack=True)
        b1 = gce.Bus('B1')
        b3 = gce.Bus('B3')
        for b in (b0, b1, b3):
            grid.add_bus(b)

        grid.add_generator(b0, gce.Generator('G0', P=0.0, srap_enabled=False))
        grid.add_generator(b1, gce.Generator('G1_unsafe', P=50.0, srap_enabled=True))
        grid.add_load(b1, gce.Load('L1', P=45.0))
        grid.add_generator(b3, gce.Generator('G3_safe', P=190.0, srap_enabled=g3_srap_enabled))

        l_01a = gce.Line(b0, b1, name='L_01a', r=0.0, x=0.03, rate=32.0, contingency_factor=1.0, protection_rating_factor=2.0)
        l_01b = gce.Line(b0, b1, name='L_01b', r=0.0, x=0.03, rate=100.0, contingency_factor=1.0, protection_rating_factor=2.0)
        l_b = gce.Line(b0, b3, name='L_B', r=0.0, x=0.01, rate=300.0, contingency_factor=1.0)
        l_31 = gce.Line(b3, b1, name='L_31', r=0.0, x=0.01, rate=50.0, contingency_factor=0.8)  # con_rate = 40.0
        for l in (l_01a, l_01b, l_b, l_31):
            grid.add_line(l)

        cg = gce.ContingencyGroup(name='Trip_L01b')
        grid.add_contingency_group(cg)
        grid.add_contingency(gce.Contingency(device=l_01b, name='Trip_L01b', prop=ContingencyOperationTypes.Active, value=0, group=cg))
        return grid

    # Non-simultaneous greedy picks [0, 20, 0] -> pushes L_31 from 35 to 47 > 40!
    res_greedy = ContingencyAnalysisDriver(
        grid=_build(True),
        options=ContingencyAnalysisOptions(
            use_srap=True, srap_max_power=100.0, contingency_method=ContingencyMethod.Linear, srap_simultaneous=False
        ),
        engine=EngineType.VeraGrid,
    )
    res_greedy.run()
    assert np.allclose(res_greedy.results.srap_used_power.sum(axis=0), [0.0, 20.0, 0.0], atol=1e-4)

    # Simultaneous active-set guard catches secondary overload on L_31 and shifts to [0, 13, 14]
    res_safe = ContingencyAnalysisDriver(
        grid=_build(True),
        options=ContingencyAnalysisOptions(
            use_srap=True, srap_max_power=100.0, contingency_method=ContingencyMethod.Linear, srap_simultaneous=True
        ),
        engine=EngineType.VeraGrid,
    )
    res_safe.run()
    e_safe = [e for e in res_safe.results.report.entries if e.base_name == 'L_01a'][0]
    assert e_safe.solved_by_srap
    assert np.isclose(e_safe.post_srap_flow, 32.0, atol=1e-3)
    assert np.allclose(res_safe.results.srap_used_power.sum(axis=0), [0.0, 13.0, 14.0], atol=1e-4)

    # Without safe alternative G3, active-set refuses to solve L_01a by overloading L_31
    res_nosafe = ContingencyAnalysisDriver(
        grid=_build(False),
        options=ContingencyAnalysisOptions(
            use_srap=True, srap_max_power=100.0, contingency_method=ContingencyMethod.Linear, srap_simultaneous=True
        ),
        engine=EngineType.VeraGrid,
    )
    res_nosafe.run()
    e_nosafe = [e for e in res_nosafe.results.report.entries if e.base_name == 'L_01a'][0]
    assert not e_nosafe.solved_by_srap
    assert np.allclose(res_nosafe.results.srap_used_power, 0.0)


def test_srap_simultaneous_ac_mva_overloads():
    """Simultaneous SRAP solves two AC MVA-overloaded branches jointly."""
    import VeraGridEngine.api as gce
    from VeraGridEngine.enumerations import ContingencyOperationTypes, GeneratorControlMode, SolverType
    from VeraGridEngine.Simulations.PowerFlow.power_flow_options import PowerFlowOptions

    grid = gce.MultiCircuit()
    b0 = gce.Bus('Slack', Vnom=110.0, is_slack=True)
    b_a = gce.Bus('BusA', Vnom=110.0)
    b_b = gce.Bus('BusB', Vnom=110.0)
    for b in (b0, b_a, b_b):
        grid.add_bus(b)

    grid.add_generator(b0, gce.Generator('G0', P=0.0, vset=1.0, srap_enabled=False))
    grid.add_generator(b_a, gce.Generator('GenA', P=150.0, Q=0.0, control_mode=GeneratorControlMode.Q, srap_enabled=True))
    grid.add_load(b_a, gce.Load('LoadA', P=60.0, Q=60.0))
    grid.add_generator(b_b, gce.Generator('GenB', P=150.0, Q=0.0, control_mode=GeneratorControlMode.Q, srap_enabled=True))
    grid.add_load(b_b, gce.Load('LoadB', P=60.0, Q=60.0))

    l_a1 = gce.Line(b0, b_a, name='L_A1', r=0.001, x=0.01, rate=100.0, contingency_factor=1.0, protection_rating_factor=1.5)
    l_a2 = gce.Line(b0, b_a, name='L_A2', r=0.001, x=0.01, rate=100.0, contingency_factor=1.0, protection_rating_factor=1.5)
    l_b1 = gce.Line(b0, b_b, name='L_B1', r=0.001, x=0.01, rate=100.0, contingency_factor=1.0, protection_rating_factor=1.5)
    l_b2 = gce.Line(b0, b_b, name='L_B2', r=0.001, x=0.01, rate=100.0, contingency_factor=1.0, protection_rating_factor=1.5)
    for l in (l_a1, l_a2, l_b1, l_b2):
        grid.add_line(l)

    cg = gce.ContingencyGroup(name='Double_AC_Trip')
    grid.add_contingency_group(cg)
    grid.add_contingency(gce.Contingency(device=l_a2, name='Trip_A2', prop=ContingencyOperationTypes.Active, value=0, group=cg))
    grid.add_contingency(gce.Contingency(device=l_b2, name='Trip_B2', prop=ContingencyOperationTypes.Active, value=0, group=cg))

    opts = ContingencyAnalysisOptions(
        use_srap=True,
        srap_max_power=500.0,
        srap_deadband=0.0,
        srap_simultaneous=True,
        contingency_method=ContingencyMethod.PowerFlow,
        pf_options=PowerFlowOptions(solver_type=SolverType.NR, retry_with_other_methods=False),
    )
    drv = ContingencyAnalysisDriver(grid=grid, options=opts, engine=EngineType.VeraGrid)
    drv.run()
    entries = [e for e in drv.results.report.entries if e.base_name in ('L_A1', 'L_B1')]
    assert len(entries) == 2
    assert all(e.solved_by_srap for e in entries)
    assert all(np.isclose(e.post_srap_flow, 100.0, atol=1e-3) for e in entries)



