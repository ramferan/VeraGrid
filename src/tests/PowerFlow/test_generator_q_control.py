# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
import os
from VeraGridEngine.api import *


def test_q_control_true() -> None:
    """
    Test that when the Q control is enabled the Q limits are respected
    """
    fname = os.path.join('data', 'grids', 'IEEE57.gridcal')
    main_circuit = FileOpen(fname).open()

    for solver_type in [SolverType.NR, SolverType.IWAMOTO, SolverType.LM, SolverType.FASTDECOUPLED]:

        options = PowerFlowOptions(solver_type,
                                   control_q=True,
                                   retry_with_other_methods=False)

        power_flow = PowerFlowDriver(main_circuit, options)
        power_flow.run()

        nc = compile_numerical_circuit_at(main_circuit)
        indices = nc.get_simulation_indices()
        Qmax_bus, Qmin_bus = nc.get_reactive_power_limits()
        assert power_flow.results.converged

        vm = np.abs(power_flow.results.voltage)
        qfixed_bus = nc.bus_data.q_fixed - (nc.bus_data.ii_fixed + nc.bus_data.b_fixed * vm) * vm
        tol = 1e-4  # tolerance of the comparison

        for i in indices.pv:
            Q_ctrl = power_flow.results.Sbus.imag[i] - qfixed_bus[i]
            Qmin = Qmin_bus[i] * nc.Sbase - tol
            Qmax = Qmax_bus[i] * nc.Sbase + tol
            assert Qmin <= Q_ctrl <= Qmax

        pv_set = set(indices.pv.tolist())
        for g_idx, gen in enumerate(main_circuit.generators):
            if gen.active and gen.control_mode == GeneratorControlMode.V:
                bus_idx = main_circuit.get_bus_index_dict()[gen.bus]
                if bus_idx in pv_set:
                    assert gen.Qmin - tol <= power_flow.results.gen_q[g_idx] <= gen.Qmax + tol


def test_q_control_false():
    """
    Test that when the Q control is disabled PV generator Q limits are not enforced,
    whereas when enabled they are enforced.
    """
    fname = os.path.join('data', 'grids', '5Bus_LTC_FACTS_Fig4.7_Qlim.gridcal')
    main_circuit = FileOpen(fname).open()

    for solver_type in [SolverType.NR, SolverType.IWAMOTO, SolverType.LM, SolverType.FASTDECOUPLED]:
        options = PowerFlowOptions(solver_type,
                                   verbose=0,
                                   control_q=False,
                                   control_taps_modules=False,
                                   control_taps_phase=False,
                                   control_remote_voltage=False,
                                   apply_temperature_correction=False,
                                   retry_with_other_methods=False)

        power_flow = PowerFlowDriver(main_circuit, options)
        power_flow.run()

        nc = compile_numerical_circuit_at(main_circuit)
        pv_set = set(nc.get_simulation_indices().pv.tolist())
        bus_dict = main_circuit.get_bus_index_dict()
        any_violated = any(
            gen.active and gen.control_mode == GeneratorControlMode.V
            and bus_dict[gen.bus] in pv_set
            and (power_flow.results.gen_q[g_idx] < gen.Qmin - 1e-4 or power_flow.results.gen_q[g_idx] > gen.Qmax + 1e-4)
            for g_idx, gen in enumerate(main_circuit.generators)
        )
        assert any_violated


if __name__ == '__main__':
    test_q_control_true()
