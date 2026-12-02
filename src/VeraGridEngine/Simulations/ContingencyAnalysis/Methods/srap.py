# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.  
# SPDX-License-Identifier: MPL-2.0
import numpy as np
import numba as nb
from scipy.optimize import linprog
from typing import List, Tuple
from VeraGridEngine.basic_structures import Vec, IntVec, Mat


@nb.jit(cache=True)
def get_valid_negatives(sensitivities: Vec, p_available: Vec):
    """

    :param sensitivities:
    :param p_available:
    :return:
    """
    assert len(sensitivities) == len(p_available)
    n = len(sensitivities)
    idx = np.empty(n, nb.int32)
    k = 0
    for i in range(n):
        # if sensitivities[i] < 0 and p_available[i] > 0:
        if sensitivities[i] < 0 < p_available[i]:
            idx[k] = i
            k += 1

    if k < n:
        idx = idx[:k]

    return idx


@nb.jit(cache=True)
def get_valid_positives(sensitivities: Vec, p_available: Vec):
    """

    :param sensitivities:
    :param p_available:
    :return:
    """
    assert len(sensitivities) == len(p_available)
    n = len(sensitivities)
    idx = np.empty(n, nb.int32)
    k = 0
    for i in range(n):
        if sensitivities[i] > 0 and p_available[i] > 0:
            idx[k] = i
            k += 1

    if k < n:
        idx = idx[:k]

    return idx


@nb.jit(cache=True)
def vector_sum_used_power_srap(p_available3: Vec, sensitivities3: Vec, max_srap_power: float):
    """

    :param p_available3:
    :param sensitivities3:
    :param max_srap_power:
    :return:
    """
    # inicializar la suma parcial
    suma = 0.0
    max_srap_power = np.abs(max_srap_power)
    sensitivities3 = np.abs(sensitivities3)

    p_used = np.zeros(len(p_available3))

    # recorrer los elementos de p_available3
    for i in range(len(p_available3)):

        if suma + p_available3[i] * sensitivities3[i] <= max_srap_power:
            suma += p_available3[i] * sensitivities3[i]
            p_used[i] = p_available3[i]

        else:
            p_used[i] = (max_srap_power - suma) / sensitivities3[i]
            suma += p_used[i] * sensitivities3[i]

            return p_used

    return p_used


@nb.jit(cache=True)
def vector_sum_srap(p_available3: Vec, sensitivities3: Vec, srap_pmax_mw: float):
    """

    :param p_available3:
    :param sensitivities3:
    :param srap_pmax_mw:
    :return:
    """
    # inicializar la suma parcial
    suma = 0.0
    max_srap_power = 0.0
    # p_used = np.zeros(len(p_available3))

    # recorrer los elementos de p_available3
    for i in range(len(p_available3)):

        # si la suma más el elemento actual es menor o igual que srap_pmax_mw
        if suma + p_available3[i] <= srap_pmax_mw:
            # asignar el elemento a b
            # p_available_red[i] = p_available3[i]
            max_srap_power += p_available3[i] * sensitivities3[i]
            # p_used[i] = p_available3[i]
            # actualizar la suma
            suma += p_available3[i]

        # si la suma más el elemento actual es mayor que srap_pmax_mw
        else:
            # asignar la diferencia entre srap_pmax_mw y la suma
            # p_available_red[i] = srap_pmax_mw - suma
            max_srap_power += (srap_pmax_mw - suma) * sensitivities3[i]
            # p_used[i] = srap_pmax_mw - suma
            # p_used_unit = p_used/p_available3
            # salir del bucle
            # break
            # return max_srap_power, p_used
            return max_srap_power

    # max_srap_power = np.sum(p_available_red * sensitivities3)
    # p_used_unit = p_used / p_available3

    # return max_srap_power, p_used
    return max_srap_power


class BusesForSrap:
    """
    Buses information for SRAP over a particular branch
    """

    __slots__ = ("branch_idx", "bus_indices", "sensitivities")

    def __init__(self,
                 branch_idx: int,
                 bus_indices: IntVec,
                 sensitivities: Vec):
        """

        :param branch_idx:
        :param bus_indices:
        :param sensitivities:
        """
        self.branch_idx = branch_idx
        self.bus_indices = bus_indices
        self.sensitivities = sensitivities

    def compute_greedy_curtailment(
            self,
            c_flow: float,
            rating: float,
            srap_pmax_mw: float,
            available_power: Vec,
            top_n: int = 1000,
    ) -> Tuple[bool, float, IntVec, Vec]:
        """
        Evaluate greedy single-branch SRAP curtailment without mutating external usage arrays.

        :return: (solved, max_srap_power, used_bus_indices, used_bus_powers_mw)
        """
        empty_idx = np.zeros(0, dtype=int)
        empty_pow = np.zeros(0, dtype=float)
        if c_flow == 0.0:
            return rating >= 0.0, 0.0, empty_idx, empty_pow

        p_available = available_power[self.bus_indices]
        srap_gen_used = self.bus_indices

        if c_flow > 0:
            overload = c_flow - rating
            if overload <= 0.0:
                return True, 0.0, empty_idx, empty_pow

            positive_idx = get_valid_positives(self.sensitivities, p_available)
            if len(positive_idx):
                p_available2 = p_available[positive_idx]
                sensitivities2 = self.sensitivities[positive_idx]
                srap_gen_used2 = srap_gen_used[positive_idx]

                idx = np.argsort(-sensitivities2, kind='stable')
                idx2 = idx[:top_n]
                p_available3 = p_available2[idx2]
                sensitivities3 = sensitivities2[idx2]
                srap_gen_used3 = srap_gen_used2[idx2]

                max_srap_power = vector_sum_srap(p_available3, sensitivities3, srap_pmax_mw)
                solved = max_srap_power >= overload
                if solved:
                    max_srap_power = c_flow - rating
                    p_used = vector_sum_used_power_srap(p_available3, sensitivities3, max_srap_power)
                    return True, float(max_srap_power), srap_gen_used3, p_used
                return False, float(max_srap_power), empty_idx, empty_pow

            return False, 0.0, empty_idx, empty_pow

        overload = c_flow + rating
        if overload >= 0.0:
            return True, 0.0, empty_idx, empty_pow

        negative_idx = get_valid_negatives(self.sensitivities, p_available)
        if len(negative_idx):
            p_available2 = p_available[negative_idx]
            sensitivities2 = self.sensitivities[negative_idx]
            srap_gen_used2 = srap_gen_used[negative_idx]

            idx = np.argsort(sensitivities2, kind='stable')
            idx2 = idx[:top_n]
            p_available3 = p_available2[idx2]
            sensitivities3 = sensitivities2[idx2]
            srap_gen_used3 = srap_gen_used2[idx2]

            max_srap_power = vector_sum_srap(p_available3, sensitivities3, srap_pmax_mw)
            solved = max_srap_power <= overload
            if solved:
                max_srap_power = c_flow + rating
                p_used = vector_sum_used_power_srap(p_available3, sensitivities3, max_srap_power)
                return True, float(max_srap_power), srap_gen_used3, p_used
            return False, float(max_srap_power), empty_idx, empty_pow

        return False, 0.0, empty_idx, empty_pow

    def is_solvable(self,
                    c_flow: float,
                    rating: float,
                    srap_pmax_mw: float,
                    available_power: Vec,
                    srap_used_power: Mat,
                    branch_idx: int,
                    top_n: int = 1000,
                    record_usage: bool = True) -> Tuple[bool, float]:
        """
        Get the maximum amount of power (MW) to dispatch using SRAP
        :param c_flow: Contingency flow (MW)
        :param rating: Branch rating (MW active limit)
        :param srap_pmax_mw: SRAP limit in MW
        :param available_power: Array of available power per bus
        :param srap_used_power: Matrix including power used in SRAP (nbranch,nbus)
        :param branch_idx: overloaded branch index
        :param top_n: maximum number of nodes affecting the overload
        :param record_usage: accumulate per-bus SRAP used power when solved
        :return: (solved, relief_mw)
        """
        solved, max_srap_power, used_buses, p_used = self.compute_greedy_curtailment(
            c_flow=c_flow,
            rating=rating,
            srap_pmax_mw=srap_pmax_mw,
            available_power=available_power,
            top_n=top_n,
        )
        if solved and record_usage and srap_used_power is not None and len(used_buses) > 0:
            srap_used_power[branch_idx, used_buses] += p_used
        return solved, max_srap_power


def _build_branch_flow_lp_rows(
        ptdf_sub: Mat,
        p_c: Vec,
        p_limit: Vec,
        n_cand: int,
        n_total_cols: int,
        slack_start_col: int | None = None,
) -> Tuple[Mat, Vec]:
    """
    Build two-sided linear constraints ``|p_c - ptdf_sub @ u| <= p_limit (+ slack)``.
    """
    n_rows = len(p_c)
    a = np.zeros((2 * n_rows, n_total_cols), dtype=float)
    a[:n_rows, :n_cand] = -ptdf_sub
    a[n_rows:, :n_cand] = ptdf_sub
    if slack_start_col is not None:
        idx = np.arange(n_rows)
        a[idx, slack_start_col + idx] = -1.0
        a[n_rows + idx, slack_start_col + idx] = -1.0
    b = np.concatenate((p_limit - p_c, p_limit + p_c))
    return a, b


def solve_simultaneous_srap(
        prim_ptdf: Mat,
        prim_p_c: Vec,
        prim_p_limit: Vec,
        cand_avail: Vec,
        srap_pmax_mw: float,
        sec_ptdf: Mat | None = None,
        sec_p_c: Vec | None = None,
        sec_p_limit: Vec | None = None,
        max_active_set_iter: int = 5,
) -> Tuple[np.ndarray, Vec, Vec, bool]:
    """
    Solve joint SRAP generation curtailment across all primary overloaded branches
    within one contingency using an active-set LP that shares ``srap_pmax_mw``
    and prevents new secondary overloads on monitored branches.

    :return: (solved_mask, active_relief_mw, bus_curtailment_u, fully_solved)
    """
    n_prim = len(prim_p_c)
    n_cand = len(cand_avail)
    if n_cand == 0 or srap_pmax_mw <= 0.0:
        return np.zeros(n_prim, dtype=bool), np.zeros(n_prim, dtype=float), np.zeros(n_cand, dtype=float), False

    bounds_u = [(0.0, float(av)) for av in cand_avail]
    has_sec = sec_ptdf is not None and sec_p_c is not None and sec_p_limit is not None and len(sec_p_c) > 0

    # Phase 1: minimize total SRAP curtailment subject to all primary limits & active secondary guards
    active_sec: List[int] = []
    active_sec_set: set[int] = set()
    budget_row_u = np.ones((1, n_cand), dtype=float)
    budget_rhs = np.array([float(srap_pmax_mw)], dtype=float)
    a_prim, b_prim = _build_branch_flow_lp_rows(prim_ptdf, prim_p_c, prim_p_limit, n_cand, n_cand)

    for _ in range(max_active_set_iter):
        a_parts = [budget_row_u, a_prim]
        b_parts = [budget_rhs, b_prim]
        if has_sec and len(active_sec) > 0:
            sec_idx = np.array(active_sec, dtype=int)
            a_sec, b_sec = _build_branch_flow_lp_rows(
                sec_ptdf[sec_idx, :], sec_p_c[sec_idx], sec_p_limit[sec_idx], n_cand, n_cand
            )
            a_parts.append(a_sec)
            b_parts.append(b_sec)

        res = linprog(
            c=np.ones(n_cand, dtype=float),
            A_ub=np.vstack(a_parts),
            b_ub=np.concatenate(b_parts),
            bounds=bounds_u,
            method="highs",
        )
        if not res.success:
            break

        u = np.clip(res.x, 0.0, cand_avail)
        if not has_sec:
            relief = prim_ptdf @ u
            return np.ones(n_prim, dtype=bool), relief, u, True

        viol_amt = np.abs(sec_p_c - sec_ptdf @ u) - sec_p_limit
        new_viol = np.where(viol_amt > 1e-4)[0]
        added = 0
        if len(new_viol) > 0:
            order = new_viol[np.argsort(-viol_amt[new_viol])]
            for s_idx in order:
                s_int = int(s_idx)
                if s_int not in active_sec_set:
                    active_sec_set.add(s_int)
                    active_sec.append(s_int)
                    added += 1
                    if added >= 15:
                        break
        if added == 0:
            relief = prim_ptdf @ u
            return np.ones(n_prim, dtype=bool), relief, u, True

    # Phase 2: Phase 1 infeasible -> minimize residual primary overload while heavily penalizing secondary violations
    u_best = np.zeros(n_cand, dtype=float)
    for _ in range(3):
        n_act_sec = len(active_sec)
        n_cols = n_cand + n_prim + n_act_sec
        c_p2 = np.zeros(n_cols, dtype=float)
        c_p2[:n_cand] = 1e-6
        c_p2[n_cand:n_cand + n_prim] = 1.0
        if n_act_sec > 0:
            c_p2[n_cand + n_prim:] = 1e4

        budget_p2 = np.zeros((1, n_cols), dtype=float)
        budget_p2[0, :n_cand] = 1.0
        a_prim_p2, b_prim_p2 = _build_branch_flow_lp_rows(
            prim_ptdf, prim_p_c, prim_p_limit, n_cand, n_cols, slack_start_col=n_cand
        )
        a_parts = [budget_p2, a_prim_p2]
        b_parts = [budget_rhs, b_prim_p2]

        if has_sec and n_act_sec > 0:
            sec_idx = np.array(active_sec, dtype=int)
            a_sec_p2, b_sec_p2 = _build_branch_flow_lp_rows(
                sec_ptdf[sec_idx, :], sec_p_c[sec_idx], sec_p_limit[sec_idx],
                n_cand, n_cols, slack_start_col=n_cand + n_prim
            )
            a_parts.append(a_sec_p2)
            b_parts.append(b_sec_p2)

        bounds_p2 = bounds_u + [(0.0, None)] * (n_prim + n_act_sec)
        res2 = linprog(
            c=c_p2,
            A_ub=np.vstack(a_parts),
            b_ub=np.concatenate(b_parts),
            bounds=bounds_p2,
            method="highs",
        )
        if not res2.success:
            u_best = np.zeros(n_cand, dtype=float)
            break

        u_cand = np.clip(res2.x[:n_cand], 0.0, cand_avail)
        if not has_sec:
            u_best = u_cand
            break

        viol_amt = np.abs(sec_p_c - sec_ptdf @ u_cand) - sec_p_limit
        new_viol = np.where(viol_amt > 1e-4)[0]
        added = 0
        if len(new_viol) > 0:
            order = new_viol[np.argsort(-viol_amt[new_viol])]
            for s_idx in order:
                s_int = int(s_idx)
                if s_int not in active_sec_set:
                    active_sec_set.add(s_int)
                    active_sec.append(s_int)
                    added += 1
                    if added >= 15:
                        break
        u_best = u_cand
        if added == 0:
            break

    relief = prim_ptdf @ u_best
    p_post_prim = prim_p_c - relief
    sec_ok = (not has_sec) or bool(np.all(np.abs(sec_p_c - sec_ptdf @ u_best) <= sec_p_limit + 1e-3))
    solved_mask = (np.abs(p_post_prim) <= prim_p_limit + 1e-3) & sec_ok
    return solved_mask, relief, u_best, bool(np.all(solved_mask))
