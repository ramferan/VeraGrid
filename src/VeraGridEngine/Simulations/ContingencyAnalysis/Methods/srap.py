# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.  
# SPDX-License-Identifier: MPL-2.0
import numpy as np
import numba as nb
from scipy.optimize import linprog
from typing import List, Tuple
from VeraGridEngine.basic_structures import Vec, IntVec, Mat

try:
    import highspy
    _HAS_HIGHSPY = True
    _HIGHS_SOLVER = highspy.Highs()
    _HIGHS_SOLVER.setOptionValue("output_flag", False)
    _HIGHS_SOLVER.setOptionValue("threads", 1)
except ImportError:
    highspy = None
    _HAS_HIGHSPY = False
    _HIGHS_SOLVER = None


def _solve_lp_ub(c: Vec, a_ub: Mat, b_ub: Vec, lb: Vec, ub: Vec) -> Tuple[bool, Vec]:
    """
    Solve min c^T x s.t. a_ub @ x <= b_ub, lb <= x <= ub using direct highspy.
    Falls back to scipy.optimize.linprog if highspy is unavailable.
    """
    if _HAS_HIGHSPY:
        num_row, num_col = a_ub.shape
        lp = highspy.HighsLp()
        lp.num_col_ = num_col
        lp.num_row_ = num_row
        lp.col_cost_ = np.ascontiguousarray(c, dtype=np.float64)
        lp.col_lower_ = np.ascontiguousarray(lb, dtype=np.float64)
        lp.col_upper_ = np.where(np.isinf(ub), highspy.kHighsInf, ub).astype(np.float64)
        lp.row_lower_ = np.full(num_row, -highspy.kHighsInf, dtype=np.float64)
        lp.row_upper_ = np.ascontiguousarray(b_ub, dtype=np.float64)
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = np.arange(0, num_col + 1, dtype=np.int32) * num_row
        lp.a_matrix_.index_ = np.tile(np.arange(num_row, dtype=np.int32), num_col)
        lp.a_matrix_.value_ = np.asfortranarray(a_ub, dtype=np.float64).ravel(order="F")

        _HIGHS_SOLVER.clearModel()
        _HIGHS_SOLVER.passModel(lp)
        _HIGHS_SOLVER.run()
        if _HIGHS_SOLVER.getModelStatus() == highspy.HighsModelStatus.kOptimal:
            return True, np.asarray(_HIGHS_SOLVER.getSolution().col_value, dtype=np.float64)
        return False, np.empty(0, dtype=np.float64)

    bounds = [(float(l), None if np.isinf(u) else float(u)) for l, u in zip(lb, ub)]
    res = linprog(c=c, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if res.success:
        return True, np.asarray(res.x, dtype=np.float64)
    return False, np.empty(0, dtype=np.float64)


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
        s_prim_max: Vec | None = None,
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

    lb_u = np.zeros(n_cand, dtype=float)
    ub_u = np.asarray(cand_avail, dtype=float)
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

        ok, x_sol = _solve_lp_ub(
            c=np.ones(n_cand, dtype=float),
            a_ub=np.vstack(a_parts),
            b_ub=np.concatenate(b_parts),
            lb=lb_u,
            ub=ub_u,
        )
        if not ok:
            break

        u = np.clip(x_sol, 0.0, cand_avail)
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

        n_slack_p2 = n_prim + n_act_sec
        lb_p2 = np.concatenate([lb_u, np.zeros(n_slack_p2, dtype=float)])
        ub_p2 = np.concatenate([ub_u, np.full(n_slack_p2, np.inf, dtype=float)])
        ok2, x_sol2 = _solve_lp_ub(
            c=c_p2,
            a_ub=np.vstack(a_parts),
            b_ub=np.concatenate(b_parts),
            lb=lb_p2,
            ub=ub_p2,
        )
        if not ok2:
            u_best = np.zeros(n_cand, dtype=float)
            break

        u_cand = np.clip(x_sol2[:n_cand], 0.0, cand_avail)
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


def _build_action_flow_lp_rows(
        ptdf_sub: Mat | None,
        psdf_sub: Mat | None,
        p_c: Vec,
        p_limit: Vec,
        n_cand: int,
        n_pst: int,
        n_total_cols: int,
        slack_start_col: int | None = None,
) -> Tuple[Mat, Vec]:
    """
    Build two-sided linear constraints ``|p_c - ptdf_sub @ u + psdf_sub @ (dtau_pos - dtau_neg)| <= p_limit (+ slack)``.
    """
    n_rows = len(p_c)
    a = np.zeros((2 * n_rows, n_total_cols), dtype=float)
    if n_cand > 0 and ptdf_sub is not None:
        a[:n_rows, :n_cand] = -ptdf_sub
        a[n_rows:, :n_cand] = ptdf_sub
    if n_pst > 0 and psdf_sub is not None:
        pos_s = n_cand
        neg_s = n_cand + n_pst
        a[:n_rows, pos_s:neg_s] = psdf_sub
        a[:n_rows, neg_s:neg_s + n_pst] = -psdf_sub
        a[n_rows:, pos_s:neg_s] = -psdf_sub
        a[n_rows:, neg_s:neg_s + n_pst] = psdf_sub
    if slack_start_col is not None:
        idx = np.arange(n_rows)
        a[idx, slack_start_col + idx] = -1.0
        a[n_rows + idx, slack_start_col + idx] = -1.0
    b = np.concatenate((p_limit - p_c, p_limit + p_c))
    return a, b


def _add_worst_secondary_violations(
        viol_amt: Vec,
        active_sec: List[int],
        active_sec_set: set[int],
        max_add: int = 15,
) -> int:
    """Append up to ``max_add`` worst secondary violations exceeding ``1e-4``."""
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
                if added >= max_add:
                    break
    return added


def _pst_effort_weights(pst_k_mw: Vec, scale: float) -> Vec:
    """Compute MW-scaled deterministic effort weights for PST tap changes."""
    n_pst = len(pst_k_mw)
    p_idx = np.arange(n_pst, dtype=float)
    return scale * (1.0 + 1e-3 * p_idx) * np.maximum(np.abs(pst_k_mw), 1.0)


def solve_single_branch_pst(
        psdf_row: Vec,
        p_c: float,
        p_limit: float,
        pst_lb: Vec,
        pst_ub: Vec,
        pst_k_mw: Vec,
) -> Tuple[Vec, float]:
    """
    Exact analytical greedy PST allocation for a single overloaded branch without
    secondary constraints (matches the LP optimum order by effort per MW relieved).

    :return: (dtau_rad, delta_p_mw)
    """
    n_pst = len(pst_lb)
    ov = abs(p_c) - p_limit
    if ov <= 0.0 or n_pst == 0:
        return np.zeros(n_pst, dtype=float), 0.0

    sgn = 1.0 if p_c > 0.0 else -1.0
    eff_w = _pst_effort_weights(pst_k_mw, scale=1e-5)
    signed_sens = sgn * psdf_row

    helpful: list[tuple[float, int, float, float]] = []
    for p in range(n_pst):
        sv = float(signed_sens[p])
        if sv < -1e-12:
            headroom = max(0.0, float(pst_ub[p]))
            direction = 1.0
        elif sv > 1e-12:
            headroom = max(0.0, -float(pst_lb[p]))
            direction = -1.0
        else:
            continue
        if headroom > 1e-12:
            gain = abs(sv)
            helpful.append((float(eff_w[p]) / gain, p, direction, headroom))

    if not helpful:
        return np.zeros(n_pst, dtype=float), 0.0

    helpful.sort(key=lambda item: item[0])
    dtau = np.zeros(n_pst, dtype=float)
    rem_ov = ov
    for _, p, direction, headroom in helpful:
        gain = abs(float(signed_sens[p]))
        max_rel = gain * headroom
        if max_rel <= rem_ov:
            dtau[p] = direction * headroom
            rem_ov -= max_rel
        else:
            dtau[p] = direction * (rem_ov / gain)
            rem_ov = 0.0
            break

    return dtau, float(psdf_row @ dtau)


def solve_corrective_pst(
        prim_psdf: Mat,
        prim_p_c: Vec,
        prim_p_limit: Vec,
        pst_lb: Vec,
        pst_ub: Vec,
        pst_k_mw: Vec,
        sec_psdf: Mat | None = None,
        sec_p_c: Vec | None = None,
        sec_p_limit: Vec | None = None,
        s_prim_max: Vec | None = None,
        max_active_set_iter: int = 5,
) -> Tuple[Vec, Vec, bool]:
    """
    Solve priority zero-SRAP corrective PST tap movement minimizing residual primary
    overloads with hard secondary-overload guards via an active-set LP.

    :return: (dtau_rad, delta_p_prim_mw, sec_ok)
    """
    n_prim = len(prim_p_c)
    n_pst = len(pst_lb)
    if n_prim == 0 or n_pst == 0:
        return np.zeros(n_pst, dtype=float), np.zeros(n_prim, dtype=float), True

    n_cols = 2 * n_pst + n_prim
    lb_pst = np.zeros(n_cols, dtype=float)
    ub_slack = (
        np.where(np.isfinite(s_prim_max), s_prim_max, np.inf).astype(float)
        if s_prim_max is not None
        else np.full(n_prim, np.inf, dtype=float)
    )
    ub_pst = np.concatenate([
        np.maximum(0.0, pst_ub),
        np.maximum(0.0, -pst_lb),
        ub_slack,
    ])

    c = np.zeros(n_cols, dtype=float)
    eff_w = _pst_effort_weights(pst_k_mw, scale=1e-5)
    c[:n_pst] = eff_w
    c[n_pst:2 * n_pst] = eff_w
    c[2 * n_pst:] = 1.0

    has_sec = sec_psdf is not None and sec_p_c is not None and sec_p_limit is not None and len(sec_p_c) > 0
    eff_sec_lim = np.maximum(sec_p_limit, np.abs(sec_p_c)) if has_sec else None

    a_prim, b_prim = _build_action_flow_lp_rows(
        ptdf_sub=None,
        psdf_sub=prim_psdf,
        p_c=prim_p_c,
        p_limit=prim_p_limit,
        n_cand=0,
        n_pst=n_pst,
        n_total_cols=n_cols,
        slack_start_col=2 * n_pst,
    )

    active_sec: List[int] = []
    active_sec_set: set[int] = set()
    dtau_best = np.zeros(n_pst, dtype=float)

    for _ in range(max_active_set_iter):
        a_parts = [a_prim]
        b_parts = [b_prim]
        if has_sec and len(active_sec) > 0:
            sec_idx = np.array(active_sec, dtype=int)
            a_sec, b_sec = _build_action_flow_lp_rows(
                ptdf_sub=None,
                psdf_sub=sec_psdf[sec_idx, :],
                p_c=sec_p_c[sec_idx],
                p_limit=eff_sec_lim[sec_idx],
                n_cand=0,
                n_pst=n_pst,
                n_total_cols=n_cols,
                slack_start_col=None,
            )
            a_parts.append(a_sec)
            b_parts.append(b_sec)

        ok, x_sol = _solve_lp_ub(
            c=c,
            a_ub=np.vstack(a_parts),
            b_ub=np.concatenate(b_parts),
            lb=lb_pst,
            ub=ub_pst,
        )
        if not ok:
            dtau_best = np.zeros(n_pst, dtype=float)
            break

        dtau = np.clip(x_sol[:n_pst] - x_sol[n_pst:2 * n_pst], pst_lb, pst_ub)
        dtau_best = dtau
        if not has_sec:
            return dtau, prim_psdf @ dtau, True

        viol_amt = np.abs(sec_p_c + sec_psdf @ dtau) - eff_sec_lim
        added = _add_worst_secondary_violations(viol_amt, active_sec, active_sec_set)
        if added == 0:
            return dtau, prim_psdf @ dtau, True

    sec_ok = (not has_sec) or bool(np.all(np.abs(sec_p_c + sec_psdf @ dtau_best) <= eff_sec_lim + 1e-3))
    if not sec_ok:
        return np.zeros(n_pst, dtype=float), np.zeros(n_prim, dtype=float), False
    return dtau_best, prim_psdf @ dtau_best, True


def solve_simultaneous_srap_with_pst(
        prim_ptdf: Mat,
        prim_psdf: Mat,
        prim_p_c: Vec,
        prim_p_limit: Vec,
        cand_avail: Vec,
        srap_pmax_mw: float,
        pst_lb: Vec,
        pst_ub: Vec,
        pst_k_mw: Vec,
        sec_ptdf: Mat | None = None,
        sec_psdf: Mat | None = None,
        sec_p_c: Vec | None = None,
        sec_p_limit: Vec | None = None,
        s_prim_max: Vec | None = None,
        max_active_set_iter: int = 5,
) -> Tuple[np.ndarray, Vec, Vec, Vec, bool]:
    """
    Solve joint PST + SRAP active-set LP across primary overloaded branches with
    near-zero cost for PST movement, shared ``srap_pmax_mw`` budget for SRAP,
    and secondary-overload guards.

    :return: (solved_mask, total_relief_mw, bus_curtailment_u, dtau_rad, fully_solved)
    """
    n_prim = len(prim_p_c)
    n_cand = len(cand_avail)
    n_pst = len(pst_lb)
    if n_cand == 0 or srap_pmax_mw <= 0.0:
        dtau, dp_pst, sec_ok = solve_corrective_pst(
            prim_psdf=prim_psdf,
            prim_p_c=prim_p_c,
            prim_p_limit=prim_p_limit,
            pst_lb=pst_lb,
            pst_ub=pst_ub,
            pst_k_mw=pst_k_mw,
            sec_psdf=sec_psdf,
            sec_p_c=sec_p_c,
            sec_p_limit=sec_p_limit,
            max_active_set_iter=max_active_set_iter,
        )
        relief = -dp_pst
        p_post = prim_p_c - relief
        solved_mask = (np.abs(p_post) <= prim_p_limit + 1e-3) & sec_ok
        return solved_mask, relief, np.zeros(n_cand, dtype=float), dtau, bool(np.all(solved_mask))

    n_ctrl = n_cand + 2 * n_pst
    lb_ctrl = np.zeros(n_ctrl, dtype=float)
    ub_ctrl = np.concatenate([
        np.asarray(cand_avail, dtype=float),
        np.maximum(0.0, pst_ub),
        np.maximum(0.0, -pst_lb),
    ])
    has_sec = sec_ptdf is not None and sec_p_c is not None and sec_p_limit is not None and len(sec_p_c) > 0
    eff_sec_lim = np.maximum(sec_p_limit, np.abs(sec_p_c)) if has_sec else None

    active_sec: List[int] = []
    active_sec_set: set[int] = set()
    budget_row = np.zeros((1, n_ctrl), dtype=float)
    budget_row[0, :n_cand] = 1.0
    budget_rhs = np.array([float(srap_pmax_mw)], dtype=float)

    a_prim, b_prim = _build_action_flow_lp_rows(
        ptdf_sub=prim_ptdf,
        psdf_sub=prim_psdf,
        p_c=prim_p_c,
        p_limit=prim_p_limit,
        n_cand=n_cand,
        n_pst=n_pst,
        n_total_cols=n_ctrl,
    )
    c_p1 = np.zeros(n_ctrl, dtype=float)
    c_p1[:n_cand] = 1.0
    eff_w_p1 = _pst_effort_weights(pst_k_mw, scale=1e-5)
    c_p1[n_cand:n_cand + n_pst] = eff_w_p1
    c_p1[n_cand + n_pst:] = eff_w_p1

    for _ in range(max_active_set_iter):
        a_parts = [budget_row, a_prim]
        b_parts = [budget_rhs, b_prim]
        if has_sec and len(active_sec) > 0:
            sec_idx = np.array(active_sec, dtype=int)
            a_sec, b_sec = _build_action_flow_lp_rows(
                ptdf_sub=sec_ptdf[sec_idx, :],
                psdf_sub=sec_psdf[sec_idx, :] if sec_psdf is not None else None,
                p_c=sec_p_c[sec_idx],
                p_limit=eff_sec_lim[sec_idx],
                n_cand=n_cand,
                n_pst=n_pst,
                n_total_cols=n_ctrl,
            )
            a_parts.append(a_sec)
            b_parts.append(b_sec)

        ok, x_sol = _solve_lp_ub(
            c=c_p1,
            a_ub=np.vstack(a_parts),
            b_ub=np.concatenate(b_parts),
            lb=lb_ctrl,
            ub=ub_ctrl,
        )
        if not ok:
            break

        u = np.clip(x_sol[:n_cand], 0.0, cand_avail)
        dtau = np.clip(x_sol[n_cand:n_cand + n_pst] - x_sol[n_cand + n_pst:], pst_lb, pst_ub)
        if not has_sec:
            relief = prim_ptdf @ u - prim_psdf @ dtau
            return np.ones(n_prim, dtype=bool), relief, u, dtau, True

        sec_delta = (sec_psdf @ dtau) if sec_psdf is not None else 0.0
        viol_amt = np.abs(sec_p_c - sec_ptdf @ u + sec_delta) - eff_sec_lim
        if _add_worst_secondary_violations(viol_amt, active_sec, active_sec_set) == 0:
            relief = prim_ptdf @ u - prim_psdf @ dtau
            return np.ones(n_prim, dtype=bool), relief, u, dtau, True

    # Phase 2: minimize residual primary overload while heavily penalizing secondary violations
    u_best = np.zeros(n_cand, dtype=float)
    dtau_best = np.zeros(n_pst, dtype=float)
    eff_w_p2 = _pst_effort_weights(pst_k_mw, scale=1e-7)

    for _ in range(3):
        n_act_sec = len(active_sec)
        n_cols = n_ctrl + n_prim + n_act_sec
        c_p2 = np.zeros(n_cols, dtype=float)
        c_p2[:n_cand] = 1e-3
        c_p2[n_cand:n_cand + n_pst] = eff_w_p2
        c_p2[n_cand + n_pst:n_ctrl] = eff_w_p2
        c_p2[n_ctrl:n_ctrl + n_prim] = 1.0
        if n_act_sec > 0:
            c_p2[n_ctrl + n_prim:] = 1e4

        budget_p2 = np.zeros((1, n_cols), dtype=float)
        budget_p2[0, :n_cand] = 1.0
        a_prim_p2, b_prim_p2 = _build_action_flow_lp_rows(
            ptdf_sub=prim_ptdf,
            psdf_sub=prim_psdf,
            p_c=prim_p_c,
            p_limit=prim_p_limit,
            n_cand=n_cand,
            n_pst=n_pst,
            n_total_cols=n_cols,
            slack_start_col=n_ctrl,
        )
        a_parts = [budget_p2, a_prim_p2]
        b_parts = [budget_rhs, b_prim_p2]

        if has_sec and n_act_sec > 0:
            sec_idx = np.array(active_sec, dtype=int)
            a_sec_p2, b_sec_p2 = _build_action_flow_lp_rows(
                ptdf_sub=sec_ptdf[sec_idx, :],
                psdf_sub=sec_psdf[sec_idx, :] if sec_psdf is not None else None,
                p_c=sec_p_c[sec_idx],
                p_limit=eff_sec_lim[sec_idx],
                n_cand=n_cand,
                n_pst=n_pst,
                n_total_cols=n_cols,
                slack_start_col=n_ctrl + n_prim,
            )
            a_parts.append(a_sec_p2)
            b_parts.append(b_sec_p2)

        n_slack_p2 = n_prim + n_act_sec
        lb_p2 = np.concatenate([lb_ctrl, np.zeros(n_slack_p2, dtype=float)])
        ub_p2 = np.concatenate([ub_ctrl, np.full(n_slack_p2, np.inf, dtype=float)])
        ok2, x_sol2 = _solve_lp_ub(
            c=c_p2,
            a_ub=np.vstack(a_parts),
            b_ub=np.concatenate(b_parts),
            lb=lb_p2,
            ub=ub_p2,
        )
        if not ok2:
            u_best = np.zeros(n_cand, dtype=float)
            dtau_best = np.zeros(n_pst, dtype=float)
            break

        u_cand = np.clip(x_sol2[:n_cand], 0.0, cand_avail)
        dtau_cand = np.clip(x_sol2[n_cand:n_cand + n_pst] - x_sol2[n_cand + n_pst:n_ctrl], pst_lb, pst_ub)
        if not has_sec:
            u_best = u_cand
            dtau_best = dtau_cand
            break

        sec_delta = (sec_psdf @ dtau_cand) if sec_psdf is not None else 0.0
        viol_amt = np.abs(sec_p_c - sec_ptdf @ u_cand + sec_delta) - eff_sec_lim
        u_best = u_cand
        dtau_best = dtau_cand
        if _add_worst_secondary_violations(viol_amt, active_sec, active_sec_set) == 0:
            break

    relief = prim_ptdf @ u_best - prim_psdf @ dtau_best
    p_post_prim = prim_p_c - relief
    sec_delta_best = (sec_psdf @ dtau_best) if sec_psdf is not None else 0.0
    sec_ok = (not has_sec) or bool(np.all(np.abs(sec_p_c - sec_ptdf @ u_best + sec_delta_best) <= eff_sec_lim + 1e-3))
    solved_mask = (np.abs(p_post_prim) <= prim_p_limit + 1e-3) & sec_ok
    return solved_mask, relief, u_best, dtau_best, bool(np.all(solved_mask))
