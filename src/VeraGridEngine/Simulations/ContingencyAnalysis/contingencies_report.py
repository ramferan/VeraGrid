# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
import numpy as np
import numba as nb
import pandas as pd
from scipy.sparse import csc_matrix
from typing import List, Union, Any
from VeraGridEngine.basic_structures import IntVec, StrMat, StrVec, Vec, Mat
from VeraGridEngine.enumerations import TapPhaseControl
from VeraGridEngine.DataStructures.numerical_circuit import NumericalCircuit
from VeraGridEngine.Devices import ContingencyGroup
from VeraGridEngine.Simulations.LinearFactors.linear_analysis import LinearMultiContingency
from VeraGridEngine.Simulations.ContingencyAnalysis.Methods.srap import (
    BusesForSrap,
    solve_corrective_pst,
    solve_simultaneous_srap,
    solve_simultaneous_srap_with_pst,
    solve_single_branch_pst,
)
from VeraGridEngine.Utils.Sparse.csc_numba import get_sparse_array_numba


@nb.jit(cache=True)
def get_ptdf_comp_numba(data: Vec, indices: IntVec, indptr: IntVec, PTDF: Mat, m: int, bd_indices: IntVec):
    """
    This computes the compensatd PTDF for a single branch
    PTDFc = MLODF[m, βδ] x PTDF[βδ, :] + PTDF[m, :]
    :param data: MLODF[:, βδ].data
    :param indices: MLODF[:, βδ].indices
    :param indptr: MLODF[:, βδ].indptr
    :param PTDF: Full PTDF matrix
    :param m: intex of the monitored branch
    :param bd_indices: indices of the failed branches
    :return:
    """
    # Perform the operation
    # We need to create a copy. Otherwise we were modifying the PTDF matrix
    # and over several passes it degraded making curtailments not converge
    # += would mutate the original PTDF matrix since it is a view
    result = PTDF[m, :].copy()

    for j, bd_index in enumerate(bd_indices):
        for i in range(indptr[j], indptr[j + 1]):
            row_index = indices[i]
            if row_index == m:
                result += data[i] * PTDF[bd_index, :]

    return result


def get_ptdf_comp(mon_br_idx: int, branch_indices: IntVec, mlodf_factors: csc_matrix, PTDF: Mat):
    """
    Get the compensated PTDF values for a single monitored branch
    :param mon_br_idx:
    :param branch_indices:
    :param mlodf_factors:
    :param PTDF:
    :return:
    """
    # PTDFc = MLODF[m, βδ] x PTDF[βδ, :] + PTDF[m, :]
    # PTDFc = mlodf_factors[mon_br_idx, :] @ PTDF[branch_indices, :] + PTDF[mon_br_idx, :]

    res = get_ptdf_comp_numba(data=mlodf_factors.data,
                              indices=mlodf_factors.indices,
                              indptr=mlodf_factors.indptr,
                              PTDF=PTDF,
                              m=mon_br_idx,
                              bd_indices=branch_indices)

    # ok = np.allclose(res, PTDFc[0, :], atol=1e-6)

    return res


def _compute_single_ptdfc(m: int, multi_contingency: LinearMultiContingency | None, PTDF: Mat) -> Vec:
    """Compute full post-contingency PTDF sensitivity vector for monitored branch ``m``."""
    if multi_contingency is None:
        return PTDF[m, :].copy()
    ptdfc = get_ptdf_comp(
        mon_br_idx=m,
        branch_indices=multi_contingency.branch_indices,
        mlodf_factors=multi_contingency.mlodf_factors,
        PTDF=PTDF,
    )
    if multi_contingency.island_disconnected_buses is not None:
        ptdfc[multi_contingency.island_disconnected_buses] = 0.0
    return ptdfc


def _compute_ptdf_submatrix(
        rows: IntVec,
        cols: IntVec,
        multi_contingency: LinearMultiContingency | None,
        PTDF: Mat,
) -> Mat:
    """Compute post-contingency ``PTDFc[rows, cols]`` submatrix without materializing the full matrix."""
    if len(rows) == 0 or len(cols) == 0:
        return np.zeros((len(rows), len(cols)), dtype=float)
    res = PTDF[np.ix_(rows, cols)].copy()
    if multi_contingency is not None:
        if len(multi_contingency.branch_indices) > 0:
            mlodf_sub = multi_contingency.mlodf_factors[rows, :]
            ptdf_con = PTDF[np.ix_(multi_contingency.branch_indices, cols)]
            res += mlodf_sub @ ptdf_con
        if (multi_contingency.island_disconnected_buses is not None
                and len(multi_contingency.island_disconnected_buses) > 0):
            disc_mask = np.isin(cols, multi_contingency.island_disconnected_buses)
            if np.any(disc_mask):
                res[:, disc_mask] = 0.0
    return res


def _collect_helpful_buses(ptdfc_row: Vec, p_c: float, available_power: Vec, top_n: int) -> IntVec:
    """Return up to ``top_n`` bus indices whose curtailment reduces ``|p_c|``."""
    if p_c > 0.0:
        cand = np.where((ptdfc_row >= 1e-3) & (available_power > 0.0))[0]
        if len(cand) > top_n:
            order = np.argsort(-ptdfc_row[cand], kind='stable')[:top_n]
            return cand[order]
        return cand
    elif p_c < 0.0:
        cand = np.where((ptdfc_row <= -1e-3) & (available_power > 0.0))[0]
        if len(cand) > top_n:
            order = np.argsort(ptdfc_row[cand], kind='stable')[:top_n]
            return cand[order]
        return cand
    return np.zeros(0, dtype=int)


def _build_secondary_guards(
        mon_idx: IntVec,
        nc: NumericalCircuit,
        contingency_flows: Vec,
        multi_contingency: LinearMultiContingency | None,
        excluded_branches: IntVec,
):
    """Identify healthy monitored branches and their active-power headroom under contingency."""
    if len(mon_idx) == 0:
        empty_i = np.zeros(0, dtype=int)
        empty_f = np.zeros(0, dtype=float)
        return empty_i, empty_f, empty_f

    keep = np.zeros(nc.nbr, dtype=bool)
    keep[mon_idx] = True
    keep &= nc.passive_branch_data.active.astype(bool)
    if len(excluded_branches) > 0:
        keep[excluded_branches] = False
    if multi_contingency is not None:
        if len(multi_contingency.branch_indices) > 0:
            keep[multi_contingency.branch_indices] = False
        if multi_contingency.island_zero_branches is not None and len(multi_contingency.island_zero_branches) > 0:
            keep[multi_contingency.island_zero_branches] = False

    sec_branches = np.flatnonzero(keep)
    if len(sec_branches) == 0:
        empty_f = np.zeros(0, dtype=float)
        return sec_branches, empty_f, empty_f

    sec_flows = contingency_flows[sec_branches]
    con_rates = nc.passive_branch_data.contingency_rates[sec_branches]
    healthy = np.abs(sec_flows) <= (con_rates + 1e-6)
    sec_branches = sec_branches[healthy]
    if len(sec_branches) == 0:
        empty_f = np.zeros(0, dtype=float)
        return sec_branches, empty_f, empty_f

    sec_flows = sec_flows[healthy]
    con_rates = con_rates[healthy]
    sec_p_c = sec_flows.real.astype(float)
    sec_q_c = sec_flows.imag.astype(float)
    sec_p_limit = np.where(
        np.abs(sec_q_c) < con_rates,
        np.sqrt(np.maximum(con_rates * con_rates - sec_q_c * sec_q_c, 0.0)),
        np.abs(sec_p_c),
    )
    return sec_branches, sec_p_c, sec_p_limit


def _get_controllable_psts(
        nc: NumericalCircuit,
        multi_contingency: LinearMultiContingency | None,
        post_con_active: np.ndarray | None = None,
):
    """Identify active post-contingency PST branches with phase-shift control and valid tap bounds."""
    ctrl_mode = nc.active_branch_data.tap_phase_control_mode
    pf_code = TapPhaseControl.Pf.idx()
    pt_code = TapPhaseControl.Pt.idx()
    cand_mask = (ctrl_mode == pf_code) | (ctrl_mode == pt_code)
    cand_mask &= nc.passive_branch_data.active.astype(bool)
    if post_con_active is not None:
        cand_mask &= post_con_active.astype(bool)
    cand_mask &= ~nc.passive_branch_data.dc.astype(bool)

    if not np.any(cand_mask):
        empty_i = np.zeros(0, dtype=int)
        empty_f = np.zeros(0, dtype=float)
        return empty_i, empty_i, empty_i, empty_f, empty_f, empty_f

    exclude_br: set[int] = set()
    disc_buses: set[int] = set()
    if multi_contingency is not None:
        exclude_br.update(int(x) for x in multi_contingency.branch_indices)
        if multi_contingency.island_zero_branches is not None:
            exclude_br.update(int(x) for x in multi_contingency.island_zero_branches)
        if multi_contingency.island_disconnected_buses is not None:
            disc_buses.update(int(x) for x in multi_contingency.island_disconnected_buses)

    pst_idx_l: list[int] = []
    pst_f_l: list[int] = []
    pst_t_l: list[int] = []
    pst_k_l: list[float] = []
    pst_lb_l: list[float] = []
    pst_ub_l: list[float] = []

    for p_raw in np.flatnonzero(cand_mask):
        p = int(p_raw)
        if p in exclude_br:
            continue
        f_p = int(nc.passive_branch_data.F[p])
        t_p = int(nc.passive_branch_data.T[p])
        if f_p in disc_buses or t_p in disc_buses:
            continue
        x_p = float(nc.passive_branch_data.X[p])
        m_p = float(nc.active_branch_data.tap_module[p])
        if abs(x_p) <= 1e-12 or abs(m_p) <= 1e-12:
            continue
        tau_min = float(nc.active_branch_data.tap_angle_min[p])
        tau_max = float(nc.active_branch_data.tap_angle_max[p])
        if tau_min > tau_max:
            continue
        tau_0 = float(nc.active_branch_data.tap_angle[p])
        lb_p = min(0.0, tau_min - tau_0)
        ub_p = max(0.0, tau_max - tau_0)
        if ub_p - lb_p <= 1e-9:
            continue

        pst_idx_l.append(p)
        pst_f_l.append(f_p)
        pst_t_l.append(t_p)
        pst_k_l.append(float(nc.Sbase) / (x_p * m_p))
        pst_lb_l.append(lb_p)
        pst_ub_l.append(ub_p)

    return (
        np.array(pst_idx_l, dtype=int),
        np.array(pst_f_l, dtype=int),
        np.array(pst_t_l, dtype=int),
        np.array(pst_k_l, dtype=float),
        np.array(pst_lb_l, dtype=float),
        np.array(pst_ub_l, dtype=float),
    )


def _compute_psdf_matrix(
        rows: IntVec,
        pst_indices: IntVec,
        pst_F: IntVec,
        pst_T: IntVec,
        pst_K: Vec,
        multi_contingency: LinearMultiContingency | None,
        PTDF: Mat,
        ptdfc_cache: dict[int, Vec] | None = None,
) -> Mat:
    """
    Compute post-contingency PSDF matrix ``dP_m / dtau_p`` (MW/rad) in O(K) per row
    from post-contingency PTDF: ``K_p * (PTDFc[m, F_p] - PTDFc[m, T_p] - delta_{m, p})``.
    """
    n_rows = len(rows)
    n_pst = len(pst_indices)
    if n_rows == 0 or n_pst == 0:
        return np.zeros((n_rows, n_pst), dtype=float)

    if ptdfc_cache is not None and all(int(r) in ptdfc_cache for r in rows):
        diff = np.vstack([ptdfc_cache[int(r)][pst_F] - ptdfc_cache[int(r)][pst_T] for r in rows])
    else:
        end_cols, inv = np.unique(np.concatenate((pst_F, pst_T)), return_inverse=True)
        ptdf_sub = _compute_ptdf_submatrix(
            rows=rows,
            cols=end_cols,
            multi_contingency=multi_contingency,
            PTDF=PTDF,
        )
        f_pos = inv[:n_pst]
        t_pos = inv[n_pst:]
        diff = ptdf_sub[:, f_pos] - ptdf_sub[:, t_pos]

    pst_pos_map = {int(p): j for j, p in enumerate(pst_indices)}
    for r_pos, r_br in enumerate(rows):
        p_col = pst_pos_map.get(int(r_br))
        if p_col is not None:
            diff[r_pos, p_col] -= 1.0

    return diff * pst_K[None, :]


def compute_base_pst_psdf(nc: NumericalCircuit, PTDF: Mat):
    """
    Precompute base-case controllable PST metadata and full ``(nbr, n_pst)`` PSDF matrix
    once per topological state so per-contingency PSDFs can be updated via a single
    sparse ``mlodf_factors @ base_psdf[branch_indices, :]`` product.
    """
    pst_indices, pst_F, pst_T, pst_K, pst_lb, pst_ub = _get_controllable_psts(
        nc=nc, multi_contingency=None, post_con_active=None
    )
    if len(pst_indices) == 0:
        return pst_indices, pst_F, pst_T, pst_K, pst_lb, pst_ub, np.zeros((nc.nbr, 0), dtype=float)

    base_psdf = (PTDF[:, pst_F] - PTDF[:, pst_T]) * pst_K[None, :]
    for j, p_br in enumerate(pst_indices):
        base_psdf[int(p_br), j] -= pst_K[j]
    return pst_indices, pst_F, pst_T, pst_K, pst_lb, pst_ub, base_psdf


class ContingencyTableEntry:
    """
    Entry of a contingency report
    """

    __slots__ = (
        "time_index",
        "t_prob",
        "mon_idx",
        "con_group_idx",
        "area_from",
        "area_to",
        "base_name",
        "contingency_name",
        "base_rating",
        "contingency_rating",
        "srap_rating",
        "base_flow",
        "post_contingency_flow",
        "post_srap_flow",
        "base_loading",
        "post_contingency_loading",
        "post_srap_loading",
        "msg_ov",
        "msg_srap",
        "srap_power",
        "solved_by_srap",
        "pst_power",
        "solved_by_pst",
    )

    __hdr__ = ["Time idx",
               "Time",
               "Probability cluster",
               "Area 1",
               "Area 2",
               "Monitored",
               "Contingency",
               "Base rating (MW)",
               "Contingency rating (MW)",
               "SRAP rating (MW)",
               "Base flow (MW)",
               "Post-Contingency flow (MW)",
               "Post-SRAP flow (MW)",
               "Base loading (pu)",
               "Post-Contingency loading (pu)",
               "Post-SRAP loading (pu)",
               "Overload",
               "SRAP availability",
               "SRAP Power (MW)",
               "Solved with SRAP",
               "PST Power (MW)",
               "Solved with PST"]

    def __init__(self,
                 time_index: int,
                 t_prob: float,
                 mon_idx: int,
                 con_group_idx: int,
                 area_from: str,
                 area_to: str,
                 base_name: str,
                 contingency_name: str,
                 base_rating: float,
                 contingency_rating: float,
                 srap_rating: float,
                 base_flow: complex,
                 post_contingency_flow: complex,
                 post_srap_flow: complex,
                 base_loading: float,
                 post_contingency_loading: float,
                 post_srap_loading: float,
                 msg_ov: str,
                 msg_srap: str,
                 srap_power: float,
                 solved_by_srap: bool = False,
                 pst_power: float = 0.0,
                 solved_by_pst: bool = False):
        """
        ContingencyTableEntry constructor
        :param time_index:
        :param t_prob:
        :param area_from:
        :param area_to:
        :param base_name:
        :param contingency_name:
        :param base_rating:
        :param contingency_rating:
        :param srap_rating:
        :param base_flow:
        :param post_contingency_flow:
        :param post_srap_flow:
        :param base_loading:
        :param post_contingency_loading:
        :param post_srap_loading:
        :param msg_ov:
        :param msg_srap:
        :param srap_power:
        :param solved_by_srap:
        """
        self.time_index: int = time_index
        self.t_prob: float = t_prob
        self.mon_idx: int = mon_idx
        self.con_group_idx: int = con_group_idx
        self.area_from: str = area_from
        self.area_to: str = area_to
        self.base_name: str = base_name
        self.contingency_name: str = contingency_name
        self.base_rating: float = base_rating
        self.contingency_rating: float = contingency_rating
        self.srap_rating: float = srap_rating
        self.base_flow: complex = base_flow
        self.post_contingency_flow: complex = post_contingency_flow
        self.post_srap_flow: complex = post_srap_flow
        self.base_loading: float = base_loading
        self.post_contingency_loading: float = post_contingency_loading
        self.post_srap_loading: float = post_srap_loading
        self.msg_ov: str = msg_ov
        self.msg_srap: str = msg_srap
        self.srap_power: float = srap_power
        self.solved_by_srap: bool = solved_by_srap
        self.pst_power: float = pst_power
        self.solved_by_pst: bool = solved_by_pst

    def get_headers(self) -> List[str]:
        """
        Get the headers
        :return: list of header names
        """
        return self.__hdr__

    def to_list(self, time_array: Union[pd.DatetimeIndex, None], time_format='%Y/%m/%d  %H:%M.%S') -> List[Any]:
        """
        Get a list representation of this entry
        :param time_array: optional time array to get the time
        :param time_format: optional time format to display the time
        :return: List[Any]
        """
        t_str = time_array[self.time_index].strftime(time_format) if time_array is not None else ""

        return [self.time_index,
                t_str,
                self.t_prob,
                self.area_from,
                self.area_to,
                self.base_name,
                self.contingency_name,
                self.base_rating,
                self.contingency_rating,
                self.srap_rating,
                self.base_flow,
                self.post_contingency_flow,
                self.post_srap_flow,
                self.base_loading,
                self.post_contingency_loading,
                self.post_srap_loading,
                self.msg_ov,
                self.msg_srap,
                self.srap_power,
                self.solved_by_srap,
                self.pst_power,
                self.solved_by_pst]

    def to_string_list(self, time_array: Union[pd.DatetimeIndex, None], time_format='%Y/%m/%d  %H:%M.%S') -> List[str]:
        """
        Get list of string values
        :return: List[str]
        """
        return [str(a) for a in self.to_list(time_array=time_array, time_format=time_format)]

    def to_array(self, time_array: Union[pd.DatetimeIndex, None], time_format='%Y/%m/%d  %H:%M.%S') -> StrVec:
        """
        Get array of string values
        :return: StrVec
        """
        return np.array(self.to_string_list(time_array=time_array, time_format=time_format))


class ContingencyResultsReport:
    """
    Contingency results report table
    """

    __slots__ = ("entries",)

    def __init__(self) -> None:
        """
        Constructor
        """
        self.entries: List[ContingencyTableEntry] = list()

    def add_entry(self, entry: ContingencyTableEntry):
        """
        Add contingencies entry
        :param entry: ContingencyTableEntry
        """
        self.entries.append(entry)

    def add(self,
            time_index: int,
            t_prob: float,
            mon_idx: int,
            con_group_idx: int,
            area_from: str,
            area_to: str,
            base_name: str,
            contingency_name: str,
            base_rating: float,
            contingency_rating: float,
            srap_rating: float,
            base_flow: complex,
            post_contingency_flow: complex,
            post_srap_flow: complex,
            base_loading: float,
            post_contingency_loading: float,
            post_srap_loading: float,
            msg_ov: str,
            msg_srap: str,
            srap_power: float,
            solved_by_srap: bool = False,
            pst_power: float = 0.0,
            solved_by_pst: bool = False):

        """
        Add report data
        :param time_index:
        :param mon_idx:
        :param con_group_idx:
        :param t_prob:
        :param area_from:
        :param area_to:
        :param base_name:
        :param contingency_name:
        :param base_rating:
        :param contingency_rating:
        :param srap_rating:
        :param base_flow:
        :param post_contingency_flow:
        :param post_srap_flow:
        :param base_loading:
        :param post_contingency_loading:
        :param post_srap_loading:
        :param msg_ov:
        :param msg_srap:
        :param srap_power:
        :param solved_by_srap:
        :return:
        """
        self.add_entry(ContingencyTableEntry(
            time_index=time_index,
            t_prob=t_prob,
            mon_idx=mon_idx,
            con_group_idx=con_group_idx,
            area_from=area_from,
            area_to=area_to,
            base_name=base_name,
            contingency_name=contingency_name,
            base_rating=base_rating,
            contingency_rating=contingency_rating,
            srap_rating=srap_rating,
            base_flow=base_flow,
            post_contingency_flow=post_contingency_flow,
            post_srap_flow=post_srap_flow,
            base_loading=base_loading,
            post_contingency_loading=post_contingency_loading,
            post_srap_loading=post_srap_loading,
            msg_ov=msg_ov,
            msg_srap=msg_srap,
            srap_power=srap_power,
            solved_by_srap=solved_by_srap,
            pst_power=pst_power,
            solved_by_pst=solved_by_pst)
        )

    def merge(self, other: "ContingencyResultsReport"):
        """
        Add another ContingencyResultsReport in-place
        :param other: ContingencyResultsReport instance
        """
        self.entries += other.entries

    def size(self) -> int:
        """
        Get the size
        :return: number of entries
        """
        return len(self.entries)

    def n_cols(self) -> int:
        """
        Number of columns
        :return: int
        """
        return len(self.get_headers())

    @staticmethod
    def get_headers() -> list[str]:
        """
        Get the headers
        :return: List[str]
        """
        return ContingencyTableEntry.__hdr__

    def get_index(self) -> IntVec:
        """
        Get the index
        :return: IntVec
        """
        return np.arange(0, self.size())

    def get_data(self, time_array: Union[pd.DatetimeIndex, None] = None, time_format='%Y/%m/%d  %H:%M.%S') -> StrMat:
        """
        Get data as list of lists of strings
        :return: List[List[str]]
        """
        data = np.empty((self.size(), self.n_cols()), dtype=object)
        for i, e in enumerate(self.entries):
            data[i, :] = e.to_array(time_array=time_array, time_format=time_format)
        return data

    def get_df(self, time_array: Union[pd.DatetimeIndex, None], time_format='%Y/%m/%d  %H:%M.%S') -> pd.DataFrame:
        """
        Get data as pandas DataFrame
        :return: DataFrame
        """
        return pd.DataFrame(data=self.get_data(time_array=time_array, time_format=time_format),
                            index=self.get_index(),
                            columns=self.get_headers())

    def get_summary_table(self,
                          time_array: Union[pd.DatetimeIndex, None],
                          time_format='%Y/%m/%d  %H:%M.%S') -> pd.DataFrame:
        """

        :param time_array:
        :param time_format:
        :return:
        """

        df = self.get_df(time_array=time_array, time_format=time_format)

        if df.empty:
            return pd.DataFrame(columns=[
                "Area 1",
                "Area 2",
                "Monitored",
                "Contingency",
                "Base rating (MW)",
                "Contingency rating (MW)",
                "SRAP rating (MW)",
                "Overload max (pu)",
                "Date Overload max",
                "Overload average weighting time (pu)",
                "Annual time the Monitored line is overloaded by this contingency (pu)",
                "Time this line is monitored by any contingency (pu)",
                "Number of clusters this line is monitored",
                "Overload average for clusters(pu)",
                "Standard deviation for clusters(pu)",
                "Number of clusters with this overload (h)",
            ])

        df["Time idx"] = df["Time idx"].astype(int)

        if "Probability cluster" in df.columns:
            df["Probability cluster"] = df["Probability cluster"].astype(float)
        else:
            df["Probability cluster"] = np.ones(df.shape[0])

        df["Base rating (MW)"] = df["Base rating (MW)"].astype(float)
        df["Contingency rating (MW)"] = df["Contingency rating (MW)"].astype(float)
        df["SRAP rating (MW)"] = df["SRAP rating (MW)"].astype(float)
        df["Base flow (MW)"] = df["Base flow (MW)"].astype(float)
        df["Post-Contingency flow (MW)"] = df["Post-Contingency flow (MW)"].astype(float)
        df["Post-SRAP flow (MW)"] = df["Post-SRAP flow (MW)"].astype(float)
        df["Base loading (pu)"] = df["Base loading (pu)"].astype(float)
        df["Post-Contingency loading (pu)"] = df["Post-Contingency loading (pu)"].astype(float)
        df["Post-SRAP loading (pu)"] = df["Post-SRAP loading (pu)"].astype(float)
        df["SRAP Power (MW)"] = df["SRAP Power (MW)"].astype(float)
        df["Solved with SRAP"] = df["Solved with SRAP"].astype(str).str.lower() == "true"
        df["PST Power (MW)"] = df["PST Power (MW)"].astype(float)
        df["Solved with PST"] = df["Solved with PST"].astype(str).str.lower() == "true"

        # If we are analyzing a base case, we report base case
        # If we are analyzing an overload due to a contingency (not in base), we report:
        # --- If 'SRAP applicable' or PST corrective action applied, we report "Post-SRAP loading (pu)"
        # --- Otherwise we report "Post-Contingency loading (pu)"
        use_post_action = (
            (df["SRAP availability"] == "SRAP applicable")
            | df["Solved with PST"]
            | (df["PST Power (MW)"] > 0.0)
        )
        df["Overload for reporting"] = np.select(
            condlist=[(df["Contingency"] == "Base"),
                      (df["Contingency"] != "Base") & use_post_action,
                      (df["Contingency"] != "Base") & (~use_post_action)],
            choicelist=[df["Base loading (pu)"], df["Post-SRAP loading (pu)"], df["Post-Contingency loading (pu)"]],
            default=-999999
        )

        df["Overload for reporting weighted with cluster"] = df["Overload for reporting"] * df["Probability cluster"]

        # Count the number of Hours the monitored line appears

        df_ = df[["Time idx", "Monitored", "Probability cluster"]].drop_duplicates()
        df_monit_time_pu = pd.pivot_table(df_, values='Probability cluster', index="Monitored", aggfunc="sum")
        df_monit_time_clust = pd.pivot_table(df_, values='Probability cluster', index="Monitored", aggfunc="count")

        df['Time this line is monitored by any contingency (pu)'] = df['Monitored'].map(
            df_monit_time_pu['Probability cluster'])
        df['Number of clusters this line is monitored'] = df['Monitored'].map(
            df_monit_time_clust['Probability cluster'])

        # Group de columns by Area1, Area2, Monitored, Contingency
        df_grp = df.groupby(
            ["Area 1", "Area 2", "Monitored", "Contingency", "Base rating (MW)", "Contingency rating (MW)",
             "SRAP rating (MW)", "Time this line is monitored by any contingency (pu)",
             "Number of clusters this line is monitored"])

        # Compute the columns
        ov_max = df_grp["Overload for reporting"].max()
        ov_max_date = df.loc[df_grp["Overload for reporting"].idxmax(), "Time idx"]
        ov_avg = df_grp["Overload for reporting"].mean()

        ov_desvest = df_grp["Overload for reporting"].std()
        ov_desvest = ov_desvest.fillna(0)

        ov_count_clusters = df_grp["Overload for reporting"].count()

        ov_time_pu = df_grp["Probability cluster"].sum()

        if time_array is not None:
            ov_max_dates = [time_array[t].strftime(time_format) for t in ov_max_date.values]
        else:
            ov_max_dates = ov_max_date.values

        # new, work in progress
        ov_avg_clust = df_grp["Overload for reporting weighted with cluster"].sum() / df_grp[
            "Probability cluster"].sum()  # checked
        ov_desvest_clust = df_grp["Overload for reporting weighted with cluster"].std() / df_grp[
            "Probability cluster"].sum()

        # Create the new dataframe with the columns we need
        df_summary = pd.DataFrame({
            "Area 1": ov_max.index.get_level_values("Area 1"),
            "Area 2": ov_max.index.get_level_values("Area 2"),
            "Monitored": ov_max.index.get_level_values("Monitored"),
            "Contingency": ov_max.index.get_level_values("Contingency"),

            # "Area 1": ov_max.index.get_level_values("Area 1"),
            # "Area 2": ov_max.index.get_level_values("Area 2"),
            # "Monitored": ov_max.index.get_level_values("Monitored"),
            # "Contingency": ov_max.index.get_level_values("Contingency"),

            "Base rating (MW)": ov_max.index.get_level_values("Base rating (MW)"),
            "Contingency rating (MW)": ov_max.index.get_level_values("Contingency rating (MW)"),
            "SRAP rating (MW)": ov_max.index.get_level_values("SRAP rating (MW)"),

            "Overload max (pu)": ov_max.values,
            "Date Overload max": ov_max_dates,

            "Overload average weighting time (pu)": ov_avg_clust.values,
            "Annual time the Monitored line is overloaded by this contingency (pu)": ov_time_pu.values,

            "Time this line is monitored by any contingency (pu)": ov_max.index.get_level_values(
                "Time this line is monitored by any contingency (pu)"),
            "Number of clusters this line is monitored": ov_max.index.get_level_values(
                "Number of clusters this line is monitored"),

            "Overload average for clusters(pu)": ov_avg.values,
            "Standard deviation for clusters(pu)": ov_desvest.values,
            "Number of clusters with this overload (h)": ov_count_clusters.values.astype(int)

        })

        df_summary = df_summary.sort_values(by="Contingency", ascending=False)

        cols_1dec = ["Number of clusters this line is monitored", "Number of clusters with this overload (h)"]
        cols_2dec = ["Base rating (MW)", "Contingency rating (MW)", "SRAP rating (MW)"]
        cols_4dec = ["Overload max (pu)", "Overload average weighting time (pu)",
                     "Annual time the Monitored line is overloaded by this contingency (pu)",
                     "Time this line is monitored by any contingency (pu)", "Overload average for clusters(pu)",
                     "Standard deviation for clusters(pu)"]

        df_summary[cols_1dec] = df_summary[cols_1dec].map(lambda x: f'{x:.1f}')
        df_summary[cols_2dec] = df_summary[cols_2dec].map(lambda x: f'{x:.2f}')
        df_summary[cols_4dec] = df_summary[cols_4dec].map(lambda x: f'{x:.4f}')

        return df_summary

    def __iadd__(self, other: "ContingencyResultsReport"):
        """
        Incremental adition of reports
        :param other: ContingencyResultsReport
        :return: self
        """
        for entry in other.entries:
            self.add_entry(entry)
        return self

    def report_base_overloads(self,
                              t: Union[None, int],
                              t_prob: float,
                              mon_idx: IntVec,
                              nc: NumericalCircuit,
                              base_flow: Vec,
                              srap_ratings: Vec,
                              F: IntVec | None = None,
                              T: IntVec | None = None,
                              bus_area_indices: IntVec | None = None,
                              area_names: Vec = None,
                              con_group_idx: int = 0) -> None:
        """Record any monitored branches overloaded in the base case."""
        mon_idx = np.asarray(mon_idx)
        base_overloaded = mon_idx[
            np.abs(base_flow[mon_idx]) > nc.passive_branch_data.rates[mon_idx]
        ]

        for m in base_overloaded:
            if area_names is None:
                area_from = ""
                area_to = ""
            elif len(area_names):
                area_from = area_names[bus_area_indices[F[m]]]
                area_to = area_names[bus_area_indices[T[m]]]
            else:
                area_from = ""
                area_to = ""

            self.add(time_index=t if t is not None else 0,
                     t_prob=t_prob,
                     mon_idx=m,
                     con_group_idx=con_group_idx,
                     area_from=area_from,
                     area_to=area_to,
                     base_name=nc.passive_branch_data.names[m],
                     contingency_name='Base',
                     base_rating=nc.passive_branch_data.rates[m],
                     contingency_rating=nc.passive_branch_data.contingency_rates[m],
                     srap_rating=srap_ratings[m],
                     base_flow=abs(base_flow[m]),
                     post_contingency_flow=0.0,
                     post_srap_flow=0.0,
                     base_loading=abs(base_flow[m]) / (nc.passive_branch_data.rates[m] + 1e-9),
                     post_contingency_loading=0.0,
                     post_srap_loading=0.0,
                     msg_ov='Overload not acceptable',
                     msg_srap='SRAP not applicable',
                     srap_power=0.0,
                     solved_by_srap=False)

    def analyze(self,
                t: Union[None, int],
                t_prob: float,
                mon_idx: IntVec,
                nc: NumericalCircuit,
                base_flow: Vec,
                base_loading: Vec,
                contingency_flows: Vec,
                contingency_loadings: Vec,
                contingency_group_idx: int,
                contingency_group: ContingencyGroup,
                using_srap: bool = False,
                srap_ratings: Union[Vec, None] = None,
                srap_max_power: float = 1400.0,
                srap_deadband: float = 0.0,
                contingency_deadband: float = 0.0,
                srap_revert_to_nominal_rating: bool = False,
                multi_contingency: LinearMultiContingency | None = None,
                PTDF: Mat = None,
                available_power: Vec = None,
                srap_used_power: Mat = None,
                F: IntVec | None = None,
                T: IntVec | None = None,
                bus_area_indices: IntVec | None = None,
                area_names: Vec = None,
                top_n: int = 5,
                detailed_massive_report: bool = True,
                srap_simultaneous: bool = True,
                use_pst_corrective: bool = False,
                post_con_active: np.ndarray | None = None,
                base_pst_data: tuple | None = None):
        """
        Analyze contingency results and add them to the report
        :param t: time index
        :param t_prob: probability of the time
        :param mon_idx: array of monitored branch indices
        :param nc: NumericalCircuit
        :param base_flow: base flows array
        :param base_loading: base loading array
        :param contingency_flows: flows array after the contingency
        :param contingency_loadings: loading array after the contingency in the base of the normal rate
        :param contingency_group_idx: contingency group index
        :param contingency_group: ContingencyGroup
        :param using_srap: Inspect contingency using the SRAP conditions
        :param srap_ratings: Array of protection ratings of the branches to use with SRAP
        :param srap_max_power: Max amount of power to lower using SRAP conditions
        :param srap_deadband: (in %)
        :param contingency_deadband:
        :param srap_revert_to_nominal_rating:
        :param multi_contingency: list of buses for SRAP conditions
        :param PTDF: PTDF for SRAP conditions
        :param available_power: Array of power available for SRAP
        :param srap_used_power: (branch, nbus) matrix to stre SRAP usage
        :param F: Array of From branch indices
        :param T: Array of To branch indices
        :param bus_area_indices: Array of area indices per bus
        :param area_names: Array of area names
        :param top_n: maximum number of nodes affecting the oveload
        :param detailed_massive_report: Generate massive report
        """

        mon_idx = np.asarray(mon_idx)

        # Reporting base case
        if contingency_group_idx == 0:  # only doing it once per hour
            self.report_base_overloads(
                t=t,
                t_prob=t_prob,
                mon_idx=mon_idx,
                nc=nc,
                base_flow=base_flow,
                srap_ratings=srap_ratings,
                F=F,
                T=T,
                bus_area_indices=bus_area_indices,
                area_names=area_names,
                con_group_idx=contingency_group_idx,
            )

        # Now evaluating the effect of contingencies.
        # (`affected_by_cont1 and affected_by_cont2 and c_load > 1 and c_flow > b_flow`).
        # Only branches actually overloaded by this contingency can produce an entry
        _cf_sel = contingency_flows[mon_idx]
        _bf_sel = base_flow[mon_idx]
        _cflow_sel = np.abs(_cf_sel)
        _bflow_sel = np.abs(_bf_sel)
        _cload_sel = np.abs(contingency_loadings[mon_idx])

        _screen = ((_cf_sel != _bf_sel)
                   & (_cflow_sel / (_bflow_sel + 1e-9) - 1.0 > contingency_deadband)
                   & (_cload_sel > 1.0)
                   & (_cflow_sel > _bflow_sel))
        candidate_branches = mon_idx[_screen]

        # Pass 1: classify overloaded candidate branches and identify PST / SRAP items
        records = []
        prim_record_indices = []
        unacceptable_record_indices = []
        deferred_greedy_indices = []
        prim_ptdfc_rows = {}

        def _flow_mag(p_val: float, q_val: float) -> float:
            return abs(p_val) if abs(q_val) < 1e-12 else float(np.hypot(p_val, q_val))

        def _eval_greedy_srap(rec_d: dict, p_start: float) -> None:
            m_g = rec_d["m"]
            q_g = rec_d["q_c"]
            rate_g = rec_d["rate_goal"]
            ov_g = rec_d["ov_status"]
            ptdfc_g = prim_ptdfc_rows.get(m_g)
            if ptdfc_g is None:
                ptdfc_g = _compute_single_ptdfc(m=m_g, multi_contingency=multi_contingency, PTDF=PTDF)
                prim_ptdfc_rows[m_g] = ptdfc_g
            sens_g, idx_g = get_sparse_array_numba(ptdfc_g, threshold=1e-3)
            buses_g = BusesForSrap(branch_idx=m_g, bus_indices=idx_g, sensitivities=sens_g)

            if abs(q_g) < 1e-12:
                solved_raw, max_sp = buses_g.is_solvable(
                    c_flow=p_start,
                    rating=rate_g,
                    srap_pmax_mw=srap_max_power,
                    available_power=available_power,
                    branch_idx=m_g,
                    top_n=top_n,
                    srap_used_power=srap_used_power,
                    record_usage=(ov_g == 2),
                )
                post_fl = max(abs(p_start) - abs(max_sp), 0.0)
            elif abs(q_g) >= rate_g:
                _, max_sp = buses_g.is_solvable(
                    c_flow=p_start,
                    rating=0.0,
                    srap_pmax_mw=srap_max_power,
                    available_power=available_power,
                    branch_idx=m_g,
                    top_n=top_n,
                    srap_used_power=srap_used_power,
                    record_usage=False,
                )
                solved_raw = False
                p_post_g = max(abs(p_start) - abs(max_sp), 0.0)
                post_fl = float(np.hypot(p_post_g, q_g))
            else:
                p_lim_g = float(np.sqrt(max(rate_g * rate_g - q_g * q_g, 0.0)))
                solved_raw, max_sp = buses_g.is_solvable(
                    c_flow=p_start,
                    rating=p_lim_g,
                    srap_pmax_mw=srap_max_power,
                    available_power=available_power,
                    branch_idx=m_g,
                    top_n=top_n,
                    srap_used_power=srap_used_power,
                    record_usage=(ov_g == 2),
                )
                p_post_g = max(abs(p_start) - abs(max_sp), 0.0)
                post_fl = float(np.hypot(p_post_g, q_g))

            rec_d["max_srap_power"] = max_sp
            rec_d["post_srap_flow"] = post_fl
            if solved_raw and ov_g == 2:
                rec_d["solved_by_srap"] = True
                rec_d["msg_ov"] = 'Overload acceptable'
            elif rec_d["solved_by_pst"]:
                rec_d["solved_by_srap"] = False
                rec_d["msg_ov"] = 'Overload acceptable'
            else:
                rec_d["solved_by_srap"] = False
                rec_d["msg_ov"] = 'Overload not acceptable'

        for m in candidate_branches:  # for each branch actually overloaded by this contingency

            if area_names is None:
                area_from = ""
                area_to = ""
            else:
                if len(area_names):
                    area_from = area_names[bus_area_indices[F[m]]]
                    area_to = area_names[bus_area_indices[T[m]]]
                else:
                    area_from = ""
                    area_to = ""

            c_flow = abs(contingency_flows[m])
            b_flow = abs(base_flow[m])
            c_load = abs(contingency_loadings[m])

            rate_nx_pu = nc.passive_branch_data.contingency_rates[m] / (nc.passive_branch_data.rates[m] + 1e-9)
            rate_srap_pu = srap_ratings[m] / (nc.passive_branch_data.rates[m] + 1e-9)

            affected_by_cont1 = contingency_flows[m] != base_flow[m]
            affected_by_cont2 = c_flow / (b_flow + 1e-9) - 1 > contingency_deadband

            if affected_by_cont1 and affected_by_cont2 and c_load > 1 and c_flow > b_flow:

                if 1 < c_load <= rate_nx_pu:
                    ov_status = 1
                    msg_ov = 'Overload acceptable'
                    cond_srap = False
                    msg_srap = 'SRAP not needed'
                    solved_by_srap = False
                    post_srap_flow = c_flow
                    max_srap_power = 0.0
                elif rate_nx_pu < c_load <= rate_srap_pu:
                    ov_status = 2
                    msg_ov = 'Overload not acceptable'
                    cond_srap = True
                    msg_srap = 'SRAP applicable'
                    solved_by_srap = False
                    post_srap_flow = c_flow
                    max_srap_power = 0.0
                elif rate_srap_pu < c_load <= rate_srap_pu + srap_deadband / 100:
                    ov_status = 3
                    msg_ov = 'Overload not acceptable'
                    cond_srap = True
                    msg_srap = 'SRAP not applicable'
                    solved_by_srap = False
                    post_srap_flow = c_flow
                    max_srap_power = 0.0
                elif c_load > rate_srap_pu + srap_deadband / 100:
                    ov_status = 4
                    msg_ov = 'Overload not acceptable'
                    cond_srap = False
                    msg_srap = 'SRAP not applicable'
                    solved_by_srap = False
                    post_srap_flow = c_flow
                    max_srap_power = 0.0
                else:
                    msg_srap = 'Error'
                    ov_status = 0
                    cond_srap = False
                    post_srap_flow = c_flow
                    msg_ov = 'Error'
                    max_srap_power = -99999.999
                    solved_by_srap = False

                rate_goal = (
                    nc.passive_branch_data.rates[m]
                    if srap_revert_to_nominal_rating
                    else nc.passive_branch_data.contingency_rates[m]
                )
                rate_goal_pst = (
                    rate_goal
                    if ov_status == 2
                    else float(nc.passive_branch_data.contingency_rates[m])
                )
                c_flow_cx = complex(contingency_flows[m])
                p_c = float(c_flow_cx.real)
                q_c = float(c_flow_cx.imag)
                p_limit = (
                    rate_goal
                    if abs(q_c) < 1e-12
                    else float(np.sqrt(max(rate_goal * rate_goal - q_c * q_c, 0.0)))
                )
                p_limit_pst = (
                    rate_goal_pst
                    if abs(q_c) < 1e-12
                    else float(np.sqrt(max(rate_goal_pst * rate_goal_pst - q_c * q_c, 0.0)))
                )

                is_primary_srap = (
                    using_srap
                    and cond_srap
                    and ov_status == 2
                    and abs(q_c) < rate_goal
                )

                rec_idx = len(records)
                rec = {
                    "m": m,
                    "area_from": area_from,
                    "area_to": area_to,
                    "c_flow": c_flow,
                    "b_flow": b_flow,
                    "c_load": c_load,
                    "p_c": p_c,
                    "q_c": q_c,
                    "rate_goal": rate_goal,
                    "p_limit": p_limit,
                    "p_limit_pst": p_limit_pst,
                    "p_pst": p_c,
                    "pst_power": 0.0,
                    "solved_by_pst": False,
                    "ov_status": ov_status,
                    "msg_ov": msg_ov,
                    "msg_srap": msg_srap,
                    "post_srap_flow": post_srap_flow,
                    "max_srap_power": max_srap_power,
                    "solved_by_srap": solved_by_srap,
                }
                records.append(rec)

                if ov_status in (2, 3, 4) and abs(q_c) < rate_goal_pst:
                    unacceptable_record_indices.append(rec_idx)

                if using_srap and cond_srap:
                    if not srap_simultaneous or not is_primary_srap:
                        if use_pst_corrective:
                            deferred_greedy_indices.append(rec_idx)
                        else:
                            _eval_greedy_srap(rec, p_c)
                    else:
                        prim_record_indices.append(rec_idx)

        # Pass 2A: priority zero-SRAP corrective PST movement over all unacceptable overloads
        pst_indices = np.zeros(0, dtype=int)
        pst_F = np.zeros(0, dtype=int)
        pst_T = np.zeros(0, dtype=int)
        pst_K = np.zeros(0, dtype=float)
        pst_lb = np.zeros(0, dtype=float)
        pst_ub = np.zeros(0, dtype=float)
        sec_branches = np.zeros(0, dtype=int)
        sec_p_c = np.zeros(0, dtype=float)
        sec_p_limit = np.zeros(0, dtype=float)
        sec_psdf_mat: Mat | None = None
        has_sec_built = False
        surv_cols: np.ndarray | None = None

        def _eval_base_psdf(rows: np.ndarray, cols: np.ndarray) -> Mat:
            if len(rows) == 0 or len(cols) == 0:
                return np.zeros((len(rows), len(cols)), dtype=float)
            res = base_pst_data[6][np.ix_(rows, cols)].copy()
            if len(multi_contingency.branch_indices) > 0:
                res += multi_contingency.mlodf_factors[rows, :] @ base_pst_data[6][np.ix_(multi_contingency.branch_indices, cols)]
            if multi_contingency.island_zero_branches is not None and len(multi_contingency.island_zero_branches) > 0:
                zero_mask = np.isin(rows, multi_contingency.island_zero_branches)
                if np.any(zero_mask):
                    res[zero_mask, :] = 0.0
            return res

        if use_pst_corrective and PTDF is not None and len(unacceptable_record_indices) > 0:
            unacc_m_arr = np.array([records[idx]["m"] for idx in unacceptable_record_indices], dtype=int)

            if base_pst_data is not None and multi_contingency is not None:
                b_idx, b_f, b_t, b_k, b_lb, b_ub, _ = base_pst_data
                if len(b_idx) > 0:
                    surv = np.ones(len(b_idx), dtype=bool)
                    if len(multi_contingency.branch_indices) > 0:
                        surv &= ~np.isin(b_idx, multi_contingency.branch_indices)
                    if multi_contingency.island_zero_branches is not None and len(multi_contingency.island_zero_branches) > 0:
                        surv &= ~np.isin(b_idx, multi_contingency.island_zero_branches)
                    if multi_contingency.island_disconnected_buses is not None and len(multi_contingency.island_disconnected_buses) > 0:
                        surv &= ~np.isin(b_f, multi_contingency.island_disconnected_buses)
                        surv &= ~np.isin(b_t, multi_contingency.island_disconnected_buses)
                    if np.any(surv):
                        surv_cols = np.flatnonzero(surv)
                        pst_indices = b_idx[surv_cols]
                        pst_F = b_f[surv_cols]
                        pst_T = b_t[surv_cols]
                        pst_K = b_k[surv_cols]
                        pst_lb = b_lb[surv_cols]
                        pst_ub = b_ub[surv_cols]
                        unacc_psdf = _eval_base_psdf(unacc_m_arr, surv_cols)
            else:
                pst_indices, pst_F, pst_T, pst_K, pst_lb, pst_ub = _get_controllable_psts(
                    nc=nc,
                    multi_contingency=multi_contingency,
                    post_con_active=post_con_active,
                )
                if len(pst_indices) > 0:
                    for m_u in unacc_m_arr:
                        m_int = int(m_u)
                        if m_int not in prim_ptdfc_rows:
                            prim_ptdfc_rows[m_int] = _compute_single_ptdfc(
                                m=m_int, multi_contingency=multi_contingency, PTDF=PTDF
                            )
                    unacc_psdf = _compute_psdf_matrix(
                        rows=unacc_m_arr,
                        pst_indices=pst_indices,
                        pst_F=pst_F,
                        pst_T=pst_T,
                        pst_K=pst_K,
                        multi_contingency=multi_contingency,
                        PTDF=PTDF,
                        ptdfc_cache=prim_ptdfc_rows,
                    )

            if len(pst_indices) > 0:
                max_span = np.maximum(np.abs(pst_lb), np.abs(pst_ub))
                eff_cols = np.flatnonzero(np.max(np.abs(unacc_psdf) * max_span[None, :], axis=0) >= 0.1)
                if len(eff_cols) == 0:
                    pst_indices = np.zeros(0, dtype=int)
                elif len(eff_cols) < len(pst_indices):
                    pst_indices = pst_indices[eff_cols]
                    pst_F = pst_F[eff_cols]
                    pst_T = pst_T[eff_cols]
                    pst_K = pst_K[eff_cols]
                    pst_lb = pst_lb[eff_cols]
                    pst_ub = pst_ub[eff_cols]
                    unacc_psdf = unacc_psdf[:, eff_cols]
                    if surv_cols is not None:
                        surv_cols = surv_cols[eff_cols]

            if len(pst_indices) > 0:
                unacc_p_arr = np.array([records[idx]["p_c"] for idx in unacceptable_record_indices], dtype=float)
                unacc_lim_arr = np.array([records[idx]["p_limit_pst"] for idx in unacceptable_record_indices], dtype=float)
                sec_branches, sec_p_c, sec_p_limit = _build_secondary_guards(
                    mon_idx=mon_idx,
                    nc=nc,
                    contingency_flows=contingency_flows,
                    multi_contingency=multi_contingency,
                    excluded_branches=unacc_m_arr,
                )
                has_sec_built = True
                if surv_cols is not None:
                    sec_psdf_mat = _eval_base_psdf(sec_branches, surv_cols)
                else:
                    sec_psdf_mat = _compute_psdf_matrix(
                        rows=sec_branches,
                        pst_indices=pst_indices,
                        pst_F=pst_F,
                        pst_T=pst_T,
                        pst_K=pst_K,
                        multi_contingency=multi_contingency,
                        PTDF=PTDF,
                    )
                dtau_2a = np.zeros(len(pst_indices), dtype=float)
                prim_dp_2a = np.zeros(len(unacceptable_record_indices), dtype=float)
                sec_ok_2a = True
                used_fast_pst = False

                if len(unacceptable_record_indices) == 1:
                    dtau_fast, dp_fast = solve_single_branch_pst(
                        psdf_row=unacc_psdf[0, :],
                        p_c=float(unacc_p_arr[0]),
                        p_limit=float(unacc_lim_arr[0]),
                        pst_lb=pst_lb,
                        pst_ub=pst_ub,
                        pst_k_mw=pst_K,
                    )
                    if len(sec_branches) > 0:
                        eff_sec_lim_fast = np.maximum(sec_p_limit, np.abs(sec_p_c))
                        sec_viol_fast = bool(
                            np.any(np.abs(sec_p_c + sec_psdf_mat @ dtau_fast) > eff_sec_lim_fast + 1e-4)
                        )
                    else:
                        sec_viol_fast = False
                    if not sec_viol_fast:
                        dtau_2a = dtau_fast
                        prim_dp_2a = np.array([dp_fast], dtype=float)
                        sec_ok_2a = True
                        used_fast_pst = True

                if not used_fast_pst:
                    unacc_s_max = np.array(
                        [
                            max(abs(records[idx]["p_c"]) - records[idx]["p_limit_pst"], 0.0)
                            if records[idx]["ov_status"] == 2
                            else np.inf
                            for idx in unacceptable_record_indices
                        ],
                        dtype=float,
                    )
                    dtau_2a, prim_dp_2a, sec_ok_2a = solve_corrective_pst(
                        prim_psdf=unacc_psdf,
                        prim_p_c=unacc_p_arr,
                        prim_p_limit=unacc_lim_arr,
                        pst_lb=pst_lb,
                        pst_ub=pst_ub,
                        pst_k_mw=pst_K,
                        sec_psdf=sec_psdf_mat,
                        sec_p_c=sec_p_c,
                        sec_p_limit=sec_p_limit,
                        s_prim_max=unacc_s_max,
                    )
                if not sec_ok_2a:
                    dtau_2a = np.zeros(len(pst_indices), dtype=float)
                sec_p_c_pst = (sec_p_c + sec_psdf_mat @ dtau_2a) if len(sec_branches) > 0 else sec_p_c
                for r_pos, rec_idx in enumerate(unacceptable_record_indices):
                    rec = records[rec_idx]
                    p_pst_r = rec["p_c"] + float(prim_dp_2a[r_pos])
                    rec["p_pst"] = p_pst_r
                    rec["pst_power"] = max(abs(rec["p_c"]) - abs(p_pst_r), 0.0)
                    rec["post_srap_flow"] = _flow_mag(p_pst_r, rec["q_c"])
                    if sec_ok_2a and abs(p_pst_r) <= rec["p_limit_pst"] + 1e-3:
                        rec["solved_by_pst"] = True
                        rec["msg_ov"] = 'Overload acceptable'

        # Pass 2B: residual / cooperative SRAP
        if using_srap:
            for rec_idx in deferred_greedy_indices:
                rec = records[rec_idx]
                if not rec["solved_by_pst"]:
                    _eval_greedy_srap(rec, rec["p_pst"])

        if using_srap and srap_simultaneous and len(prim_record_indices) > 0:
            rem_prim_indices = (
                [idx for idx in prim_record_indices if not records[idx]["solved_by_pst"]]
                if len(pst_indices) > 0
                else prim_record_indices
            )
            if len(rem_prim_indices) > 0:
                if not has_sec_built:
                    prim_m_excl = np.array([records[idx]["m"] for idx in rem_prim_indices], dtype=int)
                    sec_branches, sec_p_c, sec_p_limit = _build_secondary_guards(
                        mon_idx=mon_idx,
                        nc=nc,
                        contingency_flows=contingency_flows,
                        multi_contingency=multi_contingency,
                        excluded_branches=prim_m_excl,
                    )
                    sec_p_c_pst = sec_p_c

                use_joint_pst_srap = len(pst_indices) > 0
                use_lp = len(rem_prim_indices) >= 2
                if not use_lp:
                    # Single-branch fast path with one-shot secondary overload verification
                    rec = records[rem_prim_indices[0]]
                    m0 = rec["m"]
                    ptdfc0 = prim_ptdfc_rows.get(m0)
                    if ptdfc0 is None:
                        ptdfc0 = _compute_single_ptdfc(m=m0, multi_contingency=multi_contingency, PTDF=PTDF)
                        prim_ptdfc_rows[m0] = ptdfc0
                    sens0, idx0 = get_sparse_array_numba(ptdfc0, threshold=1e-3)
                    buses0 = BusesForSrap(branch_idx=m0, bus_indices=idx0, sensitivities=sens0)
                    p_start0 = rec["p_pst"] if use_joint_pst_srap else rec["p_c"]
                    solved0, relief0, used_buses0, p_used0 = buses0.compute_greedy_curtailment(
                        c_flow=p_start0,
                        rating=rec["p_limit"],
                        srap_pmax_mw=srap_max_power,
                        available_power=available_power,
                        top_n=top_n,
                    )
                    sec_violated = False
                    if solved0 and len(used_buses0) > 0:
                        if use_joint_pst_srap:
                            rem_set0 = set(rem_prim_indices)
                            sh_idx0 = [
                                idx for idx in unacceptable_record_indices
                                if idx not in rem_set0 and records[idx]["solved_by_pst"]
                            ]
                            if len(sh_idx0) > 0:
                                sh_m0 = np.array([records[idx]["m"] for idx in sh_idx0], dtype=int)
                                sh_pc0 = np.array([records[idx]["p_pst"] for idx in sh_idx0], dtype=float)
                                sh_lim0 = np.array(
                                    [max(abs(records[idx]["p_pst"]), records[idx]["p_limit_pst"]) for idx in sh_idx0],
                                    dtype=float,
                                )
                                chk_branches = np.concatenate((sec_branches, sh_m0))
                                chk_pc = np.concatenate((sec_p_c_pst, sh_pc0))
                                chk_lim = np.concatenate((sec_p_limit, sh_lim0))
                            else:
                                chk_branches = sec_branches
                                chk_pc = sec_p_c_pst
                                chk_lim = sec_p_limit
                        else:
                            chk_branches = sec_branches
                            chk_pc = sec_p_c
                            chk_lim = sec_p_limit

                        if len(chk_branches) > 0:
                            sec_ptdf_used = _compute_ptdf_submatrix(
                                rows=chk_branches,
                                cols=used_buses0,
                                multi_contingency=multi_contingency,
                                PTDF=PTDF,
                            )
                            sec_violated = bool(np.any(np.abs(chk_pc - sec_ptdf_used @ p_used0) > chk_lim + 1e-4))

                    if sec_violated:
                        use_lp = True
                    else:
                        rec["max_srap_power"] = abs(relief0)
                        p_post0 = max(abs(p_start0) - abs(relief0), 0.0)
                        rec["post_srap_flow"] = _flow_mag(p_post0, rec["q_c"])
                        if solved0 and rec["ov_status"] == 2:
                            rec["solved_by_srap"] = True
                            rec["msg_ov"] = 'Overload acceptable'
                            if srap_used_power is not None and len(used_buses0) > 0:
                                srap_used_power[m0, used_buses0] += p_used0

                if use_lp:
                    cand_set: set[int] = set()
                    prim_ptdfc_list = []
                    prim_m_arr = np.array([records[idx]["m"] for idx in rem_prim_indices], dtype=int)
                    prim_p_arr = np.array([records[idx]["p_c"] for idx in rem_prim_indices], dtype=float)
                    prim_lim_arr = np.array([records[idx]["p_limit"] for idx in rem_prim_indices], dtype=float)

                    for rec_idx in rem_prim_indices:
                        rec = records[rec_idx]
                        m_r = rec["m"]
                        ptdfc_r = prim_ptdfc_rows.get(m_r)
                        if ptdfc_r is None:
                            ptdfc_r = _compute_single_ptdfc(m=m_r, multi_contingency=multi_contingency, PTDF=PTDF)
                            prim_ptdfc_rows[m_r] = ptdfc_r
                        prim_ptdfc_list.append(ptdfc_r)
                        cand_r = _collect_helpful_buses(ptdfc_r, rec["p_c"], available_power, top_n)
                        cand_set.update(int(b) for b in cand_r)

                    cand_buses = np.array(sorted(cand_set), dtype=int)
                    if use_joint_pst_srap:
                        rem_set = set(rem_prim_indices)
                        shield_indices = [
                            idx for idx in unacceptable_record_indices
                            if idx not in rem_set and records[idx]["solved_by_pst"]
                        ]
                        if len(shield_indices) > 0:
                            sh_m = np.array([records[idx]["m"] for idx in shield_indices], dtype=int)
                            sh_p_c = np.array([records[idx]["p_pst"] for idx in shield_indices], dtype=float)
                            sh_lim = np.array(
                                [max(abs(records[idx]["p_pst"]), records[idx]["p_limit_pst"]) for idx in shield_indices],
                                dtype=float,
                            )
                            sh_psdf = (
                                _eval_base_psdf(sh_m, surv_cols)
                                if surv_cols is not None
                                else _compute_psdf_matrix(
                                    rows=sh_m,
                                    pst_indices=pst_indices,
                                    pst_F=pst_F,
                                    pst_T=pst_T,
                                    pst_K=pst_K,
                                    multi_contingency=multi_contingency,
                                    PTDF=PTDF,
                                    ptdfc_cache=prim_ptdfc_rows,
                                )
                            )
                            sec_all_branches = np.concatenate((sec_branches, sh_m))
                            sec_all_p_c = np.concatenate((sec_p_c_pst, sh_p_c))
                            sec_all_p_limit = np.concatenate((sec_p_limit, sh_lim))
                            sec_all_psdf = np.vstack((sec_psdf_mat, sh_psdf)) if len(sec_branches) > 0 else sh_psdf
                        else:
                            sec_all_branches = sec_branches
                            sec_all_p_c = sec_p_c_pst
                            sec_all_p_limit = sec_p_limit
                            sec_all_psdf = sec_psdf_mat

                        prim_psdf_2b = (
                            _eval_base_psdf(prim_m_arr, surv_cols)
                            if surv_cols is not None
                            else _compute_psdf_matrix(
                                rows=prim_m_arr,
                                pst_indices=pst_indices,
                                pst_F=pst_F,
                                pst_T=pst_T,
                                pst_K=pst_K,
                                multi_contingency=multi_contingency,
                                PTDF=PTDF,
                                ptdfc_cache=prim_ptdfc_rows,
                            )
                        )
                        prim_p_2b_arr = np.array([records[idx]["p_pst"] for idx in rem_prim_indices], dtype=float)
                        rem_pst_lb = pst_lb - dtau_2a
                        rem_pst_ub = pst_ub - dtau_2a
                        if len(cand_buses) > 0:
                            prim_ptdf_mat = np.vstack([row[cand_buses] for row in prim_ptdfc_list])
                            sec_ptdf_mat = _compute_ptdf_submatrix(
                                rows=sec_all_branches,
                                cols=cand_buses,
                                multi_contingency=multi_contingency,
                                PTDF=PTDF,
                            )
                            solved_mask, relief_vec, u_vec, dtau_2b, _ = solve_simultaneous_srap_with_pst(
                                prim_ptdf=prim_ptdf_mat,
                                prim_psdf=prim_psdf_2b,
                                prim_p_c=prim_p_2b_arr,
                                prim_p_limit=prim_lim_arr,
                                cand_avail=available_power[cand_buses],
                                srap_pmax_mw=srap_max_power,
                                pst_lb=rem_pst_lb,
                                pst_ub=rem_pst_ub,
                                pst_k_mw=pst_K,
                                sec_ptdf=sec_ptdf_mat,
                                sec_psdf=sec_all_psdf,
                                sec_p_c=sec_all_p_c,
                                sec_p_limit=sec_all_p_limit,
                            )
                            dp_pst_2b = prim_psdf_2b @ dtau_2b
                            dp_srap_2b = prim_ptdf_mat @ u_vec
                            for r_pos, rec_idx in enumerate(rem_prim_indices):
                                rec = records[rec_idx]
                                p_after_pst = rec["p_pst"] + float(dp_pst_2b[r_pos])
                                rec["p_pst"] = p_after_pst
                                rec["pst_power"] = max(abs(rec["p_c"]) - abs(p_after_pst), 0.0)
                                rec["max_srap_power"] = abs(float(dp_srap_2b[r_pos]))
                                p_post_r = rec["p_pst"] - float(dp_srap_2b[r_pos])
                                rec["post_srap_flow"] = _flow_mag(p_post_r, rec["q_c"])
                                if bool(solved_mask[r_pos]) and rec["ov_status"] == 2:
                                    if abs(p_after_pst) <= rec["p_limit"] + 1e-3 and np.allclose(u_vec, 0.0):
                                        rec["solved_by_pst"] = True
                                        rec["solved_by_srap"] = False
                                    else:
                                        rec["solved_by_srap"] = True
                                    rec["msg_ov"] = 'Overload acceptable'
                                else:
                                    rec["solved_by_srap"] = False
                                    rec["msg_ov"] = 'Overload not acceptable'

                            if len(shield_indices) > 0:
                                sh_dp_pst = sh_psdf @ dtau_2b
                                sh_ptdf_sub = sec_ptdf_mat[len(sec_branches):, :]
                                sh_dp_srap = sh_ptdf_sub @ u_vec
                                for s_pos, rec_idx in enumerate(shield_indices):
                                    rec = records[rec_idx]
                                    p_after_pst_s = rec["p_pst"] + float(sh_dp_pst[s_pos])
                                    p_post_s = p_after_pst_s - float(sh_dp_srap[s_pos])
                                    rec["p_pst"] = p_after_pst_s
                                    rec["pst_power"] = max(abs(rec["p_c"]) - abs(p_after_pst_s), 0.0)
                                    rec["post_srap_flow"] = _flow_mag(p_post_s, rec["q_c"])
                                    if abs(p_post_s) <= rec["p_limit_pst"] + 1e-3:
                                        rec["solved_by_pst"] = True
                                        rec["msg_ov"] = 'Overload acceptable'
                                    else:
                                        rec["solved_by_pst"] = False
                                        rec["msg_ov"] = 'Overload not acceptable'

                            is_ov2 = np.array([records[idx]["ov_status"] == 2 for idx in rem_prim_indices], dtype=bool)
                            eff_solved = solved_mask & is_ov2
                            if srap_used_power is not None and np.any(u_vec > 0.0) and np.any(eff_solved):
                                ov_weights = np.maximum(np.abs(prim_p_arr) - prim_lim_arr, 0.0)
                                solved_weights = np.where(eff_solved, ov_weights, 0.0)
                                w_sum = float(np.sum(solved_weights))
                                if w_sum > 1e-12:
                                    weights = solved_weights / w_sum
                                else:
                                    n_s = float(np.count_nonzero(eff_solved))
                                    weights = np.where(eff_solved, 1.0 / n_s, 0.0)
                                for r_pos, rec_idx in enumerate(rem_prim_indices):
                                    if weights[r_pos] > 0.0:
                                        srap_used_power[records[rec_idx]["m"], cand_buses] += weights[r_pos] * u_vec
                    else:
                        if len(cand_buses) > 0:
                            prim_ptdf_mat = np.vstack([row[cand_buses] for row in prim_ptdfc_list])
                            sec_ptdf_mat = _compute_ptdf_submatrix(
                                rows=sec_branches,
                                cols=cand_buses,
                                multi_contingency=multi_contingency,
                                PTDF=PTDF,
                            )
                            solved_mask, relief_vec, u_vec, _ = solve_simultaneous_srap(
                                prim_ptdf=prim_ptdf_mat,
                                prim_p_c=prim_p_arr,
                                prim_p_limit=prim_lim_arr,
                                cand_avail=available_power[cand_buses],
                                srap_pmax_mw=srap_max_power,
                                sec_ptdf=sec_ptdf_mat,
                                sec_p_c=sec_p_c,
                                sec_p_limit=sec_p_limit,
                            )
                        else:
                            n_prim = len(rem_prim_indices)
                            solved_mask = np.zeros(n_prim, dtype=bool)
                            relief_vec = np.zeros(n_prim, dtype=float)
                            u_vec = np.zeros(0, dtype=float)

                        for r_pos, rec_idx in enumerate(rem_prim_indices):
                            rec = records[rec_idx]
                            rel_r = float(relief_vec[r_pos])
                            p_post_r = rec["p_c"] - rel_r
                            rec["max_srap_power"] = abs(rel_r)
                            rec["post_srap_flow"] = _flow_mag(p_post_r, rec["q_c"])
                            if bool(solved_mask[r_pos]) and rec["ov_status"] == 2:
                                rec["solved_by_srap"] = True
                                rec["msg_ov"] = 'Overload acceptable'
                            else:
                                rec["solved_by_srap"] = False
                                rec["msg_ov"] = 'Overload not acceptable'

                        is_ov2 = np.array([records[idx]["ov_status"] == 2 for idx in rem_prim_indices], dtype=bool)
                        eff_solved = solved_mask & is_ov2
                        if srap_used_power is not None and len(cand_buses) > 0 and np.any(u_vec > 0.0) and np.any(eff_solved):
                            ov_weights = np.maximum(np.abs(prim_p_arr) - prim_lim_arr, 0.0)
                            solved_weights = np.where(eff_solved, ov_weights, 0.0)
                            w_sum = float(np.sum(solved_weights))
                            if w_sum > 1e-12:
                                weights = solved_weights / w_sum
                            else:
                                n_s = float(np.count_nonzero(eff_solved))
                                weights = np.where(eff_solved, 1.0 / n_s, 0.0)
                            for r_pos, rec_idx in enumerate(rem_prim_indices):
                                if weights[r_pos] > 0.0:
                                    srap_used_power[records[rec_idx]["m"], cand_buses] += weights[r_pos] * u_vec

        # Pass 3: emit entries preserving candidate branch order
        if detailed_massive_report:
            for rec in records:
                m = rec["m"]
                self.add(time_index=t if t is not None else 0,
                         t_prob=t_prob,
                         mon_idx=m,
                         con_group_idx=contingency_group_idx,
                         area_from=rec["area_from"],
                         area_to=rec["area_to"],
                         base_name=nc.passive_branch_data.names[m],
                         contingency_name=contingency_group.name,
                         base_rating=nc.passive_branch_data.rates[m],
                         contingency_rating=nc.passive_branch_data.contingency_rates[m],
                         srap_rating=srap_ratings[m],
                         base_flow=abs(rec["b_flow"]),
                         post_contingency_flow=abs(rec["c_flow"]),
                         post_srap_flow=rec["post_srap_flow"],
                         base_loading=abs(base_loading[m]),
                         post_contingency_loading=abs(contingency_loadings[m]),
                         post_srap_loading=rec["post_srap_flow"] / (nc.passive_branch_data.rates[m] + 1e-9),
                         msg_ov=rec["msg_ov"],
                         msg_srap=rec["msg_srap"],
                         srap_power=abs(rec["max_srap_power"]),
                         solved_by_srap=rec["solved_by_srap"],
                         pst_power=abs(rec["pst_power"]),
                         solved_by_pst=rec["solved_by_pst"])
