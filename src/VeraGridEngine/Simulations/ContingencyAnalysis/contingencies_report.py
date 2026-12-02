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
from VeraGridEngine.DataStructures.numerical_circuit import NumericalCircuit
from VeraGridEngine.Devices import ContingencyGroup
from VeraGridEngine.Simulations.LinearFactors.linear_analysis import LinearMultiContingency
from VeraGridEngine.Simulations.ContingencyAnalysis.Methods.srap import (
    BusesForSrap,
    solve_simultaneous_srap,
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
    active_mon = mon_idx[nc.passive_branch_data.active[mon_idx].astype(bool)]
    if len(active_mon) == 0:
        empty_i = np.zeros(0, dtype=int)
        empty_f = np.zeros(0, dtype=float)
        return empty_i, empty_f, empty_f

    exclude = set(int(x) for x in excluded_branches)
    if multi_contingency is not None:
        exclude.update(int(x) for x in multi_contingency.branch_indices)
        if multi_contingency.island_zero_branches is not None:
            exclude.update(int(x) for x in multi_contingency.island_zero_branches)

    sec_branches = np.array([int(b) for b in active_mon if int(b) not in exclude], dtype=int)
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
               "Solved with SRAP"]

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
                 solved_by_srap: bool = False):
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
                self.solved_by_srap]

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
            solved_by_srap: bool = False):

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
            solved_by_srap=solved_by_srap)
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

        # If we are analyzing a base case, we report base case
        # If we are analyzing an overload due to a contingency (not in base), we report:
        # --- If 'SRAP applicable' we report "Post-SRAP loading (pu)"
        # --- If it is different to 'SRAP  applicable' (only two options available "not applicable" o "not needed") and we report "Post-Contingency loading (pu)"

        df["Overload for reporting"] = np.select(
            condlist=[(df["Contingency"] == "Base"),
                      (df["Contingency"] != "Base") & (df["SRAP availability"] == "SRAP applicable"),
                      (df["Contingency"] != "Base") & (df["SRAP availability"] != "SRAP applicable")],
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
                srap_simultaneous: bool = True):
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

        # Pass 1: classify overloaded candidate branches and identify simultaneous-SRAP items
        records = []
        prim_record_indices = []
        prim_ptdfc_rows = {}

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
                c_flow_cx = complex(contingency_flows[m])
                p_c = float(c_flow_cx.real)
                q_c = float(c_flow_cx.imag)
                p_limit = 0.0

                is_primary_srap = (
                    using_srap
                    and cond_srap
                    and ov_status == 2
                    and abs(q_c) < rate_goal
                )

                if using_srap and cond_srap:
                    if not srap_simultaneous or not is_primary_srap:
                        PTDFc = _compute_single_ptdfc(m=m, multi_contingency=multi_contingency, PTDF=PTDF)
                        sensitivities, indices = get_sparse_array_numba(PTDFc, threshold=1e-3)
                        buses_for_srap = BusesForSrap(
                            branch_idx=m,
                            bus_indices=indices,
                            sensitivities=sensitivities,
                        )
                        if abs(q_c) < 1e-12:
                            solved_srap_raw, max_srap_power = buses_for_srap.is_solvable(
                                c_flow=p_c,
                                rating=rate_goal,
                                srap_pmax_mw=srap_max_power,
                                available_power=available_power,
                                branch_idx=m,
                                top_n=top_n,
                                srap_used_power=srap_used_power,
                                record_usage=(ov_status == 2),
                            )
                            post_srap_flow = max(abs(p_c) - abs(max_srap_power), 0.0)
                        elif abs(q_c) >= rate_goal:
                            _, max_srap_power = buses_for_srap.is_solvable(
                                c_flow=p_c,
                                rating=0.0,
                                srap_pmax_mw=srap_max_power,
                                available_power=available_power,
                                branch_idx=m,
                                top_n=top_n,
                                srap_used_power=srap_used_power,
                                record_usage=False,
                            )
                            solved_srap_raw = False
                            p_post = max(abs(p_c) - abs(max_srap_power), 0.0)
                            post_srap_flow = float(np.hypot(p_post, q_c))
                        else:
                            p_limit = float(np.sqrt(max(rate_goal * rate_goal - q_c * q_c, 0.0)))
                            solved_srap_raw, max_srap_power = buses_for_srap.is_solvable(
                                c_flow=p_c,
                                rating=p_limit,
                                srap_pmax_mw=srap_max_power,
                                available_power=available_power,
                                branch_idx=m,
                                top_n=top_n,
                                srap_used_power=srap_used_power,
                                record_usage=(ov_status == 2),
                            )
                            p_post = max(abs(p_c) - abs(max_srap_power), 0.0)
                            post_srap_flow = float(np.hypot(p_post, q_c))

                        if solved_srap_raw and ov_status == 2:
                            solved_by_srap = True
                            msg_ov = 'Overload acceptable'
                        else:
                            solved_by_srap = False
                            msg_ov = 'Overload not acceptable'
                    else:
                        p_limit = (
                            rate_goal
                            if abs(q_c) < 1e-12
                            else float(np.sqrt(max(rate_goal * rate_goal - q_c * q_c, 0.0)))
                        )
                        prim_record_indices.append(len(records))

                records.append({
                    "m": m,
                    "area_from": area_from,
                    "area_to": area_to,
                    "c_flow": c_flow,
                    "b_flow": b_flow,
                    "c_load": c_load,
                    "p_c": p_c,
                    "q_c": q_c,
                    "p_limit": p_limit,
                    "msg_ov": msg_ov,
                    "msg_srap": msg_srap,
                    "post_srap_flow": post_srap_flow,
                    "max_srap_power": max_srap_power,
                    "solved_by_srap": solved_by_srap,
                })

        # Pass 2: simultaneous active-set SRAP with secondary-overload guard
        if using_srap and srap_simultaneous and len(prim_record_indices) > 0:
            prim_m_excl = np.array([records[idx]["m"] for idx in prim_record_indices], dtype=int)
            sec_branches, sec_p_c, sec_p_limit = _build_secondary_guards(
                mon_idx=mon_idx,
                nc=nc,
                contingency_flows=contingency_flows,
                multi_contingency=multi_contingency,
                excluded_branches=prim_m_excl,
            )

            use_lp = len(prim_record_indices) >= 2
            if not use_lp:
                # Single-branch fast path with one-shot secondary overload verification
                rec = records[prim_record_indices[0]]
                m0 = rec["m"]
                ptdfc0 = _compute_single_ptdfc(m=m0, multi_contingency=multi_contingency, PTDF=PTDF)
                prim_ptdfc_rows[m0] = ptdfc0
                sens0, idx0 = get_sparse_array_numba(ptdfc0, threshold=1e-3)
                buses0 = BusesForSrap(branch_idx=m0, bus_indices=idx0, sensitivities=sens0)
                solved0, relief0, used_buses0, p_used0 = buses0.compute_greedy_curtailment(
                    c_flow=rec["p_c"],
                    rating=rec["p_limit"],
                    srap_pmax_mw=srap_max_power,
                    available_power=available_power,
                    top_n=top_n,
                )
                sec_violated = False
                if solved0 and len(sec_branches) > 0 and len(used_buses0) > 0:
                    sec_ptdf_used = _compute_ptdf_submatrix(
                        rows=sec_branches,
                        cols=used_buses0,
                        multi_contingency=multi_contingency,
                        PTDF=PTDF,
                    )
                    sec_violated = bool(np.any(np.abs(sec_p_c - sec_ptdf_used @ p_used0) > sec_p_limit + 1e-4))

                if sec_violated:
                    use_lp = True
                else:
                    rec["max_srap_power"] = abs(relief0)
                    p_post0 = max(abs(rec["p_c"]) - abs(relief0), 0.0)
                    rec["post_srap_flow"] = (
                        p_post0 if abs(rec["q_c"]) < 1e-12 else float(np.hypot(p_post0, rec["q_c"]))
                    )
                    if solved0:
                        rec["solved_by_srap"] = True
                        rec["msg_ov"] = 'Overload acceptable'
                        if srap_used_power is not None and len(used_buses0) > 0:
                            srap_used_power[m0, used_buses0] += p_used0

            if use_lp:
                cand_set: set[int] = set()
                prim_ptdfc_list = []
                prim_m_arr = np.array([records[idx]["m"] for idx in prim_record_indices], dtype=int)
                prim_p_arr = np.array([records[idx]["p_c"] for idx in prim_record_indices], dtype=float)
                prim_lim_arr = np.array([records[idx]["p_limit"] for idx in prim_record_indices], dtype=float)

                for r_pos, rec_idx in enumerate(prim_record_indices):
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
                    n_prim = len(prim_record_indices)
                    solved_mask = np.zeros(n_prim, dtype=bool)
                    relief_vec = np.zeros(n_prim, dtype=float)
                    u_vec = np.zeros(0, dtype=float)

                for r_pos, rec_idx in enumerate(prim_record_indices):
                    rec = records[rec_idx]
                    rel_r = float(relief_vec[r_pos])
                    p_post_r = rec["p_c"] - rel_r
                    rec["max_srap_power"] = abs(rel_r)
                    rec["post_srap_flow"] = (
                        abs(p_post_r)
                        if abs(rec["q_c"]) < 1e-12
                        else float(np.hypot(p_post_r, rec["q_c"]))
                    )
                    if bool(solved_mask[r_pos]):
                        rec["solved_by_srap"] = True
                        rec["msg_ov"] = 'Overload acceptable'
                    else:
                        rec["solved_by_srap"] = False
                        rec["msg_ov"] = 'Overload not acceptable'

                if srap_used_power is not None and len(cand_buses) > 0 and np.any(u_vec > 0.0) and np.any(solved_mask):
                    ov_weights = np.maximum(np.abs(prim_p_arr) - prim_lim_arr, 0.0)
                    solved_weights = np.where(solved_mask, ov_weights, 0.0)
                    w_sum = float(np.sum(solved_weights))
                    if w_sum > 1e-12:
                        weights = solved_weights / w_sum
                    else:
                        n_s = float(np.count_nonzero(solved_mask))
                        weights = np.where(solved_mask, 1.0 / n_s, 0.0)
                    for r_pos, rec_idx in enumerate(prim_record_indices):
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
                         solved_by_srap=rec["solved_by_srap"])
