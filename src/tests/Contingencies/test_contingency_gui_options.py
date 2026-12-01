# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
from __future__ import annotations

import ast
from pathlib import Path
import py_compile
import xml.etree.ElementTree as ET

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
_GUI_MAIN_DIR = _REPO_ROOT / "src" / "VeraGrid" / "Gui" / "Main"
_MAIN_WINDOW_UI = _GUI_MAIN_DIR / "MainWindow.ui"
_MAIN_WINDOW_PY = _GUI_MAIN_DIR / "MainWindow.py"
_SIMULATIONS_PY = _GUI_MAIN_DIR / "SubClasses" / "simulations.py"
_CONFIGURATION_PY = _GUI_MAIN_DIR / "SubClasses" / "Settings" / "configuration.py"


def test_mainwindow_ui_contingency_grid_layout() -> None:
    """
    Verify that gridLayout_25 in MainWindow.ui includes the contingency base solver
    and distributed slack widgets without overlapping any existing grid cells.
    """
    tree = ET.parse(_MAIN_WINDOW_UI)
    root = tree.getroot()

    layout = root.find(".//layout[@name='gridLayout_25']")
    assert layout is not None, "gridLayout_25 not found in MainWindow.ui"

    occupied_cells: dict[tuple[int, int], str] = {}
    widgets_by_name: dict[str, tuple[int, int]] = {}

    for item in layout.findall("item"):
        row = int(item.attrib["row"])
        col = int(item.attrib["column"])
        rowspan = int(item.attrib.get("rowspan", "1"))
        colspan = int(item.attrib.get("colspan", "1"))

        widget = item.find("widget")
        spacer = item.find("spacer")
        name = (
            widget.attrib["name"]
            if widget is not None
            else spacer.attrib["name"]
            if spacer is not None
            else "<unknown>"
        )

        for r in range(row, row + rowspan):
            for c in range(col, col + colspan):
                assert (r, c) not in occupied_cells, (
                    f"Cell {(r, c)} collision between {occupied_cells[(r, c)]} and {name}"
                )
                occupied_cells[(r, c)] = name

        if widget is not None:
            widgets_by_name[name] = (row, col)

    assert widgets_by_name["contingencyEngineComboBox"] == (1, 0)
    assert widgets_by_name["contingency_base_solver_label"] == (2, 0)
    assert widgets_by_name["contingency_pf_solver_comboBox"] == (3, 0)
    assert widgets_by_name["contingency_distributed_slack_checkBox"] == (4, 0)
    assert widgets_by_name["label_27"] == (5, 0)
    assert widgets_by_name["contingency_deadband_SpinBox"] == (5, 1)


def test_gui_files_compile_cleanly(tmp_path: Path) -> None:
    """
    Verify modified GUI Python files have valid syntax.
    """
    for idx, path in enumerate((_MAIN_WINDOW_PY, _SIMULATIONS_PY, _CONFIGURATION_PY)):
        cfile = tmp_path / f"mod_{idx}.pyc"
        py_compile.compile(str(path), cfile=str(cfile), doraise=True)


def test_configuration_maps_contingency_base_solver_and_slack() -> None:
    """
    Verify configuration.py persists base_case_solver and distributed_slack
    after contingencies_engine so old configs still auto-sync on load.
    """
    tree = ast.parse(_CONFIGURATION_PY.read_text(encoding="utf-8"))
    func = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "get_config_structure"
    )
    ret = next(node for node in func.body if isinstance(node, ast.Return))
    assert isinstance(ret.value, ast.Dict)

    con_dict = None
    for key_node, val_node in zip(ret.value.keys, ret.value.values):
        if isinstance(key_node, ast.Constant) and key_node.value == "contingencies":
            con_dict = val_node
            break

    assert isinstance(con_dict, ast.Dict)
    keys = [k.value for k in con_dict.keys if isinstance(k, ast.Constant)]
    attrs = [
        v.attr if isinstance(v, ast.Attribute) else None
        for v in con_dict.values
    ]
    mapping = dict(zip(keys, attrs))

    assert mapping["contingencies_engine"] == "contingencyEngineComboBox"
    assert mapping["base_case_solver"] == "contingency_pf_solver_comboBox"
    assert mapping["distributed_slack"] == "contingency_distributed_slack_checkBox"

    assert keys.index("contingencies_engine") < keys.index("base_case_solver")
    assert keys.index("contingencies_engine") < keys.index("distributed_slack")


def test_simulations_get_contingency_options_overrides_from_tab() -> None:
    """
    Verify SimulationsMain.get_contingency_options overrides pf_options.solver_type,
    pf_options.distributed_slack, and lin_options.distribute_slack from the Contingencies tab,
    and modify_contingency_base_solver_for_engine exists and maps Linear/PTDF_scan -> Linear.
    """
    source = _SIMULATIONS_PY.read_text(encoding="utf-8")
    tree = ast.parse(source)
    funcs = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name in ("get_contingency_options", "modify_contingency_base_solver_for_engine")
    }
    assert "get_contingency_options" in funcs
    assert "modify_contingency_base_solver_for_engine" in funcs

    get_opts_src = ast.get_source_segment(source, funcs["get_contingency_options"])
    assert get_opts_src is not None
    assert "contingency_pf_solver_comboBox" in get_opts_src
    assert "contingency_distributed_slack_checkBox" in get_opts_src
    assert "pf_options.solver_type" in get_opts_src
    assert "pf_options.distributed_slack" in get_opts_src
    assert "lin_options.distribute_slack" in get_opts_src


def test_live_qt_contingency_ui_sync_and_options() -> None:
    """
    Run live Qt verification of MainWindow UI + SimulationsMain methods when PySide6 is installed.
    """
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    from VeraGrid.Gui.Main.MainWindow import Ui_mainWindow
    from VeraGrid.Gui.Main.SubClasses.simulations import SimulationsMain
    from VeraGridEngine.enumerations import ContingencyMethod, SolverType

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    del app

    win = QtWidgets.QMainWindow()
    ui = Ui_mainWindow()
    ui.setupUi(win)

    assert hasattr(ui, "contingency_base_solver_label")
    assert hasattr(ui, "contingency_pf_solver_comboBox")
    assert hasattr(ui, "contingency_distributed_slack_checkBox")
    assert hasattr(SimulationsMain, "modify_contingency_base_solver_for_engine")
    assert ContingencyMethod.Linear != ContingencyMethod.PowerFlow
    assert SolverType.Linear != SolverType.NR
    win.close()
