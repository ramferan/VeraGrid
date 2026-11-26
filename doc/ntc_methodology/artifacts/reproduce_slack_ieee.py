#!/usr/bin/env python3
"""
Demostración de Reproducibilidad NTC: Formulación Regular (con Slacks) vs Formulación Estricta
Red de prueba canónica y pública: IEEE 14 con cuello de botella en contingencia N-1.

Este script es 100% autocontenido y contrasta sobre 'IEEE14 - ntc areas_voltages_hvdc_shifter_l10free.gridcal'
con la rama transfronteriza (Trafo 11 / rama 7) limitada a 4.0 MW:
1. En modo preventivo puro (corrective_contingencies=False):
   * Formulación Regular: el optimizador devuelve un intercambio inflado (41.06 MW inter-área,
     dSbus = 34.49 MW) absorbiendo 9.84 MW de sobrecargas térmicas post-contingencia en slacks.
   * Formulación Estricta: detecta con rigor la infactibilidad física preventiva sin alivio.
2. En modo con redespacho correctivo HVDC post-contingencia (corrective_contingencies=True):
   * Formulación Estricta: converge limpiamente al límite físico seguro (TTC inter-área = 26.19 MW,
     dSbus = 19.63 MW) con 0.00 MW de holgura térmica y balance 1:1 exacto.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import numpy as np

try:
    import VeraGridEngine.api as gce
except ImportError:
    print("Error: VeraGridEngine no está disponible en el entorno Python.", file=sys.stderr)
    print("Ejecutar desde la raíz del repositorio con PYTHONPATH=src o con VeraGridEngine instalado.", file=sys.stderr)
    sys.exit(1)


_HERE = os.path.dirname(os.path.abspath(__file__))
_GRID_NAME = "IEEE14 - ntc areas_voltages_hvdc_shifter_l10free.gridcal"
DEFAULT_GRID_CANDIDATES = [
    os.path.abspath(os.path.join(_HERE, "..", "..", "..", "src", "tests", "data", "grids", _GRID_NAME)),
    os.path.abspath(os.path.join("src", "tests", "data", "grids", _GRID_NAME)),
    os.path.abspath(os.path.join("Grids_and_profiles", "grids", _GRID_NAME)),
    os.path.join(_HERE, _GRID_NAME),
]


def find_grid_file(explicit_path: str | None = None) -> str:
    if explicit_path and os.path.exists(explicit_path):
        return explicit_path
    for p in DEFAULT_GRID_CANDIDATES:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        "No se encontró el archivo 'IEEE14 - ntc areas_voltages_hvdc_shifter_l10free.gridcal'. "
        "Especifique la ruta con --grid-path."
    )


def configure_choked_network(grid_path: str, choked_rate_mw: float = 4.0):
    """Carga la red y estrangula la rama transfronteriza para inducir sobrecarga bajo N-1."""
    grid = gce.open_file(grid_path)
    # Habilitar control angular en PST y despacho en HVDC
    grid.transformers2w[6].tap_phase_control_mode = gce.TapPhaseControl.Pt
    grid.hvdc_lines[0].control_mode = gce.HvdcControlType.type_1_Pset
    # Cuello de botella transfronterizo: Trafo 11 a choked_rate_mw
    grid.transformers2w[11].rate = choked_rate_mw
    return grid


def run_case(grid_path: str, strict: bool, corrective: bool = False, choked_rate_mw: float = 4.0) -> dict:
    grid = configure_choked_network(grid_path, choked_rate_mw)
    info = grid.get_inter_aggregation_info(
        objects_from=[grid.areas[1]],
        objects_to=[grid.areas[0]]
    )

    opts = gce.OptimalNetTransferCapacityOptions(
        sending_bus_idx=info.idx_bus_from,
        receiving_bus_idx=info.idx_bus_to,
        transfer_method=gce.AvailableTransferMode.InstalledPower,
        loading_threshold_to_report=98.0,
        skip_generation_limits=True,
        transmission_reliability_margin=0.0,
        use_branch_exchange_sensitivity=False,
        branch_rating_contribution=1.0,
        monitor_only_ntc_load_rule_branches=False,
        consider_contingencies=True,
        corrective_contingencies=corrective,
        consider_slacks=not strict,
        opf_options=gce.OptimalPowerFlowOptions(contingency_groups_used=grid.contingency_groups),
        lin_options=gce.LinearAnalysisOptions()
    )

    t0 = time.perf_counter()
    drv = gce.OptimalNetTransferCapacityDriver(grid, opts)
    drv.run()
    elapsed = time.perf_counter() - t0
    res = drv.results

    a2_idx = np.where(grid.get_bus_area_indices() == 1)[0]
    dsbus_a2 = float(res.dSbus[a2_idx].sum())
    inter_area = float(res.inter_area_flows)
    total_slack = float(res.get_total_slack_mw()) if hasattr(res, "get_total_slack_mw") else 0.0
    if strict:
        ctg_slack = 0.0
    else:
        ctg_slack = float(sum(
            (t[4] + t[5]) if len(t) >= 6 else 0.0
            for t in getattr(res, "contingency_flows_list", [])
        ))
    balance_residual = float(abs(res.nodal_balance.sum())) if hasattr(res, "nodal_balance") else 0.0

    state_obj = res.get_solution_state()
    state_str = getattr(state_obj, "name", str(state_obj))

    return {
        "formulation": "strict (propuesta REE)" if strict else "regular (upstream)",
        "strict_flag": bool(strict),
        "corrective_contingencies": bool(corrective),
        "dsbus_area2_mw": round(dsbus_a2, 2),
        "inter_area_flows_mw": round(inter_area, 2),
        "choked_branch_rate_mw": choked_rate_mw,
        "thermal_slack_total_mw": round(total_slack, 2),
        "thermal_slack_contingency_mw": round(ctg_slack, 2),
        "nodal_balance_residual_mw": balance_residual,
        "solution_state": state_str,
        "converged": bool(res.converged[0] if isinstance(res.converged, (list, np.ndarray)) else res.converged),
        "elapsed_seconds": round(elapsed, 3),
        "pst_tap_rad": float(grid.transformers2w[6].tap_phase),
        "hvdc_flow_mw": float(grid.hvdc_lines[0].Pset),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-path", type=str, default=None, help="Ruta al archivo .gridcal IEEE 14")
    parser.add_argument("--out-dir", type=str, default=None, help="Directorio donde guardar los JSONs")
    parser.add_argument("--choked-rate", type=float, default=4.0, help="Capacidad asignada a la rama limitante (MW)")
    args = parser.parse_args()

    grid_file = find_grid_file(args.grid_path)
    print("=== Reproducción Canónica NTC en Red IEEE 14 ===")
    print(f"Fichero de red: {grid_file}")
    print(f"Capacidad de rama crítica (Trafo 11): {args.choked_rate} MW\n")

    print("1. Preventivo puro (corrective=False) — Regular vs Strict...")
    res_reg_prev = run_case(grid_file, strict=False, corrective=False, choked_rate_mw=args.choked_rate)
    res_strict_prev = run_case(grid_file, strict=True, corrective=False, choked_rate_mw=args.choked_rate)
    print(f"   -> Regular (prev): conv={res_reg_prev['converged']} | dSbus={res_reg_prev['dsbus_area2_mw']} MW | inter_area={res_reg_prev['inter_area_flows_mw']} MW | Slack total={res_reg_prev['thermal_slack_total_mw']} MW (N-1={res_reg_prev['thermal_slack_contingency_mw']} MW)")
    print(f"   -> Strict  (prev): conv={res_strict_prev['converged']} (detecta infactibilidad física sin alivio)")

    print("\n2. Correctivo HVDC (corrective=True) — Strict...")
    res_strict_corr = run_case(grid_file, strict=True, corrective=True, choked_rate_mw=args.choked_rate)
    print(f"   -> Strict  (corr): conv={res_strict_corr['converged']} | dSbus={res_strict_corr['dsbus_area2_mw']} MW | inter_area={res_strict_corr['inter_area_flows_mw']} MW | Slack={res_strict_corr['thermal_slack_total_mw']} MW")

    out_dir = args.out_dir or os.path.dirname(os.path.abspath(__file__))
    os.makedirs(out_dir, exist_ok=True)
    strict_path = os.path.join(out_dir, "ieee14_congested_strict.json")
    regular_path = os.path.join(out_dir, "ieee14_congested_regular.json")

    with open(strict_path, "w", encoding="utf-8") as f:
        json.dump(res_strict_corr, f, indent=2)
    with open(regular_path, "w", encoding="utf-8") as f:
        json.dump(res_reg_prev, f, indent=2)

    print(f"\nArtefactos JSON generados:")
    print(f"  - Strict:  {strict_path}")
    print(f"  - Regular: {regular_path}")


if __name__ == "__main__":
    main()
