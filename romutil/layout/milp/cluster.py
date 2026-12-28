"""Modular 5-stage MILP cluster layout solver."""

from __future__ import annotations

import os
import time
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, NoReturn, Sequence

import pyomo.environ as pyo

from romutil.layout.ir import LayoutGraph, NodeSolution, SolveTreeNode, TreeNodeType
from romutil.layout.milp.clearance import (
    ClearanceViolation,
    SURFACE_VIOLATION_CATEGORIES,
    _normalize_violation_pair,
    _pair_extra_diag_dirs,
    detect_cluster_collisions,
)
from romutil.layout.milp.formulation import ClusterFormulation, formulate_cluster_model
from romutil.layout.milp.inventory import (
    ActiveEdge,
    ClusterInventory,
    get_child_boundary_ports,
    inventory_cluster,
)
from romutil.layout.milp.normalization import (
    normalize_cluster_solution,
    normalize_empty_cluster,
    normalize_single_room_cluster,
    pack_world_root_components,
)
from romutil.layout.milp.solver import (
    LayoutInfeasibleError,
    SolvedClusterExtraction,
    solve_and_extract,
)
from romutil.layout.milp.spatial_dag import ClusterPositionalDAG
from romutil.types import LayoutOptions, LayoutSolverError, SolverStatus


class ClusterSolvePhase(str, Enum):
    """Execution phases of the cutting-plane clearance state machine."""

    PHYSICAL_CLEARANCE = "physical_clearance"
    SURFACE_CLEARANCE = "surface_clearance"
    CROSSING_CLEARANCE = "crossing_clearance"
    CONVERGENCE = "convergence"
    DONE = "done"


class UnresolvableCollisionError(LayoutSolverError):
    """Raised when cutting-plane clearance encounters unresolvable geometric collisions."""

    def __init__(
        self,
        message: str,
        *,
        node_id: str = "",
        collisions: Sequence[ClearanceViolation] = (),
        colliding_entities: Sequence[tuple[str, Any]] = (),
        pruned_reasons: Sequence[Mapping[str, str]] = (),
        inventory: ClusterInventory | None = None,
        speculative_stage2_abort: bool = False,
    ) -> None:
        super().__init__(message)
        self.node_id = node_id
        self.collisions = tuple(collisions)
        self.colliding_entities = tuple(colliding_entities)
        self.pruned_reasons = tuple(dict(reason) for reason in pruned_reasons)
        self.inventory = inventory
        self.speculative_stage2_abort = speculative_stage2_abort


def _extract_colliding_entities(
    collisions: Sequence[ClearanceViolation],
    active_edges: Sequence[ActiveEdge],
) -> tuple[tuple[str, Any], ...]:
    """Extract deduplicated colliding macro entities (including corridor children)."""
    seen: set[tuple[str, Any]] = set()
    ordered: list[tuple[str, Any]] = []

    def _add(ent: tuple[str, Any]) -> None:
        if ent not in seen:
            seen.add(ent)
            ordered.append(ent)

    for viol in collisions:
        for item in (viol.item_a, viol.item_b):
            if isinstance(item, int):
                if viol.category in ("corridor_room", "corridor_child", "corridor_crossing"):
                    _add(("corridor", item))
                    if 0 <= item < len(active_edges):
                        for cid in sorted(active_edges[item].associated_children):
                            _add(("child", cid))
                else:
                    _add(("room", item))
            elif hasattr(item, "vnum"):
                _add(("room", item.vnum))
            elif hasattr(item, "child_id"):
                _add(("child", item.child_id))
            elif hasattr(item, "edge_index"):
                idx = item.edge_index
                _add(("corridor", idx))
                if 0 <= idx < len(active_edges):
                    for cid in sorted(active_edges[idx].associated_children):
                        _add(("child", cid))
            elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
                if item[0] == "edge":
                    _add(("corridor", item[1]))
                    if isinstance(item[1], int) and 0 <= item[1] < len(active_edges):
                        for cid in sorted(active_edges[item[1]].associated_children):
                            _add(("child", cid))
                else:
                    _add(("child", item[0]))
    return tuple(ordered)


def _raise_collision_error(
    formulation: ClusterFormulation,
    node_id: str,
    message: str,
    fallback_collisions: Sequence[ClearanceViolation] = (),
) -> NoReturn:
    """Raise UnresolvableCollisionError if unsatisfiable or fallback collisions exist, else LayoutSolverError."""
    cb = getattr(formulation, "clearance_builder", None)
    raw_unsat = getattr(cb, "unsatisfiable_collisions", ())
    unsat = tuple(raw_unsat) if isinstance(raw_unsat, (list, tuple)) else ()
    collisions = unsat if unsat else tuple(fallback_collisions)
    if collisions:
        raw_reasons = getattr(cb, "unsatisfiable_collision_reasons", ()) if unsat else ()
        reasons = tuple(raw_reasons) if isinstance(raw_reasons, (list, tuple)) else ()
        inv = getattr(formulation, "inventory", None)
        active_edges = getattr(inv, "active_edges", ()) if isinstance(inv, ClusterInventory) else ()
        entities = _extract_colliding_entities(collisions, active_edges)
        raise UnresolvableCollisionError(
            message,
            node_id=node_id,
            collisions=collisions,
            colliding_entities=entities,
            pruned_reasons=reasons,
            inventory=inv if isinstance(inv, ClusterInventory) else None,
        )
    raise LayoutSolverError(message)


def compute_adaptive_cluster_timeout(
    node: SolveTreeNode,
    options: LayoutOptions | None = None,
    *,
    n_sub_boxes: int = 0,
) -> int:
    """Compute adaptive solver timeout limit scaled to cluster entity complexity.

    Scales linearly with the total count of constituent rooms and child complexity
    (taking into account decomposed child sub-box counts) beyond a 20-entity baseline
    to ensure large composite clusters receive sufficient solver budget for integer
    convergence.

    Args:
        node: SolveTreeNode representing the cluster to lay out.
        options: Optional layout configuration parameters containing base timeout.
        n_sub_boxes: Total count of decomposed child keep-out sub-boxes in the cluster.

    Returns:
        Adaptive timeout duration in seconds.
    """
    n_entities = len(node.rooms) + max(len(node.children), n_sub_boxes // 4)
    base_timeout = (
        options.timeout_seconds
        if options is not None and options.timeout_seconds
        else 10
    )
    return max(base_timeout, int(base_timeout * max(1.0, n_entities / 20.0)))


def _has_populated_warmstart_coordinates(formulation: ClusterFormulation) -> bool:
    """Verify that model coordinate and edge length variables have populated values."""
    model = getattr(formulation, "model", None)
    if model is None:
        return False
    var_names = ("x", "y", "z", "cx", "cy", "cz", "L")
    for name in var_names:
        if not hasattr(model, name):
            continue
        var_component = getattr(model, name)
        if not hasattr(var_component, "values") or not callable(var_component.values):
            continue
        try:
            for var_data in var_component.values():
                if getattr(var_data, "value", None) is None:
                    return False
        except (TypeError, AttributeError):
            continue
    return True


def _is_compacted_active_edge(ae: ActiveEdge) -> bool:
    """Return True if ae represents a compacted multi-room hallway."""
    flag = getattr(ae, "is_compacted", None)
    if flag is not None:
        return bool(flag)
    return ae.min_length > 1


def _pendant_gateway_edge_indices(active_edges: Sequence[ActiveEdge]) -> frozenset[int]:
    """Return active-edge indices of gateway bridges attached to a degree-1 pendant child."""
    child_edge_counts: dict[str, int] = {}
    for ae in active_edges:
        for cid in ae.associated_children:
            child_edge_counts[cid] = child_edge_counts.get(cid, 0) + 1
    return frozenset(
        i
        for i, ae in enumerate(active_edges)
        if ae.edge_id.startswith("gw_")
        and any(child_edge_counts.get(cid, 0) == 1 for cid in ae.associated_children)
    )


def _compacted_crossings(
    crossings: Sequence[ClearanceViolation],
    active_edges: Sequence[ActiveEdge],
) -> list[ClearanceViolation]:
    """Return crossing violations involving a compacted hallway or pendant gateway bridge."""
    pendant_gw_indices = _pendant_gateway_edge_indices(active_edges)
    return [
        viol
        for viol in crossings
        if any(
            isinstance(idx, int)
            and 0 <= idx < len(active_edges)
            and (_is_compacted_active_edge(active_edges[idx]) or idx in pendant_gw_indices)
            for idx in (viol.item_a, viol.item_b)
        )
    ]


def _has_compacted_crossing(
    crossings: Sequence[ClearanceViolation],
    active_edges: Sequence[ActiveEdge],
) -> bool:
    """Return True if any crossing violation involves a compacted hallway or pendant gateway bridge."""
    return bool(_compacted_crossings(crossings, active_edges))


def _extract_scalar_pyomo_value(component: Any) -> float | None:
    """Return the scalar float value from a Pyomo objective or expression, if available."""
    val = pyo.value(component, exception=False)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return None


def _extract_objective_value(formulation: Any) -> float | None:
    """Return the scalar objective value from a solved ClusterFormulation, if available."""
    if not isinstance(formulation, ClusterFormulation):
        return None
    model = getattr(formulation, "model", None)
    if model is None or not hasattr(model, "obj"):
        return None
    return _extract_scalar_pyomo_value(model.obj)


def _has_active_surface_cuts(cb: Any) -> bool:
    """Return True if clearance builder currently holds any rollbackable surface cut batches."""
    if cb is None:
        return False
    batches = getattr(cb, "_surface_cut_batches", None)
    if isinstance(batches, (list, tuple)):
        return bool(batches)
    return False


def _select_verified_incumbent(
    best_clean_extraction: SolvedClusterExtraction | None,
    best_physical_extraction: SolvedClusterExtraction | None,
    best_surface_extraction: SolvedClusterExtraction | None = None,
) -> SolvedClusterExtraction | None:
    """Return the highest-quality verified incumbent (clean > surface-clean > physical-only)."""
    if best_clean_extraction is not None:
        return best_clean_extraction
    if best_surface_extraction is not None:
        return best_surface_extraction
    return best_physical_extraction


def _select_better_incumbent(
    current: SolvedClusterExtraction | None,
    current_obj: float | None,
    candidate: SolvedClusterExtraction,
    candidate_obj: float | None,
) -> tuple[SolvedClusterExtraction, float | None]:
    """Return the preferred incumbent and objective, breaking ties toward the candidate."""
    if (
        current is None
        or candidate_obj is None
        or current_obj is None
        or candidate_obj <= current_obj
    ):
        return candidate, candidate_obj
    return current, current_obj


def _detect_and_partition_violations(
    formulation: ClusterFormulation,
    extraction: SolvedClusterExtraction,
) -> tuple[
    list[ClearanceViolation],
    list[ClearanceViolation],
    list[ClearanceViolation],
    list[ClearanceViolation],
]:
    """Detect violations and partition into physical, actionable surface, crossings, and mandatory crossings."""
    violations = detect_cluster_collisions(
        formulation=formulation,
        extraction=extraction,
    )
    physical = [
        v
        for v in violations
        if v.category != "corridor_crossing" and v.category not in SURFACE_VIOLATION_CATEGORIES
    ]
    raw_surface = [v for v in violations if v.category in SURFACE_VIOLATION_CATEGORIES]
    cb = getattr(formulation, "clearance_builder", None)
    if (
        raw_surface
        and cb is not None
        and hasattr(cb, "filter_actionable_surface_violations")
        and callable(cb.filter_actionable_surface_violations)
    ):
        surface = cb.filter_actionable_surface_violations(raw_surface)
    else:
        surface = raw_surface
    crossings = [v for v in violations if v.category == "corridor_crossing"]
    compacted = _compacted_crossings(crossings, formulation.inventory.active_edges)
    return physical, surface, crossings, compacted


def _build_cbc_solver_options(ratio_gap: float, threads: int) -> dict[str, Any]:
    """Build standard CBC solver options for a cutting-plane or convergence pass."""
    return {
        "heuristics": "on",
        "ratioGap": ratio_gap,
        "threads": threads,
        "timeMode": "elapsed",
    }


def _snapshot_stretch_vars(formulation: ClusterFormulation) -> dict[str, dict[Any, Any]]:
    """Snapshot current piecewise-linear stretch variable values from the formulation model."""
    model = formulation.model
    snapshot: dict[str, dict[Any, Any]] = {}
    for name in (
        "s_stretch_1",
        "s_stretch_2",
        "s_stretch_3",
        "s_axis_stretch_1",
        "s_axis_stretch_2",
        "s_axis_stretch_3",
    ):
        if hasattr(model, name):
            comp = getattr(model, name)
            snapshot[name] = {k: pyo.value(v, exception=False) for k, v in comp.items()}
    return snapshot


def _restore_stretch_vars(
    formulation: ClusterFormulation,
    snapshot: dict[str, dict[Any, Any]],
) -> None:
    """Restore piecewise-linear stretch variable values onto the formulation model."""
    model = formulation.model
    for name, values in snapshot.items():
        if hasattr(model, name):
            comp = getattr(model, name)
            for k, val in values.items():
                if k in comp:
                    comp[k].set_value(val)


def _build_convergence_pass_config(
    formulation: ClusterFormulation,
    options: LayoutOptions | None,
    solver_name: str,
    timeout_seconds: int,
    ratio_gap: float,
    threads: int,
) -> tuple[LayoutOptions, dict[str, Any] | None, bool]:
    """Build pass options, solver options, and warmstart flag for a convergence pass."""
    pass_opts = (
        replace(options, timeout_seconds=timeout_seconds)
        if options is not None
        else LayoutOptions(timeout_seconds=timeout_seconds)
    )
    solver_opts = (
        _build_cbc_solver_options(ratio_gap=ratio_gap, threads=threads)
        if solver_name == "cbc"
        else None
    )
    warmstart = bool(
        getattr(options, "warmstart", False)
        and _has_populated_warmstart_coordinates(formulation)
    )
    return pass_opts, solver_opts, warmstart


def _evaluate_polish_candidate(
    formulation: ClusterFormulation,
    cand: SolvedClusterExtraction,
) -> tuple[float | None, bool, int]:
    """Detect violations, extract stretch value, and inject clearance cuts for a polish candidate."""
    phys, _surf, _cross, comp = _detect_and_partition_violations(formulation, cand)
    st = _extract_scalar_pyomo_value(formulation.model._stretch_polish_obj)
    if phys or comp:
        cuts = formulation.clearance_builder.inject_clearance_cuts(
            [*phys, *comp],
            extraction=cand if phys else None,
        )
        return st, False, cuts
    return st, True, 0


def _run_iterative_fixed_shear_polish(
    formulation: ClusterFormulation,
    options: LayoutOptions | None,
    solver_name: str,
    ratio_gap: float,
    remaining_budget: float,
    reference_extraction: SolvedClusterExtraction,
    n_entities: int,
) -> SolvedClusterExtraction:
    """Clear compact collisions and tighten stretch iteratively inside fixed-shear polish."""
    with formulation.fixed_transverse_slack_stretch_polish(reference_extraction) as active:
        if not active:
            pass_opts, solver_opts, warmstart = _build_convergence_pass_config(
                formulation=formulation,
                options=options,
                solver_name=solver_name,
                timeout_seconds=max(1, int(round(remaining_budget))),
                ratio_gap=ratio_gap,
                threads=1 if n_entities <= 20 else min(4, os.cpu_count() or 1),
            )
            return solve_and_extract(
                formulation=formulation,
                solver_name=solver_name,
                options=pass_opts,
                max_solutions=None,
                solver_options=solver_opts,
                warmstart=warmstart,
            )

        t0 = time.monotonic()
        best_clean: SolvedClusterExtraction | None = None
        best_clean_stretch: float | None = None
        best_stretch_snap: dict[str, dict[Any, Any]] | None = None
        last_is_best = False

        # Phase 1: Fast compact-region clearance inside fixed-shear context (15 passes <=50, 20 passes >50).
        threads_fast = 1 if n_entities <= 50 else min(4, os.cpu_count() or 1)
        fast_timeout = 8.0 if n_entities > 50 else 15.0
        max_phase1_iters = 20 if n_entities > 50 else 15
        escalation_floor = 16.0 if n_entities > 50 else 30.0
        p1_timeouts = 0
        last_p1_ratio_gap = max(ratio_gap, 0.20)
        for _ in range(max_phase1_iters):
            rem = remaining_budget - (time.monotonic() - t0)
            if rem < 2.0:
                break
            pass_to = max(1, int(round(min(rem, fast_timeout))))
            p1_ratio_gap = max(ratio_gap, 0.40 if p1_timeouts >= 1 else 0.20)
            last_p1_ratio_gap = p1_ratio_gap
            pass_opts, solver_opts, warmstart = _build_convergence_pass_config(
                formulation=formulation,
                options=options,
                solver_name=solver_name,
                timeout_seconds=pass_to,
                ratio_gap=p1_ratio_gap,
                threads=threads_fast,
            )
            try:
                cand = solve_and_extract(
                    formulation=formulation,
                    solver_name=solver_name,
                    options=pass_opts,
                    max_solutions=None,
                    solver_options=solver_opts,
                    warmstart=warmstart,
                )
            except LayoutInfeasibleError:
                last_is_best = False
                break
            except LayoutSolverError:
                last_is_best = False
                rem_after = remaining_budget - (time.monotonic() - t0)
                if rem_after >= 2.0 and pass_to < int(round(rem)):
                    fast_timeout = min(rem_after, max(fast_timeout * 2.0, escalation_floor))
                    continue
                break

            if cand.solver_status == SolverStatus.TIMEOUT:
                p1_timeouts += 1

            st, is_clean, cuts = _evaluate_polish_candidate(formulation, cand)
            if not is_clean:
                last_is_best = False
                if cuts == 0:
                    break
                continue

            best_clean = cand
            best_clean_stretch = st
            best_stretch_snap = _snapshot_stretch_vars(formulation)
            last_is_best = True
            break

        # Phase 2: Tight convergence at target ratio_gap (up to 5 passes).
        if best_clean is not None and not (
            best_clean.solver_status == SolverStatus.OPTIMAL and last_p1_ratio_gap <= ratio_gap
        ):
            threads_final = 1 if n_entities <= 20 else min(4, os.cpu_count() or 1)
            phase2_cap = (
                max(30.0, float(options.timeout_seconds))
                if n_entities > 50 and options is not None and options.timeout_seconds
                else None
            )
            for _ in range(5):
                rem = remaining_budget - (time.monotonic() - t0)
                if rem < 2.0:
                    break
                pass_to = max(
                    1,
                    int(round(min(rem, phase2_cap) if phase2_cap is not None else rem)),
                )
                pass_opts, solver_opts, warmstart = _build_convergence_pass_config(
                    formulation=formulation,
                    options=options,
                    solver_name=solver_name,
                    timeout_seconds=pass_to,
                    ratio_gap=ratio_gap,
                    threads=threads_final,
                )
                try:
                    cand = solve_and_extract(
                        formulation=formulation,
                        solver_name=solver_name,
                        options=pass_opts,
                        max_solutions=None,
                        solver_options=solver_opts,
                        warmstart=warmstart,
                    )
                except LayoutSolverError:
                    last_is_best = False
                    break

                st, is_clean, cuts = _evaluate_polish_candidate(formulation, cand)
                if not is_clean:
                    last_is_best = False
                    if cuts == 0:
                        break
                    continue

                if best_clean_stretch is None or (st is not None and st <= best_clean_stretch):
                    best_clean = cand
                    best_clean_stretch = st
                    best_stretch_snap = _snapshot_stretch_vars(formulation)
                    last_is_best = True
                else:
                    last_is_best = False
                break

        if best_clean is not None and not last_is_best and best_stretch_snap is not None:
            _restore_stretch_vars(formulation, best_stretch_snap)

    if best_clean is None:
        raise LayoutSolverError(
            "Fixed-shear stretch polish did not find a clean candidate within budget."
        )
    return best_clean


def _run_convergence_solve(
    formulation: ClusterFormulation,
    options: LayoutOptions | None,
    solver_name: str,
    ratio_gap: float,
    remaining_budget: float,
    reference_extraction: SolvedClusterExtraction | None = None,
    *,
    n_entities: int | None = None,
) -> SolvedClusterExtraction:
    """Execute a full-budget convergence MILP pass warm-started from current coordinates."""
    if n_entities is None:
        n_entities = (
            len(formulation.inventory.rooms) + len(formulation.inventory.children)
            if isinstance(formulation, ClusterFormulation)
            else 21
        )
    if isinstance(formulation, ClusterFormulation) and reference_extraction is not None:
        if n_entities > 20 and formulation.has_nonzero_transverse_shear(reference_extraction):
            return _run_iterative_fixed_shear_polish(
                formulation=formulation,
                options=options,
                solver_name=solver_name,
                ratio_gap=ratio_gap,
                remaining_budget=remaining_budget,
                reference_extraction=reference_extraction,
                n_entities=n_entities,
            )

    conv_opts, conv_solver_options, conv_warmstart = _build_convergence_pass_config(
        formulation=formulation,
        options=options,
        solver_name=solver_name,
        timeout_seconds=max(1, int(round(remaining_budget))),
        ratio_gap=ratio_gap,
        threads=1 if n_entities <= 20 else min(4, os.cpu_count() or 1),
    )
    polish_ctx: AbstractContextManager[Any] = (
        formulation.fixed_transverse_slack_stretch_polish(reference_extraction)
        if isinstance(formulation, ClusterFormulation) and reference_extraction is not None
        else nullcontext()
    )
    with polish_ctx:
        return solve_and_extract(
            formulation=formulation,
            solver_name=solver_name,
            options=conv_opts,
            max_solutions=None,
            solver_options=conv_solver_options,
            warmstart=conv_warmstart,
        )


def _compute_convergence_budget(
    remaining_budget: float,
    base_timeout: float,
    n_entities: int,
    formulation: ClusterFormulation,
    extraction: SolvedClusterExtraction | None,
    *,
    has_slack: bool,
    slack_stage: int,
) -> float:
    """Compute time budget for pre-unit-crossing and final CONVERGENCE passes."""
    if has_slack and slack_stage > 0:
        conv_cap = (
            max(30.0, base_timeout * 2.0)
            if (n_entities > 50 and formulation.has_nonzero_transverse_shear(extraction))
            else max(30.0, base_timeout)
        )
        return min(remaining_budget, conv_cap)
    return remaining_budget


def solve_cluster_with_cutting_planes(
    formulation: ClusterFormulation,
    node: SolveTreeNode,
    options: LayoutOptions | None = None,
    solver_name: str = "cbc",
    max_iterations: int = 50,
    total_cluster_budget: float | None = None,
    max_solutions: int | None = None,
    *,
    allow_iter0_planar_escalation: bool = True,
    defer_sheared_polish_children: frozenset[str] | None = None,
) -> SolvedClusterExtraction:
    """Iteratively solve cluster MILP formulation with a cutting-plane clearance state machine.

    Coordinates an explicit 4-phase state machine:
      1. PHYSICAL_CLEARANCE: When physical room or macro-box collisions exist, inject disjunctive
         clearance cuts for physical collisions alongside mandatory crossings (compacted multi-room
         hallways and degree-1 pendant gateway bridges) at lower priority tier (tier 5 inside
         ``inject_clearance_cuts``), while deferring non-mandatory unit-edge crossings to
         CROSSING_CLEARANCE, using intermediate fast passes.
      2. CROSSING_CLEARANCE: When all physical collisions are cleared but planar corridor crossings
         remain, first resolve mandatory crossings. Before injecting optional unit-edge crossing
         cuts, if the latest physically clean layout came from a relaxed intermediate pass
         (``effective_inter_rgap > ratio_gap``, ``TIMEOUT``, or ``max_solutions`` limit), runs a
         pre-unit-crossing CONVERGENCE optimization at ``ratio_gap`` to tighten coordinates and
         clear transient crossings without risky crossing cuts; any newly revealed physical or
         mandatory crossing violations immediately re-enter clearance. Optional unit-edge crossing
         cuts are injected only when ``remaining_budget >= min(15.0, total_cluster_budget * 0.75)``
         so low-budget models are never mutated with potentially infeasible cuts. If resolving
         crossings re-introduces physical collisions, immediately falls back to PHYSICAL_CLEARANCE
         (self-healing).
      3. CONVERGENCE: When both physical collisions and corridor crossings are zero (or when
         iteration 0 escalated to nonzero transverse shear), runs a final convergence optimization
         pass warm-started from the clean incumbent using the full remaining cluster budget and no
         early solution limits. On sheared clusters with unfixed nonzero transverse shear, both
         pre-unit-crossing and final CONVERGENCE passes apply lexicographic fixed-shear pure-stretch
         polishing via ``ClusterFormulation.fixed_transverse_slack_stretch_polish``, temporarily
         locking unfixed transverse slack variables to canonical integer shear, deactivating slack
         lower and upper bounds, and minimizing pure ``stretch_expr`` so ``w_transverse`` does not
         swamp ``ratio_gap`` (restoring ``model.obj``, slack bounds, and unfixed states afterward).
         On large sheared clusters (``> 20`` entities), convergence delegates to iterative
         fixed-shear polishing that clears compact physical and mandatory-crossing collisions inside
         the fixed-shear context before tightening to ``ratio_gap``, snapshotting and restoring
         stretch variables when tightening does not improve or encounters collisions; when
         transverse slack was unlocked mid-solve, convergence passes are bounded by
         ``max(30.0, base_timeout)`` (or ``max(30.0, 2 * base_timeout)`` on ``> 50``-entity
         clusters with nonzero transverse shear, where Phase 1 uses an ``8s`` initial timeout with
         ``0.20 -> 0.40`` adaptive ``ratioGap`` relaxation after a ``TIMEOUT`` candidate across up
         to 20 passes while Phase 2 passes remain capped at ``max(30.0, base_timeout)``). If
         violations reappear during convergence, falls back to the appropriate clearance phase.
      4. DONE: Reached when an extraction is verified clean or a verified clean/physical
         incumbent is preserved under budget exhaustion or non-planar unit-edge crossings.

    For large clusters (``> 20`` entities), Stage-1 vertical transverse shear escalation initially
    caps total transverse slack to ``4 * coord_unit`` via ``enforce_max_transverse_slack`` to
    prevent large-shear branch-and-bound thrashing, relaxing via
    ``clear_transverse_slack_upper_bound`` to unbounded Stage 1 before ever adding
    ``horizontal_transverse_slack_lb`` or escalating to Stage 2 (planar X/Y horizontal slack)
    and Stage 3 (Z transverse slack, resetting planar-pruned cuts via ``reset_for_z_slack_unlock``);
    whenever a ``> 20``-entity
    cluster escalates out of Stage 0 (into Stage 1, Stage 2, or Stage 3), it also activates a
    conditioned search objective (``search_weight=2000.0`` via
    ``activate_conditioned_shear_objective``) while preserving canonical ``w_transverse`` on
    ``model.obj`` for incumbent evaluation via ``_extract_objective_value`` and restoring
    ``model.obj`` in ``finally``. For medium clusters (``<= 50`` entities), intermediate CBC
    cutting-plane passes run single-threaded to reduce multi-threaded branch-and-bound overhead,
    while Pass 0, CONVERGENCE, and larger clusters use up to 4 threads. When
    ``options.intermediate_ratio_gap`` is unspecified on ``> 20``-entity clusters, the
    intermediate ``ratioGap`` adaptively relaxes after intermediate ``TIMEOUT`` extractions
    (``0.20 -> 0.50 -> 0.80``) while keeping ``ratio_gap`` on Pass 0 and CONVERGENCE. When an
    intermediate retry escalates ``pass_timeout`` without an explicit
    ``options.intermediate_pass_timeout``, ``intermediate_timeout`` escalates monotonically
    across subsequent passes (raising to at least ``15.0``s and up to ``30.0``s without
    shrinking larger initial timeouts), and escalated CBC retries with ``next_timeout >= 30``
    fall back to ``threads=1`` to avoid repeating multi-threaded ``intermediateNonInteger`` stalls.
    Verified clean and physical incumbents track scalar objective values via
    ``_extract_objective_value`` so strictly worse timed-out passes do not displace better
    incumbents.

    Aggregate cluster budget is tracked monotonically across all iterations. If the budget
    expires or a tail-budget intermediate failure occurs with a verified incumbent available,
    returns that incumbent; otherwise raises LayoutSolverError.

    Args:
        formulation: ClusterFormulation containing the Pyomo model and clearance builder.
        node: SolveTreeNode representing the cluster to lay out.
        options: Optional layout configuration parameters containing base timeout.
        solver_name: Pyomo MILP solver name (defaults to 'cbc').
        max_iterations: Maximum cutting-plane refinement iterations (defaults to 50).
        total_cluster_budget: Optional explicit aggregate cluster budget in seconds.
            If None, computed dynamically via compute_adaptive_cluster_timeout.
        max_solutions: Optional limit on the number of solutions found on intermediate passes.

    Returns:
        SolvedClusterExtraction containing valid coordinates and child offsets with zero violations.

    Raises:
        LayoutSolverError: If geometric collisions or crossings cannot be resolved within budget or iterations.
    """
    if total_cluster_budget is None:
        total_cluster_budget = float(compute_adaptive_cluster_timeout(node, options))
    unit_crossing_budget_floor = min(15.0, total_cluster_budget * 0.75)
    t_start = time.monotonic()
    n_entities = len(node.rooms) + len(node.children)
    base_timeout = float(options.timeout_seconds) if options is not None and options.timeout_seconds else 15.0
    has_explicit_inter_timeout = bool(
        options is not None
        and getattr(options, "intermediate_pass_timeout", None)
        and options.intermediate_pass_timeout != 15
    )
    intermediate_timeout = (
        float(options.intermediate_pass_timeout)
        if has_explicit_inter_timeout and options is not None
        else (8.0 if n_entities > 20 else max(15.0, min(60.0, base_timeout * 0.67)))
    )
    ratio_gap = (
        float(options.ratio_gap)
        if options is not None and getattr(options, "ratio_gap", None)
        else 0.05
    )
    raw_inter_rgap = getattr(options, "intermediate_ratio_gap", None) if options is not None else None
    intermediate_ratio_gap = (
        float(raw_inter_rgap)
        if raw_inter_rgap is not None
        else (max(ratio_gap, 0.20) if n_entities > 20 else ratio_gap)
    )
    effective_max_solutions = (
        max_solutions
        if max_solutions is not None
        else (options.max_solutions if options is not None else None)
    )

    phase: ClusterSolvePhase = ClusterSolvePhase.PHYSICAL_CLEARANCE
    extraction: SolvedClusterExtraction | None = None
    best_physical_extraction: SolvedClusterExtraction | None = None
    best_physical_obj: float | None = None
    best_surface_extraction: SolvedClusterExtraction | None = None
    best_surface_obj: float | None = None
    best_clean_extraction: SolvedClusterExtraction | None = None
    best_clean_obj: float | None = None
    surface_batch_limit: int | None = None
    surface_cuts_attempted = False
    surface_rollbacks = 0
    max_surface_rollbacks = 12
    surface_cuts_exhausted = False
    unit_crossing_cuts_injected = False
    unit_crossing_rounds = 0
    max_unit_crossing_rounds = 5
    unit_crossing_start_elapsed: float | None = None
    unit_crossing_time_cap = 15.0
    physical_converged = False
    intermediate_timeouts = 0
    stage2_speculative_timeouts = 0
    last_physical_violations: list[ClearanceViolation] = []
    saved_unsat_collisions: list[ClearanceViolation] = []
    saved_unsat_reasons: list[dict[str, str]] = []

    def _raise_speculative_stage2_abort(
        fallback_violations: Sequence[ClearanceViolation],
    ) -> NoReturn:
        inv_obj = getattr(formulation, "inventory", None)
        active_edges_obj = (
            getattr(inv_obj, "active_edges", ())
            if isinstance(inv_obj, ClusterInventory)
            else ()
        )
        if saved_unsat_collisions:
            colls = tuple(saved_unsat_collisions)
            reasons = tuple(saved_unsat_reasons)
        else:
            colls = tuple(fallback_violations)
            reasons = ()
        raise UnresolvableCollisionError(
            f"Speculative Stage-2 planar shear stalled with unresolved physical collisions for cluster '{node.node_id}'.",
            node_id=node.node_id,
            collisions=colls,
            colliding_entities=_extract_colliding_entities(colls, active_edges_obj),
            pruned_reasons=reasons,
            inventory=inv_obj if isinstance(inv_obj, ClusterInventory) else None,
            speculative_stage2_abort=True,
        )

    has_slack = isinstance(formulation, ClusterFormulation) and formulation.has_transverse_slack()
    slack_stage = 0 if has_slack else 3
    stage1_shear_cap_active = False
    if has_slack:
        formulation.lock_transverse_slack()
        cb_init = getattr(formulation, "clearance_builder", None)
        if cb_init is not None and hasattr(cb_init, "activate_zero_shear_spatial_dag"):
            cb_init.activate_zero_shear_spatial_dag()

    def _confirm_surface_batch() -> None:
        nonlocal surface_batch_limit
        cb = getattr(formulation, "clearance_builder", None)
        batches = getattr(cb, "_surface_cut_batches", None)
        had_pending = (
            isinstance(batches, list)
            and bool(batches)
            and not getattr(batches[-1], "confirmed", True)
        )
        confirm = getattr(cb, "confirm_pending_surface_batch", None)
        if callable(confirm):
            confirm()
        if had_pending and surface_batch_limit is not None:
            default_cap = getattr(options, "max_cuts_per_pass", 20) if options else 20
            next_limit = surface_batch_limit * 2
            surface_batch_limit = None if next_limit >= default_cap else next_limit

    def _rollback_surface_on_conflict() -> bool:
        nonlocal surface_batch_limit, physical_converged, surface_rollbacks, surface_cuts_exhausted
        cb = getattr(formulation, "clearance_builder", None)
        if cb is None or not _has_active_surface_cuts(cb):
            return False
        last_batch = cb._surface_cut_batches[-1]
        last_len = (
            len(last_batch.surface_norm_keys)
            if hasattr(last_batch, "surface_norm_keys")
            else len(last_batch[1])
        )
        surface_rollbacks += 1
        if last_len > 1:
            cb.rollback_last_surface_batch(mark_skipped=False)
            surface_batch_limit = 1
        else:
            cb.rollback_last_surface_batch(mark_skipped=True)
            surface_batch_limit = None
        if surface_rollbacks >= max_surface_rollbacks:
            surface_cuts_exhausted = True
        physical_converged = False
        return True

    def _reset_cuts_for_slack_unlock(*, allow_z_slack: bool) -> None:
        nonlocal surface_cuts_attempted, surface_batch_limit, surface_rollbacks, surface_cuts_exhausted
        cb = getattr(formulation, "clearance_builder", None)
        if cb is not None:
            raw_unsat_snap = getattr(cb, "unsatisfiable_collisions", ())
            if isinstance(raw_unsat_snap, (list, tuple)) and raw_unsat_snap:
                saved_unsat_collisions[:] = list(raw_unsat_snap)
                raw_reasons_snap = getattr(cb, "unsatisfiable_collision_reasons", ())
                if isinstance(raw_reasons_snap, (list, tuple)):
                    saved_unsat_reasons[:] = [dict(r) for r in raw_reasons_snap]
            if allow_z_slack and hasattr(cb, "reset_for_z_slack_unlock"):
                cb.reset_for_z_slack_unlock()
            elif not allow_z_slack and hasattr(cb, "reset_cuts_and_rebuild_dag"):
                cb.reset_cuts_and_rebuild_dag(allow_z_slack=False)
            else:
                return
            surface_cuts_attempted = False
            surface_batch_limit = None
            surface_rollbacks = 0
            surface_cuts_exhausted = False

    def _escalate_transverse_slack(
        *,
        proven_infeasible: bool = False,
        allow_planar: bool = True,
    ) -> bool:
        nonlocal slack_stage, stage1_shear_cap_active
        if not has_slack or slack_stage >= 3:
            return False
        if slack_stage == 0:
            if formulation.unlock_vertical_transverse_slack():
                if proven_infeasible:
                    formulation.enforce_min_transverse_slack(1)
                slack_stage = 1
                if n_entities > 20:
                    coord_unit = max(1, int(getattr(formulation.inventory, "coord_unit", 1)))
                    stage1_shear_cap_active = formulation.enforce_max_transverse_slack(4 * coord_unit)
                    formulation.activate_conditioned_shear_objective()
                _reset_cuts_for_slack_unlock(allow_z_slack=False)
                return True
            if not allow_planar:
                return False
            if formulation.unlock_horizontal_transverse_slack():
                if proven_infeasible:
                    formulation.enforce_min_transverse_slack(1)
                slack_stage = 2
                if n_entities > 20:
                    formulation.activate_conditioned_shear_objective()
                _reset_cuts_for_slack_unlock(allow_z_slack=False)
                return True
            slack_stage = 2
        if slack_stage == 1:
            if stage1_shear_cap_active:
                formulation.clear_transverse_slack_upper_bound()
                stage1_shear_cap_active = False
                return True
            if not allow_planar:
                return False
            if formulation.unlock_horizontal_transverse_slack():
                if proven_infeasible:
                    formulation.enforce_min_transverse_slack(1, horizontal_only=True)
                slack_stage = 2
                return True
            slack_stage = 2
        if slack_stage == 2:
            if not allow_planar:
                return False
            if formulation.unlock_z_transverse_slack():
                if proven_infeasible:
                    formulation.enforce_min_transverse_slack(1, z_only=True)
                if stage1_shear_cap_active:
                    formulation.clear_transverse_slack_upper_bound()
                    stage1_shear_cap_active = False
                if n_entities > 20 and not hasattr(formulation.model, "_conditioned_shear_obj"):
                    formulation.activate_conditioned_shear_objective()
                _reset_cuts_for_slack_unlock(allow_z_slack=True)
                slack_stage = 3
                return True
            slack_stage = 3
            return False
        return False

    try:
        for iteration in range(max_iterations):
            elapsed = time.monotonic() - t_start
            remaining_budget = total_cluster_budget - elapsed
            if remaining_budget <= 0:
                verified_incumbent = _select_verified_incumbent(
                    best_clean_extraction, best_physical_extraction, best_surface_extraction
                )
                if verified_incumbent is not None:
                    extraction = verified_incumbent
                    phase = ClusterSolvePhase.DONE
                    break
                raise LayoutSolverError(
                    f"MILP solver budget of {total_cluster_budget:.1f}s expired with unresolved collisions for cluster '{node.node_id}'."
                )

            if iteration > 0 and solver_name == "cbc":
                effective_inter_rgap = intermediate_ratio_gap
                if raw_inter_rgap is None:
                    if has_slack and slack_stage >= 2:
                        effective_inter_rgap = max(effective_inter_rgap, 0.50)
                    if n_entities > 20 or (has_slack and slack_stage > 0):
                        if intermediate_timeouts >= 2 or elapsed >= total_cluster_budget * 0.55:
                            effective_inter_rgap = max(effective_inter_rgap, 0.80)
                        elif intermediate_timeouts == 1 or elapsed >= total_cluster_budget * 0.25:
                            effective_inter_rgap = max(effective_inter_rgap, 0.50)
            else:
                effective_inter_rgap = ratio_gap

            solver_opts: dict[str, Any] = {}
            if solver_name == "cbc":
                if n_entities <= 20:
                    pass_threads = 1
                elif iteration > 0:
                    pass_threads = 1 if n_entities <= 50 else min(4, os.cpu_count() or 1)
                else:
                    pass_threads = min(4, os.cpu_count() or 1)
                solver_opts = _build_cbc_solver_options(
                    ratio_gap=effective_inter_rgap,
                    threads=pass_threads,
                )

            if iteration > 0:
                pass_timeout = max(1, int(round(min(remaining_budget, intermediate_timeout))))
                if unit_crossing_cuts_injected and not has_explicit_inter_timeout:
                    pass_timeout = min(pass_timeout, 20)
                pass_max_sol = effective_max_solutions
                use_warmstart = (
                    getattr(options, "warmstart", False)
                    and _has_populated_warmstart_coordinates(formulation)
                )
            else:
                pass_timeout = max(1, int(round(remaining_budget)))
                pass_max_sol = None
                use_warmstart = False

            finish_with_incumbent = False
            surface_rolled_back = False
            pass_escalated = False
            retry_solver_opts = solver_opts
            while True:
                pass_options = (
                    replace(options, timeout_seconds=pass_timeout)
                    if options is not None
                    else LayoutOptions(timeout_seconds=pass_timeout)
                )
                try:
                    extraction = solve_and_extract(
                        formulation=formulation,
                        solver_name=solver_name,
                        options=pass_options,
                        max_solutions=pass_max_sol,
                        solver_options=retry_solver_opts if retry_solver_opts else None,
                        warmstart=use_warmstart,
                    )
                    break
                except LayoutInfeasibleError as exc:
                    verified_incumbent = _select_verified_incumbent(
                        best_clean_extraction, best_physical_extraction, best_surface_extraction
                    )
                    if unit_crossing_cuts_injected and verified_incumbent is not None:
                        extraction = verified_incumbent
                        finish_with_incumbent = True
                        phase = ClusterSolvePhase.DONE
                        break
                    if _rollback_surface_on_conflict():
                        surface_rolled_back = True
                        break
                    if surface_cuts_attempted and verified_incumbent is not None:
                        extraction = verified_incumbent
                        finish_with_incumbent = True
                        phase = ClusterSolvePhase.DONE
                        break
                    if _escalate_transverse_slack(
                        proven_infeasible=True,
                        allow_planar=(iteration > 0 or allow_iter0_planar_escalation),
                    ):
                        continue
                    cb = getattr(formulation, "clearance_builder", None)
                    raw_unsat = getattr(cb, "unsatisfiable_collisions", None)
                    if isinstance(raw_unsat, (list, tuple)) and raw_unsat:
                        _raise_collision_error(
                            formulation,
                            node.node_id,
                            str(exc),
                        )
                    if saved_unsat_collisions:
                        inv_obj = getattr(formulation, "inventory", None)
                        active_edges_obj = (
                            getattr(inv_obj, "active_edges", ())
                            if isinstance(inv_obj, ClusterInventory)
                            else ()
                        )
                        raise UnresolvableCollisionError(
                            str(exc),
                            node_id=node.node_id,
                            collisions=saved_unsat_collisions,
                            colliding_entities=_extract_colliding_entities(
                                saved_unsat_collisions, active_edges_obj
                            ),
                            pruned_reasons=saved_unsat_reasons,
                            inventory=inv_obj if isinstance(inv_obj, ClusterInventory) else None,
                        )
                    if iteration > 0 and last_physical_violations:
                        _raise_collision_error(
                            formulation,
                            node.node_id,
                            str(exc),
                            fallback_collisions=last_physical_violations,
                        )
                    raise
                except LayoutSolverError:
                    cb = getattr(formulation, "clearance_builder", None)
                    verified_incumbent = _select_verified_incumbent(
                        best_clean_extraction, best_physical_extraction, best_surface_extraction
                    )
                    if (
                        unit_crossing_cuts_injected
                        or _has_active_surface_cuts(cb)
                        or surface_cuts_attempted
                    ) and verified_incumbent is not None:
                        rem = total_cluster_budget - (time.monotonic() - t_start)
                        if rem <= 2.0 or pass_timeout >= 20 or pass_timeout >= int(round(rem)):
                            extraction = verified_incumbent
                            finish_with_incumbent = True
                            phase = ClusterSolvePhase.DONE
                            break
                        pass_timeout = min(max(1, int(round(rem))), max(pass_timeout * 2, 20))
                        continue
                    if iteration == 0:
                        if _escalate_transverse_slack(
                            proven_infeasible=False,
                            allow_planar=allow_iter0_planar_escalation,
                        ):
                            continue
                        raise
                    if (
                        iteration > 0
                        and has_slack
                        and slack_stage >= 2
                        and defer_sheared_polish_children
                        and best_physical_extraction is None
                    ):
                        stage2_speculative_timeouts += 1
                        if stage2_speculative_timeouts >= 2 and (
                            saved_unsat_collisions or last_physical_violations
                        ):
                            _raise_speculative_stage2_abort(last_physical_violations)
                    rem = total_cluster_budget - (time.monotonic() - t_start)
                    if rem <= 2.0:
                        if verified_incumbent is not None:
                            extraction = verified_incumbent
                            finish_with_incumbent = True
                            phase = ClusterSolvePhase.DONE
                            break
                        raise
                    if stage1_shear_cap_active and pass_timeout >= 30:
                        if _escalate_transverse_slack(proven_infeasible=False):
                            pass_timeout = min(pass_timeout, max(1, int(round(rem))))
                            continue
                    next_timeout = min(max(1, int(round(rem))), max(pass_timeout * 2, 30))
                    if pass_timeout >= int(round(rem)) or next_timeout <= pass_timeout:
                        if surface_cuts_attempted and verified_incumbent is not None:
                            extraction = verified_incumbent
                            finish_with_incumbent = True
                            phase = ClusterSolvePhase.DONE
                            break
                        if _escalate_transverse_slack(proven_infeasible=False):
                            pass_timeout = min(pass_timeout, max(1, int(round(rem))))
                            continue
                        raise
                    pass_timeout = next_timeout
                    if (
                        solver_name == "cbc"
                        and next_timeout >= 30
                        and retry_solver_opts.get("threads", 1) > 1
                    ):
                        retry_solver_opts = {**retry_solver_opts, "threads": 1}
                    pass_escalated = True

            if finish_with_incumbent:
                break
            if surface_rolled_back:
                continue
            assert extraction is not None

            if (
                iteration > 0
                and pass_escalated
                and not has_explicit_inter_timeout
                and not unit_crossing_cuts_injected
                and phase != ClusterSolvePhase.SURFACE_CLEARANCE
            ):
                intermediate_timeout = max(
                    intermediate_timeout, min(30.0, max(intermediate_timeout * 1.5, 15.0))
                )

            if iteration > 0 and extraction.solver_status == SolverStatus.TIMEOUT:
                intermediate_timeouts += 1
                if has_slack and slack_stage >= 2:
                    stage2_speculative_timeouts += 1

            physical_collisions, surface_overlaps, corridor_crossings, compacted_crossings = (
                _detect_and_partition_violations(formulation, extraction)
            )
            has_compacted_crossing = bool(compacted_crossings)
            if physical_collisions or corridor_crossings:
                last_physical_violations = [*physical_collisions, *corridor_crossings]

            # Fast single-pass exit when iteration 0 is already optimal and violation-free.
            if (
                not physical_collisions
                and not surface_overlaps
                and not corridor_crossings
                and iteration == 0
                and extraction.solver_status == SolverStatus.OPTIMAL
                and effective_max_solutions is None
                and not (
                    has_slack
                    and slack_stage > 0
                    and formulation.has_nonzero_transverse_shear(extraction)
                )
            ):
                phase = ClusterSolvePhase.DONE
                break

            cur_obj = _extract_objective_value(formulation)

            if not physical_collisions and not surface_overlaps and not corridor_crossings:
                best_clean_extraction, best_clean_obj = _select_better_incumbent(
                    best_clean_extraction,
                    best_clean_obj,
                    extraction,
                    cur_obj,
                )
            if (
                not physical_collisions
                and not has_compacted_crossing
                and not surface_overlaps
                and (best_clean_extraction is None or not corridor_crossings)
            ):
                best_surface_extraction, best_surface_obj = _select_better_incumbent(
                    best_surface_extraction,
                    best_surface_obj,
                    extraction,
                    cur_obj,
                )
            if (
                not physical_collisions
                and not has_compacted_crossing
                and (best_clean_extraction is None or not corridor_crossings)
            ):
                _confirm_surface_batch()
                best_physical_extraction, best_physical_obj = _select_better_incumbent(
                    best_physical_extraction,
                    best_physical_obj,
                    extraction,
                    cur_obj,
                )

            if physical_collisions:
                if (
                    unit_crossing_cuts_injected
                    and unit_crossing_start_elapsed is not None
                    and ((time.monotonic() - t_start) - unit_crossing_start_elapsed)
                    >= unit_crossing_time_cap
                ):
                    verified_incumbent = _select_verified_incumbent(
                        best_clean_extraction, best_physical_extraction, best_surface_extraction
                    )
                    if verified_incumbent is not None:
                        extraction = verified_incumbent
                        phase = ClusterSolvePhase.DONE
                        break
                if (
                    defer_sheared_polish_children
                    and has_slack
                    and slack_stage >= 2
                    and best_physical_extraction is None
                    and stage2_speculative_timeouts >= 2
                    and isinstance(formulation, ClusterFormulation)
                    and (
                        saved_unsat_collisions
                        or formulation.has_nonzero_planar_shear_for_children(
                            extraction, defer_sheared_polish_children
                        )
                    )
                ):
                    _raise_speculative_stage2_abort(physical_collisions)
                phase = ClusterSolvePhase.PHYSICAL_CLEARANCE
                physical_converged = False
                new_cuts = formulation.clearance_builder.inject_clearance_cuts(
                    [*physical_collisions, *compacted_crossings],
                    extraction=extraction,
                )
                cb = getattr(formulation, "clearance_builder", None)
                raw_unsat = getattr(cb, "unsatisfiable_collisions", ())
                phys_unsat = (
                    [
                        v
                        for v in raw_unsat
                        if getattr(v, "category", None) != "corridor_crossing"
                    ]
                    if isinstance(raw_unsat, (list, tuple))
                    else []
                )
                if phys_unsat:
                    verified_incumbent = _select_verified_incumbent(
                        best_clean_extraction, best_physical_extraction, best_surface_extraction
                    )
                    if unit_crossing_cuts_injected and verified_incumbent is not None:
                        extraction = verified_incumbent
                        phase = ClusterSolvePhase.DONE
                        break
                    if _rollback_surface_on_conflict():
                        continue
                    if surface_cuts_attempted and verified_incumbent is not None:
                        extraction = verified_incumbent
                        phase = ClusterSolvePhase.DONE
                        break
                    if (
                        slack_stage == 0
                        and has_slack
                        and isinstance(formulation, ClusterFormulation)
                    ):
                        relaxed_dag = ClusterPositionalDAG.from_formulation(
                            formulation, allow_z_slack=False
                        )
                        inventory = formulation.inventory

                        def _has_relaxed_dir(viol_item: ClearanceViolation) -> bool:
                            cat, _norm_key, pair = _normalize_violation_pair(viol_item)
                            if relaxed_dag.filter_candidate_directions(
                                pair[0], pair[1], cat, inventory
                            )[0]:
                                return True
                            extra = _pair_extra_diag_dirs(cat, pair[0], pair[1], inventory)
                            return bool(
                                extra
                                and relaxed_dag.filter_extra_diagonal_directions(
                                    extra, pair[0], pair[1], cat, inventory
                                )[0]
                            )

                        if any(_has_relaxed_dir(viol) for viol in phys_unsat):
                            if _escalate_transverse_slack(proven_infeasible=True):
                                continue
                    if (
                        slack_stage < 3
                        and isinstance(formulation, ClusterFormulation)
                        and formulation.has_locked_z_transverse_slack()
                    ):
                        z_dag = ClusterPositionalDAG.from_formulation(
                            formulation, allow_z_slack=True
                        )
                        inventory = formulation.inventory

                        def _has_z_dir(viol_item: ClearanceViolation) -> bool:
                            cat, _norm_key, pair = _normalize_violation_pair(viol_item)
                            if z_dag.filter_candidate_directions(
                                pair[0], pair[1], cat, inventory
                            )[0]:
                                return True
                            extra = _pair_extra_diag_dirs(cat, pair[0], pair[1], inventory)
                            return bool(
                                extra
                                and z_dag.filter_extra_diagonal_directions(
                                    extra, pair[0], pair[1], cat, inventory
                                )[0]
                            )

                        has_z_resolution = any(_has_z_dir(viol) for viol in phys_unsat)
                        if has_z_resolution:
                            formulation.unlock_transverse_slack()
                            if stage1_shear_cap_active:
                                formulation.clear_transverse_slack_upper_bound()
                                stage1_shear_cap_active = False
                            if n_entities > 20 and not hasattr(
                                formulation.model, "_conditioned_shear_obj"
                            ):
                                formulation.activate_conditioned_shear_objective()
                            if cb is not None and hasattr(cb, "reset_for_z_slack_unlock"):
                                cb.reset_for_z_slack_unlock()
                                surface_cuts_attempted = False
                                surface_batch_limit = None
                                surface_rollbacks = 0
                                surface_cuts_exhausted = False
                            slack_stage = 3
                            continue
                    _raise_collision_error(
                        formulation,
                        node.node_id,
                        f"MILP solver encountered unresolvable geometric collisions for cluster '{node.node_id}'.",
                        fallback_collisions=physical_collisions,
                    )
                if new_cuts == 0:
                    verified_incumbent = _select_verified_incumbent(
                        best_clean_extraction, best_physical_extraction, best_surface_extraction
                    )
                    if unit_crossing_cuts_injected and verified_incumbent is not None:
                        extraction = verified_incumbent
                        phase = ClusterSolvePhase.DONE
                        break
                    if _rollback_surface_on_conflict():
                        continue
                    if surface_cuts_attempted and verified_incumbent is not None:
                        extraction = verified_incumbent
                        phase = ClusterSolvePhase.DONE
                        break
                    if _escalate_transverse_slack(proven_infeasible=False):
                        continue
                    if iteration > 0 and intermediate_timeout < remaining_budget - 1.0:
                        intermediate_timeout = remaining_budget
                        continue
                    _raise_collision_error(
                        formulation,
                        node.node_id,
                        f"MILP solver encountered unresolvable geometric collisions for cluster '{node.node_id}'.",
                        fallback_collisions=physical_collisions,
                    )
                continue

            if compacted_crossings:
                phase = ClusterSolvePhase.CROSSING_CLEARANCE
                max_crossing_cuts = (
                    getattr(options, "max_cuts_per_pass", 20) if options else 20
                )
                new_cuts = formulation.clearance_builder.inject_clearance_cuts(
                    compacted_crossings, max_cuts_per_pass=max_crossing_cuts
                )
                if new_cuts > 0:
                    physical_converged = False
                    continue
                verified_incumbent = _select_verified_incumbent(
                    best_clean_extraction, best_physical_extraction, best_surface_extraction
                )
                if verified_incumbent is not None:
                    extraction = verified_incumbent
                    phase = ClusterSolvePhase.DONE
                    break

            if (
                defer_sheared_polish_children
                and has_slack
                and slack_stage >= 2
                and isinstance(formulation, ClusterFormulation)
                and formulation.has_nonzero_planar_shear_for_children(
                    extraction, defer_sheared_polish_children
                )
            ):
                extraction = replace(extraction, deferred_sheared_polish=True)
                phase = ClusterSolvePhase.DONE
                break

            if surface_overlaps:
                if (
                    unit_crossing_cuts_injected
                    and unit_crossing_start_elapsed is not None
                    and ((time.monotonic() - t_start) - unit_crossing_start_elapsed)
                    >= unit_crossing_time_cap
                ):
                    verified_incumbent = _select_verified_incumbent(
                        best_clean_extraction, best_physical_extraction, best_surface_extraction
                    )
                    if verified_incumbent is not None:
                        extraction = verified_incumbent
                        phase = ClusterSolvePhase.DONE
                        break
                remaining_budget = total_cluster_budget - (time.monotonic() - t_start)
                if not surface_cuts_exhausted and remaining_budget >= 2.0:
                    phase = ClusterSolvePhase.SURFACE_CLEARANCE
                    max_surface_cuts = (
                        surface_batch_limit
                        if surface_batch_limit is not None
                        else (getattr(options, "max_cuts_per_pass", 20) if options else 20)
                    )
                    new_cuts = formulation.clearance_builder.inject_clearance_cuts(
                        surface_overlaps,
                        max_cuts_per_pass=max_surface_cuts,
                        extraction=extraction,
                    )
                    if new_cuts > 0:
                        surface_cuts_attempted = True
                        physical_converged = False
                        continue

            if corridor_crossings:
                phase = ClusterSolvePhase.CROSSING_CLEARANCE
                max_crossing_cuts = (
                    getattr(options, "max_cuts_per_pass", 20) if options else 20
                )
                needs_pre_unit_convergence = (
                    not physical_converged
                    and not unit_crossing_cuts_injected
                    and (
                        effective_inter_rgap > ratio_gap
                        or extraction.solver_status == SolverStatus.TIMEOUT
                        or pass_max_sol is not None
                    )
                )
                if needs_pre_unit_convergence and remaining_budget >= 1.0:
                    remaining_budget = total_cluster_budget - (time.monotonic() - t_start)
                    if remaining_budget >= 1.0:
                        try:
                            conv_budget = _compute_convergence_budget(
                                remaining_budget=remaining_budget,
                                base_timeout=base_timeout,
                                n_entities=n_entities,
                                formulation=formulation,
                                extraction=extraction,
                                has_slack=has_slack,
                                slack_stage=slack_stage,
                            )
                            conv_extraction = _run_convergence_solve(
                                formulation=formulation,
                                options=options,
                                solver_name=solver_name,
                                ratio_gap=ratio_gap,
                                remaining_budget=conv_budget,
                                reference_extraction=extraction,
                                n_entities=n_entities,
                            )
                            conv_physical, conv_surface, conv_crossings, conv_compacted = (
                                _detect_and_partition_violations(formulation, conv_extraction)
                            )
                            if conv_physical or conv_compacted:
                                new_conv_cuts = formulation.clearance_builder.inject_clearance_cuts(
                                    [*conv_physical, *conv_compacted],
                                    extraction=conv_extraction if conv_physical else None,
                                )
                                remaining_budget = total_cluster_budget - (time.monotonic() - t_start)
                                if new_conv_cuts > 0 and remaining_budget >= 1.0:
                                    physical_converged = False
                                    extraction = conv_extraction
                                    phase = (
                                        ClusterSolvePhase.PHYSICAL_CLEARANCE
                                        if conv_physical
                                        else ClusterSolvePhase.CROSSING_CLEARANCE
                                    )
                                    continue
                                verified_incumbent = _select_verified_incumbent(
                                    best_clean_extraction, best_physical_extraction, best_surface_extraction
                                )
                                extraction = (
                                    verified_incumbent
                                    if verified_incumbent is not None
                                    else conv_extraction
                                )
                                phase = ClusterSolvePhase.DONE
                                break
                            elif conv_surface:
                                _confirm_surface_batch()
                                conv_obj = _extract_objective_value(formulation)
                                if best_physical_extraction is None:
                                    best_physical_extraction, best_physical_obj = (
                                        _select_better_incumbent(
                                            best_physical_extraction,
                                            best_physical_obj,
                                            conv_extraction,
                                            conv_obj,
                                        )
                                    )
                                remaining_budget = total_cluster_budget - (time.monotonic() - t_start)
                                if not surface_cuts_exhausted and remaining_budget >= 2.0:
                                    max_surface_cuts = (
                                        surface_batch_limit
                                        if surface_batch_limit is not None
                                        else (getattr(options, "max_cuts_per_pass", 20) if options else 20)
                                    )
                                    new_surf_cuts = formulation.clearance_builder.inject_clearance_cuts(
                                        conv_surface,
                                        max_cuts_per_pass=max_surface_cuts,
                                        extraction=conv_extraction,
                                    )
                                    if new_surf_cuts > 0:
                                        surface_cuts_attempted = True
                                        physical_converged = False
                                        extraction = conv_extraction
                                        phase = ClusterSolvePhase.SURFACE_CLEARANCE
                                        continue
                                physical_converged = True
                                if best_clean_extraction is None or not conv_crossings:
                                    best_physical_extraction, best_physical_obj = (
                                        _select_better_incumbent(
                                            best_physical_extraction,
                                            best_physical_obj,
                                            conv_extraction,
                                            conv_obj,
                                        )
                                    )
                                extraction = conv_extraction
                                if not conv_crossings:
                                    phase = ClusterSolvePhase.DONE
                                    break
                                corridor_crossings = conv_crossings
                                remaining_budget = total_cluster_budget - (time.monotonic() - t_start)
                            else:
                                _confirm_surface_batch()
                                physical_converged = True
                                conv_obj = _extract_objective_value(formulation)
                                if best_clean_extraction is None or not conv_crossings:
                                    best_surface_extraction, best_surface_obj = (
                                        _select_better_incumbent(
                                            best_surface_extraction,
                                            best_surface_obj,
                                            conv_extraction,
                                            conv_obj,
                                        )
                                    )
                                    best_physical_extraction, best_physical_obj = (
                                        _select_better_incumbent(
                                            best_physical_extraction,
                                            best_physical_obj,
                                            conv_extraction,
                                            conv_obj,
                                        )
                                    )
                                if not conv_crossings:
                                    best_clean_extraction, best_clean_obj = (
                                        _select_better_incumbent(
                                            best_clean_extraction,
                                            best_clean_obj,
                                            conv_extraction,
                                            conv_obj,
                                        )
                                    )
                                    extraction = best_clean_extraction
                                    phase = ClusterSolvePhase.DONE
                                    break
                                extraction = conv_extraction
                                corridor_crossings = conv_crossings
                                remaining_budget = total_cluster_budget - (time.monotonic() - t_start)
                        except LayoutSolverError:
                            physical_converged = True
                            remaining_budget = total_cluster_budget - (time.monotonic() - t_start)

                if unit_crossing_cuts_injected and unit_crossing_start_elapsed is not None:
                    cur_elapsed = time.monotonic() - t_start
                    remaining_budget = total_cluster_budget - cur_elapsed
                else:
                    cur_elapsed = total_cluster_budget - remaining_budget
                if (
                    remaining_budget >= unit_crossing_budget_floor
                    and unit_crossing_rounds < max_unit_crossing_rounds
                    and (
                        unit_crossing_start_elapsed is None
                        or (cur_elapsed - unit_crossing_start_elapsed) < unit_crossing_time_cap
                    )
                ):
                    new_cuts = formulation.clearance_builder.inject_clearance_cuts(
                        corridor_crossings, max_cuts_per_pass=max_crossing_cuts
                    )
                    if new_cuts > 0:
                        unit_crossing_cuts_injected = True
                        unit_crossing_rounds += 1
                        if unit_crossing_start_elapsed is None:
                            unit_crossing_start_elapsed = cur_elapsed
                        continue

                if physical_converged:
                    verified_incumbent = _select_verified_incumbent(
                        best_clean_extraction, best_physical_extraction, best_surface_extraction
                    )
                    extraction = verified_incumbent if verified_incumbent is not None else extraction
                    phase = ClusterSolvePhase.DONE
                    break

            phase = ClusterSolvePhase.CONVERGENCE
            elapsed = time.monotonic() - t_start
            remaining_budget = total_cluster_budget - elapsed
            if remaining_budget >= 1.0:
                try:
                    conv_budget = _compute_convergence_budget(
                        remaining_budget=remaining_budget,
                        base_timeout=base_timeout,
                        n_entities=n_entities,
                        formulation=formulation,
                        extraction=extraction,
                        has_slack=has_slack,
                        slack_stage=slack_stage,
                    )
                    final_extraction = _run_convergence_solve(
                        formulation=formulation,
                        options=options,
                        solver_name=solver_name,
                        ratio_gap=ratio_gap,
                        remaining_budget=conv_budget,
                        reference_extraction=extraction,
                        n_entities=n_entities,
                    )
                    final_physical, final_surface, final_crossings, final_compacted = (
                        _detect_and_partition_violations(formulation, final_extraction)
                    )
                    if final_physical:
                        phase = ClusterSolvePhase.PHYSICAL_CLEARANCE
                        extraction = final_extraction
                        new_cuts = formulation.clearance_builder.inject_clearance_cuts(
                            [*final_physical, *final_compacted],
                            extraction=final_extraction,
                        )
                        remaining_budget = total_cluster_budget - (time.monotonic() - t_start)
                        if new_cuts == 0 or remaining_budget < 1.0:
                            if new_cuts == 0 and remaining_budget >= 1.0 and _rollback_surface_on_conflict():
                                continue
                            if best_clean_extraction is not None:
                                extraction = best_clean_extraction
                                phase = ClusterSolvePhase.DONE
                                break
                            if best_surface_extraction is not None:
                                extraction = best_surface_extraction
                                phase = ClusterSolvePhase.DONE
                                break
                            if surface_cuts_attempted and best_physical_extraction is not None:
                                extraction = best_physical_extraction
                                phase = ClusterSolvePhase.DONE
                                break
                            _raise_collision_error(
                                formulation,
                                node.node_id,
                                f"MILP solver encountered unresolvable geometric collisions for cluster '{node.node_id}'.",
                                fallback_collisions=final_physical if new_cuts == 0 else (),
                            )
                        physical_converged = False
                        continue
                    elif final_compacted:
                        phase = ClusterSolvePhase.CROSSING_CLEARANCE
                        extraction = final_extraction
                        max_crossing_cuts = (
                            getattr(options, "max_cuts_per_pass", 20) if options else 20
                        )
                        remaining_budget = total_cluster_budget - (time.monotonic() - t_start)
                        new_cuts = formulation.clearance_builder.inject_clearance_cuts(
                            final_compacted, max_cuts_per_pass=max_crossing_cuts
                        )
                        if new_cuts > 0:
                            physical_converged = False
                            continue
                        if best_clean_extraction is not None:
                            extraction = best_clean_extraction
                        elif best_surface_extraction is not None:
                            extraction = best_surface_extraction
                        elif best_physical_extraction is not None:
                            extraction = best_physical_extraction
                        phase = ClusterSolvePhase.DONE
                        break
                    elif final_surface:
                        _confirm_surface_batch()
                        if best_physical_extraction is None:
                            final_obj = _extract_objective_value(formulation)
                            best_physical_extraction, best_physical_obj = (
                                _select_better_incumbent(
                                    best_physical_extraction,
                                    best_physical_obj,
                                    final_extraction,
                                    final_obj,
                                )
                            )
                        remaining_budget = total_cluster_budget - (time.monotonic() - t_start)
                        if not surface_cuts_exhausted and remaining_budget >= 2.0:
                            max_surface_cuts = (
                                surface_batch_limit
                                if surface_batch_limit is not None
                                else (getattr(options, "max_cuts_per_pass", 20) if options else 20)
                            )
                            new_surf_cuts = formulation.clearance_builder.inject_clearance_cuts(
                                final_surface,
                                max_cuts_per_pass=max_surface_cuts,
                                extraction=final_extraction,
                            )
                            if new_surf_cuts > 0:
                                surface_cuts_attempted = True
                                phase = ClusterSolvePhase.SURFACE_CLEARANCE
                                extraction = final_extraction
                                physical_converged = False
                                continue
                        verified_incumbent = _select_verified_incumbent(
                            best_clean_extraction, best_physical_extraction, best_surface_extraction
                        )
                        extraction = (
                            verified_incumbent
                            if verified_incumbent is not None
                            else final_extraction
                        )
                        phase = ClusterSolvePhase.DONE
                        break
                    elif final_crossings:
                        _confirm_surface_batch()
                        phase = ClusterSolvePhase.CROSSING_CLEARANCE
                        extraction = final_extraction
                        max_crossing_cuts = (
                            getattr(options, "max_cuts_per_pass", 20) if options else 20
                        )
                        remaining_budget = total_cluster_budget - (time.monotonic() - t_start)
                        cur_elapsed = total_cluster_budget - remaining_budget
                        if (
                            remaining_budget >= unit_crossing_budget_floor
                            and unit_crossing_rounds < max_unit_crossing_rounds
                            and (
                                unit_crossing_start_elapsed is None
                                or (cur_elapsed - unit_crossing_start_elapsed)
                                < unit_crossing_time_cap
                            )
                        ):
                            new_cuts = formulation.clearance_builder.inject_clearance_cuts(
                                final_crossings, max_cuts_per_pass=max_crossing_cuts
                            )
                            if new_cuts > 0:
                                unit_crossing_cuts_injected = True
                                unit_crossing_rounds += 1
                                if unit_crossing_start_elapsed is None:
                                    unit_crossing_start_elapsed = cur_elapsed
                                continue
                        if best_clean_extraction is not None:
                            extraction = best_clean_extraction
                        phase = ClusterSolvePhase.DONE
                        break
                    else:
                        final_obj = _extract_objective_value(formulation)
                        if (
                            best_clean_extraction is not None
                            and final_obj is not None
                            and best_clean_obj is not None
                            and final_obj > best_clean_obj
                        ):
                            extraction = best_clean_extraction
                        else:
                            if (
                                final_extraction.solver_status == SolverStatus.TIMEOUT
                                and extraction.solver_status == SolverStatus.OPTIMAL
                            ):
                                final_extraction = replace(
                                    final_extraction,
                                    solver_status=SolverStatus.OPTIMAL,
                                )
                            extraction = final_extraction
                        phase = ClusterSolvePhase.DONE
                        break
                except LayoutSolverError:
                    # If final optimization pass fails but current extraction is verified clean, accept incumbent.
                    if best_clean_extraction is not None:
                        extraction = best_clean_extraction
                    elif best_surface_extraction is not None:
                        extraction = best_surface_extraction
                    phase = ClusterSolvePhase.DONE
                    break
            else:
                if best_clean_extraction is not None:
                    extraction = best_clean_extraction
                elif best_surface_extraction is not None:
                    extraction = best_surface_extraction
                phase = ClusterSolvePhase.DONE
                break

        if phase != ClusterSolvePhase.DONE or extraction is None:
            verified_incumbent = _select_verified_incumbent(
                best_clean_extraction, best_physical_extraction, best_surface_extraction
            )
            if verified_incumbent is not None:
                extraction = verified_incumbent
            else:
                _raise_collision_error(
                    formulation,
                    node.node_id,
                    f"MILP solver failed to resolve all geometric collisions within {max_iterations} iterations for cluster '{node.node_id}'.",
                )
    finally:
        if has_slack:
            formulation.restore_base_objective()
            formulation.clear_transverse_slack_lower_bounds()
            formulation.clear_transverse_slack_upper_bound()
            if slack_stage < 3:
                formulation.unlock_transverse_slack()
    return extraction


def solve_cluster(
    node: SolveTreeNode,
    child_solutions: Mapping[str, NodeSolution] | LayoutGraph | None = None,
    graph: LayoutGraph | None = None,
    options: LayoutOptions | None = None,
    solver_name: str = "cbc",
    debug_solve_dir: Path | str | None = None,
    *,
    allow_iter0_planar_escalation: bool = True,
    defer_sheared_polish_children: frozenset[str] | None = None,
) -> NodeSolution:
    """Solve layout cluster embedding constituent rooms and child macro-boxes via MILP.

    Coordinates the canonical MILP layout optimization pipeline:
      1. Inventory & Interface Classification (inventory_cluster)
      2. Basic MILP Formulation (formulate_cluster_model)
      3. Iterative Cutting-Plane Clearance & Solve (detect_cluster_collisions & solve_and_extract)
      4. Coordinate Normalization (normalize_cluster_solution)

    Args:
        node: SolveTreeNode representing the cluster to lay out.
        child_solutions: Mapping of child node_id to already-solved NodeSolution,
            or LayoutGraph if solving a leaf cluster without children.
        graph: Underlying LayoutGraph with room definitions and exit edges.
        options: Optional layout configuration parameters.
        solver_name: Pyomo MILP solver name (defaults to 'cbc').
        debug_solve_dir: Optional filesystem directory for exporting debug solve SVGs.

    Returns:
        NodeSolution containing local coordinates and child offsets in metadata.

    Raises:
        LayoutSolverError: If the MILP solver is unavailable, infeasible, or solving fails.
    """
    if isinstance(child_solutions, LayoutGraph):
        graph = child_solutions
        child_solutions = {}
    elif child_solutions is None:
        child_solutions = {}

    if graph is None:
        graph = LayoutGraph(rooms={}, edges=())
    rooms = sorted(node.rooms)
    children = list(node.children)
    boundary_ports = frozenset(get_child_boundary_ports(node))

    if not rooms and not children:
        return normalize_empty_cluster(node)

    if node.node_type == TreeNodeType.WORLD_ROOT:
        from romutil.layout.milp.inventory import _collect_extended_footprints

        coord_unit, _room_scales, room_extents = _collect_extended_footprints(graph, options)
        return pack_world_root_components(
            node=node,
            child_solutions=child_solutions,
            options=options,
            coord_unit=coord_unit,
            room_extents=room_extents,
            graph=graph,
        )

    if len(rooms) == 1 and not children and not boundary_ports:
        r = rooms[0]
        return normalize_single_room_cluster(
            node=node,
            room=r,
            is_boundary_port=False,
        )

    try:
        # Stage 1: Inventory & Interface Classification
        inventory = inventory_cluster(
            node=node,
            child_solutions=child_solutions,
            graph=graph,
            options=options,
            boundary_ports=boundary_ports,
        )

        n_sub_boxes = sum(len(sbs) for sbs in inventory.child_sub_boxes.values())
        t_cluster = compute_adaptive_cluster_timeout(
            node, options, n_sub_boxes=n_sub_boxes
        )

        # Stage 2: Basic MILP Formulation
        formulation = formulate_cluster_model(inventory=inventory, options=options)

        # Stage 3: Iterative Cutting-Plane Clearance & Solve
        extraction = solve_cluster_with_cutting_planes(
            formulation=formulation,
            node=node,
            options=options,
            solver_name=solver_name,
            total_cluster_budget=float(t_cluster),
            allow_iter0_planar_escalation=allow_iter0_planar_escalation,
            defer_sheared_polish_children=defer_sheared_polish_children,
        )

        assert extraction is not None

        debug_dir = (
            debug_solve_dir
            if debug_solve_dir is not None
            else (options.debug_solve_dir if options is not None else None)
        )
        if debug_dir is not None:
            from romutil.layout.milp.debug import render_cluster_solve_svg

            out_dir = Path(debug_dir)
            out_file = out_dir / f"cluster_{node.node_id}.svg"
            render_cluster_solve_svg(
                extraction=extraction,
                inventory=inventory,
                output_path=out_file,
                title=f"Cluster {node.node_id}",
                graph=graph,
            )

        # Stage 5: Coordinate Normalization
        sol = normalize_cluster_solution(
            extraction=extraction,
            node=node,
            children=inventory.children,
            child_solutions=child_solutions,
            child_sub_boxes=inventory.child_sub_boxes,
            active_edges=inventory.active_edges,
            graph=graph,
            room_extents=inventory.room_extents,
        )
        if extraction.deferred_sheared_polish:
            meta = dict(sol.metadata)
            meta["_deferred_sheared_polish"] = True
            return replace(sol, metadata=meta)
        return sol
    except LayoutSolverError:
        raise
    except Exception as exc:
        raise LayoutSolverError(
            f"MILP solver failed for cluster '{node.node_id}': {exc}"
        ) from exc


class HierarchicalClusterSolver:
    """Solver for layout clusters (both leaf and composite parent clusters) via MILP."""

    def __init__(self, solver_name: str = "cbc") -> None:
        self.solver_name = solver_name

    def solve(
        self,
        node: SolveTreeNode,
        child_solutions: Mapping[str, NodeSolution] | LayoutGraph | None = None,
        graph: LayoutGraph | None = None,
        options: LayoutOptions | None = None,
        debug_solve_dir: Path | str | None = None,
    ) -> NodeSolution:
        """Solve cluster layout non-overlapping coordinates and child offsets."""
        return solve_cluster(
            node=node,
            child_solutions=child_solutions,
            graph=graph,
            options=options,
            solver_name=self.solver_name,
            debug_solve_dir=debug_solve_dir,
        )


__all__ = [
    "ClusterSolvePhase",
    "HierarchicalClusterSolver",
    "UnresolvableCollisionError",
    "compute_adaptive_cluster_timeout",
    "solve_cluster",
    "solve_cluster_with_cutting_planes",
]
