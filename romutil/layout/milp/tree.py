"""Bottom-up tree traversal and MILP solving for hierarchical layout trees."""

from __future__ import annotations

import collections
from dataclasses import replace
from typing import Any, Collection, Mapping, Sequence

import pyomo.environ as pyo

from romutil.layout.geometry import BoundingBox3D, decompose_into_orthogonal_sub_boxes
from romutil.layout.ir import (
    ArticulationPointCut,
    BridgeCut,
    CutType,
    LayoutEdge,
    LayoutGraph,
    NodeSolution,
    SolveTree,
    SolveTreeNode,
    SplitPairCut,
    TreeNodeType,
    TreeSolution,
    bridge_cut_displacement,
    direction_to_displacement,
    displacement_to_direction_hint,
    get_edge_displacement,
    invert_displacement,
)
from romutil.layout.milp.clearance_boxes import filter_box_directions
from romutil.layout.milp.cluster import (
    UnresolvableCollisionError,
    compute_adaptive_cluster_timeout,
    solve_cluster,
    solve_cluster_with_cutting_planes,
)
from romutil.layout.milp.constraints import add_disjunctive_box_separation
from romutil.layout.milp.formulation import formulate_cluster_model
from romutil.layout.milp.inventory import (
    _collect_extended_footprints,
    _collect_ground_inside_rooms,
    _collect_surface_rooms,
    _expand_room_cells,
    derive_child_building_boxes,
    derive_child_sub_boxes,
    derive_child_surface_boxes,
    get_child_boundary_ports,
    get_child_coordinate,
    get_child_strictly_interior_rooms,
    inventory_cluster,
)
from romutil.layout.milp.normalization import normalize_cluster_solution
from romutil.layout.milp.solver import LayoutInfeasibleError
from romutil.layout.milp.spatial_dag import (
    ClusterPositionalDAG,
    DIRECTION_AXIS_MAP,
    SpatialBoundExpr,
    _extract_child_box_bounds,
    _get_corridor_bounds,
    _room_spatial_bounds,
)
from romutil.layout.milp.reactive_split import (
    compute_split_lp_signature,
    compute_total_edge_length,
    detect_planar_transverse_shear,
    diagnose_transverse_shear,
    diagnose_unresolvable_collision,
    generate_coordinate_threshold_partitions,
    get_child_interface_rooms,
    is_split_pair_origin,
    is_splittable_child,
    solve_3d_deformation_diagnostic,
    split_child_along_direction,
)
from romutil.layout.protocols import TreeSolver
from romutil.layout.simplification.hallways import expand_corridor_coordinates
from romutil.models import Direction, Room
from romutil.relationships import AxisConstraint
from romutil.types import Coord3D, LayoutOptions, LayoutSolverError, SolverStatus

_MAX_DYNAMIC_BRIDGE_SPLIT_DEPTH = 4
_MAX_REACTIVE_SPLIT_ROUNDS = 8
_MAX_DIAGNOSTIC_RETRIES = 4


def _safe_displacement(
    edge_or_dir: LayoutEdge | BridgeCut | int | Direction,
) -> tuple[int, int, int] | None:
    """Return the 3D unit displacement for an edge, contract, or direction, or None if unsupported."""
    try:
        if isinstance(edge_or_dir, LayoutEdge):
            return get_edge_displacement(edge_or_dir)
        if isinstance(edge_or_dir, BridgeCut):
            return bridge_cut_displacement(edge_or_dir)
        return direction_to_displacement(edge_or_dir)
    except (ValueError, KeyError):
        return None


def _with_split_promoted_axis_constraints(
    node: SolveTreeNode,
    effective_children: Sequence[SolveTreeNode],
) -> SolveTreeNode:
    """Promote any AxisConstraint stranded across split child pieces or unpacked shells to parent."""
    eff_ids = {id(c) for c in effective_children}
    orig_ids = {id(c) for c in node.children}
    if eff_ids == orig_ids:
        return replace(node, children=tuple(effective_children))

    surviving_node_ids: set[str] = set()
    kept_constraints: set[AxisConstraint] = set()

    def _collect_surviving(cur: SolveTreeNode) -> None:
        surviving_node_ids.add(cur.node_id)
        for c in cur.metadata.get("axis_constraints", ()):
            if isinstance(c, AxisConstraint):
                kept_constraints.add(c)
        for sc in cur.children:
            _collect_surviving(sc)

    for ch in effective_children:
        _collect_surviving(ch)

    promoted: list[AxisConstraint] = [
        c for c in node.metadata.get("axis_constraints", ()) if isinstance(c, AxisConstraint)
    ]
    seen = set(promoted)

    def _collect_missing(cur: SolveTreeNode) -> None:
        if cur.node_id in surviving_node_ids:
            return
        for c in cur.metadata.get("axis_constraints", ()):
            if isinstance(c, AxisConstraint) and c not in kept_constraints and c not in seen:
                seen.add(c)
                promoted.append(c)
        for sc in cur.children:
            _collect_missing(sc)

    for orig_c in node.children:
        _collect_missing(orig_c)

    meta = dict(node.metadata)
    if promoted:
        meta["axis_constraints"] = tuple(promoted)
    return replace(node, children=tuple(effective_children), metadata=meta)


def _as_coord3d(raw: Any) -> Coord3D:
    """Normalize a Coord3D or 3-tuple offset into a Coord3D instance."""
    if isinstance(raw, Coord3D):
        return raw
    if isinstance(raw, (tuple, list)) and len(raw) == 3:
        return Coord3D(int(raw[0]), int(raw[1]), int(raw[2]))
    return Coord3D(0, 0, 0)


def _collect_subtree_rooms(node: SolveTreeNode) -> set[int]:
    """Return all room IDs owned by node and its descendants."""
    rooms = set(node.rooms)
    for child in node.children:
        rooms |= _collect_subtree_rooms(child)
    return rooms


_CARDINAL_RAY_DIRS: tuple[tuple[int, int, int], ...] = (
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
)


def _ray_hits_box(
    origin: Coord3D,
    direction: tuple[int, int, int],
    box: tuple[int, int, int, int, int, int],
) -> bool:
    """Return True if the open cardinal ray from origin intersects box."""
    rx, ry, rz = direction
    min_x, max_x, min_y, max_y, min_z, max_z = box
    if rz != 0:
        if rx != 0 or ry != 0:
            return False
        if not (min_x <= origin.x <= max_x and min_y <= origin.y <= max_y):
            return False
        return max_z > origin.z if rz > 0 else min_z < origin.z
    if not (min_z <= origin.z <= max_z):
        return False
    if rx > 0:
        return max_x > origin.x and min_y <= origin.y <= max_y
    if rx < 0:
        return min_x < origin.x and min_y <= origin.y <= max_y
    if ry > 0:
        return max_y > origin.y and min_x <= origin.x <= max_x
    if ry < 0:
        return min_y < origin.y and min_x <= origin.x <= max_x
    return False


def _ray_hits_box_with_extent(
    origin: Coord3D,
    ext: tuple[int, int],
    direction: tuple[int, int, int],
    box: tuple[int, int, int, int, int, int],
) -> bool:
    """Return True if the open cardinal ray past anchor extent intersects box."""
    rx, ry, rz = direction
    lo, hi = ext
    min_x, max_x, min_y, max_y, min_z, max_z = box
    if rz != 0:
        if rx != 0 or ry != 0:
            return False
        if not (
            max_x >= origin.x - lo
            and min_x <= origin.x + hi
            and max_y >= origin.y - lo
            and min_y <= origin.y + hi
        ):
            return False
        return max_z > origin.z if rz > 0 else min_z < origin.z
    if not (min_z <= origin.z <= max_z):
        return False
    if rx > 0:
        return max_x > origin.x + hi and max_y >= origin.y - lo and min_y <= origin.y + hi
    if rx < 0:
        return min_x < origin.x - lo and max_y >= origin.y - lo and min_y <= origin.y + hi
    if ry > 0:
        return max_y > origin.y + hi and max_x >= origin.x - lo and min_x <= origin.x + hi
    if ry < 0:
        return min_y < origin.y - lo and max_x >= origin.x - lo and min_x <= origin.x + hi
    return False


def _ray_continues_beyond_neighbor(
    anchor_vnum: int,
    direction: tuple[int, int, int],
    subtree_rooms: set[int],
    graph: LayoutGraph,
) -> bool:
    """Return True if an outward neighbor along direction continues further along the same ray."""
    for edge in graph.edges:
        if edge.cut:
            continue
        nbr: int | None = None
        if edge.src == anchor_vnum and edge.dst not in subtree_rooms:
            if _safe_displacement(edge) == direction:
                nbr = edge.dst
        elif edge.dst == anchor_vnum and edge.src not in subtree_rooms:
            ed = _safe_displacement(edge)
            if ed is not None and invert_displacement(ed) == direction:
                nbr = edge.src
        if nbr is not None and _has_uncut_outward_edge_in_direction(
            nbr, direction, subtree_rooms | {anchor_vnum}, graph
        ):
            return True
    return False


def _child_attachment_rooms(
    sub_child: SolveTreeNode,
    parent_rooms: Collection[int],
    graph: LayoutGraph,
) -> set[int]:
    """Return parent room IDs to which a nested child cluster attaches."""
    ports = get_child_boundary_ports(sub_child) & set(parent_rooms)
    if ports:
        return ports
    sub_rooms = _collect_subtree_rooms(sub_child)
    for edge in graph.edges:
        if edge.cut:
            continue
        if edge.src in parent_rooms and edge.dst in sub_rooms:
            ports.add(edge.src)
        elif edge.dst in parent_rooms and edge.src in sub_rooms:
            ports.add(edge.dst)
    return ports


def _has_uncut_outward_edge_in_direction(
    anchor_vnum: int,
    direction: tuple[int, int, int],
    subtree_rooms: set[int],
    graph: LayoutGraph,
) -> bool:
    """Return True if anchor_vnum has an uncut outward graph edge along direction outside subtree_rooms."""
    for edge in graph.edges:
        if edge.cut:
            continue
        if edge.src == anchor_vnum and edge.dst not in subtree_rooms:
            if _safe_displacement(edge) == direction:
                return True
        elif edge.dst == anchor_vnum and edge.src not in subtree_rooms:
            ed = _safe_displacement(edge)
            if ed is not None and invert_displacement(ed) == direction:
                return True
    return False


def _has_outward_exit_in_direction(
    anchor_vnum: int,
    direction: tuple[int, int, int],
    subtree_rooms: set[int],
    graph: LayoutGraph,
) -> bool:
    """Return True if anchor_vnum has an outward exit outside subtree_rooms along direction."""
    if _has_uncut_outward_edge_in_direction(anchor_vnum, direction, subtree_rooms, graph):
        return True

    if anchor_vnum in graph.rooms:
        for exit_def in graph.rooms[anchor_vnum].exits:
            if exit_def.dst_vnum not in subtree_rooms and _safe_displacement(exit_def.direction) == direction:
                return True
    return False


def _find_bridge_ray_blockers(
    node: SolveTreeNode,
    node_sol: NodeSolution,
    graph: LayoutGraph,
) -> tuple[int, int, tuple[int, int, int], set[int]] | None:
    """Detect whether a solved BridgeCut child's local geometry blocks its outward anchor ray."""
    contract = node.cut_contract
    if not isinstance(contract, BridgeCut) or contract.anchor_vnum is None:
        return None
    u, v = contract.bridge_edge
    if contract.anchor_vnum != u or v not in node.rooms:
        return None
    disp = _safe_displacement(contract)
    if disp is None or disp[2] != 0 or sum(abs(c) for c in disp) != 1:
        return None

    rev_d = (-disp[0], -disp[1], -disp[2])
    if not _has_outward_exit_in_direction(u, rev_d, _collect_subtree_rooms(node), graph):
        return None

    origin = get_child_coordinate(node_sol, u)
    if origin is None:
        return None

    blockers: set[int] = set()
    for room_vnum in node.rooms:
        pt = node_sol.local_coordinates.get(room_vnum)
        if pt is not None and _ray_hits_box(origin, rev_d, (pt.x, pt.x, pt.y, pt.y, pt.z, pt.z)):
            blockers.add(room_vnum)

    for edge in graph.edges:
        if edge.cut:
            continue
        if edge.src in node.rooms and edge.dst in node.rooms:
            p1 = node_sol.local_coordinates.get(edge.src)
            p2 = node_sol.local_coordinates.get(edge.dst)
            if p1 is not None and p2 is not None:
                box = (
                    min(p1.x, p2.x),
                    max(p1.x, p2.x),
                    min(p1.y, p2.y),
                    max(p1.y, p2.y),
                    min(p1.z, p2.z),
                    max(p1.z, p2.z),
                )
                if _ray_hits_box(origin, rev_d, box):
                    blockers.add(edge.src)
                    blockers.add(edge.dst)

    child_offsets = node_sol.metadata.get("child_offsets", {})
    child_sub_boxes = node_sol.metadata.get("child_sub_boxes", {})
    for sc in node.children:
        off = _as_coord3d(child_offsets.get(sc.node_id))
        for sb in child_sub_boxes.get(sc.node_id, ()):
            box = (
                off.x + sb.min_x,
                off.x + sb.max_x,
                off.y + sb.min_y,
                off.y + sb.max_y,
                off.z + sb.min_z,
                off.z + sb.max_z,
            )
            if _ray_hits_box(origin, rev_d, box):
                blockers.update(_child_attachment_rooms(sc, node.rooms, graph))
                break

    return (u, v, rev_d, blockers) if blockers else None


def _try_detach_articulation_ray_blocking_subchild(
    child: SolveTreeNode,
    child_sol: NodeSolution,
    graph: LayoutGraph,
) -> tuple[SolveTreeNode, SolveTreeNode] | None:
    """Detach a nested BridgeCut sub-child whose solved sub-box blocks an anchor outward ray."""
    contract = child.cut_contract
    if not isinstance(contract, ArticulationPointCut) or not child.children:
        return None
    if len(child.children) == 1 and not child.rooms:
        return None

    anchor_vnum = contract.anchor_vnum
    origin = get_child_coordinate(child_sol, anchor_vnum)
    if origin is None:
        return None

    subtree_rooms = _collect_subtree_rooms(child)
    out_dirs = [
        direction
        for direction in _CARDINAL_RAY_DIRS
        if _has_uncut_outward_edge_in_direction(anchor_vnum, direction, subtree_rooms, graph)
    ]
    if not out_dirs:
        return None

    sc_rooms = {sc.node_id: _collect_subtree_rooms(sc) for sc in child.children}
    room_to_sc: dict[int, str] = {}
    for sc in child.children:
        for room_vnum in sc_rooms[sc.node_id]:
            room_to_sc[room_vnum] = sc.node_id
    sibling_connected: set[str] = set()
    for edge in graph.edges:
        if edge.cut:
            continue
        c1 = room_to_sc.get(edge.src)
        c2 = room_to_sc.get(edge.dst)
        if c1 is not None and c2 is not None and c1 != c2:
            sibling_connected.add(c1)
            sibling_connected.add(c2)

    child_offsets = child_sol.metadata.get("child_offsets", {})
    child_sub_boxes = child_sol.metadata.get("child_sub_boxes", {})
    for sc in child.children:
        if not isinstance(sc.cut_contract, BridgeCut) or sc.cut_contract.anchor_vnum is None:
            continue
        if sc.node_id in sibling_connected:
            continue
        sc_disp = _safe_displacement(sc.cut_contract)
        off = _as_coord3d(child_offsets.get(sc.node_id))
        for sb in child_sub_boxes.get(sc.node_id, ()):
            box = (
                off.x + sb.min_x,
                off.x + sb.max_x,
                off.y + sb.min_y,
                off.y + sb.max_y,
                off.z + sb.min_z,
                off.z + sb.max_z,
            )
            if any(
                _ray_hits_box(origin, direction, box)
                and not (
                    sc_disp is not None
                    and (
                        sc_disp[0] * direction[0]
                        + sc_disp[1] * direction[1]
                        + sc_disp[2] * direction[2]
                    )
                    != 0
                    and _ray_continues_beyond_neighbor(anchor_vnum, direction, subtree_rooms, graph)
                )
                for direction in out_dirs
            ):
                base_children = tuple(c for c in child.children if c.node_id != sc.node_id)
                base_sub = set(child.rooms)
                for bc in base_children:
                    base_sub |= _collect_subtree_rooms(bc)
                base_meta = dict(child.metadata)
                kept_ac = tuple(
                    c
                    for c in child.metadata.get("axis_constraints", ())
                    if isinstance(c, AxisConstraint) and c.src in base_sub and c.dst in base_sub
                )
                if kept_ac:
                    base_meta["axis_constraints"] = kept_ac
                else:
                    base_meta.pop("axis_constraints", None)
                base_node = SolveTreeNode(
                    node_id=f"{child.node_id}__base",
                    node_type=child.node_type,
                    rooms=child.rooms,
                    children=base_children,
                    metadata=base_meta,
                )
                return base_node, sc
    return None


_RAY_ALLOWED_DIRS: dict[tuple[int, int, int], tuple[str, ...]] = {
    (1, 0, 0): ("l", "a", "b", "u", "d"),
    (-1, 0, 0): ("r", "a", "b", "u", "d"),
    (0, 1, 0): ("r", "l", "b", "u", "d"),
    (0, -1, 0): ("r", "l", "a", "u", "d"),
    (0, 0, 1): ("r", "l", "a", "b", "d"),
    (0, 0, -1): ("r", "l", "a", "b", "u"),
}


def _is_ray_blocked_by_solution(
    node: SolveTreeNode,
    node_sol: NodeSolution,
    anchor: int,
    origin: Coord3D,
    ray_ext: tuple[int, int],
    direction: tuple[int, int, int],
    graph: LayoutGraph,
    room_extents: Mapping[int, tuple[int, int]],
) -> bool:
    """Return True if an open cardinal ray from anchor along direction hits solved cluster geometry."""
    for r_vnum, pt in node_sol.local_coordinates.items():
        if r_vnum == anchor:
            continue
        r_lo, r_hi = room_extents.get(r_vnum, (0, 0))
        r_box = (pt.x - r_lo, pt.x + r_hi, pt.y - r_lo, pt.y + r_hi, pt.z, pt.z)
        if _ray_hits_box_with_extent(origin, ray_ext, direction, r_box):
            return True

    for edge in graph.edges:
        if edge.cut:
            continue
        if (
            edge.src in node.rooms
            and edge.dst in node.rooms
            and edge.src != anchor
            and edge.dst != anchor
        ):
            p1 = node_sol.local_coordinates.get(edge.src)
            p2 = node_sol.local_coordinates.get(edge.dst)
            if p1 is not None and p2 is not None:
                e_box = (
                    min(p1.x, p2.x),
                    max(p1.x, p2.x),
                    min(p1.y, p2.y),
                    max(p1.y, p2.y),
                    min(p1.z, p2.z),
                    max(p1.z, p2.z),
                )
                if _ray_hits_box_with_extent(origin, ray_ext, direction, e_box):
                    return True

    child_offsets = node_sol.metadata.get("child_offsets", {})
    child_sub_boxes = node_sol.metadata.get("child_sub_boxes", {})
    for cid, sbs in child_sub_boxes.items():
        off = _as_coord3d(child_offsets.get(cid))
        for sb in sbs:
            sb_box = (
                off.x + sb.min_x,
                off.x + sb.max_x,
                off.y + sb.min_y,
                off.y + sb.max_y,
                off.z + sb.min_z,
                off.z + sb.max_z,
            )
            if _ray_hits_box_with_extent(origin, ray_ext, direction, sb_box):
                return True

    all_coords = node_sol.metadata.get("all_room_coordinates")
    if all_coords:
        for r_key, pt in all_coords.items():
            if r_key == anchor:
                continue
            r_lo, r_hi = (
                room_extents.get(r_key, (0, 0)) if isinstance(r_key, int) else (0, 0)
            )
            r_box = (pt.x - r_lo, pt.x + r_hi, pt.y - r_lo, pt.y + r_hi, pt.z, pt.z)
            if _ray_hits_box_with_extent(origin, ray_ext, direction, r_box):
                return True

    return False


def _collect_outward_neighbors_in_direction(
    port_vnum: int,
    direction: tuple[int, int, int],
    subtree_rooms: set[int],
    graph: LayoutGraph,
) -> list[int]:
    """Return uncut neighbor room IDs outside subtree_rooms connected along direction."""
    outward_nbrs: list[int] = []
    for edge in graph.edges:
        if edge.cut:
            continue
        if edge.src == port_vnum and edge.dst not in subtree_rooms:
            if _safe_displacement(edge) == direction:
                outward_nbrs.append(edge.dst)
        elif edge.dst == port_vnum and edge.src not in subtree_rooms:
            ed = _safe_displacement(edge)
            if ed is not None and invert_displacement(ed) == direction:
                outward_nbrs.append(edge.src)
    return outward_nbrs


def _has_blocked_articulation_outward_ray(
    node: SolveTreeNode,
    node_sol: NodeSolution,
    graph: LayoutGraph,
    room_extents: Mapping[int, tuple[int, int]],
) -> bool:
    """Return True if an ArticulationPointCut child blocks an anchor outward ray or neighbor swath."""
    contract = node.cut_contract
    if not isinstance(contract, ArticulationPointCut):
        return False
    if not (bool(node.rooms) or len(node.children) > 1):
        return False

    anchor = contract.anchor_vnum
    origin = get_child_coordinate(node_sol, anchor)
    if origin is None:
        return False

    subtree_rooms = _collect_subtree_rooms(node)
    a_lo, a_hi = room_extents.get(anchor, (0, 0))
    for d in _CARDINAL_RAY_DIRS:
        outward_nbrs = _collect_outward_neighbors_in_direction(anchor, d, subtree_rooms, graph)
        if not outward_nbrs:
            continue

        max_nbr_lo = max(room_extents.get(nbr, (0, 0))[0] for nbr in outward_nbrs)
        max_nbr_hi = max(room_extents.get(nbr, (0, 0))[1] for nbr in outward_nbrs)
        eff_ext = (max(a_lo, max_nbr_lo), max(a_hi, max_nbr_hi))
        if _is_ray_blocked_by_solution(
            node=node,
            node_sol=node_sol,
            anchor=anchor,
            origin=origin,
            ray_ext=eff_ext,
            direction=d,
            graph=graph,
            room_extents=room_extents,
        ):
            return True

    return False


def _filter_open_ray_directions(
    safe_dag: ClusterPositionalDAG,
    bounds_a: tuple[SpatialBoundExpr, SpatialBoundExpr, SpatialBoundExpr] | None,
    ray_bounds: tuple[SpatialBoundExpr, SpatialBoundExpr, SpatialBoundExpr],
    cand_dirs: Sequence[str],
    *,
    exact_axes: Collection[int] = (0, 1, 2),
) -> list[str] | None:
    """Filter open-ray separation directions via an unconditional DAG.

    Returns None if safe_dag already guarantees separation along at least one exact axis
    (so the disjunctive constraint can be omitted completely), an empty list if every
    candidate direction is contradicted, or the list of feasible direction codes.
    """
    if bounds_a is None:
        return list(cand_dirs)
    valid_dirs: list[str] = []
    for d_code in cand_dirs:
        axis, sense = DIRECTION_AXIS_MAP[d_code]
        if axis not in exact_axes:
            valid_dirs.append(d_code)
            continue
        ba = bounds_a[axis]
        br = ray_bounds[axis]
        if sense:
            lb = safe_dag.get_lower_bound(axis, br.max_node, ba.min_node)
            if lb is not None and lb + ba.min_const - br.max_const >= 1:
                return None
        else:
            lb = safe_dag.get_lower_bound(axis, ba.max_node, br.min_node)
            if lb is not None and lb + br.min_const - ba.max_const >= 1:
                return None
        is_valid, _ = safe_dag.check_candidate_direction(axis, sense, ba, br)
        if is_valid:
            valid_dirs.append(d_code)
    return valid_dirs


def _solve_with_open_ray_constraints(
    node: SolveTreeNode,
    child_solutions_map: Mapping[str, NodeSolution],
    blocked_port_rays: Sequence[tuple[int, tuple[int, int, int], tuple[int, int]]],
    graph: LayoutGraph,
    options: LayoutOptions | None,
    solver_name: str = "cbc",
) -> NodeSolution | None:
    """Re-solve a cluster with semi-infinite open-ray clearance constraints on blocked outward rays."""
    inv = inventory_cluster(
        node=node,
        child_solutions=child_solutions_map,
        graph=graph,
        options=options,
        boundary_ports=frozenset(get_child_boundary_ports(node)),
    )
    n_sub_boxes = sum(len(sbs) for sbs in inv.child_sub_boxes.values())
    t_cluster = compute_adaptive_cluster_timeout(node, options, n_sub_boxes=n_sub_boxes)
    form = formulate_cluster_model(inv, options)
    active_rays = [
        (p, d, ext) for (p, d, ext) in blocked_port_rays if p in form.local_rooms
    ]
    if not active_rays:
        return None

    safe_dag = ClusterPositionalDAG.from_formulation(form, allow_z_slack=True)
    ray_bounds_map = {
        rs: _ray_spatial_bounds(
            rs[0], rs[1], *inv.room_extents.get(rs[0], (0, 0)), rs[2][0], rs[2][1]
        )
        for rs in active_rays
    }

    def get_ray_box(
        ray_spec: tuple[int, tuple[int, int, int], tuple[int, int]],
    ) -> tuple[Any, Any, Any, Any, Any, Any]:
        port, d, (eff_lo, eff_hi) = ray_spec
        ax, ay, az = form.get_point(port)
        p_lo, p_hi = inv.room_extents.get(port, (0, 0))
        if d == (1, 0, 0):
            return (ax + p_hi + 1, form.m_coord, ay - eff_lo, ay + eff_hi, az, az)
        if d == (-1, 0, 0):
            return (-form.m_coord, ax - p_lo - 1, ay - eff_lo, ay + eff_hi, az, az)
        if d == (0, 1, 0):
            return (ax - eff_lo, ax + eff_hi, ay + p_hi + 1, form.m_coord, az, az)
        if d == (0, -1, 0):
            return (ax - eff_lo, ax + eff_hi, -form.m_coord, ay - p_lo - 1, az, az)
        if d == (0, 0, 1):
            return (ax - eff_lo, ax + eff_hi, ay - eff_lo, ay + eff_hi, az + 1, form.m_coord)
        return (ax - eff_lo, ax + eff_hi, ay - eff_lo, ay + eff_hi, -form.m_coord, az - 1)

    room_pairs: list[tuple[int, tuple[int, tuple[int, int, int], tuple[int, int]]]] = []
    room_dirs: dict[tuple[Any, Any], list[str]] = {}
    for u in form.local_rooms:
        for ray_spec in active_rays:
            if u == ray_spec[0]:
                continue
            vd = _filter_open_ray_directions(
                safe_dag,
                _room_spatial_bounds(u, inv),
                ray_bounds_map[ray_spec],
                _RAY_ALLOWED_DIRS[ray_spec[1]],
            )
            if vd is None:
                continue
            if not vd:
                return None
            pair_r = (u, ray_spec)
            room_pairs.append(pair_r)
            room_dirs[pair_r] = vd

    sb_pairs: list[tuple[tuple[str, int], tuple[int, tuple[int, int, int], tuple[int, int]]]] = []
    sb_dirs: dict[tuple[Any, Any], list[str]] = {}
    for sc in inv.children:
        for k in range(len(inv.child_sub_boxes.get(sc.node_id, ()))):
            key = (sc.node_id, k)
            b_sb = _extract_child_box_bounds(key, inv, "child_sub_boxes")
            for ray_spec in active_rays:
                vd = _filter_open_ray_directions(
                    safe_dag,
                    b_sb,
                    ray_bounds_map[ray_spec],
                    _RAY_ALLOWED_DIRS[ray_spec[1]],
                )
                if vd is None:
                    continue
                if not vd:
                    return None
                pair_sb = (key, ray_spec)
                sb_pairs.append(pair_sb)
                sb_dirs[pair_sb] = vd

    corr_pairs: list[tuple[int, tuple[int, tuple[int, int, int], tuple[int, int]]]] = []
    corr_dirs: dict[tuple[Any, Any], list[str]] = {}
    for idx, ae in enumerate(inv.active_edges):
        if sum(1 for c in ae.direction if c != 0) != 1:
            continue
        warp_axes = getattr(ae, "warp_ramp_axes", ())
        exact_axes = tuple(
            ax
            for ax in (0, 1, 2)
            if ae.direction[ax] != 0
            or (not ae.allow_transverse_slack and ax not in warp_axes)
        )
        b_corr = _get_corridor_bounds(ae, inv, full=True)
        for ray_spec in active_rays:
            if (
                ray_spec[0] in ae.associated_rooms
                or ae.src == ray_spec[0]
                or ae.dst == ray_spec[0]
            ):
                continue
            vd = _filter_open_ray_directions(
                safe_dag,
                b_corr,
                ray_bounds_map[ray_spec],
                _RAY_ALLOWED_DIRS[ray_spec[1]],
                exact_axes=exact_axes,
            )
            if vd is None:
                continue
            if not vd:
                return None
            pair_c = (idx, ray_spec)
            corr_pairs.append(pair_c)
            corr_dirs[pair_c] = vd

    add_disjunctive_box_separation(
        model=form.model,
        pairs=room_pairs,
        get_box_a=form.get_room_box,
        get_box_b=get_ray_box,
        prefix="ray_room",
        m_big=form.m_big,
        allowed_directions=room_dirs,
    )
    add_disjunctive_box_separation(
        model=form.model,
        pairs=sb_pairs,
        get_box_a=form.get_child_sub_box,
        get_box_b=get_ray_box,
        prefix="ray_sb",
        m_big=form.m_big,
        allowed_directions=sb_dirs,
    )
    add_disjunctive_box_separation(
        model=form.model,
        pairs=corr_pairs,
        get_box_a=lambda idx: form.get_corridor_envelope_box(inv.active_edges[idx], interior=False),
        get_box_b=get_ray_box,
        prefix="ray_corr",
        m_big=form.m_big,
        allowed_directions=corr_dirs,
    )

    try:
        extraction = solve_cluster_with_cutting_planes(
            formulation=form,
            node=node,
            options=options,
            solver_name=solver_name,
            total_cluster_budget=float(t_cluster),
        )
    except LayoutSolverError:
        return None

    return normalize_cluster_solution(
        extraction=extraction,
        node=node,
        children=inv.children,
        child_solutions=child_solutions_map,
        child_sub_boxes=inv.child_sub_boxes,
        active_edges=inv.active_edges,
        graph=graph,
        room_extents=inv.room_extents,
    )


def _try_resolve_articulation_ray_blockage(
    node: SolveTreeNode,
    node_sol: NodeSolution,
    child_solutions_map: Mapping[str, NodeSolution],
    graph: LayoutGraph,
    options: LayoutOptions | None,
    solver_name: str = "cbc",
) -> NodeSolution | None:
    """Re-solve an ArticulationPointCut cluster with semi-infinite open-ray clearance."""
    contract = node.cut_contract
    if not isinstance(contract, ArticulationPointCut):
        return None
    if _try_detach_articulation_ray_blocking_subchild(node, node_sol, graph) is not None:
        return None

    anchor = contract.anchor_vnum
    origin = get_child_coordinate(node_sol, anchor)
    if origin is None:
        return None

    subtree_rooms = _collect_subtree_rooms(node)
    out_dirs = [
        (d, nbrs)
        for d in _CARDINAL_RAY_DIRS
        if (nbrs := _collect_outward_neighbors_in_direction(anchor, d, subtree_rooms, graph))
    ]
    if not out_dirs:
        return None

    _cu, _rs, room_extents = _collect_extended_footprints(graph, options)
    a_lo, a_hi = room_extents.get(anchor, (0, 0))

    blocked_port_rays: list[tuple[int, tuple[int, int, int], tuple[int, int]]] = []
    for d, outward_nbrs in out_dirs:
        max_nbr_lo = max(room_extents.get(nbr, (0, 0))[0] for nbr in outward_nbrs)
        max_nbr_hi = max(room_extents.get(nbr, (0, 0))[1] for nbr in outward_nbrs)
        eff_ext = (max(a_lo, max_nbr_lo), max(a_hi, max_nbr_hi))
        if _is_ray_blocked_by_solution(
            node=node,
            node_sol=node_sol,
            anchor=anchor,
            origin=origin,
            ray_ext=eff_ext,
            direction=d,
            graph=graph,
            room_extents=room_extents,
        ):
            blocked_port_rays.append((anchor, d, eff_ext))

    if not blocked_port_rays:
        return None

    return _solve_with_open_ray_constraints(
        node=node,
        child_solutions_map=child_solutions_map,
        blocked_port_rays=blocked_port_rays,
        graph=graph,
        options=options,
        solver_name=solver_name,
    )


def _try_resolve_severed_bridge_ray_blockage(
    node: SolveTreeNode,
    node_sol: NodeSolution,
    child_solutions_map: Mapping[str, NodeSolution],
    graph: LayoutGraph,
    options: LayoutOptions | None,
    solver_name: str = "cbc",
) -> NodeSolution | None:
    """Re-solve a BridgeCut or severed-bridge cluster with open outward-ray clearance."""
    contract = node.cut_contract
    if isinstance(contract, ArticulationPointCut):
        return None
    is_bridge = isinstance(contract, BridgeCut)
    severed_edges = node.metadata.get("severed_bridge_edges", ())
    if not is_bridge and not severed_edges:
        return None

    subtree_rooms = _collect_subtree_rooms(node)
    candidate_ports: set[int] = set()
    for raw_u, raw_v in severed_edges:
        u, v = int(raw_u), int(raw_v)
        if u in node.rooms and v not in subtree_rooms:
            candidate_ports.add(u)
        if v in node.rooms and u not in subtree_rooms:
            candidate_ports.add(v)
    if isinstance(contract, BridgeCut):
        if contract.anchor_vnum is not None:
            candidate_ports.add(contract.anchor_vnum)
        else:
            bu, bv = contract.bridge_edge
            if bu in node.rooms and bv not in subtree_rooms:
                candidate_ports.add(bu)
            if bv in node.rooms and bu not in subtree_rooms:
                candidate_ports.add(bv)

    if not candidate_ports:
        return None

    _cu, _rs, room_extents = _collect_extended_footprints(graph, options)
    node_boundary_ports = frozenset(get_child_boundary_ports(node))
    need_sub_boxes = isinstance(contract, BridgeCut) and contract.anchor_vnum is not None
    blocked_port_rays: list[tuple[int, tuple[int, int, int], tuple[int, int]]] = []
    for port in sorted(candidate_ports):
        origin = get_child_coordinate(node_sol, port)
        if origin is None:
            continue
        outward_dirs = [
            (d, nbrs)
            for d in _CARDINAL_RAY_DIRS
            if (nbrs := _collect_outward_neighbors_in_direction(port, d, subtree_rooms, graph))
        ]
        if not outward_dirs:
            continue

        sub_boxes: tuple[BoundingBox3D, ...] | None = None
        p_lo, p_hi = room_extents.get(port, (0, 0))
        for d, outward_nbrs in outward_dirs:
            max_nbr_lo = max(room_extents.get(nbr, (0, 0))[0] for nbr in outward_nbrs)
            max_nbr_hi = max(room_extents.get(nbr, (0, 0))[1] for nbr in outward_nbrs)
            eff_ext = (max(p_lo, max_nbr_lo), max(p_hi, max_nbr_hi))
            blocked = _is_ray_blocked_by_solution(
                node=node,
                node_sol=node_sol,
                anchor=port,
                origin=origin,
                ray_ext=eff_ext,
                direction=d,
                graph=graph,
                room_extents=room_extents,
            )
            if not blocked and need_sub_boxes:
                if sub_boxes is None:
                    sub_boxes = derive_child_sub_boxes(
                        node,
                        node_sol,
                        boundary_ports=node_boundary_ports | {port},
                        room_extents=room_extents,
                    )
                blocked = any(
                    _ray_hits_box_with_extent(
                        origin,
                        eff_ext,
                        d,
                        (sb.min_x, sb.max_x, sb.min_y, sb.max_y, sb.min_z, sb.max_z),
                    )
                    for sb in sub_boxes
                )
            if blocked:
                blocked_port_rays.append((port, d, eff_ext))

    if not blocked_port_rays:
        return None
    if (
        isinstance(contract, BridgeCut)
        and contract.anchor_vnum is not None
        and _try_split_ray_blocked_child(node, node_sol, graph) is not None
    ):
        return None

    return _solve_with_open_ray_constraints(
        node=node,
        child_solutions_map=child_solutions_map,
        blocked_port_rays=blocked_port_rays,
        graph=graph,
        options=options,
        solver_name=solver_name,
    )


_SURFACE_RAY_ALLOWED_DIRS: dict[tuple[int, int, int], tuple[str, ...]] = {
    (1, 0, 0): ("l", "a", "b"),
    (-1, 0, 0): ("r", "a", "b"),
    (0, 1, 0): ("r", "l", "b"),
    (0, -1, 0): ("r", "l", "a"),
}


def _ray_spatial_bounds(
    port: int,
    direction: tuple[int, int, int],
    p_lo: int,
    p_hi: int,
    eff_lo: int,
    eff_hi: int,
) -> tuple[SpatialBoundExpr, SpatialBoundExpr, SpatialBoundExpr]:
    """Return finite-face affine spatial bounds for an open cardinal ray from port."""
    if direction == (1, 0, 0):
        bx = SpatialBoundExpr(min_node=port, min_const=p_hi + 1, max_node=port, max_const=p_hi + 1)
        by = SpatialBoundExpr(min_node=port, min_const=-eff_lo, max_node=port, max_const=eff_hi)
        bz = SpatialBoundExpr(min_node=port, min_const=0, max_node=port, max_const=0)
    elif direction == (-1, 0, 0):
        bx = SpatialBoundExpr(min_node=port, min_const=-p_lo - 1, max_node=port, max_const=-p_lo - 1)
        by = SpatialBoundExpr(min_node=port, min_const=-eff_lo, max_node=port, max_const=eff_hi)
        bz = SpatialBoundExpr(min_node=port, min_const=0, max_node=port, max_const=0)
    elif direction == (0, 1, 0):
        bx = SpatialBoundExpr(min_node=port, min_const=-eff_lo, max_node=port, max_const=eff_hi)
        by = SpatialBoundExpr(min_node=port, min_const=p_hi + 1, max_node=port, max_const=p_hi + 1)
        bz = SpatialBoundExpr(min_node=port, min_const=0, max_node=port, max_const=0)
    elif direction == (0, -1, 0):
        bx = SpatialBoundExpr(min_node=port, min_const=-eff_lo, max_node=port, max_const=eff_hi)
        by = SpatialBoundExpr(min_node=port, min_const=-p_lo - 1, max_node=port, max_const=-p_lo - 1)
        bz = SpatialBoundExpr(min_node=port, min_const=0, max_node=port, max_const=0)
    elif direction == (0, 0, 1):
        bx = SpatialBoundExpr(min_node=port, min_const=-eff_lo, max_node=port, max_const=eff_hi)
        by = SpatialBoundExpr(min_node=port, min_const=-eff_lo, max_node=port, max_const=eff_hi)
        bz = SpatialBoundExpr(min_node=port, min_const=1, max_node=port, max_const=1)
    else:
        bx = SpatialBoundExpr(min_node=port, min_const=-eff_lo, max_node=port, max_const=eff_hi)
        by = SpatialBoundExpr(min_node=port, min_const=-eff_lo, max_node=port, max_const=eff_hi)
        bz = SpatialBoundExpr(min_node=port, min_const=-1, max_node=port, max_const=-1)
    return bx, by, bz


def _is_surface_bridge_gateway(
    u: int,
    v: int,
    graph: LayoutGraph,
    surface_rooms: frozenset[int],
) -> bool:
    """Return True if a bridge edge connects surface rooms or traverses a surface corridor."""
    if u in surface_rooms or v in surface_rooms:
        return True
    for edge in graph.edges:
        if edge.cut:
            continue
        if (edge.src == u and edge.dst == v) or (edge.src == v and edge.dst == u):
            corr = edge.metadata.get("corridor") if edge.metadata else None
            if corr is not None and any(r in surface_rooms for r in corr.intermediate_vnums):
                return True
    return False


def _solve_with_surface_open_ray_constraints(
    node: SolveTreeNode,
    child_solutions_map: Mapping[str, NodeSolution],
    port: int,
    ext_nbr: int,
    direction: tuple[int, int, int],
    ray_ext: tuple[int, int],
    graph: LayoutGraph,
    options: LayoutOptions | None,
    solver_name: str = "cbc",
) -> NodeSolution | None:
    """Re-solve a surface BridgeCut cluster keeping its gateway outward 2D ray clear of surfaces and overhangs."""
    inv = inventory_cluster(
        node=node,
        child_solutions=child_solutions_map,
        graph=graph,
        options=options,
        boundary_ports=frozenset(get_child_boundary_ports(node)),
    )
    if port not in inv.rooms and port not in inv.boundary_ports:
        return None
    n_sub_boxes = sum(len(sbs) for sbs in inv.child_sub_boxes.values())
    t_cluster = compute_adaptive_cluster_timeout(node, options, n_sub_boxes=n_sub_boxes)
    form = formulate_cluster_model(inv, options)
    if port not in form.local_rooms:
        return None

    excluded_rooms = {port, ext_nbr}
    zero_shear_dag = ClusterPositionalDAG.from_formulation(form, ignore_transverse_slack=True)
    p_lo, p_hi = inv.room_extents.get(port, (0, 0))
    eff_lo, eff_hi = ray_ext
    ray_spec = (port, direction, ray_ext)
    ray_bounds = _ray_spatial_bounds(port, direction, p_lo, p_hi, eff_lo, eff_hi)
    planar_cands = _SURFACE_RAY_ALLOWED_DIRS[direction]
    bldg_cands = (*planar_cands, "d")

    surf_room_pairs: list[tuple[int, Any]] = []
    surf_room_dirs: dict[tuple[Any, Any], tuple[str, ...]] = {}
    bldg_room_pairs: list[tuple[int, Any]] = []
    bldg_room_dirs: dict[tuple[Any, Any], tuple[str, ...]] = {}
    for u in form.local_rooms:
        if u in excluded_rooms:
            continue
        if u in inv.surface_rooms:
            v_dirs = filter_box_directions(
                zero_shear_dag, _room_spatial_bounds(u, inv), ray_bounds, planar_cands
            )
            if v_dirs:
                pair = (u, ray_spec)
                surf_room_pairs.append(pair)
                surf_room_dirs[pair] = tuple(v_dirs)
        elif u in inv.ground_inside_rooms:
            v_dirs = filter_box_directions(
                zero_shear_dag, _room_spatial_bounds(u, inv), ray_bounds, bldg_cands
            )
            if v_dirs:
                pair = (u, ray_spec)
                bldg_room_pairs.append(pair)
                bldg_room_dirs[pair] = tuple(v_dirs)

    surf_sb_pairs: list[tuple[tuple[str, int], Any]] = []
    surf_sb_dirs: dict[tuple[Any, Any], tuple[str, ...]] = {}
    bldg_sb_pairs: list[tuple[tuple[str, int], Any]] = []
    bldg_sb_dirs: dict[tuple[Any, Any], tuple[str, ...]] = {}
    for sc in inv.children:
        for k in range(len(inv.child_surface_boxes.get(sc.node_id, ()))):
            key = (sc.node_id, k)
            b_a = _extract_child_box_bounds(key, inv, "child_surface_boxes")
            if b_a is None:
                continue
            v_dirs = filter_box_directions(zero_shear_dag, b_a, ray_bounds, planar_cands)
            if v_dirs:
                sb_pair: tuple[tuple[str, int], Any] = (key, ray_spec)
                surf_sb_pairs.append(sb_pair)
                surf_sb_dirs[sb_pair] = tuple(v_dirs)
        for k in range(len(inv.child_building_boxes.get(sc.node_id, ()))):
            key = (sc.node_id, k)
            b_a = _extract_child_box_bounds(key, inv, "child_building_boxes")
            if b_a is None:
                continue
            v_dirs = filter_box_directions(zero_shear_dag, b_a, ray_bounds, bldg_cands)
            if v_dirs:
                sb_pair = (key, ray_spec)
                bldg_sb_pairs.append(sb_pair)
                bldg_sb_dirs[sb_pair] = tuple(v_dirs)

    if not (surf_room_pairs or surf_sb_pairs or bldg_room_pairs or bldg_sb_pairs):
        return None

    def get_3d_ray_box(
        spec: tuple[int, tuple[int, int, int], tuple[int, int]],
    ) -> tuple[Any, Any, Any, Any, Any, Any]:
        rp, rd, (r_lo, r_hi) = spec
        ax, ay, az = form.get_point(rp)
        rp_lo, rp_hi = inv.room_extents.get(rp, (0, 0))
        if rd == (1, 0, 0):
            return (ax + rp_hi + 1, form.m_coord, ay - r_lo, ay + r_hi, az, az)
        if rd == (-1, 0, 0):
            return (-form.m_coord, ax - rp_lo - 1, ay - r_lo, ay + r_hi, az, az)
        if rd == (0, 1, 0):
            return (ax - r_lo, ax + r_hi, ay + rp_hi + 1, form.m_coord, az, az)
        return (ax - r_lo, ax + r_hi, -form.m_coord, ay - rp_lo - 1, az, az)

    def get_planar_ray_box(
        spec: tuple[int, tuple[int, int, int], tuple[int, int]],
    ) -> tuple[Any, Any, Any, Any, Any, Any]:
        x0, x1, y0, y1, _z0, _z1 = get_3d_ray_box(spec)
        return (x0, x1, y0, y1, 0, 0)

    active_rays = [ray_spec]
    room_pairs = [(u, rs) for u in form.local_rooms for rs in active_rays if u not in excluded_rooms]
    sb_pairs = [
        ((sc.node_id, k), rs)
        for sc in inv.children
        for k in range(len(inv.child_sub_boxes.get(sc.node_id, ())))
        for rs in active_rays
    ]
    corr_pairs = [
        (idx, rs)
        for idx, ae in enumerate(inv.active_edges)
        if sum(1 for c in ae.direction if c != 0) == 1
        for rs in active_rays
        if not (excluded_rooms & ae.associated_rooms)
        and ae.src not in excluded_rooms
        and ae.dst not in excluded_rooms
    ]
    add_disjunctive_box_separation(
        model=form.model,
        pairs=room_pairs,
        get_box_a=form.get_room_box,
        get_box_b=get_3d_ray_box,
        prefix="ray_room",
        m_big=form.m_big,
        allowed_directions={pair: _RAY_ALLOWED_DIRS[pair[1][1]] for pair in room_pairs},
    )
    add_disjunctive_box_separation(
        model=form.model,
        pairs=sb_pairs,
        get_box_a=form.get_child_sub_box,
        get_box_b=get_3d_ray_box,
        prefix="ray_sb",
        m_big=form.m_big,
        allowed_directions={pair: _RAY_ALLOWED_DIRS[pair[1][1]] for pair in sb_pairs},
    )
    add_disjunctive_box_separation(
        model=form.model,
        pairs=corr_pairs,
        get_box_a=lambda idx: form.get_corridor_envelope_box(inv.active_edges[idx], interior=False),
        get_box_b=get_3d_ray_box,
        prefix="ray_corr",
        m_big=form.m_big,
        allowed_directions={pair: _RAY_ALLOWED_DIRS[pair[1][1]] for pair in corr_pairs},
    )
    if surf_room_pairs:
        add_disjunctive_box_separation(
            model=form.model,
            pairs=surf_room_pairs,
            get_box_a=form.get_room_box,
            get_box_b=get_planar_ray_box,
            prefix="sray_room",
            m_big=form.m_big,
            allowed_directions=surf_room_dirs,
        )
    if surf_sb_pairs:
        add_disjunctive_box_separation(
            model=form.model,
            pairs=surf_sb_pairs,
            get_box_a=form.get_child_surface_box,
            get_box_b=get_planar_ray_box,
            prefix="sray_sb",
            m_big=form.m_big,
            allowed_directions=surf_sb_dirs,
        )
    if bldg_room_pairs:
        add_disjunctive_box_separation(
            model=form.model,
            pairs=bldg_room_pairs,
            get_box_a=form.get_room_box,
            get_box_b=get_3d_ray_box,
            prefix="bray_room",
            m_big=form.m_big,
            allowed_directions=bldg_room_dirs,
        )
    if bldg_sb_pairs:
        add_disjunctive_box_separation(
            model=form.model,
            pairs=bldg_sb_pairs,
            get_box_a=form.get_child_building_box,
            get_box_b=get_3d_ray_box,
            prefix="bray_sb",
            m_big=form.m_big,
            allowed_directions=bldg_sb_dirs,
        )

    try:
        extraction = solve_cluster_with_cutting_planes(
            formulation=form,
            node=node,
            options=options,
            solver_name=solver_name,
            total_cluster_budget=float(t_cluster),
        )
    except LayoutSolverError:
        return None

    if any(
        (pyo.value(v) or 0.0) > 1e-4
        for sp, sm in form._non_warp_transverse_slack().values()
        for v in (sp, sm)
    ):
        return None

    return normalize_cluster_solution(
        extraction=extraction,
        node=node,
        children=inv.children,
        child_solutions=child_solutions_map,
        child_sub_boxes=inv.child_sub_boxes,
        active_edges=inv.active_edges,
        graph=graph,
        room_extents=inv.room_extents,
    )


def _try_resolve_surface_bridge_ray_blockage(
    node: SolveTreeNode,
    node_sol: NodeSolution,
    child_solutions_map: Mapping[str, NodeSolution],
    graph: LayoutGraph,
    options: LayoutOptions | None,
    solver_name: str = "cbc",
) -> NodeSolution | None:
    """Re-solve a horizontal surface BridgeCut whose interior surface or elevated building blocks its 2D gateway ray."""
    if options is not None and not getattr(options, "surface_separation", True):
        return None
    contract = node.cut_contract
    if not isinstance(contract, BridgeCut):
        return None
    disp = _safe_displacement(contract)
    if disp is None or disp[2] != 0 or sum(abs(c) for c in disp) != 1:
        return None

    subtree_rooms = _collect_subtree_rooms(node)
    u, v = contract.bridge_edge
    if u in node.rooms and v not in subtree_rooms:
        port, ext_nbr, rev_d = u, v, disp
    elif v in node.rooms and u not in subtree_rooms:
        port, ext_nbr, rev_d = v, u, (-disp[0], -disp[1], 0)
    else:
        return None

    surface_rooms = _collect_surface_rooms(graph)
    if not _is_surface_bridge_gateway(port, ext_nbr, graph, surface_rooms):
        return None
    origin = get_child_coordinate(node_sol, port)
    if origin is None:
        return None

    _cu, _rs, room_extents = _collect_extended_footprints(graph, options)
    p_lo, p_hi = room_extents.get(port, (0, 0))
    ext_lo, ext_hi = room_extents.get(ext_nbr, (0, 0))
    eff_ext = (max(p_lo, ext_lo), max(p_hi, ext_hi))
    node_boundary_ports = frozenset(get_child_boundary_ports(node)) | {port}

    surf_boxes = derive_child_surface_boxes(
        node,
        node_sol,
        surface_rooms=surface_rooms,
        boundary_ports=node_boundary_ports,
        room_extents=room_extents,
    )
    blocked = any(
        _ray_hits_box_with_extent(
            origin,
            eff_ext,
            rev_d,
            (sb.min_x, sb.max_x, sb.min_y, sb.max_y, origin.z, origin.z),
        )
        for sb in surf_boxes
    )
    if not blocked:
        ground_inside_rooms = _collect_ground_inside_rooms(graph, surface_rooms)
        bldg_boxes = derive_child_building_boxes(
            node,
            node_sol,
            ground_inside_rooms=ground_inside_rooms,
            boundary_ports=node_boundary_ports,
            room_extents=room_extents,
        )
        blocked = any(
            sb.min_z > origin.z
            and _ray_hits_box_with_extent(
                origin,
                eff_ext,
                rev_d,
                (sb.min_x, sb.max_x, sb.min_y, sb.max_y, origin.z, origin.z),
            )
            for sb in bldg_boxes
        )
    if not blocked:
        return None

    return _solve_with_surface_open_ray_constraints(
        node=node,
        child_solutions_map=child_solutions_map,
        port=port,
        ext_nbr=ext_nbr,
        direction=rev_d,
        ray_ext=eff_ext,
        graph=graph,
        options=options,
        solver_name=solver_name,
    )


def _try_resolve_split_pair_ray_blockage(
    node: SolveTreeNode,
    node_sol: NodeSolution,
    child_solutions_map: Mapping[str, NodeSolution],
    graph: LayoutGraph,
    options: LayoutOptions | None,
    solver_name: str = "cbc",
) -> NodeSolution | None:
    """Re-solve a SplitPairCut cluster with open outward-ray clearance on blocked ports."""
    if not (isinstance(node.cut_contract, SplitPairCut) or is_split_pair_origin(node)):
        return None

    subtree_rooms = _collect_subtree_rooms(node)
    boundary_ports = frozenset(get_child_boundary_ports(node))
    candidate_ports = set(node.rooms) | set(boundary_ports)
    if not candidate_ports:
        return None

    _cu, _rs, room_extents = _collect_extended_footprints(graph, options)
    blocked_port_rays: list[tuple[int, tuple[int, int, int], tuple[int, int]]] = []
    for port in sorted(candidate_ports):
        origin = get_child_coordinate(node_sol, port)
        if origin is None:
            continue
        outward_dirs = [
            (d, nbrs)
            for d in _CARDINAL_RAY_DIRS
            if (nbrs := _collect_outward_neighbors_in_direction(port, d, subtree_rooms, graph))
        ]
        if not outward_dirs:
            continue

        sub_boxes: tuple[BoundingBox3D, ...] | None = None
        p_lo, p_hi = room_extents.get(port, (0, 0))
        for d, outward_nbrs in outward_dirs:
            max_nbr_lo = max(room_extents.get(nbr, (0, 0))[0] for nbr in outward_nbrs)
            max_nbr_hi = max(room_extents.get(nbr, (0, 0))[1] for nbr in outward_nbrs)
            eff_ext = (max(p_lo, max_nbr_lo), max(p_hi, max_nbr_hi))
            blocked = _is_ray_blocked_by_solution(
                node=node,
                node_sol=node_sol,
                anchor=port,
                origin=origin,
                ray_ext=eff_ext,
                direction=d,
                graph=graph,
                room_extents=room_extents,
            )
            if not blocked:
                if sub_boxes is None:
                    sub_boxes = derive_child_sub_boxes(
                        node,
                        node_sol,
                        boundary_ports=boundary_ports | {port},
                        room_extents=room_extents,
                    )
                blocked = any(
                    _ray_hits_box_with_extent(
                        origin,
                        eff_ext,
                        d,
                        (sb.min_x, sb.max_x, sb.min_y, sb.max_y, sb.min_z, sb.max_z),
                    )
                    for sb in sub_boxes
                )
            if blocked:
                blocked_port_rays.append((port, d, eff_ext))

    if not blocked_port_rays:
        return None

    return _solve_with_open_ray_constraints(
        node=node,
        child_solutions_map=child_solutions_map,
        blocked_port_rays=blocked_port_rays,
        graph=graph,
        options=options,
        solver_name=solver_name,
    )


def _try_split_ray_blocked_child(
    child: SolveTreeNode,
    child_sol: NodeSolution,
    graph: LayoutGraph,
) -> tuple[SolveTreeNode, SolveTreeNode] | None:
    """Split a ray-blocked BridgeCut child across an internal orthogonal planar bridge edge."""
    blocker_info = _find_bridge_ray_blockers(child, child_sol, graph)
    if blocker_info is None:
        return _try_detach_articulation_ray_blocking_subchild(child, child_sol, graph)

    _u, v, rev_d, blockers = blocker_info
    adj: dict[int, list[int]] = collections.defaultdict(list)
    edge_info: dict[tuple[int, int], tuple[int, tuple[int, int, int], int]] = {}
    for edge in graph.edges:
        if edge.cut:
            continue
        if edge.src in child.rooms and edge.dst in child.rooms:
            ed = _safe_displacement(edge)
            if ed is None:
                continue
            dir_int = int(edge.direction)
            if edge.displacement is not None:
                rev_dir = displacement_to_direction_hint(invert_displacement(ed))
            else:
                rev_dir = int(Direction(edge.direction).invert())
            adj[edge.src].append(edge.dst)
            adj[edge.dst].append(edge.src)
            weight = max(1, edge.weight)
            edge_info[(edge.src, edge.dst)] = (dir_int, ed, weight)
            edge_info[(edge.dst, edge.src)] = (rev_dir, invert_displacement(ed), weight)

    sc_attach = {
        sc.node_id: _child_attachment_rooms(sc, child.rooms, graph)
        for sc in child.children
    }
    sc_rooms = {sc.node_id: _collect_subtree_rooms(sc) for sc in child.children}
    sc_adj: dict[str, set[str]] = {sc.node_id: set() for sc in child.children}
    room_to_sc: dict[int, str] = {}
    for sc in child.children:
        for room_vnum in sc_rooms[sc.node_id]:
            room_to_sc[room_vnum] = sc.node_id
    for edge in graph.edges:
        if edge.cut:
            continue
        c1 = room_to_sc.get(edge.src)
        c2 = room_to_sc.get(edge.dst)
        if c1 is not None and c2 is not None and c1 != c2:
            sc_adj[c1].add(c2)
            sc_adj[c2].add(c1)
    sc_groups: list[tuple[list[SolveTreeNode], set[int]]] = []
    sc_by_id = {sc.node_id: sc for sc in child.children}
    seen_sc: set[str] = set()
    for sc in child.children:
        if sc.node_id in seen_sc:
            continue
        grp_ids: list[str] = []
        q_grp: collections.deque[str] = collections.deque([sc.node_id])
        seen_sc.add(sc.node_id)
        while q_grp:
            cur_id = q_grp.popleft()
            grp_ids.append(cur_id)
            for nxt_id in sorted(sc_adj[cur_id]):
                if nxt_id not in seen_sc:
                    seen_sc.add(nxt_id)
                    q_grp.append(nxt_id)
        grp_nodes = [sc_by_id[gid] for gid in grp_ids]
        grp_pts: set[int] = set()
        for gid in grp_ids:
            grp_pts.update(sc_attach[gid])
        sc_groups.append((grp_nodes, grp_pts))

    dist: dict[int, int] = {v: 0}
    queue: collections.deque[int] = collections.deque([v])
    while queue:
        curr = queue.popleft()
        for nxt in adj[curr]:
            if nxt not in dist:
                dist[nxt] = dist[curr] + 1
                queue.append(nxt)

    best: tuple[
        tuple[int, int, int, int],
        int,
        int,
        int,
        int,
        set[int],
        set[int],
        list[SolveTreeNode],
        list[SolveTreeNode],
    ] | None = None
    seen_undirected: set[tuple[int, int]] = set()

    for (raw_a, raw_b), _info in edge_info.items():
        undir_key = (min(raw_a, raw_b), max(raw_a, raw_b))
        if undir_key in seen_undirected:
            continue
        seen_undirected.add(undir_key)

        if raw_a not in dist or raw_b not in dist:
            continue
        a, b = (raw_a, raw_b) if dist[raw_a] <= dist[raw_b] else (raw_b, raw_a)
        dir_int, ed, weight = edge_info[(a, b)]
        # Candidate cut must be planar cardinal and orthogonal to the blocked ray
        if ed[2] != 0 or sum(abs(c) for c in ed) != 1 or (ed[0] * rev_d[0] + ed[1] * rev_d[1]) != 0:
            continue

        side_v: set[int] = {v}
        q_bridge: collections.deque[int] = collections.deque([v])
        while q_bridge:
            curr = q_bridge.popleft()
            for nxt in adj[curr]:
                if (curr == a and nxt == b) or (curr == b and nxt == a):
                    continue
                if nxt not in side_v:
                    side_v.add(nxt)
                    q_bridge.append(nxt)
        if b in side_v:
            continue

        side_other = set(child.rooms) - side_v
        valid_partition = True
        base_children: list[SolveTreeNode] = []
        wing_children: list[SolveTreeNode] = []
        for grp_nodes, pts in sc_groups:
            if (pts & side_v) and (pts & side_other):
                valid_partition = False
                break
            if pts & side_other:
                wing_children.extend(grp_nodes)
            else:
                base_children.extend(grp_nodes)
        if not valid_partition:
            continue

        separated_blockers = len(blockers & side_other)
        if separated_blockers == 0:
            continue

        score = (-separated_blockers, dist[a], a, b)
        if best is None or score < best[0]:
            best = (score, a, b, dir_int, weight, side_v, side_other, base_children, wing_children)

    if best is None:
        return None

    _score, a, b, dir_int, weight, side_v, side_other, base_children, wing_children = best
    base_subtree = set(side_v)
    for bc in base_children:
        base_subtree |= _collect_subtree_rooms(bc)
    wing_subtree = set(side_other)
    for wc in wing_children:
        wing_subtree |= _collect_subtree_rooms(wc)

    orig_constraints = child.metadata.get("axis_constraints", ())
    base_meta = dict(child.metadata)
    base_constraints = tuple(
        c
        for c in orig_constraints
        if isinstance(c, AxisConstraint) and c.src in base_subtree and c.dst in base_subtree
    )
    if base_constraints:
        base_meta["axis_constraints"] = base_constraints
    else:
        base_meta.pop("axis_constraints", None)

    base_node = SolveTreeNode(
        node_id=f"{child.node_id}__base",
        node_type=child.node_type,
        rooms=frozenset(side_v),
        children=tuple(base_children),
        metadata=base_meta,
    )
    wing_contract = BridgeCut(bridge_edge=(a, b), direction=dir_int, weight=weight, anchor_vnum=a)
    wing_meta: dict[str, Any] = {
        "cut_type": CutType.BRIDGE,
        "anchor_vnum": a,
        "bridge_edge": (a, b),
        "direction": dir_int,
        "weight": weight,
        "cut_contract": wing_contract,
    }
    wing_constraints = tuple(
        c
        for c in orig_constraints
        if isinstance(c, AxisConstraint) and c.src in wing_subtree and c.dst in wing_subtree
    )
    if wing_constraints:
        wing_meta["axis_constraints"] = wing_constraints
    wing_severed = sorted(
        {
            tuple(edge)
            for wc in wing_children
            for edge in wc.metadata.get("severed_bridge_edges", ())
        }
    )
    if wing_severed:
        wing_meta["severed_bridge_edges"] = tuple(wing_severed)
    wing_node = SolveTreeNode(
        node_id=f"{child.node_id}__wing",
        node_type=child.node_type,
        rooms=frozenset(side_other),
        children=tuple(wing_children),
        metadata=wing_meta,
    )
    return base_node, wing_node


def _extract_status(node_sol: NodeSolution) -> SolverStatus:
    """Normalize a NodeSolution status metadata entry to SolverStatus."""
    raw = node_sol.metadata.get("status", SolverStatus.FEASIBLE)
    if isinstance(raw, SolverStatus):
        return raw
    if isinstance(raw, str):
        try:
            return SolverStatus(raw.lower())
        except ValueError:
            return SolverStatus.FEASIBLE
    return SolverStatus.FEASIBLE


def _resynthesize_split_child_solution(
    orig_child: SolveTreeNode,
    pieces: Sequence[tuple[SolveTreeNode, NodeSolution]],
    parent_sol: NodeSolution,
    solutions: Mapping[str, NodeSolution],
    room_extents: Mapping[int, tuple[int, int]] | None = None,
    *,
    unpacked_ids: Collection[str] = (),
    graph: LayoutGraph | None = None,
    descendant_solutions_out: dict[str, NodeSolution] | None = None,
) -> tuple[NodeSolution, Coord3D, tuple[BoundingBox3D, ...]]:
    """Recombine dynamically split sub-pieces back into orig_child and unpacked descendants."""
    parent_offsets = parent_sol.metadata.get("child_offsets", {})

    abs_room_coords: dict[int, Coord3D] = {}
    sub_offsets_in_parent: dict[str, Coord3D] = {}
    sub_boxes_map: dict[str, tuple[BoundingBox3D, ...]] = {}
    all_coords_in_parent: dict[Any, Coord3D] = {}
    port_in_parent: dict[int, Coord3D] = {}

    orig_child_ids = {c.node_id for c in orig_child.children}
    orig_subtree_rooms = _collect_subtree_rooms(orig_child)
    parent_sub_boxes = parent_sol.metadata.get("child_sub_boxes", {})
    exclude_corridor_cells: frozenset[Coord3D] = frozenset(
        parent_sol.metadata.get("boundary_corridor_cells", ())
    )
    unpacked_set = set(unpacked_ids) | {orig_child.node_id}

    for p_node, p_sol in pieces:
        p_off = _as_coord3d(parent_offsets.get(p_node.node_id))
        if (p_node.node_id in orig_child_ids and not unpacked_ids) or (
            p_node.node_id in solutions and p_node.node_id not in unpacked_set
        ):
            sub_offsets_in_parent[p_node.node_id] = p_off
            if p_node.node_id in parent_sub_boxes:
                sub_boxes_map[p_node.node_id] = tuple(parent_sub_boxes[p_node.node_id])
            for room_vnum, pt in p_sol.local_coordinates.items():
                translated = Coord3D(p_off.x + pt.x, p_off.y + pt.y, p_off.z + pt.z)
                if room_vnum in orig_subtree_rooms:
                    abs_room_coords.setdefault(room_vnum, translated)
                if room_vnum not in orig_child.rooms:
                    all_coords_in_parent.setdefault(room_vnum, translated)
            for key, pt in p_sol.metadata.get("all_room_coordinates", {}).items():
                if key not in orig_child.rooms:
                    all_coords_in_parent.setdefault(
                        key, Coord3D(p_off.x + pt.x, p_off.y + pt.y, p_off.z + pt.z)
                    )
            continue

        for port_vnum, pt in p_sol.port_coordinates.items():
            port_in_parent[port_vnum] = Coord3D(p_off.x + pt.x, p_off.y + pt.y, p_off.z + pt.z)

        p_ports = set(p_sol.port_coordinates.keys())
        for key, pt in p_sol.metadata.get("all_room_coordinates", {}).items():
            if key in p_ports and key not in p_sol.local_coordinates:
                continue
            all_coords_in_parent[key] = Coord3D(p_off.x + pt.x, p_off.y + pt.y, p_off.z + pt.z)

        for room_vnum, pt in p_sol.local_coordinates.items():
            translated = Coord3D(p_off.x + pt.x, p_off.y + pt.y, p_off.z + pt.z)
            abs_room_coords[room_vnum] = translated
            all_coords_in_parent[room_vnum] = translated

        p_child_offsets = p_sol.metadata.get("child_offsets", {})
        p_child_sbs = p_sol.metadata.get("child_sub_boxes", {})
        for sc in p_node.children:
            sc_off = _as_coord3d(p_child_offsets.get(sc.node_id))
            sc_abs = Coord3D(p_off.x + sc_off.x, p_off.y + sc_off.y, p_off.z + sc_off.z)
            sub_offsets_in_parent[sc.node_id] = sc_abs
            if sc.node_id in p_child_sbs:
                sub_boxes_map[sc.node_id] = tuple(p_child_sbs[sc.node_id])
            sc_sol = solutions.get(sc.node_id)
            if sc_sol is not None:
                for rv, pt in sc_sol.local_coordinates.items():
                    abs_room_coords.setdefault(rv, Coord3D(sc_abs.x + pt.x, sc_abs.y + pt.y, sc_abs.z + pt.z))

    def _add_corridor_cells(a: int, b: int, disp: tuple[int, int, int]) -> None:
        pa = abs_room_coords.get(a) or all_coords_in_parent.get(a)
        pb = abs_room_coords.get(b) or all_coords_in_parent.get(b)
        if pa is None or pb is None:
            return
        dx, dy, dz = disp
        dist = abs(pb.x - pa.x) + abs(pb.y - pa.y) + abs(pb.z - pa.z)
        if (
            dist > 1
            and pb.x - pa.x == dist * dx
            and pb.y - pa.y == dist * dy
            and pb.z - pa.z == dist * dz
        ):
            if dz == 0:
                ext_a = (room_extents or {}).get(a, (0, 0))
                ext_b = (room_extents or {}).get(b, (0, 0))
                pos_dir = (dx > 0) or (dy > 0)
                t_start = (ext_a[1] + 1) if pos_dir else (ext_a[0] + 1)
                t_stop = dist - (ext_b[0] if pos_dir else ext_b[1])
            else:
                t_start, t_stop = 1, dist
            for step in range(t_start, t_stop):
                pt = Coord3D(pa.x + step * dx, pa.y + step * dy, pa.z + step * dz)
                if pt in exclude_corridor_cells:
                    continue
                all_coords_in_parent.setdefault(f"corridor_{a}_{b}_{step}", pt)

    # Include stretched corridor cells along inter-piece split bridges
    for p_node, _p_sol in pieces:
        contract = p_node.cut_contract
        if not isinstance(contract, BridgeCut):
            continue
        disp = _safe_displacement(contract)
        if disp is not None:
            _add_corridor_cells(contract.bridge_edge[0], contract.bridge_edge[1], disp)

    # Include stretched corridor cells along severed inter-piece edges (e.g. directed parallel cuts)
    if graph is not None:
        severed_pairs: set[frozenset[int]] = set()
        for p_node, _p_sol in pieces:
            for e_raw in p_node.metadata.get("severed_bridge_edges", ()):
                severed_pairs.add(frozenset((int(e_raw[0]), int(e_raw[1]))))
        if severed_pairs:
            for edge in graph.edges:
                if edge.cut:
                    continue
                if frozenset({edge.src, edge.dst}) in severed_pairs:
                    if edge.src in orig_subtree_rooms and edge.dst in orig_subtree_rooms:
                        disp = _safe_displacement(edge)
                        if disp is not None:
                            _add_corridor_cells(edge.src, edge.dst, disp)

    statuses = [_extract_status(p_sol) for _p_node, p_sol in pieces]
    statuses.append(_extract_status(parent_sol))
    if any(s == SolverStatus.TIMEOUT for s in statuses):
        merged_status = SolverStatus.TIMEOUT
    elif all(s == SolverStatus.OPTIMAL for s in statuses):
        merged_status = SolverStatus.OPTIMAL
    else:
        merged_status = SolverStatus.FEASIBLE

    extents = room_extents or {}

    def _project_node(
        cur_node: SolveTreeNode,
    ) -> tuple[NodeSolution, Coord3D, tuple[BoundingBox3D, ...]]:
        if cur_node.node_id not in unpacked_set:
            c_sol = solutions[cur_node.node_id]
            c_off = sub_offsets_in_parent.get(cur_node.node_id, Coord3D(0, 0, 0))
            c_sbs = sub_boxes_map.get(cur_node.node_id, c_sol.sub_boxes)
            return c_sol, c_off, c_sbs

        cur_local_in_parent = {
            r: abs_room_coords[r]
            for r in cur_node.rooms
            if r in abs_room_coords
        }
        cur_all_in_parent: dict[Any, Coord3D] = dict(cur_local_in_parent)
        cur_sub_offsets_in_parent: dict[str, Coord3D] = {}
        cur_sub_boxes_map: dict[str, tuple[BoundingBox3D, ...]] = {}
        child_projected: list[tuple[SolveTreeNode, NodeSolution, Coord3D]] = []

        for ch in cur_node.children:
            ch_sol, ch_off, ch_sbs = _project_node(ch)
            child_projected.append((ch, ch_sol, ch_off))
            cur_sub_offsets_in_parent[ch.node_id] = ch_off
            if ch_sbs:
                cur_sub_boxes_map[ch.node_id] = tuple(ch_sbs)
            elif ch.node_id in sub_boxes_map:
                cur_sub_boxes_map[ch.node_id] = sub_boxes_map[ch.node_id]
            for rv, pt in ch_sol.local_coordinates.items():
                if rv not in cur_node.rooms:
                    cur_all_in_parent.setdefault(
                        rv, Coord3D(ch_off.x + pt.x, ch_off.y + pt.y, ch_off.z + pt.z)
                    )
            for key, pt in ch_sol.metadata.get("all_room_coordinates", {}).items():
                if key not in cur_node.rooms:
                    translated = Coord3D(ch_off.x + pt.x, ch_off.y + pt.y, ch_off.z + pt.z)
                    if (
                        isinstance(key, str)
                        and key.startswith("corridor_")
                        and translated in exclude_corridor_cells
                    ):
                        continue
                    cur_all_in_parent.setdefault(key, translated)

        if cur_node.node_id == orig_child.node_id:
            for key, pt in all_coords_in_parent.items():
                if (
                    isinstance(key, str)
                    and key.startswith("corridor_")
                    and pt in exclude_corridor_cells
                ):
                    continue
                cur_all_in_parent.setdefault(key, pt)
        else:
            cur_sub_and_ports = _collect_subtree_rooms(cur_node) | get_child_boundary_ports(cur_node)
            for key, pt in all_coords_in_parent.items():
                if isinstance(key, int) and key in cur_sub_and_ports:
                    cur_all_in_parent.setdefault(key, pt)

        bound_pts: list[Coord3D] = list(cur_local_in_parent.values()) + list(cur_all_in_parent.values())
        for _ch, ch_sol, ch_off in child_projected:
            if ch_sol.bounding_box is not None:
                bb = ch_sol.bounding_box
                bound_pts.append(Coord3D(ch_off.x + bb.min_x, ch_off.y + bb.min_y, ch_off.z + bb.min_z))
                bound_pts.append(Coord3D(ch_off.x + bb.max_x, ch_off.y + bb.max_y, ch_off.z + bb.max_z))

        if bound_pts:
            node_origin = Coord3D(
                min(pt.x for pt in bound_pts),
                min(pt.y for pt in bound_pts),
                min(pt.z for pt in bound_pts),
            )
        else:
            node_origin = Coord3D(0, 0, 0)

        def _shift(pt: Coord3D) -> Coord3D:
            return Coord3D(pt.x - node_origin.x, pt.y - node_origin.y, pt.z - node_origin.z)

        merged_local = {r: _shift(pt) for r, pt in cur_local_in_parent.items()}
        merged_sub_offsets = {cid: _shift(pt) for cid, pt in cur_sub_offsets_in_parent.items()}
        merged_all = {k: _shift(pt) for k, pt in cur_all_in_parent.items()}

        merged_ports: dict[int, Coord3D] = {}
        for bp in get_child_boundary_ports(cur_node):
            raw_pt = (
                abs_room_coords.get(bp)
                or parent_sol.local_coordinates.get(bp)
                or parent_sol.port_coordinates.get(bp)
                or port_in_parent.get(bp)
                or cur_all_in_parent.get(bp)
                or all_coords_in_parent.get(bp)
                or parent_sol.metadata.get("all_room_coordinates", {}).get(bp)
            )
            if raw_pt is not None:
                merged_ports[bp] = _shift(raw_pt)

        bp_coord_set: set[Coord3D] = set()
        for bp, pt in merged_ports.items():
            bp_coord_set.update(_expand_room_cells(pt, extents.get(bp, (0, 0))))

        interior_cells: set[Coord3D] = set()
        for key, pt in merged_all.items():
            if key in merged_ports:
                continue
            ext = extents.get(key, (0, 0)) if isinstance(key, int) else (0, 0)
            for cell in _expand_room_cells(pt, ext):
                if cell not in bp_coord_set:
                    interior_cells.add(cell)
        if interior_cells:
            node_sub_boxes = decompose_into_orthogonal_sub_boxes(interior_cells)
        elif merged_all:
            node_sub_boxes = (BoundingBox3D.from_coordinates(merged_all.values()),)
        else:
            node_sub_boxes = ()

        node_sol = NodeSolution(
            node_id=cur_node.node_id,
            local_coordinates=merged_local,
            port_coordinates=merged_ports,
            sub_boxes=(),
            metadata={
                "child_offsets": merged_sub_offsets,
                "status": merged_status,
                "child_sub_boxes": cur_sub_boxes_map,
                "all_room_coordinates": merged_all,
                "port_coordinates": merged_ports,
            },
        )
        if cur_node.node_id != orig_child.node_id and descendant_solutions_out is not None:
            descendant_solutions_out[cur_node.node_id] = node_sol
        return node_sol, node_origin, node_sub_boxes

    return _project_node(orig_child)


def _resynthesize_unpacked_articulation_child(
    art_child: SolveTreeNode,
    unpacked_sol: NodeSolution,
    solutions: Mapping[str, NodeSolution],
    room_extents: Mapping[int, tuple[int, int]],
    graph: LayoutGraph,
) -> tuple[NodeSolution, Coord3D, tuple[BoundingBox3D, ...]]:
    """Rebuild an unpacked ArticulationPointCut child's NodeSolution from its parent's solve."""
    art_local_in_parent: dict[int, Coord3D] = {
        r: unpacked_sol.local_coordinates[r]
        for r in art_child.rooms
        if r in unpacked_sol.local_coordinates
    }
    art_all_in_parent: dict[Any, Coord3D] = dict(art_local_in_parent)

    unpacked_offsets = unpacked_sol.metadata.get("child_offsets", {})
    unpacked_sbs = unpacked_sol.metadata.get("child_sub_boxes", {})
    gc_offsets_in_parent: dict[str, Coord3D] = {}
    gc_sub_boxes_map: dict[str, tuple[BoundingBox3D, ...]] = {}
    gc_solutions: list[tuple[SolveTreeNode, NodeSolution, Coord3D]] = []

    for gc in art_child.children:
        gc_off = _as_coord3d(unpacked_offsets.get(gc.node_id))
        gc_offsets_in_parent[gc.node_id] = gc_off
        gc_sol = solutions.get(gc.node_id)
        if gc.node_id in unpacked_sbs:
            gc_sub_boxes_map[gc.node_id] = tuple(unpacked_sbs[gc.node_id])
        elif gc_sol is not None and gc_sol.sub_boxes:
            gc_sub_boxes_map[gc.node_id] = tuple(gc_sol.sub_boxes)
        if gc_sol is not None:
            gc_solutions.append((gc, gc_sol, gc_off))
            for rv, pt in gc_sol.local_coordinates.items():
                if rv not in art_child.rooms:
                    art_all_in_parent.setdefault(
                        rv, Coord3D(gc_off.x + pt.x, gc_off.y + pt.y, gc_off.z + pt.z)
                    )
            for key, pt in gc_sol.metadata.get("all_room_coordinates", {}).items():
                if key not in art_child.rooms:
                    art_all_in_parent.setdefault(
                        key, Coord3D(gc_off.x + pt.x, gc_off.y + pt.y, gc_off.z + pt.z)
                    )

    for edge in getattr(graph, "edges", ()):
        corr = edge.metadata.get("corridor") if edge.metadata else None
        if corr and corr.intermediate_vnums:
            if corr.start_vnum in art_all_in_parent and corr.end_vnum in art_all_in_parent:
                exp = expand_corridor_coordinates(
                    corr,
                    art_all_in_parent[corr.start_vnum],
                    art_all_in_parent[corr.end_vnum],
                )
                for vnum, pt in exp.items():
                    art_all_in_parent.setdefault(vnum, pt)

    bound_pts: list[Coord3D] = list(art_all_in_parent.values())
    for _gc, gc_sol, gc_off in gc_solutions:
        if gc_sol.bounding_box is not None:
            bb = gc_sol.bounding_box
            bound_pts.append(Coord3D(gc_off.x + bb.min_x, gc_off.y + bb.min_y, gc_off.z + bb.min_z))
            bound_pts.append(Coord3D(gc_off.x + bb.max_x, gc_off.y + bb.max_y, gc_off.z + bb.max_z))

    if bound_pts:
        art_origin = Coord3D(
            min(pt.x for pt in bound_pts),
            min(pt.y for pt in bound_pts),
            min(pt.z for pt in bound_pts),
        )
    else:
        art_origin = Coord3D(0, 0, 0)

    def _shift(pt: Coord3D) -> Coord3D:
        return Coord3D(pt.x - art_origin.x, pt.y - art_origin.y, pt.z - art_origin.z)

    unpacked_all_rooms = unpacked_sol.metadata.get("all_room_coordinates", {})

    def _lookup_parent_coord(vnum: int) -> Coord3D | None:
        for src_map in (
            unpacked_sol.local_coordinates,
            unpacked_sol.port_coordinates,
            art_all_in_parent,
            unpacked_all_rooms,
        ):
            if vnum in src_map:
                return src_map[vnum]
        return None

    b_ports = get_child_boundary_ports(art_child)
    art_port_coords: dict[int, Coord3D] = {}
    raw_port_coords: dict[int, Coord3D] = {}
    for bp in b_ports:
        raw_pt = _lookup_parent_coord(bp)
        if raw_pt is not None:
            raw_port_coords[bp] = raw_pt
            art_port_coords[bp] = _shift(raw_pt)

    if raw_port_coords:
        interior_endpoints = set(art_all_in_parent) - set(raw_port_coords)
        corridor_endpoints = dict(art_all_in_parent)
        corridor_endpoints.update(raw_port_coords)
        for edge in getattr(graph, "edges", ()):
            corr = edge.metadata.get("corridor") if edge.metadata else None
            if corr and corr.intermediate_vnums:
                if (
                    corr.start_vnum in corridor_endpoints
                    and corr.end_vnum in corridor_endpoints
                    and (
                        corr.start_vnum in interior_endpoints
                        or corr.end_vnum in interior_endpoints
                    )
                ):
                    exp = expand_corridor_coordinates(
                        corr,
                        corridor_endpoints[corr.start_vnum],
                        corridor_endpoints[corr.end_vnum],
                    )
                    for vnum, pt in exp.items():
                        art_all_in_parent.setdefault(vnum, pt)

    shifted_local = {r: _shift(pt) for r, pt in art_local_in_parent.items()}
    shifted_gc_offsets = {cid: _shift(pt) for cid, pt in gc_offsets_in_parent.items()}
    shifted_all = {k: _shift(pt) for k, pt in art_all_in_parent.items()}

    bp_coord_set: set[Coord3D] = set()
    for bp, pt in art_port_coords.items():
        bp_coord_set.update(_expand_room_cells(pt, room_extents.get(bp, (0, 0))))

    interior_cells: set[Coord3D] = set()
    for key, pt in shifted_all.items():
        if key in art_port_coords:
            continue
        ext = room_extents.get(key, (0, 0)) if isinstance(key, int) else (0, 0)
        for cell in _expand_room_cells(pt, ext):
            if cell not in bp_coord_set:
                interior_cells.add(cell)

    for gc in art_child.children:
        shifted_gc_off = shifted_gc_offsets.get(gc.node_id)
        if shifted_gc_off is None:
            continue
        for sb in gc_sub_boxes_map.get(gc.node_id, ()):
            for x in range(sb.min_x, sb.max_x + 1):
                for y in range(sb.min_y, sb.max_y + 1):
                    for z in range(sb.min_z, sb.max_z + 1):
                        cell = Coord3D(shifted_gc_off.x + x, shifted_gc_off.y + y, shifted_gc_off.z + z)
                        if cell not in bp_coord_set:
                            interior_cells.add(cell)

    if interior_cells:
        art_sub_boxes = decompose_into_orthogonal_sub_boxes(interior_cells)
    elif shifted_all:
        art_sub_boxes = (BoundingBox3D.from_coordinates(shifted_all.values()),)
    else:
        art_sub_boxes = ()

    rebuilt_art_sol = NodeSolution(
        node_id=art_child.node_id,
        local_coordinates=shifted_local,
        port_coordinates=art_port_coords,
        sub_boxes=(),
        metadata={
            "child_offsets": shifted_gc_offsets,
            "status": _extract_status(unpacked_sol),
            "child_sub_boxes": gc_sub_boxes_map,
            "all_room_coordinates": shifted_all,
            "port_coordinates": art_port_coords,
        },
    )
    return rebuilt_art_sol, art_origin, art_sub_boxes


class HierarchicalTreeSolver(TreeSolver):
    """Hierarchical tree solver that solves tree nodes bottom-up via MILP."""

    def __init__(
        self,
        graph: LayoutGraph | None = None,
        solver_name: str = "cbc",
    ) -> None:
        self.graph = graph
        self.solver_name = solver_name

    def solve_tree(
        self,
        tree: SolveTree,
        options: LayoutOptions | None = None,
    ) -> TreeSolution:
        """Recursively solve tree nodes bottom-up (post-order traversal)."""
        layout_graph = self.graph if self.graph is not None else tree.graph
        if layout_graph is None:
            all_rooms: set[int] = set()

            def _collect_rooms(n: SolveTreeNode) -> None:
                all_rooms.update(n.rooms)
                for ch in n.children:
                    _collect_rooms(ch)

            _collect_rooms(tree.root)
            for comp in tree.components:
                _collect_rooms(comp)

            layout_graph = LayoutGraph(
                rooms={v: Room(vnum=v, name=f"Room {v}", description="", exits=()) for v in all_rooms},
                edges=(),
            )
        if layout_graph.coord_unit is None and layout_graph.rooms:
            resolved_unit, _scales, _extents = _collect_extended_footprints(layout_graph, options)
            layout_graph = replace(layout_graph, coord_unit=resolved_unit)
        _cu, _rs, resolved_extents = _collect_extended_footprints(layout_graph, options)

        solutions: dict[str, NodeSolution] = {}

        def _expand_child(
            child_node: SolveTreeNode,
            child_sol: NodeSolution,
            g: LayoutGraph,
            depth: int = 0,
        ) -> list[tuple[SolveTreeNode, NodeSolution]]:
            if depth >= _MAX_DYNAMIC_BRIDGE_SPLIT_DEPTH:
                return [(child_node, child_sol)]
            split_pair = _try_split_ray_blocked_child(child_node, child_sol, g)
            if split_pair is None:
                return [(child_node, child_sol)]

            def _resolve_expanded_rays(
                p_node: SolveTreeNode,
                p_sol: NodeSolution,
                p_c_sols: Mapping[str, NodeSolution],
            ) -> NodeSolution:
                if not (
                    isinstance(p_node.cut_contract, BridgeCut)
                    or p_node.metadata.get("severed_bridge_edges")
                ):
                    return p_sol
                cur_sol = p_sol
                resolved = _try_resolve_severed_bridge_ray_blockage(
                    node=p_node,
                    node_sol=cur_sol,
                    child_solutions_map=p_c_sols,
                    graph=g,
                    options=options,
                    solver_name=self.solver_name,
                )
                if resolved is not None:
                    cur_sol = resolved
                if isinstance(p_node.cut_contract, BridgeCut):
                    surf_resolved = _try_resolve_surface_bridge_ray_blockage(
                        node=p_node,
                        node_sol=cur_sol,
                        child_solutions_map=p_c_sols,
                        graph=g,
                        options=options,
                        solver_name=self.solver_name,
                    )
                    if surf_resolved is not None:
                        cur_sol = surf_resolved
                return cur_sol

            base_node, wing_node = split_pair
            base_c_sols = {
                sc.node_id: solutions[sc.node_id]
                for sc in base_node.children
                if sc.node_id in solutions
            }
            base_sol = solve_cluster(
                node=base_node,
                child_solutions=base_c_sols,
                graph=g,
                options=options,
                solver_name=self.solver_name,
            )
            base_sol = _resolve_expanded_rays(base_node, base_sol, base_c_sols)
            if wing_node.node_id in solutions:
                return _expand_child(base_node, base_sol, g, depth + 1) + [
                    (wing_node, solutions[wing_node.node_id])
                ]
            wing_c_sols = {
                sc.node_id: solutions[sc.node_id]
                for sc in wing_node.children
                if sc.node_id in solutions
            }
            wing_sol = solve_cluster(
                node=wing_node,
                child_solutions=wing_c_sols,
                graph=g,
                options=options,
                solver_name=self.solver_name,
            )
            wing_sol = _resolve_expanded_rays(wing_node, wing_sol, wing_c_sols)
            return _expand_child(base_node, base_sol, g, depth + 1) + _expand_child(
                wing_node, wing_sol, g, depth + 1
            )

        def _solve_node(
            node: SolveTreeNode,
            g: LayoutGraph,
            *,
            cache_solution: bool = True,
        ) -> NodeSolution:
            if node.node_id in solutions:
                return solutions[node.node_id]

            # Post-order traversal: solve all children first
            child_solutions_map: dict[str, NodeSolution] = {}
            for child in node.children:
                child_sol = _solve_node(child, g)
                child_solutions_map[child.node_id] = child_sol

            def _maybe_resolve_rays(
                target_node: SolveTreeNode,
                sol: NodeSolution,
                c_sols: Mapping[str, NodeSolution],
            ) -> NodeSolution:
                if isinstance(target_node.cut_contract, ArticulationPointCut):
                    resolved = _try_resolve_articulation_ray_blockage(
                        node=target_node,
                        node_sol=sol,
                        child_solutions_map=c_sols,
                        graph=g,
                        options=options,
                        solver_name=self.solver_name,
                    )
                    if resolved is not None:
                        return resolved
                elif isinstance(target_node.cut_contract, BridgeCut) or target_node.metadata.get(
                    "severed_bridge_edges"
                ):
                    cur_sol = sol
                    resolved = _try_resolve_severed_bridge_ray_blockage(
                        node=target_node,
                        node_sol=cur_sol,
                        child_solutions_map=c_sols,
                        graph=g,
                        options=options,
                        solver_name=self.solver_name,
                    )
                    if resolved is not None:
                        cur_sol = resolved
                    if isinstance(target_node.cut_contract, BridgeCut):
                        surf_resolved = _try_resolve_surface_bridge_ray_blockage(
                            node=target_node,
                            node_sol=cur_sol,
                            child_solutions_map=c_sols,
                            graph=g,
                            options=options,
                            solver_name=self.solver_name,
                        )
                        if surf_resolved is not None:
                            cur_sol = surf_resolved
                    return cur_sol
                return sol

            if node.node_type == TreeNodeType.WORLD_ROOT or not node.children:
                cluster_sol = solve_cluster(
                    node=node,
                    child_solutions=child_solutions_map,
                    graph=g,
                    options=options,
                    solver_name=self.solver_name,
                )
                cluster_sol = _maybe_resolve_rays(node, cluster_sol, child_solutions_map)
                if cache_solution:
                    solutions[node.node_id] = cluster_sol
                return cluster_sol

            effective_children: list[SolveTreeNode] = []
            effective_child_solutions: dict[str, NodeSolution] = {}
            split_map: dict[str, tuple[SolveTreeNode, list[tuple[SolveTreeNode, NodeSolution]]]] = {}
            piece_origin: dict[str, str] = {}

            for child in node.children:
                pieces = _expand_child(child, child_solutions_map[child.node_id], g)
                if len(pieces) > 1:
                    split_map[child.node_id] = (child, pieces)
                for p_node, p_sol in pieces:
                    effective_children.append(p_node)
                    effective_child_solutions[p_node.node_id] = p_sol
                    piece_origin[p_node.node_id] = child.node_id

            def _has_any_splittable(
                inv: Any,
                cur_children: Sequence[SolveTreeNode],
                cur_child_sols: Mapping[str, NodeSolution],
            ) -> bool:
                return any(
                    is_splittable_child(c, inv, cur_child_sols)
                    for c in cur_children
                )

            has_split_candidate = any(is_split_pair_origin(c) for c in effective_children)
            reactive_unpacked_ids: dict[str, set[str]] = collections.defaultdict(set)
            unpacked_art_children: list[SolveTreeNode] = []
            ray_resolved_cids: set[str] = set()
            ray_updated_cids: set[str] = set()
            ray_updated_descendants: dict[str, dict[str, NodeSolution]] = {}

            def _try_resolve_blocked_split_pair_children(
                cur_children: Sequence[SolveTreeNode],
                cur_child_sols: dict[str, NodeSolution],
                target_cids: set[str] | None = None,
            ) -> bool:
                resolved_any = False
                for c in sorted(
                    cur_children,
                    key=lambda ch: (len(ch.rooms) + len(ch.children), ch.node_id),
                ):
                    cid = c.node_id
                    if target_cids is not None and cid not in target_cids:
                        continue
                    if cid in ray_resolved_cids or cid not in cur_child_sols:
                        continue
                    if not (isinstance(c.cut_contract, SplitPairCut) or is_split_pair_origin(c)):
                        continue
                    if not all(gc.node_id in solutions for gc in c.children):
                        continue
                    ray_resolved_cids.add(cid)
                    gc_sols = {gc.node_id: solutions[gc.node_id] for gc in c.children}
                    resolved = _try_resolve_split_pair_ray_blockage(
                        node=c,
                        node_sol=cur_child_sols[cid],
                        child_solutions_map=gc_sols,
                        graph=g,
                        options=options,
                        solver_name=self.solver_name,
                    )
                    if (
                        resolved is None
                        and not c.rooms
                        and isinstance(c.cut_contract, SplitPairCut)
                    ):
                        updated_gcs: dict[str, NodeSolution] = {}
                        for gc in c.children:
                            if not isinstance(gc.cut_contract, SplitPairCut):
                                continue
                            if gc.node_id not in solutions:
                                continue
                            if not all(ggc.node_id in solutions for ggc in gc.children):
                                continue
                            ggc_sols = {ggc.node_id: solutions[ggc.node_id] for ggc in gc.children}
                            gc_resolved = _try_resolve_split_pair_ray_blockage(
                                node=gc,
                                node_sol=solutions[gc.node_id],
                                child_solutions_map=ggc_sols,
                                graph=g,
                                options=options,
                                solver_name=self.solver_name,
                            )
                            if gc_resolved is not None:
                                updated_gcs[gc.node_id] = gc_resolved
                        if updated_gcs:
                            new_gc_sols = {
                                gc.node_id: updated_gcs.get(gc.node_id, solutions[gc.node_id])
                                for gc in c.children
                            }
                            try:
                                resolved = solve_cluster(
                                    node=c,
                                    child_solutions=new_gc_sols,
                                    graph=g,
                                    options=options,
                                    solver_name=self.solver_name,
                                )
                            except LayoutSolverError:
                                resolved = None
                            if resolved is not None:
                                ray_updated_descendants[cid] = updated_gcs
                    if resolved is not None:
                        cur_child_sols[cid] = resolved
                        ray_updated_cids.add(cid)
                        resolved_any = True
                return resolved_any

            def _commit_ray_updated_children(
                unpacked_ids: set[str] | frozenset[str] = frozenset(),
            ) -> None:
                if not cache_solution or not ray_updated_cids:
                    return
                active_ids = {c.node_id for c in effective_children}
                for cid in ray_updated_cids:
                    if (
                        cid in active_ids
                        and cid in effective_child_solutions
                        and cid not in split_map
                        and cid not in unpacked_ids
                    ):
                        solutions[cid] = effective_child_solutions[cid]
                        solutions.update(ray_updated_descendants.get(cid, {}))

            def _try_unpack_blocked_articulation_children(
                cur_children: Sequence[SolveTreeNode],
                cur_child_sols: Mapping[str, NodeSolution],
            ) -> tuple[
                SolveTreeNode,
                NodeSolution,
                list[SolveTreeNode],
                dict[str, NodeSolution],
                list[SolveTreeNode],
            ] | None:
                candidates = sorted(
                    (
                        orig_c
                        for orig_c in node.children
                        if orig_c.node_id in child_solutions_map
                        and _has_blocked_articulation_outward_ray(
                            orig_c, child_solutions_map[orig_c.node_id], g, resolved_extents
                        )
                    ),
                    key=lambda c: (len(c.rooms) + len(c.children), c.node_id),
                )
                if not candidates:
                    return None

                unpacked_art: list[SolveTreeNode] = []
                unpacked_rooms = set(node.rooms)
                active_children = list(cur_children)
                active_child_sols = dict(cur_child_sols)
                active_severed: set[tuple[int, int]] = {
                    (int(e[0]), int(e[1]))
                    for e in node.metadata.get("severed_bridge_edges", ())
                }

                active_constraints: list[AxisConstraint] = [
                    c
                    for c in _with_split_promoted_axis_constraints(node, cur_children).metadata.get(
                        "axis_constraints", ()
                    )
                    if isinstance(c, AxisConstraint)
                ]
                seen_ac = set(active_constraints)

                for orig_c in candidates:
                    orig_id = orig_c.node_id
                    kept_children: list[SolveTreeNode] = []
                    for ac in active_children:
                        if (
                            ac.node_id == orig_id
                            or piece_origin.get(ac.node_id) == orig_id
                            or ac.metadata.get("reactive_split_origin") == orig_id
                        ):
                            active_child_sols.pop(ac.node_id, None)
                        else:
                            kept_children.append(ac)
                    active_children = kept_children
                    unpacked_art.append(orig_c)
                    unpacked_rooms.update(orig_c.rooms)
                    for gc in orig_c.children:
                        active_children.append(gc)
                        gc_sol = solutions.get(gc.node_id) or child_solutions_map.get(gc.node_id)
                        if gc_sol is not None:
                            active_child_sols[gc.node_id] = gc_sol
                    for e_raw in orig_c.metadata.get("severed_bridge_edges", ()):
                        active_severed.add((int(e_raw[0]), int(e_raw[1])))
                    for c in orig_c.metadata.get("axis_constraints", ()):
                        if isinstance(c, AxisConstraint) and c not in seen_ac:
                            seen_ac.add(c)
                            active_constraints.append(c)

                    unpacked_meta = dict(node.metadata)
                    if active_severed:
                        unpacked_meta["severed_bridge_edges"] = tuple(sorted(active_severed))
                    if active_constraints:
                        unpacked_meta["axis_constraints"] = tuple(active_constraints)
                    unpacked_node = SolveTreeNode(
                        node_id=node.node_id,
                        node_type=node.node_type,
                        rooms=frozenset(unpacked_rooms),
                        children=tuple(active_children),
                        metadata=unpacked_meta,
                    )
                    try:
                        unpacked_sol = solve_cluster(
                            node=unpacked_node,
                            child_solutions=active_child_sols,
                            graph=g,
                            options=options,
                            solver_name=self.solver_name,
                        )
                        return (
                            unpacked_node,
                            unpacked_sol,
                            active_children,
                            active_child_sols,
                            unpacked_art,
                        )
                    except (LayoutInfeasibleError, UnresolvableCollisionError):
                        continue

                return None

            init_inv = (
                inventory_cluster(
                    node=(
                        _with_split_promoted_axis_constraints(node, effective_children)
                        if split_map
                        else node
                    ),
                    child_solutions=effective_child_solutions,
                    graph=g,
                    options=options,
                )
                if has_split_candidate
                else None
            )

            if init_inv is None or not _has_any_splittable(
                init_inv, effective_children, effective_child_solutions
            ):
                target_node = (
                    _with_split_promoted_axis_constraints(node, effective_children)
                    if split_map
                    else node
                )
                target_sols = effective_child_solutions if split_map else child_solutions_map
                try:
                    cluster_sol = solve_cluster(
                        node=target_node,
                        child_solutions=target_sols,
                        graph=g,
                        options=options,
                        solver_name=self.solver_name,
                    )
                except (LayoutInfeasibleError, UnresolvableCollisionError):
                    if _try_resolve_blocked_split_pair_children(
                        effective_children, effective_child_solutions
                    ):
                        target_sols = effective_child_solutions
                        try:
                            cluster_sol = solve_cluster(
                                node=target_node,
                                child_solutions=target_sols,
                                graph=g,
                                options=options,
                                solver_name=self.solver_name,
                            )
                        except (LayoutInfeasibleError, UnresolvableCollisionError):
                            unpack_res = _try_unpack_blocked_articulation_children(
                                effective_children, effective_child_solutions
                            )
                            if unpack_res is None:
                                raise
                            (
                                target_node,
                                cluster_sol,
                                active_children,
                                active_child_sols,
                                unpacked_art_children,
                            ) = unpack_res
                            effective_children[:] = active_children
                            effective_child_solutions.clear()
                            effective_child_solutions.update(active_child_sols)
                            target_sols = effective_child_solutions
                            for art_c in unpacked_art_children:
                                split_map.pop(art_c.node_id, None)
                                reactive_unpacked_ids.pop(art_c.node_id, None)
                    else:
                        unpack_res = _try_unpack_blocked_articulation_children(
                            effective_children, effective_child_solutions
                        )
                        if unpack_res is None:
                            raise
                        (
                            target_node,
                            cluster_sol,
                            active_children,
                            active_child_sols,
                            unpacked_art_children,
                        ) = unpack_res
                        effective_children[:] = active_children
                        effective_child_solutions.clear()
                        effective_child_solutions.update(active_child_sols)
                        target_sols = effective_child_solutions
                        for art_c in unpacked_art_children:
                            split_map.pop(art_c.node_id, None)
                            reactive_unpacked_ids.pop(art_c.node_id, None)
                cluster_sol = _maybe_resolve_rays(target_node, cluster_sol, target_sols)
                if not split_map and not unpacked_art_children:
                    _commit_ray_updated_children()
                    if cache_solution:
                        solutions[node.node_id] = cluster_sol
                    return cluster_sol
            else:
                orig_child_by_id = {c.node_id: c for c in node.children}
                split_seq = 0
                attempted_splits: set[
                    tuple[str, tuple[int, ...], tuple[int, ...], tuple[int, int, int]]
                ] = set()
                failed_splits: set[tuple[str, int, int]] = set()

                def _compute_parent_attach_rooms(
                    cur_children: Sequence[SolveTreeNode],
                    cur_child_sols: Mapping[str, NodeSolution],
                ) -> set[int]:
                    b_ports = frozenset(get_child_boundary_ports(node))
                    strictly_int: set[int] = set()
                    for c in cur_children:
                        strictly_int.update(
                            get_child_strictly_interior_rooms(c, cur_child_sols.get(c.node_id))
                        )
                    ext_ports = {p for p in b_ports if p not in strictly_int}
                    return set(node.rooms) | ext_ports

                def _apply_reactive_split(
                    target_cid: str,
                    s_rooms: set[int],
                    t_rooms: set[int],
                    direction: tuple[int, int, int],
                ) -> bool:
                    nonlocal split_seq
                    sig = (
                        target_cid,
                        tuple(sorted(s_rooms)),
                        tuple(sorted(t_rooms)),
                        direction,
                    )
                    if sig in attempted_splits:
                        return False
                    attempted_splits.add(sig)

                    target_idx = next(
                        (i for i, c in enumerate(effective_children) if c.node_id == target_cid),
                        None,
                    )
                    if target_idx is None:
                        return False
                    target_child = effective_children[target_idx]
                    parent_attach = _compute_parent_attach_rooms(
                        effective_children, effective_child_solutions
                    )
                    split_res = split_child_along_direction(
                        child=target_child,
                        s_rooms=s_rooms,
                        t_rooms=t_rooms,
                        direction=direction,
                        parent_attach_rooms=parent_attach,
                        graph=g,
                        split_tag=f"rs{split_seq}",
                    )
                    if split_res is None:
                        return False
                    split_seq += 1
                    piece_nodes, unpacked_nodes = split_res

                    solved_pairs: list[tuple[SolveTreeNode, NodeSolution]] = []
                    try:
                        for p_n in piece_nodes:
                            p_s = _solve_node(p_n, g, cache_solution=False)
                            solved_pairs.append((p_n, p_s))
                    except LayoutSolverError:
                        return False

                    orig_root_id = str(
                        target_child.metadata.get("reactive_split_origin")
                        or target_child.node_id
                    )
                    new_pieces: list[tuple[SolveTreeNode, NodeSolution]] = []
                    for p_n, p_s in solved_pairs:
                        expanded = _expand_child(p_n, p_s, g)
                        for ep_n, ep_s in expanded:
                            if ep_n.metadata.get("reactive_split_origin") != orig_root_id:
                                ep_meta = dict(ep_n.metadata)
                                ep_meta["reactive_split_origin"] = orig_root_id
                                ep_n = replace(ep_n, metadata=ep_meta)
                            new_pieces.append((ep_n, ep_s))

                    effective_child_solutions.pop(target_cid, None)
                    updated_list = (
                        effective_children[:target_idx]
                        + [pn for pn, _ in new_pieces]
                        + effective_children[target_idx + 1 :]
                    )
                    effective_children[:] = updated_list
                    root_piece_origin = piece_origin.get(target_cid, orig_root_id)
                    for pn, ps in new_pieces:
                        effective_child_solutions[pn.node_id] = ps
                        piece_origin[pn.node_id] = root_piece_origin

                    for desc in unpacked_nodes:
                        reactive_unpacked_ids[orig_root_id].add(desc.node_id)
                    return True

                def _record_failed_split(
                    target_cid: str,
                    s_rooms: set[int],
                    t_rooms: set[int],
                    u_dir: tuple[int, int, int],
                    inv_ctx: Any,
                ) -> None:
                    target_child = next(
                        (c for c in effective_children if c.node_id == target_cid),
                        None,
                    )
                    if target_child is None:
                        return
                    iface, _ = get_child_interface_rooms(
                        target_child, inv_ctx, effective_child_solutions
                    )
                    lp_sig = compute_split_lp_signature(iface, s_rooms, t_rooms, u_dir)
                    if lp_sig is not None:
                        failed_splits.add((target_cid, lp_sig[0], lp_sig[1]))

                def _try_apply_split_request(
                    target_cid: str,
                    s_rooms: set[int],
                    t_rooms: set[int],
                    u_dir: tuple[int, int, int],
                    inv_ctx: Any,
                    *,
                    preserve_lp_sign: bool = True,
                ) -> bool:
                    if _apply_reactive_split(target_cid, s_rooms, t_rooms, u_dir):
                        return True
                    target_child = next(
                        (c for c in effective_children if c.node_id == target_cid),
                        None,
                    )
                    if target_child is not None:
                        iface, _ = get_child_interface_rooms(
                            target_child, inv_ctx, effective_child_solutions
                        )
                        orig_sig = compute_split_lp_signature(iface, s_rooms, t_rooms, u_dir)
                        alt_parts = generate_coordinate_threshold_partitions(
                            effective_child_solutions.get(target_cid),
                            s_rooms,
                            t_rooms,
                            u_dir,
                        )
                        for cand_s, cand_t, cand_dir in alt_parts:
                            if preserve_lp_sign:
                                if cand_dir != u_dir:
                                    continue
                                if (
                                    orig_sig is not None
                                    and compute_split_lp_signature(
                                        iface, cand_s, cand_t, cand_dir
                                    )
                                    != orig_sig
                                ):
                                    continue
                            if _apply_reactive_split(target_cid, cand_s, cand_t, cand_dir):
                                return True
                    _record_failed_split(target_cid, s_rooms, t_rooms, u_dir, inv_ctx)
                    return False

                best_valid_state: tuple[
                    NodeSolution,
                    list[SolveTreeNode],
                    dict[str, NodeSolution],
                    dict[str, set[str]],
                    tuple[int, int, int],
                ] | None = None
                cluster_sol_opt: NodeSolution | None = None
                unpacked_solve_node: SolveTreeNode | None = None

                def _restore_best_valid_state() -> NodeSolution:
                    assert best_valid_state is not None
                    (
                        restored_sol,
                        restored_children,
                        restored_child_sols,
                        restored_unpacked,
                        _,
                    ) = best_valid_state
                    effective_children[:] = restored_children
                    effective_child_solutions.clear()
                    effective_child_solutions.update(restored_child_sols)
                    reactive_unpacked_ids.clear()
                    for orig_k, desc_set in restored_unpacked.items():
                        reactive_unpacked_ids[orig_k] = set(desc_set)
                    return restored_sol

                for round_idx in range(_MAX_REACTIVE_SPLIT_ROUNDS + 1):
                    effective_node = _with_split_promoted_axis_constraints(node, effective_children)
                    inv_round = (
                        init_inv
                        if round_idx == 0
                        else inventory_cluster(
                            node=effective_node,
                            child_solutions=effective_child_solutions,
                            graph=g,
                            options=options,
                        )
                    )
                    can_split_more = (
                        round_idx < _MAX_REACTIVE_SPLIT_ROUNDS
                        and _has_any_splittable(
                            inv_round, effective_children, effective_child_solutions
                        )
                    )
                    n_sub_round = sum(len(sbs) for sbs in inv_round.child_sub_boxes.values())
                    n_eff_round = len(effective_node.rooms) + max(
                        len(effective_children), n_sub_round // 4
                    )
                    is_speculative_complex = can_split_more and n_eff_round > 20
                    defer_cids: frozenset[str] | None = None
                    if is_speculative_complex:
                        splittable_ids = {
                            c.node_id
                            for c in effective_children
                            if is_splittable_child(c, inv_round, effective_child_solutions)
                        }
                        splittable_origins = {
                            c.metadata.get("reactive_split_origin")
                            for c in effective_children
                            if c.node_id in splittable_ids
                            and c.metadata.get("reactive_split_origin") is not None
                        }
                        defer_cids = frozenset(
                            splittable_ids
                            | {
                                c.node_id
                                for c in effective_children
                                if c.metadata.get("reactive_split_origin") in splittable_origins
                            }
                        )

                    solved_this_round: NodeSolution | None = None
                    retry_next_round = False
                    break_outer = False
                    allow_iter0_planar = not is_speculative_complex
                    round_defer_cids = defer_cids
                    while True:
                        try:
                            solved_this_round = solve_cluster(
                                node=effective_node,
                                child_solutions=effective_child_solutions,
                                graph=g,
                                options=options,
                                solver_name=self.solver_name,
                                allow_iter0_planar_escalation=allow_iter0_planar,
                                defer_sheared_polish_children=round_defer_cids,
                            )
                            break
                        except UnresolvableCollisionError as exc:
                            inv_err = exc.inventory or inv_round
                            self_blocked_cids: set[str] = set()
                            if inv_err is not None:
                                for viol in exc.collisions:
                                    if (
                                        viol.category == "corridor_child"
                                        and isinstance(viol.item_a, int)
                                        and 0 <= viol.item_a < len(inv_err.active_edges)
                                        and isinstance(viol.item_b, tuple)
                                        and len(viol.item_b) == 2
                                        and isinstance(viol.item_b[0], str)
                                    ):
                                        cid_hit = viol.item_b[0]
                                        if cid_hit in inv_err.active_edges[viol.item_a].associated_children:
                                            self_blocked_cids.add(cid_hit)
                            if (
                                self_blocked_cids
                                and round_idx < _MAX_REACTIVE_SPLIT_ROUNDS
                                and _try_resolve_blocked_split_pair_children(
                                    effective_children,
                                    effective_child_solutions,
                                    target_cids=self_blocked_cids,
                                )
                            ):
                                retry_next_round = True
                                break
                            if can_split_more:
                                candidates = diagnose_unresolvable_collision(
                                    exc,
                                    effective_children,
                                    inv_err,
                                    effective_child_solutions,
                                    g,
                                )
                                if any(
                                    _apply_reactive_split(cid, s_rooms, t_rooms, u_dir)
                                    for cid, s_rooms, t_rooms, u_dir in candidates
                                ):
                                    retry_next_round = True
                                    break
                            if exc.speculative_stage2_abort and round_defer_cids:
                                round_defer_cids = None
                                allow_iter0_planar = True
                                continue
                            if (
                                round_idx < _MAX_REACTIVE_SPLIT_ROUNDS
                                and _try_resolve_blocked_split_pair_children(
                                    effective_children, effective_child_solutions
                                )
                            ):
                                retry_next_round = True
                                break
                            if best_valid_state is not None:
                                cluster_sol_opt = _restore_best_valid_state()
                                break_outer = True
                                break
                            unpack_res = _try_unpack_blocked_articulation_children(
                                effective_children, effective_child_solutions
                            )
                            if unpack_res is None:
                                raise
                            (
                                unpacked_solve_node,
                                cluster_sol_opt,
                                active_children,
                                active_child_sols,
                                unpacked_art_children,
                            ) = unpack_res
                            effective_children[:] = active_children
                            effective_child_solutions.clear()
                            effective_child_solutions.update(active_child_sols)
                            for art_c in unpacked_art_children:
                                split_map.pop(art_c.node_id, None)
                                reactive_unpacked_ids.pop(art_c.node_id, None)
                            break_outer = True
                            break
                        except LayoutInfeasibleError:
                            if can_split_more:
                                splittable_inf = [
                                    c
                                    for c in effective_children
                                    if is_splittable_child(
                                        c, inv_round, effective_child_solutions
                                    )
                                ]
                                split_ok = False
                                for _diag_attempt in range(_MAX_DIAGNOSTIC_RETRIES):
                                    diag_candidates = solve_3d_deformation_diagnostic(
                                        inventory=inv_round,
                                        splittable_children=splittable_inf,
                                        solver_name=self.solver_name,
                                        graph=g,
                                        failed_splits=failed_splits,
                                    )
                                    if not diag_candidates:
                                        break
                                    for cid, s_rooms, t_rooms, u_dir in diag_candidates:
                                        if _try_apply_split_request(
                                            cid,
                                            s_rooms,
                                            t_rooms,
                                            u_dir,
                                            inv_round,
                                            preserve_lp_sign=True,
                                        ):
                                            split_ok = True
                                            break
                                    if split_ok:
                                        break
                                if split_ok:
                                    retry_next_round = True
                                    break
                                if not allow_iter0_planar:
                                    allow_iter0_planar = True
                                    continue
                            if (
                                round_idx < _MAX_REACTIVE_SPLIT_ROUNDS
                                and _try_resolve_blocked_split_pair_children(
                                    effective_children, effective_child_solutions
                                )
                            ):
                                retry_next_round = True
                                break
                            if best_valid_state is not None:
                                cluster_sol_opt = _restore_best_valid_state()
                                break_outer = True
                                break
                            unpack_res = _try_unpack_blocked_articulation_children(
                                effective_children, effective_child_solutions
                            )
                            if unpack_res is None:
                                raise
                            (
                                unpacked_solve_node,
                                cluster_sol_opt,
                                active_children,
                                active_child_sols,
                                unpacked_art_children,
                            ) = unpack_res
                            effective_children[:] = active_children
                            effective_child_solutions.clear()
                            effective_child_solutions.update(active_child_sols)
                            for art_c in unpacked_art_children:
                                split_map.pop(art_c.node_id, None)
                                reactive_unpacked_ids.pop(art_c.node_id, None)
                            break_outer = True
                            break
                        except LayoutSolverError:
                            if best_valid_state is not None:
                                cluster_sol_opt = _restore_best_valid_state()
                                break_outer = True
                                break
                            if not allow_iter0_planar:
                                allow_iter0_planar = True
                                continue
                            raise

                    if break_outer:
                        break
                    if retry_next_round:
                        continue
                    assert solved_this_round is not None

                    inv_post = inventory_cluster(
                        node=effective_node,
                        child_solutions=effective_child_solutions,
                        graph=g,
                        options=options,
                    )
                    sheared = detect_planar_transverse_shear(
                        cluster_sol=solved_this_round,
                        inventory=inv_post,
                        effective_children=effective_children,
                        child_solutions=effective_child_solutions,
                    )
                    score = (
                        len(sheared),
                        sum(abs(v) for _ae, _ax, v in sheared),
                        compute_total_edge_length(
                            solved_this_round, inv_post, effective_child_solutions
                        ),
                    )
                    if best_valid_state is None or score < best_valid_state[4]:
                        best_valid_state = (
                            solved_this_round,
                            list(effective_children),
                            dict(effective_child_solutions),
                            {k: set(v) for k, v in reactive_unpacked_ids.items()},
                            score,
                        )

                    if not sheared or round_idx >= _MAX_REACTIVE_SPLIT_ROUNDS:
                        if best_valid_state is not None and best_valid_state[4] <= score:
                            cluster_sol_opt = _restore_best_valid_state()
                        else:
                            cluster_sol_opt = solved_this_round
                        break

                    split_ok = False
                    for _diag_attempt in range(_MAX_DIAGNOSTIC_RETRIES):
                        shear_candidates = diagnose_transverse_shear(
                            cluster_sol=solved_this_round,
                            inventory=inv_post,
                            effective_children=effective_children,
                            child_solutions=effective_child_solutions,
                            solver_name=self.solver_name,
                            graph=g,
                            failed_splits=failed_splits,
                        )
                        if not shear_candidates:
                            break
                        for cid, s_rooms, t_rooms, u_dir in shear_candidates:
                            if _try_apply_split_request(
                                cid,
                                s_rooms,
                                t_rooms,
                                u_dir,
                                inv_post,
                                preserve_lp_sign=True,
                            ):
                                split_ok = True
                                break
                        if split_ok:
                            break
                    if not split_ok:
                        cluster_sol_opt = _restore_best_valid_state()
                        break

                assert cluster_sol_opt is not None
                effective_node = (
                    unpacked_solve_node
                    if unpacked_solve_node is not None
                    else _with_split_promoted_axis_constraints(node, effective_children)
                )
                if cluster_sol_opt.metadata.get("_deferred_sheared_polish"):
                    try:
                        cluster_sol_opt = solve_cluster(
                            node=effective_node,
                            child_solutions=effective_child_solutions,
                            graph=g,
                            options=options,
                            solver_name=self.solver_name,
                        )
                    except LayoutSolverError:
                        pass
                if "_deferred_sheared_polish" in cluster_sol_opt.metadata:
                    clean_meta = dict(cluster_sol_opt.metadata)
                    clean_meta.pop("_deferred_sheared_polish", None)
                    cluster_sol_opt = replace(cluster_sol_opt, metadata=clean_meta)
                cluster_sol = _maybe_resolve_rays(
                    effective_node, cluster_sol_opt, effective_child_solutions
                )

                unpacked_art_ids = {art_c.node_id for art_c in unpacked_art_children}
                reactive_pieces_by_orig: dict[str, list[tuple[SolveTreeNode, NodeSolution]]] = (
                    collections.defaultdict(list)
                )
                for p_n in effective_children:
                    orig_root_id = p_n.metadata.get("reactive_split_origin")
                    if (
                        orig_root_id is not None
                        and orig_root_id in orig_child_by_id
                        and orig_root_id not in unpacked_art_ids
                    ):
                        reactive_pieces_by_orig[str(orig_root_id)].append(
                            (p_n, effective_child_solutions[p_n.node_id])
                        )

                for orig_cid, r_pieces in reactive_pieces_by_orig.items():
                    split_map[orig_cid] = (orig_child_by_id[orig_cid], r_pieces)

                if not split_map and not unpacked_art_children:
                    _commit_ray_updated_children(unpacked_art_ids)
                    if cache_solution:
                        solutions[node.node_id] = cluster_sol
                    return cluster_sol

            updated_meta = dict(cluster_sol.metadata)
            updated_offsets = dict(updated_meta.get("child_offsets", {}))
            updated_sub_boxes = dict(updated_meta.get("child_sub_boxes", {}))

            for art_child in unpacked_art_children:
                rebuilt_art_sol, art_origin, art_sub_boxes = _resynthesize_unpacked_articulation_child(
                    art_child=art_child,
                    unpacked_sol=cluster_sol,
                    solutions=solutions,
                    room_extents=resolved_extents,
                    graph=g,
                )
                solutions[art_child.node_id] = rebuilt_art_sol
                for gc in art_child.children:
                    updated_offsets.pop(gc.node_id, None)
                    updated_sub_boxes.pop(gc.node_id, None)
                updated_offsets[art_child.node_id] = art_origin
                updated_sub_boxes[art_child.node_id] = art_sub_boxes

            for orig_cid, (orig_child, pieces) in split_map.items():
                desc_out: dict[str, NodeSolution] = {}
                merged_sol, orig_offset, orig_sub_boxes = _resynthesize_split_child_solution(
                    orig_child=orig_child,
                    pieces=pieces,
                    parent_sol=cluster_sol,
                    solutions=solutions,
                    room_extents=resolved_extents,
                    unpacked_ids=reactive_unpacked_ids.get(orig_cid, ()),
                    graph=g,
                    descendant_solutions_out=desc_out,
                )
                solutions[orig_cid] = merged_sol
                solutions.update(desc_out)
                for p_node, _p_sol in pieces:
                    updated_offsets.pop(p_node.node_id, None)
                    updated_sub_boxes.pop(p_node.node_id, None)
                updated_offsets[orig_cid] = orig_offset
                updated_sub_boxes[orig_cid] = orig_sub_boxes

            updated_meta["child_offsets"] = updated_offsets
            updated_meta["child_sub_boxes"] = updated_sub_boxes
            if unpacked_art_children:
                restricted_local = {
                    r: pt
                    for r, pt in cluster_sol.local_coordinates.items()
                    if r in node.rooms
                }
                resynthesized_parent = replace(
                    cluster_sol,
                    local_coordinates=restricted_local,
                    metadata=updated_meta,
                )
            else:
                resynthesized_parent = replace(cluster_sol, metadata=updated_meta)
            _commit_ray_updated_children({art_c.node_id for art_c in unpacked_art_children})
            if cache_solution:
                solutions[node.node_id] = resynthesized_parent
            return resynthesized_parent

        _solve_node(tree.root, layout_graph)
        for comp in tree.components:
            if comp.node_id not in solutions:
                _solve_node(comp, layout_graph)

        if options and options.debug_solve_dir:
            from romutil.layout.milp.debug import render_debug_solve_tree_index

            render_debug_solve_tree_index(tree, options.debug_solve_dir)

        return TreeSolution(node_solutions=solutions)


__all__ = ["HierarchicalTreeSolver"]
