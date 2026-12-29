"""Stage 5: Coordinate normalization and NodeSolution construction for cluster MILP."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Sequence

from romutil.layout.geometry import (
    BoundingBox3D,
    decompose_into_orthogonal_sub_boxes,
)
from romutil.layout.ir import (
    LayoutGraph,
    NodeSolution,
    SolveTreeNode,
    direction_to_displacement,
)
from romutil.layout.milp.inventory import is_planar_diagonal_edge
from romutil.layout.milp.solver import SolvedClusterExtraction
from romutil.models import scale_to_extent
from romutil.relationships import AxisConstraint
from romutil.types import Coord3D, LayoutOptions, SolverStatus

if TYPE_CHECKING:
    from romutil.layout.milp.inventory import ActiveEdge


def normalize_empty_cluster(node: SolveTreeNode) -> NodeSolution:
    """Construct an empty NodeSolution for a degenerate zero-room, zero-child cluster."""
    return NodeSolution(
        node_id=node.node_id,
        local_coordinates={},
        sub_boxes=(),
        metadata={"child_offsets": {}},
    )


def normalize_single_room_cluster(
    node: SolveTreeNode,
    room: int,
    is_boundary_port: bool = False,
) -> NodeSolution:
    """Construct a canonical NodeSolution for a degenerate single-room leaf cluster.

    Args:
        node: SolveTreeNode representing the single-room leaf cluster.
        room: Room ID contained within the cluster.
        is_boundary_port: Whether the room functions as a boundary gateway port.

    Returns:
        NodeSolution positioned at origin (0, 0, 0).
    """
    return NodeSolution(
        node_id=node.node_id,
        local_coordinates={room: Coord3D(0, 0, 0)},
        sub_boxes=(),
        metadata={"child_offsets": {}, "status": SolverStatus.OPTIMAL},
    )


def normalize_cluster_solution(
    extraction: SolvedClusterExtraction,
    node: SolveTreeNode,
    children: Sequence[SolveTreeNode],
    child_solutions: Mapping[str, NodeSolution],
    child_sub_boxes: Mapping[str, Sequence[BoundingBox3D]] | None = None,
    active_edges: Sequence[ActiveEdge] | None = None,
    graph: Any | None = None,
    room_extents: Mapping[int, tuple[int, int]] | None = None,
) -> NodeSolution:
    """Normalize solved room coordinates and child offsets to origin (0, 0, 0).

    Computes the minimum spatial bounds across all constituent rooms and child bounding
    boxes, applies the translational shift, and returns the immutable NodeSolution.
    For composite clusters embedding child clusters, recursively aggregates physical
    occupied footprints across constituent parent rooms and translated child sub-boxes,
    decomposing them into disjoint orthogonal sub-boxes.

    Args:
        extraction: SolvedClusterExtraction containing raw coordinates and child offsets.
        node: SolveTreeNode representing the solved cluster.
        children: Sequence of child solve tree nodes.
        child_solutions: Mapping of child node IDs to already-solved NodeSolutions.
        child_sub_boxes: Optional mapping of child node IDs to derived keep-out sub-boxes.
        active_edges: Optional active edges of the cluster to identify expanded corridor paths.
        graph: Optional layout graph containing corridor route metadata.

    Returns:
        Immutable NodeSolution containing normalized coordinates, sub-boxes, and metadata.
    """
    all_pts: list[tuple[int, int, int]] = list(extraction.raw_parent_coords.values())
    for child in children:
        cid = child.node_id
        cx, cy, cz = extraction.raw_child_offsets[cid]
        c_sol = child_solutions.get(cid)
        box = c_sol.bounding_box if c_sol else None
        if box is not None:
            all_pts.append((cx + box.min_x, cy + box.min_y, cz + box.min_z))
            all_pts.append((cx + box.max_x, cy + box.max_y, cz + box.max_z))
        elif c_sol and c_sol.local_coordinates:
            all_pts.append((cx, cy, cz))

    if all_pts:
        min_x = min(p[0] for p in all_pts)
        min_y = min(p[1] for p in all_pts)
        min_z = min(p[2] for p in all_pts)
    else:
        min_x, min_y, min_z = 0, 0, 0

    norm_parent_coords = {
        u: Coord3D(x - min_x, y - min_y, z - min_z)
        for u, (x, y, z) in extraction.raw_parent_coords.items()
    }
    norm_port_coords = {
        u: Coord3D(x - min_x, y - min_y, z - min_z)
        for u, (x, y, z) in getattr(extraction, "raw_port_coords", {}).items()
    }
    norm_child_offsets = {
        cid: Coord3D(x - min_x, y - min_y, z - min_z)
        for cid, (x, y, z) in extraction.raw_child_offsets.items()
    }

    # Aggregate descendant room coordinates in cluster local frame
    all_room_coords: dict[Any, Coord3D] = dict(norm_parent_coords)
    surface_corridor_coords: dict[str, Coord3D] = {}
    for child in children:
        cid = child.node_id
        c_off = norm_child_offsets.get(cid)
        if c_off is None:
            continue
        c_sol = child_solutions.get(cid)
        if not c_sol:
            continue
        for u, pt in c_sol.local_coordinates.items():
            all_room_coords[u] = Coord3D(pt.x + c_off.x, pt.y + c_off.y, pt.z + c_off.z)
        if "all_room_coordinates" in c_sol.metadata:
            for u, pt in c_sol.metadata["all_room_coordinates"].items():
                all_room_coords[u] = Coord3D(pt.x + c_off.x, pt.y + c_off.y, pt.z + c_off.z)
        if "surface_corridor_coordinates" in c_sol.metadata:
            for k_corr, pt in c_sol.metadata["surface_corridor_coordinates"].items():
                surface_corridor_coords[k_corr] = Coord3D(
                    pt.x + c_off.x, pt.y + c_off.y, pt.z + c_off.z
                )

    if graph is not None:
        from romutil.layout.simplification.hallways import expand_corridor_coordinates

        for e in getattr(graph, "edges", ()):
            corr = (
                e.metadata.get("corridor")
                if hasattr(e, "metadata") and e.metadata
                else None
            )
            if corr and corr.intermediate_vnums:
                if (
                    corr.start_vnum in all_room_coords
                    and corr.end_vnum in all_room_coords
                ):
                    exp = expand_corridor_coordinates(
                        corr,
                        all_room_coords[corr.start_vnum],
                        all_room_coords[corr.end_vnum],
                    )
                    for vnum, pt in exp.items():
                        if vnum not in all_room_coords:
                            all_room_coords[vnum] = pt

    from romutil.layout.milp.inventory import get_child_boundary_ports

    b_ports = get_child_boundary_ports(node)
    for u in b_ports:
        if u in all_room_coords:
            norm_port_coords[u] = all_room_coords[u]

    boundary_corridor_cells: set[Coord3D] = set()
    if active_edges:
        all_parent_and_port_coords = dict(norm_parent_coords)
        all_parent_and_port_coords.update(norm_port_coords)

        def _iter_aligned_corridor_cells(ae: ActiveEdge) -> list[tuple[int, Coord3D]]:
            if getattr(ae, "independent_axes", False):
                return []
            src_vnum = ae.src[1] if isinstance(ae.src, tuple) else ae.src
            dst_vnum = ae.dst[1] if isinstance(ae.dst, tuple) else ae.dst
            p1 = (
                all_parent_and_port_coords.get(src_vnum)
                if isinstance(ae.src, int)
                else all_room_coords.get(src_vnum)
            )
            p2 = (
                all_parent_and_port_coords.get(dst_vnum)
                if isinstance(ae.dst, int)
                else all_room_coords.get(dst_vnum)
            )
            if p1 is None or p2 is None:
                return []

            dx, dy, dz = ae.direction
            steps = max(abs(p2.x - p1.x), abs(p2.y - p1.y), abs(p2.z - p1.z))
            if steps <= 1 or not (
                p2.x - p1.x == steps * dx
                and p2.y - p1.y == steps * dy
                and p2.z - p1.z == steps * dz
            ):
                return []

            ext_src = getattr(ae, "src_extent", None)
            ext_dst = getattr(ae, "dst_extent", None)
            if not ext_src and room_extents and isinstance(src_vnum, int):
                ext_src = room_extents.get(src_vnum, (0, 0))
            if not ext_dst and room_extents and isinstance(dst_vnum, int):
                ext_dst = room_extents.get(dst_vnum, (0, 0))
            s_lo, s_hi = ext_src or (0, 0)
            d_lo, d_hi = ext_dst or (0, 0)
            src_margins: list[int] = []
            dst_margins: list[int] = []
            if dx != 0:
                src_margins.append(s_hi if dx > 0 else s_lo)
                dst_margins.append(d_lo if dx > 0 else d_hi)
            if dy != 0:
                src_margins.append(s_hi if dy > 0 else s_lo)
                dst_margins.append(d_lo if dy > 0 else d_hi)
            if src_margins:
                t_start = min(src_margins) + 1
                t_stop = steps - min(dst_margins)
            else:
                t_start, t_stop = 1, steps
            return [
                (t, Coord3D(p1.x + t * dx, p1.y + t * dy, p1.z + t * dz))
                for t in range(t_start, t_stop)
            ]

        for ae in active_edges:
            if ae.edge_id.startswith(("sp_", "wr_")):
                continue
            src_vnum = ae.src[1] if isinstance(ae.src, tuple) else ae.src
            dst_vnum = ae.dst[1] if isinstance(ae.dst, tuple) else ae.dst
            if (src_vnum in norm_port_coords) != (dst_vnum in norm_port_coords):
                for _t, corr_pt in _iter_aligned_corridor_cells(ae):
                    boundary_corridor_cells.add(corr_pt)

        if boundary_corridor_cells:
            for k in [
                k
                for k, pt in all_room_coords.items()
                if isinstance(k, str) and k.startswith("corridor_") and pt in boundary_corridor_cells
            ]:
                all_room_coords.pop(k, None)
            for k in [
                k
                for k, pt in surface_corridor_coords.items()
                if isinstance(k, str) and k.startswith("surface_corridor_") and pt in boundary_corridor_cells
            ]:
                surface_corridor_coords.pop(k, None)

        for ae in active_edges:
            if ae.edge_id.startswith("sp_"):
                continue
            src_vnum = ae.src[1] if isinstance(ae.src, tuple) else ae.src
            dst_vnum = ae.dst[1] if isinstance(ae.dst, tuple) else ae.dst
            if src_vnum in norm_port_coords or dst_vnum in norm_port_coords:
                continue
            is_surf_edge = (
                getattr(ae, "is_surface_corridor", False)
                and not ae.edge_id.startswith("wr_")
                and ae.direction[2] == 0
                and (sum(1 for c in ae.direction if c != 0) == 1 or is_planar_diagonal_edge(ae))
            )
            dx, dy, _dz = ae.direction
            t_lo, t_hi = getattr(ae, "transverse_extent", (0, 0)) if is_surf_edge else (0, 0)
            perp_x, perp_y = (0, 1) if dx != 0 else (1, 0)
            for t, corr_pt in _iter_aligned_corridor_cells(ae):
                if corr_pt not in boundary_corridor_cells:
                    all_room_coords[f"corridor_{src_vnum}_{dst_vnum}_{t}"] = corr_pt
                    if is_surf_edge:
                        surface_corridor_coords[
                            f"surface_corridor_{src_vnum}_{dst_vnum}_{t}"
                        ] = corr_pt
                if is_surf_edge and (t_lo > 0 or t_hi > 0):
                    for off in range(-t_lo, t_hi + 1):
                        if off == 0:
                            continue
                        trans_pt = Coord3D(
                            corr_pt.x + off * perp_x,
                            corr_pt.y + off * perp_y,
                            corr_pt.z,
                        )
                        if trans_pt not in boundary_corridor_cells:
                            surface_corridor_coords[
                                f"surface_corridor_{src_vnum}_{dst_vnum}_{t}_{off}"
                            ] = trans_pt

    # Collect sub-boxes per child
    sub_boxes_map: dict[str, tuple[BoundingBox3D, ...]] = {}
    if child_sub_boxes is not None:
        for cid, boxes in child_sub_boxes.items():
            sub_boxes_map[cid] = tuple(boxes)
    else:
        for child in children:
            cid = child.node_id
            c_sol = child_solutions.get(cid)
            if c_sol and c_sol.sub_boxes:
                sub_boxes_map[cid] = tuple(c_sol.sub_boxes)

    metadata: dict[str, Any] = {
        "child_offsets": norm_child_offsets,
        "status": extraction.solver_status,
        "child_sub_boxes": sub_boxes_map,
        "all_room_coordinates": all_room_coords,
        "surface_corridor_coordinates": surface_corridor_coords,
        "port_coordinates": norm_port_coords,
    }
    if boundary_corridor_cells:
        metadata["boundary_corridor_cells"] = frozenset(boundary_corridor_cells)

    return NodeSolution(
        node_id=node.node_id,
        local_coordinates=norm_parent_coords,
        port_coordinates=norm_port_coords,
        sub_boxes=(),
        metadata=metadata,
    )


def _get_solution_x_span(
    solution: NodeSolution | None,
    room_extents: Mapping[int, tuple[int, int]] | None = None,
) -> tuple[int, int]:
    """Return conservative (min_x, max_x) span including room footprint half-extents."""
    if solution is None:
        return (0, 0)
    extents = room_extents or {}
    xs_min: list[int] = []
    xs_max: list[int] = []
    for sb in solution.sub_boxes:
        xs_min.append(sb.min_x)
        xs_max.append(sb.max_x)
    coord_sources = (
        solution.metadata.get("all_room_coordinates"),
        solution.local_coordinates,
    )
    for src_map in coord_sources:
        if not src_map:
            continue
        for u, pt in src_map.items():
            lo, hi = extents.get(u, (0, 0)) if isinstance(u, int) else (0, 0)
            xs_min.append(pt.x - lo)
            xs_max.append(pt.x + hi)
    if xs_min and xs_max:
        return (min(xs_min), max(xs_max))
    if solution.bounding_box is not None:
        return (solution.bounding_box.min_x, solution.bounding_box.max_x)
    return (0, 0)


def _collect_node_rooms(node: SolveTreeNode) -> set[int]:
    """Return all room identifiers recursively owned by a SolveTreeNode."""
    rooms = set(node.rooms)
    for child in node.children:
        rooms.update(_collect_node_rooms(child))
    return rooms


def _extract_component_room_coords(solution: NodeSolution | None) -> dict[int, Coord3D]:
    """Extract all integer room coordinates from a component NodeSolution."""
    coords: dict[int, Coord3D] = {}
    if solution is None:
        return coords
    for u, pt in solution.local_coordinates.items():
        if isinstance(u, int):
            coords[u] = pt
    meta_coords = solution.metadata.get("all_room_coordinates")
    if isinstance(meta_coords, Mapping):
        for u, pt in meta_coords.items():
            if isinstance(u, int):
                coords[u] = pt
    return coords


def _compute_component_cells(
    comp_coords: Mapping[int, Coord3D],
    extents: Mapping[int, tuple[int, int]],
    default_ext: tuple[int, int],
    graph: LayoutGraph | None,
) -> set[tuple[int, int, int]]:
    """Build discrete occupied cell footprint for rooms and internal non-cut edges."""
    cells: set[tuple[int, int, int]] = set()
    for u, pt in comp_coords.items():
        lo, hi = extents.get(u, default_ext)
        for cx in range(pt.x - lo, pt.x + hi + 1):
            for cy in range(pt.y - lo, pt.y + hi + 1):
                cells.add((cx, cy, pt.z))
    if graph is not None:
        seen_pairs: set[tuple[int, int]] = set()
        for edge in graph.edges:
            if edge.cut or edge.src == edge.dst:
                continue
            if edge.src not in comp_coords or edge.dst not in comp_coords:
                continue
            pair = (min(edge.src, edge.dst), max(edge.src, edge.dst))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            p1 = comp_coords[edge.src]
            p2 = comp_coords[edge.dst]
            lo1, hi1 = extents.get(edge.src, default_ext)
            lo2, hi2 = extents.get(edge.dst, default_ext)
            lo = max(lo1, lo2)
            hi = max(hi1, hi2)
            for cx in range(min(p1.x, p2.x) - lo, max(p1.x, p2.x) + hi + 1):
                for cy in range(min(p1.y, p2.y) - lo, max(p1.y, p2.y) + hi + 1):
                    for cz in range(min(p1.z, p2.z), max(p1.z, p2.z) + 1):
                        cells.add((cx, cy, cz))
    return cells


def _collect_active_component_links(
    links: Sequence[tuple[Any, ...]],
    comp_rooms: set[int],
    comp_coords: Mapping[int, Coord3D],
    placed_coords: Mapping[int, Coord3D],
) -> list[tuple[int, Coord3D, int, Coord3D, tuple[int, int, int]]]:
    """Return active links (anchor_u, cu, target_v, cv, disp_u_to_v) to already-placed rooms."""
    active: list[tuple[int, Coord3D, int, Coord3D, tuple[int, int, int]]] = []
    for raw_link in links:
        if len(raw_link) not in (3, 4):
            continue
        src_v, dst_v, raw_dir = int(raw_link[0]), int(raw_link[1]), int(raw_link[2])
        if len(raw_link) == 4 and raw_link[3] is not None:
            raw_d = raw_link[3]
            disp = (int(raw_d[0]), int(raw_d[1]), int(raw_d[2]))
        else:
            try:
                disp = direction_to_displacement(raw_dir)
            except ValueError:
                continue
        if src_v in placed_coords and (dst_v in comp_coords or dst_v in comp_rooms):
            if dst_v in comp_coords:
                active.append((src_v, placed_coords[src_v], dst_v, comp_coords[dst_v], disp))
        elif dst_v in placed_coords and (src_v in comp_coords or src_v in comp_rooms):
            if src_v in comp_coords:
                rev_disp = (-disp[0], -disp[1], -disp[2])
                active.append(
                    (dst_v, placed_coords[dst_v], src_v, comp_coords[src_v], rev_disp)
                )
    return active


def _coord_axis(pt: Coord3D, ax: int) -> int:
    """Return coordinate component for axis index 0 (x), 1 (y), or 2 (z)."""
    return pt.x if ax == 0 else (pt.y if ax == 1 else pt.z)


def _collect_active_axis_constraints(
    axis_constraints: Sequence[AxisConstraint],
    comp_coords: Mapping[int, Coord3D],
    placed_coords: Mapping[int, Coord3D],
) -> list[tuple[int, int | None, int | None]]:
    """Convert cross-component AxisConstraints into (axis, lo, hi) offset bounds on the component."""
    bounds: list[tuple[int, int | None, int | None]] = []
    for c in axis_constraints:
        ax = c.axis
        md = 0 if c.operator == "eq" else max(1, c.min_distance)
        if c.src in comp_coords and c.dst in placed_coords:
            v = _coord_axis(comp_coords[c.src], ax)
            u_w = _coord_axis(placed_coords[c.dst], ax)
            if c.operator == "eq":
                bounds.append((ax, u_w - v, u_w - v))
            elif c.operator == "gt":
                bounds.append((ax, u_w - v + md, None))
            elif c.operator == "lt":
                bounds.append((ax, None, u_w - v - md))
        elif c.dst in comp_coords and c.src in placed_coords:
            u_w = _coord_axis(placed_coords[c.src], ax)
            v = _coord_axis(comp_coords[c.dst], ax)
            if c.operator == "eq":
                bounds.append((ax, u_w - v, u_w - v))
            elif c.operator == "gt":
                bounds.append((ax, None, u_w - v - md))
            elif c.operator == "lt":
                bounds.append((ax, u_w - v + md, None))
    return bounds


def _score_axis_bounds(
    offset: tuple[int, int, int],
    active_axis: Sequence[tuple[int, int | None, int | None]],
) -> tuple[int, int]:
    """Return (violation_count, total_violation_distance) for offset against axis bounds."""
    viol = 0
    dist = 0
    for ax, lo, hi in active_axis:
        val = offset[ax]
        d = 0
        if lo is not None and val < lo:
            d += lo - val
        if hi is not None and val > hi:
            d += val - hi
        if d > 0:
            viol += 1
            dist += d
    return viol, dist


def _compute_component_surface_xy(
    comp_coords: Mapping[int, Coord3D],
    extents: Mapping[int, tuple[int, int]],
    default_ext: tuple[int, int],
    surface_rooms: frozenset[int],
) -> set[tuple[int, int]]:
    """Build 2D XY occupied cells for ground-surface rooms in a component."""
    if not surface_rooms:
        return set()
    cells: set[tuple[int, int]] = set()
    for u, pt in comp_coords.items():
        if u not in surface_rooms:
            continue
        lo, hi = extents.get(u, default_ext)
        for cx in range(pt.x - lo, pt.x + hi + 1):
            for cy in range(pt.y - lo, pt.y + hi + 1):
                cells.add((cx, cy))
    return cells


def _select_axis_constrained_offset(
    active_axis: Sequence[tuple[int, int | None, int | None]],
    c_local_cells: set[tuple[int, int, int]],
    occupied_cells: set[tuple[int, int, int]],
    default_ox: int,
    step_u: int,
    *,
    c_local_surface_xy: set[tuple[int, int]] | None = None,
    occupied_surface_xy: set[tuple[int, int]] | None = None,
) -> Coord3D:
    """Select collision-free offset minimizing violations of cross-component axis constraints."""
    defaults = (default_ox, 0, 0)
    targets: list[int] = []
    for ax in (0, 1, 2):
        los = [lo for a, lo, _ in active_axis if a == ax and lo is not None]
        his = [hi for a, _, hi in active_axis if a == ax and hi is not None]
        eff_lo = max(los) if los else None
        eff_hi = min(his) if his else None
        t = defaults[ax]
        if eff_lo is not None and eff_hi is not None:
            if eff_lo <= eff_hi:
                t = min(max(t, eff_lo), eff_hi) if ax == 0 else eff_lo
            else:
                t = (eff_lo + eff_hi) // 2
        elif eff_lo is not None:
            t = max(t, eff_lo)
        elif eff_hi is not None:
            t = min(t, eff_hi)
        targets.append(t)

    tx, ty, tz = targets
    deltas_xy = sorted({*range(-12, 13), *range(-24 * step_u, 24 * step_u + 1, step_u)})
    z_offsets = sorted({0, -1, 1, -2, 2, -3, 3, -4, 4})

    local_cells_list = list(c_local_cells)
    local_surf_list = list(c_local_surface_xy) if c_local_surface_xy else []
    occ_surf = occupied_surface_xy if occupied_surface_xy is not None else set()
    candidates: list[tuple[int, int, int, int, int, int, int]] = []
    seen_pts: set[tuple[int, int, int]] = set()
    for ox, oy, oz in ((tx, ty, tz), (default_ox, 0, 0)):
        if (ox, oy, oz) in seen_pts:
            continue
        seen_pts.add((ox, oy, oz))
        v_cnt, v_dist = _score_axis_bounds((ox, oy, oz), active_axis)
        candidates.append((v_cnt, abs(oz - tz), v_dist, abs(ox - tx) + abs(oy - ty), ox, oy, oz))

    for dz in z_offsets:
        oz = tz + dz
        for dx in deltas_xy:
            ox = tx + dx
            for dy in deltas_xy:
                oy = ty + dy
                if (ox, oy, oz) in seen_pts:
                    continue
                seen_pts.add((ox, oy, oz))
                v_cnt, v_dist = _score_axis_bounds((ox, oy, oz), active_axis)
                candidates.append((v_cnt, abs(dz), v_dist, abs(dx) + abs(dy), ox, oy, oz))

    candidates.sort()
    first_3d_free: Coord3D | None = None
    for _vc, _dz, _vd, _l1, ox, oy, oz in candidates:
        if not any(
            (cx + ox, cy + oy, cz + oz) in occupied_cells
            for cx, cy, cz in local_cells_list
        ):
            if not local_surf_list or not occ_surf:
                return Coord3D(ox, oy, oz)
            if first_3d_free is None:
                first_3d_free = Coord3D(ox, oy, oz)
            if not any((sx + ox, sy + oy) in occ_surf for sx, sy in local_surf_list):
                return Coord3D(ox, oy, oz)
    return first_3d_free if first_3d_free is not None else Coord3D(default_ox, 0, 0)


def _select_anchored_offset(
    active_links: Sequence[tuple[int, Coord3D, int, Coord3D, tuple[int, int, int]]],
    c_local_cells: set[tuple[int, int, int]],
    occupied_cells: set[tuple[int, int, int]],
    extents: Mapping[int, tuple[int, int]],
    default_ext: tuple[int, int],
    step_u: int,
    *,
    active_axis: Sequence[tuple[int, int | None, int | None]] = (),
    c_local_surface_xy: set[tuple[int, int]] | None = None,
    occupied_surface_xy: set[tuple[int, int]] | None = None,
) -> Coord3D | None:
    """Find collision-free offset near cross-component link targets, or None if blocked."""
    link_specs: list[
        tuple[int, int, int, int, int, int, int, int, int, int, int, int]
    ] = []
    target_offsets: list[tuple[int, int, int]] = []
    for u, cu, v, cv, disp in active_links:
        _u_lo, u_hi = extents.get(u, default_ext)
        v_lo, _v_hi = extents.get(v, default_ext)
        step_xy = u_hi + v_lo + 1
        tv_x = cu.x + disp[0] * step_xy
        tv_y = cu.y + disp[1] * step_xy
        tv_z = cu.z + disp[2]
        link_specs.append(
            (
                cu.x,
                cu.y,
                cu.z,
                cv.x,
                cv.y,
                cv.z,
                tv_x,
                tv_y,
                tv_z,
                disp[0],
                disp[1],
                disp[2],
            )
        )
        target_offsets.append((tv_x - cv.x, tv_y - cv.y, tv_z - cv.z))

    base_ox, base_oy, base_oz = target_offsets[0]
    scored_candidates: list[tuple[int, int, int, int, int, int, int]] = []
    search_span = 24 * step_u
    for dz in range(-4, 5):
        oz = base_oz + dz
        abs_dz = abs(dz)
        for dx in range(-search_span, search_span + 1, step_u):
            ox = base_ox + dx
            for dy in range(-search_span, search_span + 1, step_u):
                oy = base_oy + dy
                hv = 0
                l1 = 0
                for cux, cuy, cuz, cvx, cvy, cvz, tvx, tvy, tvz, dx_u, dy_u, dz_u in link_specs:
                    svx = cvx + ox
                    svy = cvy + oy
                    svz = cvz + oz
                    if (svx - cux) * dx_u + (svy - cuy) * dy_u + (svz - cuz) * dz_u <= 0:
                        hv += 1
                    l1 += abs(svx - tvx) + abs(svy - tvy) + abs(svz - tvz)
                ac_viol, ac_dist = (
                    _score_axis_bounds((ox, oy, oz), active_axis) if active_axis else (0, 0)
                )
                scored_candidates.append((ac_viol, abs_dz, hv, ac_dist + l1, ox, oy, oz))

    scored_candidates.sort()
    local_cells_list = list(c_local_cells)
    local_surf_list = list(c_local_surface_xy) if c_local_surface_xy else []
    occ_surf = occupied_surface_xy if occupied_surface_xy is not None else set()
    first_3d_free: Coord3D | None = None
    for _acv, _abs_dz, _hv, _l1, ox, oy, oz in scored_candidates:
        if not any(
            (cx + ox, cy + oy, cz + oz) in occupied_cells
            for cx, cy, cz in local_cells_list
        ):
            if not local_surf_list or not occ_surf:
                return Coord3D(ox, oy, oz)
            if first_3d_free is None:
                first_3d_free = Coord3D(ox, oy, oz)
            if not any((sx + ox, sy + oy) in occ_surf for sx, sy in local_surf_list):
                return Coord3D(ox, oy, oz)
    return first_3d_free


def pack_world_root_components(
    node: SolveTreeNode,
    child_solutions: Mapping[str, NodeSolution],
    options: LayoutOptions | None = None,
    coord_unit: int = 1,
    room_extents: Mapping[int, tuple[int, int]] | None = None,
    graph: LayoutGraph | None = None,
) -> NodeSolution:
    """Pack disconnected 0-cut component child solutions via severed-link anchoring and X-shelf packing.

    For root container nodes encapsulating disjoint topological components, places the
    primary component at origin (0, 0, 0). Subsequent components linked by cross-component
    severed edges are anchored locally near their placed counterpart without overlapping
    occupied rooms or non-cut internal corridors, while remaining unlinked or blocked
    components fall back to sequential X-axis packing separated by component padding.

    Args:
        node: SolveTreeNode representing the world root container.
        child_solutions: Mapping of child component node IDs to solved NodeSolutions.
        options: Optional layout configuration parameters containing component padding.
        coord_unit: Coordinate subdivision resolution per room unit (>= 1).
        room_extents: Optional mapping of room vnum to (lo, hi) footprint half-extents.
        graph: Optional simplified LayoutGraph used to inspect non-cut internal corridors
            and resolve terrain footprint extents when anchoring components.

    Returns:
        NodeSolution containing normalized child offsets, aggregated descendant coordinates,
        and optimal solver status.
    """
    if not node.children:
        return normalize_empty_cluster(node)

    raw_padding = options.component_padding if options is not None else 2
    step_u = max(1, int(coord_unit))
    if room_extents is not None:
        extents: dict[int, tuple[int, int]] = dict(room_extents)
    elif graph is not None and graph.rooms:
        from romutil.layout.milp.inventory import _collect_extended_footprints

        ext_unit, room_scales, computed_extents = _collect_extended_footprints(
            graph, options
        )
        if step_u > ext_unit:
            extents = {v: scale_to_extent(s, step_u) for v, s in room_scales.items()}
        else:
            step_u = max(1, int(ext_unit))
            extents = computed_extents
    else:
        extents = {}
    default_ext = scale_to_extent(1, step_u)
    padding = raw_padding * step_u

    raw_links = node.metadata.get("cross_component_severed_edges", ())
    links: tuple[tuple[Any, ...], ...] = (
        tuple(raw_links) if isinstance(raw_links, (list, tuple)) else ()
    )
    raw_axis = node.metadata.get("cross_component_axis_constraints", ())
    axis_constraints: tuple[AxisConstraint, ...] = tuple(
        c for c in raw_axis if isinstance(c, AxisConstraint)
    )
    use_anchored = (graph is not None and bool(links)) or bool(axis_constraints)
    use_surface_sep = (
        use_anchored
        and graph is not None
        and (options is None or bool(getattr(options, "surface_separation", True)))
    )
    surface_rooms: frozenset[int] = frozenset()
    if use_surface_sep and graph is not None:
        from romutil.layout.milp.inventory import _collect_surface_rooms

        surface_rooms = _collect_surface_rooms(graph)

    child_offsets: dict[str, Coord3D] = {}
    all_room_coords: dict[Any, Coord3D] = {}
    placed_coords: dict[int, Coord3D] = {}
    occupied_cells: set[tuple[int, int, int]] = set()
    occupied_surface_xy: set[tuple[int, int]] = set()
    sub_boxes_map: dict[str, tuple[BoundingBox3D, ...]] = {}

    n_children = len(node.children)
    c_sols = [child_solutions.get(child.node_id) for child in node.children]
    spans = [_get_solution_x_span(c_sol, room_extents=extents) for c_sol in c_sols]
    comp_coords_list = [_extract_component_room_coords(c_sol) for c_sol in c_sols]
    comp_rooms_list = [
        _collect_node_rooms(child) | set(comp_coords_list[i].keys())
        for i, child in enumerate(node.children)
    ]

    current_max_x = 0

    def _commit_child(
        idx: int,
        offset: Coord3D,
        local_cells: set[tuple[int, int, int]] | None,
        local_surface_xy: set[tuple[int, int]] | None = None,
    ) -> None:
        nonlocal current_max_x
        cid = node.children[idx].node_id
        c_sol = c_sols[idx]
        _c_min_x, c_max_x = spans[idx]
        child_offsets[cid] = offset
        current_max_x = c_max_x if idx == 0 else max(current_max_x, offset.x + c_max_x)

        if c_sol is not None:
            if c_sol.sub_boxes:
                sub_boxes_map[cid] = tuple(c_sol.sub_boxes)
            for u, pt in c_sol.local_coordinates.items():
                all_room_coords[u] = Coord3D(
                    pt.x + offset.x, pt.y + offset.y, pt.z + offset.z
                )
            if "all_room_coordinates" in c_sol.metadata:
                for u, pt in c_sol.metadata["all_room_coordinates"].items():
                    all_room_coords[u] = Coord3D(
                        pt.x + offset.x, pt.y + offset.y, pt.z + offset.z
                    )

        if use_anchored:
            for u, pt in comp_coords_list[idx].items():
                placed_coords[u] = Coord3D(
                    pt.x + offset.x, pt.y + offset.y, pt.z + offset.z
                )
            cells = (
                local_cells
                if local_cells is not None
                else _compute_component_cells(
                    comp_coords_list[idx], extents, default_ext, graph
                )
            )
            for cx, cy, cz in cells:
                occupied_cells.add((cx + offset.x, cy + offset.y, cz + offset.z))
            if surface_rooms:
                surf_cells = (
                    local_surface_xy
                    if local_surface_xy is not None
                    else _compute_component_surface_xy(
                        comp_coords_list[idx], extents, default_ext, surface_rooms
                    )
                )
                for sx, sy in surf_cells:
                    occupied_surface_xy.add((sx + offset.x, sy + offset.y))

    _commit_child(0, Coord3D(0, 0, 0), None)

    remaining = list(range(1, n_children))
    while remaining:
        chosen_idx: int | None = None
        chosen_offset = Coord3D(0, 0, 0)
        chosen_cells: set[tuple[int, int, int]] | None = None
        chosen_surface_xy: set[tuple[int, int]] | None = None

        if use_anchored:
            for idx in remaining:
                active_links = (
                    _collect_active_component_links(
                        links,
                        comp_rooms_list[idx],
                        comp_coords_list[idx],
                        placed_coords,
                    )
                    if graph is not None and links
                    else []
                )
                if active_links:
                    chosen_idx = idx
                    chosen_cells = _compute_component_cells(
                        comp_coords_list[idx], extents, default_ext, graph
                    )
                    chosen_surface_xy = (
                        _compute_component_surface_xy(
                            comp_coords_list[idx], extents, default_ext, surface_rooms
                        )
                        if surface_rooms
                        else None
                    )
                    active_axis = _collect_active_axis_constraints(
                        axis_constraints,
                        comp_coords_list[idx],
                        placed_coords,
                    )
                    anchored_offset = _select_anchored_offset(
                        active_links,
                        chosen_cells,
                        occupied_cells,
                        extents,
                        default_ext,
                        step_u,
                        active_axis=active_axis,
                        c_local_surface_xy=chosen_surface_xy,
                        occupied_surface_xy=occupied_surface_xy,
                    )
                    if anchored_offset is not None:
                        chosen_offset = anchored_offset
                    else:
                        c_min_x, _ = spans[idx]
                        chosen_offset = Coord3D(current_max_x + padding - c_min_x, 0, 0)
                    break

            if chosen_idx is None and axis_constraints:
                for idx in remaining:
                    active_axis = _collect_active_axis_constraints(
                        axis_constraints,
                        comp_coords_list[idx],
                        placed_coords,
                    )
                    if active_axis:
                        chosen_idx = idx
                        chosen_cells = _compute_component_cells(
                            comp_coords_list[idx], extents, default_ext, graph
                        )
                        chosen_surface_xy = (
                            _compute_component_surface_xy(
                                comp_coords_list[idx], extents, default_ext, surface_rooms
                            )
                            if surface_rooms
                            else None
                        )
                        c_min_x, _ = spans[idx]
                        default_ox = current_max_x + padding - c_min_x
                        chosen_offset = _select_axis_constrained_offset(
                            active_axis,
                            chosen_cells,
                            occupied_cells,
                            default_ox=default_ox,
                            step_u=step_u,
                            c_local_surface_xy=chosen_surface_xy,
                            occupied_surface_xy=occupied_surface_xy,
                        )
                        break

        if chosen_idx is None:
            chosen_idx = remaining[0]
            c_min_x, _ = spans[chosen_idx]
            chosen_offset = Coord3D(current_max_x + padding - c_min_x, 0, 0)

        remaining.remove(chosen_idx)
        _commit_child(chosen_idx, chosen_offset, chosen_cells, chosen_surface_xy)

    metadata: dict[str, Any] = {
        "child_offsets": child_offsets,
        "status": SolverStatus.OPTIMAL,
        "child_sub_boxes": sub_boxes_map,
        "all_room_coordinates": all_room_coords,
        "port_coordinates": {},
    }

    return NodeSolution(
        node_id=node.node_id,
        local_coordinates={},
        port_coordinates={},
        sub_boxes=(),
        metadata=metadata,
    )


__all__ = [
    "normalize_cluster_solution",
    "normalize_empty_cluster",
    "normalize_single_room_cluster",
    "pack_world_root_components",
]
