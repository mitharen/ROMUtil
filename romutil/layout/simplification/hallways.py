"""Degree-2 collinear hallway compaction and coordinate expansion."""

from __future__ import annotations

import collections
from dataclasses import replace
from typing import Mapping

import networkx as nx

from romutil.layout.ir import (
    CorridorSegment,
    LayoutEdge,
    LayoutGraph,
    SimplifiedGraph,
    direction_to_displacement,
    get_edge_displacement,
)
from romutil.models import Direction, compute_room_footprints, is_surface_terrain
from romutil.types import Coord3D, LayoutOptions


def _distribute_axis_positions(
    step_lengths: tuple[int, ...],
    delta: int,
) -> list[int]:
    """Return strictly monotonic cumulative offsets along an axis summing to delta."""
    n_steps = len(step_lengths)
    total_min = sum(step_lengths)
    if total_min <= 0:
        return [round(i * delta / n_steps) for i in range(1, n_steps)]
    sign = 1 if delta >= 0 else -1
    abs_delta = abs(delta)
    if abs_delta >= total_min:
        slack = abs_delta - total_min
        base_extra, rem = divmod(slack, n_steps)
        cum = 0
        positions: list[int] = []
        for idx in range(n_steps - 1):
            step = step_lengths[idx] + base_extra + (1 if idx < rem else 0)
            cum += step
            positions.append(sign * cum)
        return positions
    cum = 0
    positions = []
    for idx in range(n_steps - 1):
        cum += step_lengths[idx]
        positions.append(round(cum * delta / total_min))
    return positions


def expand_corridor_coordinates(
    corridor: CorridorSegment,
    start_coord: Coord3D,
    end_coord: Coord3D,
) -> Mapping[int, Coord3D]:
    """Calculate interpolated 3D integer coordinates for intermediate corridor rooms.

    Args:
        corridor: CorridorSegment containing intermediate room vnums.
        start_coord: Solved 3D coordinate of corridor.start_vnum.
        end_coord: Solved 3D coordinate of corridor.end_vnum.

    Returns:
        Mapping from intermediate room vnum to interpolated Coord3D.
    """
    if not corridor.intermediate_vnums:
        return {}

    dx = end_coord.x - start_coord.x
    dy = end_coord.y - start_coord.y
    dz = end_coord.z - start_coord.z

    n_intermediate = len(corridor.intermediate_vnums)
    step_lengths = corridor.step_lengths
    if len(step_lengths) == n_intermediate + 1 and sum(step_lengths) > 0:
        total_min = sum(step_lengths)
        xs = (
            _distribute_axis_positions(step_lengths, dx)
            if abs(dx) >= abs(dy) and abs(dx) >= abs(dz) and abs(dx) >= total_min
            else [
                round(sum(step_lengths[:i]) * dx / total_min)
                for i in range(1, n_intermediate + 1)
            ]
        )
        ys = (
            _distribute_axis_positions(step_lengths, dy)
            if abs(dy) > abs(dx) and abs(dy) >= abs(dz) and abs(dy) >= total_min
            else [
                round(sum(step_lengths[:i]) * dy / total_min)
                for i in range(1, n_intermediate + 1)
            ]
        )
        zs = (
            _distribute_axis_positions(step_lengths, dz)
            if abs(dz) > abs(dx) and abs(dz) > abs(dy) and abs(dz) >= total_min
            else [
                round(sum(step_lengths[:i]) * dz / total_min)
                for i in range(1, n_intermediate + 1)
            ]
        )
        return {
            vnum: Coord3D(
                x=int(start_coord.x + xs[idx]),
                y=int(start_coord.y + ys[idx]),
                z=int(start_coord.z + zs[idx]),
            )
            for idx, vnum in enumerate(corridor.intermediate_vnums)
        }

    total_steps = n_intermediate + 1
    expanded: dict[int, Coord3D] = {}
    for i, vnum in enumerate(corridor.intermediate_vnums, start=1):
        x = start_coord.x + round(i * dx / total_steps)
        y = start_coord.y + round(i * dy / total_steps)
        z = start_coord.z + round(i * dz / total_steps)
        expanded[vnum] = Coord3D(x=int(x), y=int(y), z=int(z))

    return expanded


def uncompact_forced_crossing_corridors(
    original_graph: LayoutGraph,
    simplified: SimplifiedGraph,
) -> SimplifiedGraph:
    """Restore compacted planar corridors forced to cross orthogonal rows or columns."""
    if not simplified.corridors:
        return simplified

    rooms = simplified.graph.rooms
    g_z = nx.Graph()
    g_z.add_nodes_from(rooms)
    g_row = nx.Graph()
    g_col = nx.Graph()

    dg_x = nx.DiGraph()
    dg_x.add_nodes_from(rooms)
    dg_y = nx.DiGraph()
    dg_y.add_nodes_from(rooms)

    strict_x_edges: list[tuple[int, int]] = []
    strict_y_edges: list[tuple[int, int]] = []

    h_compacted: list[tuple[int, int, LayoutEdge]] = []
    v_compacted: list[tuple[int, int, LayoutEdge]] = []
    seen_h: set[tuple[int, int]] = set()
    seen_v: set[tuple[int, int]] = set()

    for edge in simplified.graph.edges:
        if edge.cut or edge.src == edge.dst:
            continue
        if edge.src not in rooms or edge.dst not in rooms:
            continue
        try:
            dx, dy, dz = get_edge_displacement(edge)
        except ValueError:
            continue
        if dz != 0:
            continue

        g_z.add_edge(edge.src, edge.dst)

        if dx > 0:
            dg_x.add_edge(edge.src, edge.dst)
            strict_x_edges.append((edge.src, edge.dst))
        elif dx < 0:
            dg_x.add_edge(edge.dst, edge.src)
            strict_x_edges.append((edge.dst, edge.src))
        elif dy != 0:
            dg_x.add_edge(edge.src, edge.dst)
            dg_x.add_edge(edge.dst, edge.src)

        if dy > 0:
            dg_y.add_edge(edge.src, edge.dst)
            strict_y_edges.append((edge.src, edge.dst))
        elif dy < 0:
            dg_y.add_edge(edge.dst, edge.src)
            strict_y_edges.append((edge.dst, edge.src))
        elif dx != 0:
            dg_y.add_edge(edge.src, edge.dst)
            dg_y.add_edge(edge.dst, edge.src)

        is_compacted = bool(edge.metadata.get("is_compacted"))
        pair = (min(edge.src, edge.dst), max(edge.src, edge.dst))
        if dy == 0 and dx != 0:
            g_row.add_edge(edge.src, edge.dst)
            if is_compacted and pair not in seen_h:
                seen_h.add(pair)
                u_min_x = edge.src if dx > 0 else edge.dst
                v_max_x = edge.dst if dx > 0 else edge.src
                h_compacted.append((u_min_x, v_max_x, edge))
        elif dx == 0 and dy != 0:
            g_col.add_edge(edge.src, edge.dst)
            if is_compacted and pair not in seen_v:
                seen_v.add(pair)
                u_min_y = edge.src if dy > 0 else edge.dst
                v_max_y = edge.dst if dy > 0 else edge.src
                v_compacted.append((u_min_y, v_max_y, edge))

    if not h_compacted and not v_compacted:
        return simplified

    cond_x = nx.condensation(dg_x)
    map_x: dict[int, int] = cond_x.graph["mapping"]
    cond_y = nx.condensation(dg_y)
    map_y: dict[int, int] = cond_y.graph["mapping"]

    # Residual-warp guard: do not uncompact while strict-axis cycles remain.
    if any(map_x[u] == map_x[v] for u, v in strict_x_edges):
        return simplified
    if any(map_y[u] == map_y[v] for u, v in strict_y_edges):
        return simplified

    desc_x: dict[int, set[int]] = {s: set(nx.descendants(cond_x, s)) for s in cond_x.nodes()}
    anc_x: dict[int, set[int]] = {s: set(nx.ancestors(cond_x, s)) for s in cond_x.nodes()}
    desc_y: dict[int, set[int]] = {s: set(nx.descendants(cond_y, s)) for s in cond_y.nodes()}
    anc_y: dict[int, set[int]] = {s: set(nx.ancestors(cond_y, s)) for s in cond_y.nodes()}

    def le_x(a: int, b: int) -> bool:
        sa, sb = map_x[a], map_x[b]
        return sa == sb or sb in desc_x[sa]

    def le_y(a: int, b: int) -> bool:
        sa, sb = map_y[a], map_y[b]
        return sa == sb or sb in desc_y[sa]

    z_comp_of: dict[int, int] = {}
    for z_idx, z_comp in enumerate(nx.connected_components(g_z)):
        for node in z_comp:
            z_comp_of[node] = z_idx

    rows_by_z: dict[int, list[tuple[set[int], list[tuple[int, int, LayoutEdge]]]]] = (
        collections.defaultdict(list)
    )
    for r_comp in nx.connected_components(g_row):
        if len(r_comp) < 2:
            continue
        r_nodes = set(r_comp)
        r_compacted = [item for item in h_compacted if item[0] in r_nodes and item[1] in r_nodes]
        r_rep = next(iter(r_nodes))
        rows_by_z[z_comp_of[r_rep]].append((r_nodes, r_compacted))

    cols_by_z: dict[int, list[tuple[set[int], list[tuple[int, int, LayoutEdge]]]]] = (
        collections.defaultdict(list)
    )
    for c_comp in nx.connected_components(g_col):
        if len(c_comp) < 2:
            continue
        c_nodes = set(c_comp)
        c_compacted = [item for item in v_compacted if item[0] in c_nodes and item[1] in c_nodes]
        c_rep = next(iter(c_nodes))
        cols_by_z[z_comp_of[c_rep]].append((c_nodes, c_compacted))

    to_uncompact: set[tuple[int, int]] = set()
    for z_idx, rows in rows_by_z.items():
        cols = cols_by_z.get(z_idx)
        if not cols:
            continue
        for r_nodes, r_compacted in rows:
            r_rep = next(iter(r_nodes))
            r_y_scc = map_y[r_rep]
            r_xs = {map_x[n] for n in r_nodes}
            r_y_anc = anc_y[r_y_scc]
            r_y_desc = desc_y[r_y_scc]
            for c_nodes, c_compacted in cols:
                if not r_compacted and not c_compacted:
                    continue
                if r_nodes & c_nodes:
                    continue
                c_rep = next(iter(c_nodes))
                c_x_scc = map_x[c_rep]
                c_ys = {map_y[n] for n in c_nodes}
                if (
                    bool(r_xs & anc_x[c_x_scc])
                    and bool(r_xs & desc_x[c_x_scc])
                    and bool(c_ys & r_y_anc)
                    and bool(c_ys & r_y_desc)
                ):
                    for u, v, e in r_compacted:
                        if not le_x(v, c_rep) and not le_x(c_rep, u):
                            to_uncompact.add((min(e.src, e.dst), max(e.src, e.dst)))
                    for u, v, e in c_compacted:
                        if not le_y(v, r_rep) and not le_y(r_rep, u):
                            to_uncompact.add((min(e.src, e.dst), max(e.src, e.dst)))

    if not to_uncompact:
        return simplified

    selected_corridors: list[CorridorSegment] = []
    remaining_corridors: list[CorridorSegment] = []
    for corr in simplified.corridors:
        corr_pair = (min(corr.start_vnum, corr.end_vnum), max(corr.start_vnum, corr.end_vnum))
        if corr_pair in to_uncompact:
            selected_corridors.append(corr)
        else:
            remaining_corridors.append(corr)

    if not selected_corridors:
        return simplified

    selected_pairs = {
        (min(c.start_vnum, c.end_vnum), max(c.start_vnum, c.end_vnum))
        for c in selected_corridors
    }
    restored_inter = {
        v for c in selected_corridors for v in c.intermediate_vnums
    }

    restored_rooms = dict(rooms)
    for v in restored_inter:
        if v in original_graph.rooms:
            restored_rooms[v] = original_graph.rooms[v]

    severed_keys = {
        (s.src, s.dst, int(s.direction)) for s in simplified.severed_chords
    }
    kept_edges = [
        e
        for e in simplified.graph.edges
        if not (
            bool(e.metadata.get("is_compacted"))
            and (min(e.src, e.dst), max(e.src, e.dst)) in selected_pairs
        )
    ]
    restored_edges = [
        orig_e
        for orig_e in original_graph.edges
        if (orig_e.src in restored_inter or orig_e.dst in restored_inter)
        and (orig_e.src, orig_e.dst, int(orig_e.direction)) not in severed_keys
    ]

    remaining_corridors.sort(key=lambda c: (c.start_vnum, c.end_vnum))
    updated_graph = LayoutGraph(
        rooms=restored_rooms,
        edges=tuple(kept_edges + restored_edges),
        coord_unit=simplified.graph.coord_unit,
        virtual_rooms=simplified.graph.virtual_rooms,
        axis_constraints=simplified.graph.axis_constraints,
    )
    return SimplifiedGraph(
        graph=updated_graph,
        corridors=tuple(remaining_corridors),
        severed_chords=simplified.severed_chords,
    )


def uncompact_severed_corridors(
    original_graph: LayoutGraph,
    simplified: SimplifiedGraph,
) -> SimplifiedGraph:
    """Restore intermediate rooms for compacted corridors severed without a warp ramp."""
    if not simplified.corridors or not simplified.severed_chords:
        return simplified

    active_corridors: set[CorridorSegment] = set()
    active_compacted_pairs: set[tuple[int, int]] = set()
    pairs_with_corridor_meta: set[tuple[int, int]] = set()
    for e in simplified.graph.edges:
        if e.cut:
            continue
        corr_meta = e.metadata.get("corridor")
        pair = (min(e.src, e.dst), max(e.src, e.dst))
        if isinstance(corr_meta, CorridorSegment):
            active_corridors.add(corr_meta)
            pairs_with_corridor_meta.add(pair)
        elif bool(e.metadata.get("is_compacted")):
            active_compacted_pairs.add(pair)

    severed_nonramp_corridors: set[CorridorSegment] = set()
    severed_nonramp_pairs: set[tuple[int, int]] = set()
    for e in simplified.severed_chords:
        if e.metadata.get("warp_ramp_axes"):
            continue
        corr_meta = e.metadata.get("corridor")
        pair = (min(e.src, e.dst), max(e.src, e.dst))
        if isinstance(corr_meta, CorridorSegment):
            severed_nonramp_corridors.add(corr_meta)
            pairs_with_corridor_meta.add(pair)
        elif bool(e.metadata.get("is_compacted")):
            severed_nonramp_pairs.add(pair)

    selected_corridors: list[CorridorSegment] = []
    selected_corridor_set: set[CorridorSegment] = set()
    selected_fallback_pairs: set[tuple[int, int]] = set()
    remaining_corridors: list[CorridorSegment] = []
    for corr in simplified.corridors:
        pair = (min(corr.start_vnum, corr.end_vnum), max(corr.start_vnum, corr.end_vnum))
        if corr in severed_nonramp_corridors and corr not in active_corridors:
            selected_corridors.append(corr)
            selected_corridor_set.add(corr)
        elif (
            pair not in pairs_with_corridor_meta
            and pair in severed_nonramp_pairs
            and pair not in active_compacted_pairs
        ):
            selected_corridors.append(corr)
            selected_corridor_set.add(corr)
            selected_fallback_pairs.add(pair)
        else:
            remaining_corridors.append(corr)

    if not selected_corridors:
        return simplified

    remaining_corridors.sort(key=lambda c: (c.start_vnum, c.end_vnum))

    restored_rooms = dict(simplified.graph.rooms)
    for corr in selected_corridors:
        for v in corr.intermediate_vnums:
            if v in original_graph.rooms:
                restored_rooms[v] = original_graph.rooms[v]

    def _matches_selected_corridor(e: LayoutEdge) -> bool:
        corr_meta = e.metadata.get("corridor")
        if isinstance(corr_meta, CorridorSegment):
            return corr_meta in selected_corridor_set
        return (
            bool(e.metadata.get("is_compacted"))
            and (min(e.src, e.dst), max(e.src, e.dst)) in selected_fallback_pairs
        )

    kept_edges: list[LayoutEdge] = [
        e for e in simplified.graph.edges if not _matches_selected_corridor(e)
    ]

    updated_severed_chords: list[LayoutEdge] = [
        e
        for e in simplified.severed_chords
        if not (not e.metadata.get("warp_ramp_axes") and _matches_selected_corridor(e))
    ]
    severed_keys: set[tuple[int, int, int]] = {
        (s.src, s.dst, int(s.direction)) for s in updated_severed_chords
    }
    restored_active_edges: list[LayoutEdge] = []
    restored_edge_keys: set[tuple[int, int, int]] = {
        (e.src, e.dst, int(e.direction)) for e in kept_edges
    }

    occupied_rays: set[tuple[int, tuple[int, int, int]]] = set()
    for e in kept_edges:
        if e.cut or e.src == e.dst:
            continue
        try:
            disp = get_edge_displacement(e)
        except ValueError:
            continue
        if disp != (0, 0, 0):
            occupied_rays.add((e.src, disp))
            occupied_rays.add((e.dst, (-disp[0], -disp[1], -disp[2])))

    for corr in selected_corridors:
        if not corr.intermediate_vnums:
            continue
        inv_dir = int(Direction(corr.direction).invert())
        inter_set = set(corr.intermediate_vnums)
        corr_disp = direction_to_displacement(corr.direction)
        inv_disp = (-corr_disp[0], -corr_disp[1], -corr_disp[2])
        start_blocked = (corr.start_vnum, corr_disp) in occupied_rays
        end_blocked = (corr.end_vnum, inv_disp) in occupied_rays
        if start_blocked and not end_blocked:
            cut_u, cut_v = corr.start_vnum, corr.intermediate_vnums[0]
            occupied_rays.add((corr.end_vnum, inv_disp))
        else:
            cut_u, cut_v = corr.intermediate_vnums[-1], corr.end_vnum
            occupied_rays.add((corr.start_vnum, corr_disp))
        for oe in original_graph.edges:
            if oe.src not in inter_set and oe.dst not in inter_set:
                continue
            key = (oe.src, oe.dst, int(oe.direction))
            if (
                oe.src == cut_u
                and oe.dst == cut_v
                and int(oe.direction) == int(corr.direction)
            ) or (
                oe.src == cut_v
                and oe.dst == cut_u
                and int(oe.direction) == inv_dir
            ):
                if key not in severed_keys:
                    updated_severed_chords.append(replace(oe, cut=True))
                    severed_keys.add(key)
            elif key not in severed_keys and key not in restored_edge_keys:
                restored_active_edges.append(oe)
                restored_edge_keys.add(key)

    updated_graph = LayoutGraph(
        rooms=restored_rooms,
        edges=tuple(kept_edges + restored_active_edges),
        coord_unit=simplified.graph.coord_unit,
        virtual_rooms=simplified.graph.virtual_rooms,
        axis_constraints=simplified.graph.axis_constraints,
    )
    return SimplifiedGraph(
        graph=updated_graph,
        corridors=tuple(remaining_corridors),
        severed_chords=tuple(updated_severed_chords),
    )


class HallwayCompactor:
    """Graph simplifier collapsing degree-2 collinear hallways into macro-edges."""

    def simplify(
        self,
        graph: LayoutGraph,
        options: LayoutOptions | None = None,
    ) -> SimplifiedGraph:
        """Simplify a LayoutGraph by compacting maximal collinear degree-2 chains."""
        if not graph.rooms:
            return SimplifiedGraph(graph=graph)

        edge_map: dict[tuple[int, int], list[LayoutEdge]] = collections.defaultdict(list)
        for edge in graph.edges:
            edge_map[(edge.src, edge.dst)].append(edge)

        # Build undirected view of the layout graph
        g = nx.Graph()
        for vnum in graph.rooms:
            g.add_node(vnum)
        for edge in graph.edges:
            g.add_edge(edge.src, edge.dst)

        terrain_scales = options.terrain_scales if options is not None else None
        coord_unit, room_scales, room_extents = compute_room_footprints(
            graph.rooms,
            terrain_scales=terrain_scales,
            coord_unit=graph.coord_unit,
        )

        constrained_rooms: set[int] = {
            r for c in graph.axis_constraints for r in (c.src, c.dst)
        }

        # Identify collinear degree-2 rooms
        collinear_candidates: set[int] = set()
        for v in graph.rooms:
            if v in graph.virtual_rooms or v in constrained_rooms:
                continue
            if g.degree(v) != 2:
                continue

            neighbors = list(g.neighbors(v))
            if len(neighbors) != 2:
                continue
            u, w = neighbors[0], neighbors[1]
            if u not in graph.rooms or w not in graph.rooms:
                continue

            edges_v_u = edge_map.get((v, u), [])
            edges_u_v = edge_map.get((u, v), [])
            edges_v_w = edge_map.get((v, w), [])
            edges_w_v = edge_map.get((w, v), [])

            if (
                len(edges_v_u) != 1
                or len(edges_u_v) != 1
                or len(edges_v_w) != 1
                or len(edges_w_v) != 1
            ):
                continue

            if any(
                bool(e.metadata and e.metadata.get("external_relationship"))
                or e.displacement is not None
                for e in (edges_v_u[0], edges_u_v[0], edges_v_w[0], edges_w_v[0])
            ):
                continue

            try:
                d_vu = Direction(edges_v_u[0].direction)
                d_uv = Direction(edges_u_v[0].direction)
                d_vw = Direction(edges_v_w[0].direction)
                d_wv = Direction(edges_w_v[0].direction)
            except ValueError:
                continue

            # Must be reciprocal between u <-> v and v <-> w
            if d_uv != d_vu.invert() or d_wv != d_vw.invert():
                continue

            # Must be collinear and opposite at v:
            # exit to u and exit to w must be opposite
            if d_vu.invert() != d_vw:
                continue

            # Keep diagonal degree-2 chains uncompacted so clearance constraints apply on every room.
            d_disp = direction_to_displacement(d_vu)
            if sum(1 for c in d_disp if c != 0) != 1:
                continue

            collinear_candidates.add(v)

        if not collinear_candidates:
            resolved_graph = (
                graph
                if graph.coord_unit == coord_unit
                else LayoutGraph(
                    rooms=graph.rooms,
                    edges=graph.edges,
                    coord_unit=coord_unit,
                    virtual_rooms=graph.virtual_rooms,
                    axis_constraints=graph.axis_constraints,
                )
            )
            return SimplifiedGraph(graph=resolved_graph)

        # Find maximal chains in the induced subgraph of collinear candidates
        sub_g = g.subgraph(collinear_candidates)
        corridors: list[CorridorSegment] = []
        macro_edges: list[LayoutEdge] = []
        all_intermediate: set[int] = set()

        for comp in nx.connected_components(sub_g):
            end_candidates = [n for n in comp if sub_g.degree(n) <= 1]
            if not end_candidates:
                # Cycle with no non-collinear boundary
                continue

            if len(comp) == 1:
                node = next(iter(comp))
                chain_nodes = [node]
                neighbors = list(g.neighbors(node))
                u, w = neighbors[0], neighbors[1]
            else:
                p1, p2 = end_candidates[0], end_candidates[1]
                chain_nodes = list(nx.shortest_path(sub_g, p1, p2))
                u = next(n for n in g.neighbors(p1) if n not in comp)
                w = next(n for n in g.neighbors(p2) if n not in comp)

            # Peel scale step-ups at narrower endpoints so compacted transverse extents
            # never overhang adjacent rooms owned by endpoint clusters.
            while chain_nodes and max(room_scales.get(v, 1) for v in chain_nodes) > room_scales.get(u, 1):
                u = chain_nodes.pop(0)
            while chain_nodes and max(room_scales.get(v, 1) for v in chain_nodes) > room_scales.get(w, 1):
                w = chain_nodes.pop()
            if not chain_nodes:
                continue

            first_node = chain_nodes[0]
            edge_u_first = edge_map[(u, first_node)][0]
            d = edge_u_first.direction

            # Establish canonical orientation
            if u < w or (u == w and d <= int(Direction(d).invert())):
                start_vnum = u
                end_vnum = w
                intermediate = chain_nodes
                direction = d
            else:
                start_vnum = w
                end_vnum = u
                intermediate = list(reversed(chain_nodes))
                direction = int(Direction(d).invert())

            # Calculate minimum step lengths and macro-edge weight along the chain
            chain_sequence = [start_vnum, *intermediate, end_vnum]
            is_vertical = Direction(direction) in (Direction.up, Direction.down)
            step_lengths_list: list[int] = []
            for a, b in zip(chain_sequence, chain_sequence[1:]):
                raw_w = edge_map[(a, b)][0].weight
                if is_vertical:
                    step_lengths_list.append(max(1, raw_w))
                else:
                    hi_a = room_extents.get(a, (0, 0))[1]
                    lo_b = room_extents.get(b, (0, 0))[0]
                    step_lengths_list.append(max(raw_w, hi_a + lo_b + 1))

            step_lengths = tuple(step_lengths_list)
            total_weight = sum(step_lengths)
            if intermediate:
                transverse_extent = (
                    max(room_extents.get(v, (0, 0))[0] for v in intermediate),
                    max(room_extents.get(v, (0, 0))[1] for v in intermediate),
                )
            else:
                transverse_extent = (0, 0)

            corridor = CorridorSegment(
                start_vnum=start_vnum,
                end_vnum=end_vnum,
                direction=direction,
                intermediate_vnums=tuple(intermediate),
                step_lengths=step_lengths,
                transverse_extent=transverse_extent,
                intermediate_scales=tuple(room_scales.get(v, 1) for v in intermediate),
                intermediate_surface=tuple(
                    is_surface_terrain(getattr(graph.rooms[v], "terrain", None))
                    for v in intermediate
                ),
            )
            corridors.append(corridor)
            macro_edges.append(
                LayoutEdge(
                    src=start_vnum,
                    dst=end_vnum,
                    direction=direction,
                    weight=total_weight,
                    metadata={"corridor": corridor, "is_corridor": True, "is_compacted": True},
                )
            )
            all_intermediate.update(intermediate)

        # Sort corridors deterministically
        corridors.sort(key=lambda c: (c.start_vnum, c.end_vnum))

        # Build simplified graph
        compacted_rooms = {
            vnum: room
            for vnum, room in graph.rooms.items()
            if vnum not in all_intermediate
        }
        retained_edges = [
            edge
            for edge in graph.edges
            if edge.src not in all_intermediate and edge.dst not in all_intermediate
        ]
        compacted_edges = retained_edges + macro_edges

        compacted_graph = LayoutGraph(
            rooms=compacted_rooms,
            edges=tuple(compacted_edges),
            coord_unit=coord_unit,
            virtual_rooms=graph.virtual_rooms,
            axis_constraints=graph.axis_constraints,
        )
        return SimplifiedGraph(
            graph=compacted_graph,
            corridors=tuple(corridors),
        )
