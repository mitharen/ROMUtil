"""Non-Euclidean warp cycle detection and minimal chord severing."""

from __future__ import annotations

import collections
from dataclasses import replace
from fractions import Fraction
from typing import Any, Mapping, Sequence

import networkx as nx

from romutil.layout.ir import (
    CorridorSegment,
    LayoutEdge,
    LayoutGraph,
    SimplifiedGraph,
    direction_to_displacement,
    get_edge_displacement,
    invert_displacement,
)
from romutil.layout.protocols import GraphSimplifier
from romutil.layout.simplification.hallways import (
    uncompact_forced_crossing_corridors,
    uncompact_severed_corridors,
)
from romutil.types import LayoutOptions


def _edge_has_independent_axes(edge: LayoutEdge) -> bool:
    """Return True if edge carries a multi-axis displacement with independent step lengths."""
    return edge.displacement is not None and sum(1 for c in edge.displacement if c != 0) > 1


def _expand_cycle_vectors(
    cycle_vectors: Sequence[tuple[int, int, int]],
    independent_flags: Sequence[bool],
) -> list[tuple[int, int, int]]:
    """Expand independent multi-axis displacement vectors into single-axis steps."""
    expanded: list[tuple[int, int, int]] = []
    for vec, is_indep in zip(cycle_vectors, independent_flags):
        if not is_indep:
            expanded.append(vec)
            continue
        added = False
        if vec[0] != 0:
            expanded.append((vec[0], 0, 0))
            added = True
        if vec[1] != 0:
            expanded.append((0, vec[1], 0))
            added = True
        if vec[2] != 0:
            expanded.append((0, 0, vec[2]))
            added = True
        if not added:
            expanded.append(vec)
    return expanded


def is_euclidean_satisfiable(cycle_vectors: Sequence[tuple[int, int, int]]) -> bool:
    """Determine if a cycle of direction vectors is Euclidean satisfiable.

    A cycle is Euclidean satisfiable if there exist positive integer edge lengths
    L_e >= 1 such that sum_{e in C} L_e * d_e = (0, 0, 0).

    Elastic loops that can mathematically close (even with unequal lengths)
    are Euclidean-satisfiable and must not be cut.

    Args:
        cycle_vectors: Sequence of 3D displacement vectors along the cycle.

    Returns:
        True if the cycle can close with positive edge lengths >= 1, False otherwise.
    """
    if not cycle_vectors:
        return False

    # Check if sum is already zero with uniform edge lengths L_e = 1
    sx = sum(v[0] for v in cycle_vectors)
    sy = sum(v[1] for v in cycle_vectors)
    sz = sum(v[2] for v in cycle_vectors)
    if sx == 0 and sy == 0 and sz == 0:
        return True

    # Sign check: along each axis with non-zero motion, there must be at least one
    # positive step and at least one negative step.
    for d in range(3):
        vals = [v[d] for v in cycle_vectors if v[d] != 0]
        if vals:
            if all(x > 0 for x in vals) or all(x < 0 for x in vals):
                return False

    # If all vectors are strictly axis-aligned (at most one non-zero component each),
    # the coordinate equations decouple and the existence of positive and negative
    # steps along every active axis is necessary and sufficient.
    is_axis_aligned = all(
        sum(1 for d in range(3) if v[d] != 0) <= 1 for v in cycle_vectors
    )
    if is_axis_aligned:
        return True

    # General feasibility check for coupled/diagonal cycles via Phase-I Simplex
    # Let L_e = 1 + s_e where s_e >= 0.
    # The system is sum s_e * d_e = -sum d_e =: b with s_e >= 0.
    k = len(cycle_vectors)
    b = [-sx, -sy, -sz]

    rows_a: list[list[Fraction]] = []
    rhs: list[Fraction] = []
    for d in range(3):
        row = [cycle_vectors[i][d] for i in range(k)]
        target = b[d]
        if all(x == 0 for x in row):
            continue
        if target < 0:
            row = [-x for x in row]
            target = -target
        rows_a.append([Fraction(x) for x in row])
        rhs.append(Fraction(target))

    m = len(rows_a)

    # Build Phase-I tableau: m constraint rows + 1 objective row
    # Columns: s_0..s_{k-1}, a_0..a_{m-1}, RHS
    tableau: list[list[Fraction]] = []
    for r in range(m):
        row_cells = (
            list(rows_a[r])
            + [Fraction(1) if i == r else Fraction(0) for i in range(m)]
            + [rhs[r]]
        )
        tableau.append(row_cells)

    # Objective row: minimize W = sum a_r.
    # In terms of non-basics: W + sum_j (sum_r A_{r,j}) s_j = sum b_r
    obj_row: list[Fraction] = (
        [sum((rows_a[r][j] for r in range(m)), start=Fraction(0)) for j in range(k)]
        + [Fraction(0) for _ in range(m)]
        + [sum(rhs, start=Fraction(0))]
    )
    tableau.append(obj_row)

    while True:
        if tableau[m][-1] == 0:
            return True

        # Bland's rule: smallest index j with reduced cost > 0
        entering_col = -1
        for j in range(k):
            if tableau[m][j] > 0:
                entering_col = j
                break

        if entering_col == -1:
            return tableau[m][-1] == 0

        # Ratio test with Bland's rule for tie-breaking
        leaving_row = -1
        min_ratio: Fraction | None = None
        for r in range(m):
            val = tableau[r][entering_col]
            if val > 0:
                ratio = tableau[r][-1] / val
                if min_ratio is None or ratio < min_ratio:
                    min_ratio = ratio
                    leaving_row = r

        # Pivot on (leaving_row, entering_col)
        pivot_val = tableau[leaving_row][entering_col]
        for c in range(len(tableau[0])):
            tableau[leaving_row][c] /= pivot_val
        for r in range(m + 1):
            if r != leaving_row:
                factor = tableau[r][entering_col]
                if factor != 0:
                    for c in range(len(tableau[0])):
                        tableau[r][c] -= factor * tableau[leaving_row][c]


def _extract_canonical_cycle_basis(g: nx.Graph) -> list[list[int]]:
    """Extract a deterministic cycle basis independently per biconnected component."""
    g_sorted = nx.Graph()
    g_sorted.add_nodes_from(sorted(g.nodes()))
    g_sorted.add_edges_from(sorted((min(u, v), max(u, v)) for u, v in g.edges()))
    cycles: list[list[int]] = []
    biconnected = sorted(
        (frozenset(b) for b in nx.biconnected_components(g_sorted) if len(b) >= 3),
        key=lambda b: (-len(b), min(b)),
    )
    for bcc in biconnected:
        sub = g_sorted.subgraph(bcc)
        cycles.extend(nx.cycle_basis(sub, root=min(bcc)))
    return cycles


def _is_corridor_edge(edge: LayoutEdge) -> bool:
    """Return True if an edge represents a compacted corridor segment."""
    return (
        isinstance(edge.metadata.get("corridor"), CorridorSegment)
        or bool(edge.metadata.get("is_corridor"))
        or "corridor" in edge.metadata
        or "corridor_segment" in edge.metadata
    )


def _is_bidirectional_or_corridor(
    u_node: int,
    v_node: int,
    edges: Sequence[LayoutEdge],
) -> bool:
    """Return True if edges connect endpoints reciprocally or represent a corridor."""
    has_fwd = any(e.src == u_node and e.dst == v_node for e in edges)
    has_bwd = any(e.src == v_node and e.dst == u_node for e in edges)
    return (has_fwd and has_bwd) or any(_is_corridor_edge(e) for e in edges)


def _deduplicate_same_ray_entrances(
    graph: LayoutGraph,
    active_edges: list[LayoutEdge],
    severed_chords: list[LayoutEdge],
    *,
    virtual_only: bool = False,
) -> list[LayoutEdge]:
    """Sever duplicate same-ray neighbor edges on rooms to prevent overlapping placements."""
    if virtual_only and not graph.virtual_rooms:
        return active_edges

    g = nx.Graph()
    g.add_nodes_from(graph.rooms)
    undirected_edge_map: dict[tuple[int, int], list[LayoutEdge]] = collections.defaultdict(list)
    buckets: dict[tuple[int, tuple[int, int, int]], list[tuple[LayoutEdge, int]]] = (
        collections.defaultdict(list)
    )

    for edge in active_edges:
        if edge.cut:
            continue
        if edge.src != edge.dst:
            g.add_edge(edge.src, edge.dst)
            pair = (min(edge.src, edge.dst), max(edge.src, edge.dst))
            undirected_edge_map[pair].append(edge)
        if (
            edge.src in graph.rooms
            and edge.dst in graph.rooms
            and edge.src != edge.dst
        ):
            disp = _safe_edge_displacement(edge)
            if disp is None or disp == (0, 0, 0):
                continue
            buckets[(edge.src, disp)].append((edge, edge.dst))
            buckets[(edge.dst, invert_displacement(disp))].append((edge, edge.src))

    severed_ids: set[int] = set()
    for center, ray_disp in sorted(buckets):
        if virtual_only and center not in graph.virtual_rooms:
            continue
        bucket_entries = [
            (edge, nbr)
            for edge, nbr in buckets[(center, ray_disp)]
            if id(edge) not in severed_ids
        ]
        by_nbr: dict[int, list[LayoutEdge]] = collections.defaultdict(list)
        for edge, nbr in bucket_entries:
            by_nbr[nbr].append(edge)
        if len(by_nbr) < 2:
            continue

        def _neighbor_priority(
            nbr: int,
            *,
            _center: int = center,
            _by_nbr: Mapping[int, list[LayoutEdge]] = by_nbr,
        ) -> tuple[bool, bool, bool, int, int, int]:
            pair = (min(_center, nbr), max(_center, nbr))
            pair_edges = [
                e for e in undirected_edge_map.get(pair, []) if id(e) not in severed_ids
            ]
            has_external = any(
                bool(e.metadata and e.metadata.get("external_relationship"))
                for e in _by_nbr[nbr]
            )
            bidir_or_corridor = _is_bidirectional_or_corridor(
                pair[0], pair[1], pair_edges
            )
            has_outgoing_from_center = any(
                e.src == _center and e.dst == nbr for e in _by_nbr[nbr]
            )
            max_weight = max(e.weight for e in _by_nbr[nbr])
            deg_nbr = int(g.degree(nbr))
            return (
                has_external,
                bidir_or_corridor,
                has_outgoing_from_center,
                max_weight,
                deg_nbr,
                -nbr,
            )

        best_nbr = max(by_nbr, key=_neighbor_priority)
        for nbr, edges_for_nbr in by_nbr.items():
            if nbr == best_nbr:
                continue
            for edge in edges_for_nbr:
                if id(edge) not in severed_ids:
                    severed_chords.append(replace(edge, cut=True))
                    severed_ids.add(id(edge))

    if not severed_ids:
        return active_edges
    return [edge for edge in active_edges if id(edge) not in severed_ids]


def _safe_edge_displacement(edge: LayoutEdge) -> tuple[int, int, int] | None:
    """Return 3D unit displacement for an edge, or None if its direction is invalid."""
    try:
        return get_edge_displacement(edge)
    except ValueError:
        return None


def _find_failing_axes(
    cycle_vectors: Sequence[tuple[int, int, int]],
) -> tuple[int, ...]:
    """Return sorted failing coordinate axes (1 or 2) whose projection restores cycle closure."""
    if not cycle_vectors or is_euclidean_satisfiable(cycle_vectors):
        return ()

    failing: list[int] = []
    for axis in (0, 1, 2):
        vals = [vec[axis] for vec in cycle_vectors if vec[axis] != 0]
        if vals and (all(val > 0 for val in vals) or all(val < 0 for val in vals)):
            failing.append(axis)

    if not failing or len(failing) == 3:
        return ()

    failing_set = set(failing)
    projected: list[tuple[int, int, int]] = [
        (
            0 if 0 in failing_set else vec[0],
            0 if 1 in failing_set else vec[1],
            0 if 2 in failing_set else vec[2],
        )
        for vec in cycle_vectors
    ]
    if not is_euclidean_satisfiable(projected):
        return ()
    return tuple(failing)


def _extract_directed_cycle_vectors(
    cycle_edges: Sequence[LayoutEdge],
    axis: int,
) -> list[tuple[int, int, int]]:
    """Reconstruct ordered 3D displacement vectors along a directed SCC witness cycle."""
    if not cycle_edges:
        return []
    first = cycle_edges[0]
    d0 = _safe_edge_displacement(first)
    if d0 is None:
        return []
    if d0[axis] > 0:
        cur = first.dst
        vectors = [d0]
    else:
        cur = first.src
        vectors = [(-d0[0], -d0[1], -d0[2])]

    for edge in cycle_edges[1:]:
        disp = _safe_edge_displacement(edge)
        if disp is None:
            return []
        if edge.src == cur:
            vectors.append(disp)
            cur = edge.dst
        elif edge.dst == cur:
            vectors.append((-disp[0], -disp[1], -disp[2]))
            cur = edge.src
        else:
            return []
    return vectors


def _build_axis_scc_data(
    rooms: Mapping[int, Any],
    active_edges: Sequence[LayoutEdge],
    axis: int,
    *,
    excluded_pair: tuple[int, int] | None = None,
) -> tuple[
    dict[int, list[tuple[int, LayoutEdge]]],
    dict[int, int],
    list[set[int]],
    list[tuple[int, int, LayoutEdge]],
]:
    """Build per-axis inequality digraph, SCC mapping, and intra-SCC strict contradictions."""
    sorted_rooms = sorted(rooms)
    dg: nx.DiGraph = nx.DiGraph()
    dg.add_nodes_from(sorted_rooms)
    adj: dict[int, list[tuple[int, LayoutEdge]]] = {v: [] for v in sorted_rooms}
    strict_edges: list[tuple[int, int, LayoutEdge]] = []

    for edge in active_edges:
        if (
            edge.cut
            or edge.src not in rooms
            or edge.dst not in rooms
            or edge.src == edge.dst
        ):
            continue
        if excluded_pair is not None and (min(edge.src, edge.dst), max(edge.src, edge.dst)) == excluded_pair:
            continue
        disp = _safe_edge_displacement(edge)
        if disp is None:
            continue
        step = disp[axis]
        if step == 0:
            adj[edge.src].append((edge.dst, edge))
            adj[edge.dst].append((edge.src, edge))
        elif step > 0:
            adj[edge.src].append((edge.dst, edge))
            strict_edges.append((edge.src, edge.dst, edge))
        else:
            adj[edge.dst].append((edge.src, edge))
            strict_edges.append((edge.dst, edge.src, edge))

    for u in sorted_rooms:
        if not adj[u]:
            continue
        adj[u].sort(
            key=lambda item: (
                item[0],
                item[1].src,
                item[1].dst,
                int(item[1].direction),
                item[1].weight,
            )
        )
        for v, _e in adj[u]:
            dg.add_edge(u, v)

    scc_id: dict[int, int] = {}
    scc_nodes: list[set[int]] = []
    for sid, comp in enumerate(nx.strongly_connected_components(dg)):
        comp_set = set(comp)
        scc_nodes.append(comp_set)
        for node in comp_set:
            scc_id[node] = sid

    contradictions = sorted(
        (
            (a, b, se)
            for a, b, se in strict_edges
            if scc_id[a] == scc_id[b]
        ),
        key=lambda item: (
            item[0],
            item[1],
            item[2].src,
            item[2].dst,
            int(item[2].direction),
            item[2].weight,
        ),
    )
    return adj, scc_id, scc_nodes, contradictions


def _count_axis_contradictions(
    rooms: Mapping[int, Any],
    active_edges: Sequence[LayoutEdge],
    axis: int,
    *,
    excluded_pair: tuple[int, int] | None = None,
) -> int:
    """Count remaining strict SCC contradictions on axis after optionally removing excluded_pair."""
    _adj, _scc_id, _scc_nodes, contradictions = _build_axis_scc_data(
        rooms,
        active_edges,
        axis,
        excluded_pair=excluded_pair,
    )
    return len(contradictions)


def _pair_needs_parallel_scc(edges: Sequence[LayoutEdge]) -> bool:
    """Return True if a multi-edge pair cannot be trivially satisfied as a direct inverse pair."""
    if len(edges) < 2:
        return False
    if len(edges) == 2:
        e1, e2 = edges
        if e1.src == e2.dst and e1.dst == e2.src:
            d1 = _safe_edge_displacement(e1)
            d2 = _safe_edge_displacement(e2)
            if (
                d1 is not None
                and d2 is not None
                and (d1[0] + d2[0], d1[1] + d2[1], d1[2] + d2[2]) == (0, 0, 0)
            ):
                return False
    return True


def _find_divergent_one_way_hubs(
    undirected_edge_map: Mapping[tuple[int, int], Sequence[LayoutEdge]],
    bidir_degree: Mapping[int, int],
) -> frozenset[int]:
    """Identify one-way-only hub nodes fanning out to >= 3 distinct destinations."""
    distinct_dsts: dict[int, set[int]] = collections.defaultdict(set)
    for (u_pair, v_pair), edges in undirected_edge_map.items():
        if _is_bidirectional_or_corridor(u_pair, v_pair, edges):
            continue
        for edge in edges:
            distinct_dsts[edge.src].add(edge.dst)
    return frozenset(
        v
        for v, dsts in distinct_dsts.items()
        if bidir_degree.get(v, 0) == 0 and len(dsts) >= 3
    )


def _has_short_alternative_path(
    g: nx.Graph,
    u: int,
    v: int,
    max_hops: int = 9,
) -> bool:
    """Return True if an alternative path between u and v exists within max_hops without (u, v)."""
    if u == v or max_hops <= 0 or u not in g or v not in g:
        return False
    visited: set[int] = {u}
    frontier: set[int] = {u}
    for _ in range(max_hops):
        nxt: set[int] = set()
        for curr in frontier:
            for nbr in g.neighbors(curr):
                if (curr == u and nbr == v) or (curr == v and nbr == u):
                    continue
                if nbr == v:
                    return True
                if nbr not in visited:
                    visited.add(nbr)
                    nxt.add(nbr)
        if not nxt:
            return False
        frontier = nxt
    return False


def _select_best_chord_pair(
    candidate_pairs: Sequence[tuple[int, int]],
    undirected_edge_map: Mapping[tuple[int, int], Sequence[LayoutEdge]],
    incoming_counts: Mapping[tuple[int, int], int],
    bidir_degree: Mapping[int, int],
    g: nx.Graph,
    *,
    failing_axes: tuple[int, ...] = (),
    rooms: Mapping[int, Any] | None = None,
    active_edges: Sequence[LayoutEdge] | None = None,
    cycle_len: int | None = None,
    initial_fanout_hubs: frozenset[int] = frozenset(),
) -> tuple[int, int]:
    """Select the minimal-impact cycle chord to sever based on reciprocity, weight, contradictions, and orthogonality."""

    def chord_score(
        pair: tuple[int, int],
    ) -> tuple[
        int,
        int,
        int,
        int,
        int,
        int,
        int,
        int,
        int,
        int,
        int,
        int,
        int,
        int,
        tuple[int, int],
    ]:
        u_node, v_node = pair
        edges = undirected_edge_map.get(pair, [])
        external_rank = (
            1
            if any(bool(e.metadata and e.metadata.get("external_relationship")) for e in edges)
            else 0
        )
        is_bidirectional = _is_bidirectional_or_corridor(u_node, v_node, edges)
        reciprocity_rank = 1 if is_bidirectional else 0
        min_weight = min((e.weight for e in edges), default=1)
        max_parallel = max(
            (incoming_counts.get((e.dst, e.direction), 0) for e in edges), default=1
        )
        one_way_parallel_rank = 0 if (not is_bidirectional and max_parallel > 1) else 1
        non_ramp_1way_weight = 0 if is_bidirectional else min_weight
        ramp_eligible = bool(failing_axes) and (
            is_bidirectional
            or cycle_len is None
            or (
                cycle_len <= 6
                and len(edges) == 1
                and edges[0].weight == 1
                and max_parallel == 1
            )
        )
        if ramp_eligible:
            is_ortho = bool(edges) and all(
                (d := _safe_edge_displacement(e)) is not None
                and all(d[ax] == 0 for ax in failing_axes)
                for e in edges
            )
            on_axis_rank = 0 if is_ortho else 1
            rem_contradictions = (
                sum(
                    _count_axis_contradictions(
                        rooms,
                        active_edges,
                        ax,
                        excluded_pair=pair,
                    )
                    for ax in failing_axes
                )
                if is_ortho and rooms is not None and active_edges is not None
                else 0
            )
        else:
            on_axis_rank = 0
            rem_contradictions = 0
        parallel_rank = 0 if max_parallel > 1 else 1
        b_sum = bidir_degree.get(u_node, 0) + bidir_degree.get(v_node, 0)
        deg_sum = int(g.degree(u_node)) + int(g.degree(v_node))
        max_deg = max(int(g.degree(u_node)), int(g.degree(v_node)))
        if not is_bidirectional and cycle_len is not None and cycle_len >= 10:
            fanout_rank = (
                0 if any(e.src in initial_fanout_hubs for e in edges) else 1
            )
            long_range_rank = (
                1 if _has_short_alternative_path(g, u_node, v_node, max_hops=9) else 0
            )
            return (
                external_rank,
                reciprocity_rank,
                one_way_parallel_rank,
                fanout_rank,
                long_range_rank,
                non_ramp_1way_weight,
                on_axis_rank,
                rem_contradictions,
                min_weight,
                parallel_rank,
                -max_parallel,
                -max_deg,
                -b_sum,
                -deg_sum,
                pair,
            )
        return (
            external_rank,
            reciprocity_rank,
            one_way_parallel_rank,
            1,
            1,
            non_ramp_1way_weight,
            on_axis_rank,
            rem_contradictions,
            min_weight,
            parallel_rank,
            -max_parallel,
            b_sum,
            deg_sum,
            max_deg,
            pair,
        )

    return min(candidate_pairs, key=chord_score)


def _find_global_axis_warp_cycle_with_axis(
    rooms: Mapping[int, Any],
    active_edges: Sequence[LayoutEdge],
) -> tuple[list[LayoutEdge], int] | None:
    """Detect any global per-axis ordering contradiction and return (cycle_edges, axis) or None."""
    for axis in (0, 1, 2):
        adj, scc_id, scc_nodes, contradictions = _build_axis_scc_data(
            rooms, active_edges, axis
        )
        if not contradictions:
            continue

        best_cycle: list[LayoutEdge] | None = None
        best_key: tuple[int, int, tuple[tuple[int, int, int], ...]] | None = None

        for a, b, strict_edge in contradictions:
            scc = scc_nodes[scc_id[a]]
            queue: collections.deque[int] = collections.deque([b])
            parent: dict[int, tuple[int, LayoutEdge] | None] = {b: None}
            while queue:
                curr = queue.popleft()
                if curr == a:
                    break
                for nxt, edge in adj[curr]:
                    if nxt not in scc or edge is strict_edge or nxt in parent:
                        continue
                    parent[nxt] = (curr, edge)
                    queue.append(nxt)
                    if nxt == a:
                        break
            if a not in parent:
                continue
            path_edges: list[LayoutEdge] = []
            cur = a
            while cur != b:
                step_info = parent[cur]
                assert step_info is not None
                prev_node, prev_edge = step_info
                path_edges.append(prev_edge)
                cur = prev_node
            path_edges.reverse()
            cycle_edges = [strict_edge, *path_edges]
            cycle_vectors = _extract_directed_cycle_vectors(cycle_edges, axis)
            cycle_indep = [_edge_has_independent_axes(e) for e in cycle_edges]
            failing_axes = _find_failing_axes(
                _expand_cycle_vectors(cycle_vectors, cycle_indep)
            )
            ramp_rank = 0 if failing_axes == (axis,) else (1 if axis in failing_axes else 2)
            key = (
                ramp_rank,
                len(cycle_edges),
                tuple((e.src, e.dst, int(e.direction)) for e in cycle_edges),
            )
            if best_key is None or key < best_key:
                best_key = key
                best_cycle = cycle_edges

        if best_cycle is not None:
            return best_cycle, axis

    return None


def _find_global_axis_warp_cycle(
    rooms: Mapping[int, Any],
    active_edges: Sequence[LayoutEdge],
) -> list[LayoutEdge] | None:
    """Detect any global per-axis ordering contradiction via Tarjan SCC decomposition.

    Constructs a directed inequality graph per coordinate axis (X, Y, Z) where
    zero-step edges contribute bidirectional weak arcs and non-zero steps contribute
    strict forward arcs. Any strict edge whose endpoints fall within the same strongly
    connected component witnesses an unsatisfiable global warp cycle.
    """
    result = _find_global_axis_warp_cycle_with_axis(rooms, active_edges)
    return result[0] if result is not None else None


def _is_collinear_deg2_node(
    g: nx.Graph,
    undirected_map: Mapping[tuple[int, int], Sequence[LayoutEdge]],
    node: int,
) -> bool:
    """Return True if node has degree 2 with identical absolute axes on both incident pairs."""
    if g.degree(node) != 2:
        return False
    axes: list[tuple[int, int, int]] = []
    for nbr in g.neighbors(node):
        pair = (min(node, nbr), max(node, nbr))
        pair_axes: set[tuple[int, int, int]] = set()
        for edge in undirected_map.get(pair, ()):
            disp = _safe_edge_displacement(edge)
            if disp is None:
                return False
            pair_axes.add((abs(disp[0]), abs(disp[1]), abs(disp[2])))
        if len(pair_axes) != 1:
            return False
        axes.append(next(iter(pair_axes)))
    return len(axes) == 2 and axes[0] == axes[1]


def _is_collinear_deg2_rung(
    g: nx.Graph,
    undirected_map: Mapping[tuple[int, int], Sequence[LayoutEdge]],
    u: int,
    v: int,
) -> bool:
    """Return True when edge (u, v) is an interior rung of a collinear degree-2 chain."""
    return _is_collinear_deg2_node(g, undirected_map, u) and _is_collinear_deg2_node(
        g, undirected_map, v
    )


def _pair_weighted_disp(
    undirected_map: Mapping[tuple[int, int], Sequence[LayoutEdge]],
    a: int,
    b: int,
) -> tuple[int, int, int] | None:
    """Return signed weighted 3D displacement (d_e * max(1, e.weight)) along step a -> b."""
    pair = (min(a, b), max(a, b))
    edges = undirected_map.get(pair, ())
    candidates: list[tuple[int, int, int, int, int, tuple[int, int, int]]] = []
    for edge in edges:
        disp = _safe_edge_displacement(edge)
        if disp is None:
            continue
        w = max(1, int(edge.weight))
        sign = 1 if (edge.src == a and edge.dst == b) else -1
        fwd_rank = 0 if sign == 1 else 1
        candidates.append(
            (
                w,
                fwd_rank,
                edge.src,
                edge.dst,
                int(edge.direction),
                (sign * disp[0] * w, sign * disp[1] * w, sign * disp[2] * w),
            )
        )
    if not candidates:
        return None
    return min(candidates)[5]


def _sever_imbalanced_one_way_portals(
    rooms: Mapping[int, Any],
    active_edges: list[LayoutEdge],
    severed_chords: list[LayoutEdge],
    *,
    virtual_rooms: frozenset[int] = frozenset(),
    initial_fanout_hubs: frozenset[int] = frozenset(),
) -> None:
    """Sever non-corridor 1-way edges closing long axis-imbalanced cycles across X, Y, or Z."""
    while True:
        g = nx.Graph()
        g.add_nodes_from(sorted(rooms))
        undirected_map: dict[tuple[int, int], list[LayoutEdge]] = collections.defaultdict(
            list
        )
        for edge in active_edges:
            if edge.cut or edge.src == edge.dst:
                continue
            pair = (min(edge.src, edge.dst), max(edge.src, edge.dst))
            undirected_map[pair].append(edge)
        for (u_pair, v_pair), edges in sorted(undirected_map.items()):
            g.add_edge(u_pair, v_pair, weight=min(max(1, e.weight) for e in edges))

        bcc_of_pair: dict[tuple[int, int], int] = {}
        bcc_graphs: list[nx.Graph] = []
        for bcc in nx.biconnected_components(g):
            if len(bcc) < 3:
                continue
            comp_idx = len(bcc_graphs)
            sub = g.subgraph(sorted(bcc)).copy()
            bcc_graphs.append(sub)
            for u_e, v_e in sub.edges():
                bcc_of_pair[(min(u_e, v_e), max(u_e, v_e))] = comp_idx

        best_score: tuple[int, int, int, int, int, tuple[int, int]] | None = None
        best_edge: LayoutEdge | None = None

        for pair, edges in sorted(undirected_map.items()):
            if len(edges) != 1:
                continue
            b_idx = bcc_of_pair.get(pair)
            if b_idx is None:
                continue
            edge = edges[0]
            if (
                edge.weight != 1
                or _is_bidirectional_or_corridor(pair[0], pair[1], edges)
                or edge.src in virtual_rooms
                or edge.dst in virtual_rooms
                or bool(edge.metadata and edge.metadata.get("external_relationship"))
            ):
                continue
            disp = _safe_edge_displacement(edge)
            if disp is None:
                continue
            u, v = edge.src, edge.dst
            if _is_collinear_deg2_rung(g, undirected_map, u, v):
                continue

            sub = bcc_graphs[b_idx]
            deg_u = int(g.degree(u))
            deg_v = int(g.degree(v))
            edge_w = int(sub[pair[0]][pair[1]]["weight"])
            sub.remove_edge(pair[0], pair[1])
            try:
                if not nx.has_path(sub, u, v):
                    continue
                path = nx.shortest_path(sub, u, v, weight="weight")
            finally:
                sub.add_edge(pair[0], pair[1], weight=edge_w)

            girth = sum(int(sub[a][b]["weight"]) for a, b in zip(path, path[1:]))
            if girth < 10:
                continue

            pos_w = [max(0, disp[ax]) for ax in range(3)]
            neg_w = [max(0, -disp[ax]) for ax in range(3)]
            valid_path = True
            for a, b in zip(path, path[1:]):
                step_disp = _pair_weighted_disp(undirected_map, a, b)
                if step_disp is None:
                    valid_path = False
                    break
                for ax in range(3):
                    rev = -step_disp[ax]
                    if rev > 0:
                        pos_w[ax] += rev
                    elif rev < 0:
                        neg_w[ax] += -rev
            if not valid_path:
                continue

            imbalanced_axes: list[int] = []
            moderate_axes: list[int] = []
            for ax in (0, 1, 2):
                lo = min(pos_w[ax], neg_w[ax])
                hi = max(pos_w[ax], neg_w[ax])
                if (hi - lo) >= 3 and hi >= 4 * lo:
                    imbalanced_axes.append(ax)
                if (hi - lo) >= 4 and hi >= 2.5 * lo:
                    moderate_axes.append(ax)
            if not imbalanced_axes and girth >= 20 and len(moderate_axes) >= 2:
                imbalanced_axes = moderate_axes
            if not imbalanced_axes:
                continue

            fanout_rank = 0 if edge.src in initial_fanout_hubs else 1
            score = (
                fanout_rank,
                0 if any(disp[ax] == 0 for ax in imbalanced_axes) else 1,
                -max(
                    max(pos_w[ax], neg_w[ax]) - min(pos_w[ax], neg_w[ax])
                    for ax in imbalanced_axes
                ),
                -max(deg_u, deg_v),
                -girth,
                pair,
            )
            if best_score is None or score < best_score:
                best_score = score
                best_edge = edge

        if best_edge is None:
            break
        active_edges.remove(best_edge)
        severed_chords.append(replace(best_edge, cut=True))


def _sever_chord_pair(
    *,
    best_pair: tuple[int, int],
    edges_to_sever: Sequence[LayoutEdge],
    failing_axes: tuple[int, ...],
    virtual_rooms: frozenset[int],
    severed_chords: list[LayoutEdge],
    active_edges: list[LayoutEdge],
    cycle_len: int | None = None,
    incoming_counts: Mapping[tuple[int, int], int] | None = None,
) -> None:
    """Sever selected edges for a chord pair, tagging orthogonal warp ramps when eligible."""
    norm_axes = tuple(sorted({int(ax) for ax in failing_axes if ax in (0, 1, 2)}))
    counts = incoming_counts or {}
    is_bidir_or_corr = _is_bidirectional_or_corridor(
        best_pair[0], best_pair[1], edges_to_sever
    )
    is_short_non_convergent_one_way = (
        cycle_len is not None
        and cycle_len <= 6
        and len(edges_to_sever) == 1
        and edges_to_sever[0].weight == 1
        and counts.get((edges_to_sever[0].dst, edges_to_sever[0].direction), 0) == 1
    )
    tag_ramp = (
        bool(norm_axes)
        and best_pair[0] not in virtual_rooms
        and best_pair[1] not in virtual_rooms
        and bool(edges_to_sever)
        and all(
            (disp := _safe_edge_displacement(edge)) is not None
            and all(disp[ax] == 0 for ax in norm_axes)
            for edge in edges_to_sever
        )
        and (is_bidir_or_corr or is_short_non_convergent_one_way)
    )
    for edge in edges_to_sever:
        meta = (
            {**edge.metadata, "warp_ramp_axes": norm_axes}
            if tag_ramp
            else edge.metadata
        )
        severed_chords.append(replace(edge, cut=True, metadata=meta))
        active_edges.remove(edge)


class WarpSeverer:
    """Graph simplifier detecting non-Euclidean warp cycles and severing minimal chords."""

    def simplify(
        self,
        graph: LayoutGraph,
        options: LayoutOptions | None = None,
    ) -> SimplifiedGraph:
        """Simplify a LayoutGraph by detecting and cutting non-Euclidean warp cycles."""
        if not graph.rooms or not graph.edges:
            return SimplifiedGraph(graph=graph)

        active_edges: list[LayoutEdge] = [e for e in graph.edges if not e.cut]
        severed_chords: list[LayoutEdge] = []
        removed_ids: set[int] = set()

        # Check for non-Euclidean self-loops (1-cycles)
        for edge in active_edges:
            if edge.src == edge.dst:
                try:
                    disp = get_edge_displacement(edge)
                    satisfiable = is_euclidean_satisfiable(
                        _expand_cycle_vectors([disp], [_edge_has_independent_axes(edge)])
                    )
                except ValueError:
                    satisfiable = False
                if not satisfiable:
                    severed_chords.append(replace(edge, cut=True))
                    removed_ids.add(id(edge))

        # Check for non-Euclidean 2-cycles (antiparallel edges between same pair of rooms)
        pair_to_edges: dict[tuple[int, int], list[LayoutEdge]] = collections.defaultdict(list)
        for edge in active_edges:
            if id(edge) not in removed_ids:
                pair = (min(edge.src, edge.dst), max(edge.src, edge.dst))
                pair_to_edges[pair].append(edge)

        for pair, pair_edges in sorted(pair_to_edges.items()):
            if len(pair_edges) < 2:
                continue
            for i in range(len(pair_edges)):
                e1 = pair_edges[i]
                if id(e1) in removed_ids:
                    continue
                for j in range(i + 1, len(pair_edges)):
                    e2 = pair_edges[j]
                    if id(e1) in removed_ids or id(e2) in removed_ids:
                        continue
                    try:
                        d1 = get_edge_displacement(e1)
                        d2 = get_edge_displacement(e2)
                    except ValueError:
                        continue
                    if e1.src == e2.dst and e1.dst == e2.src:
                        expanded_2 = _expand_cycle_vectors(
                            [d1, d2],
                            [_edge_has_independent_axes(e1), _edge_has_independent_axes(e2)],
                        )
                        if not is_euclidean_satisfiable(expanded_2):
                            edge_to_cut = min(
                                (e1, e2),
                                key=lambda e: (
                                    1 if (e.metadata and e.metadata.get("external_relationship")) else 0,
                                    e.weight,
                                    0 if e is e2 else 1,
                                ),
                            )
                            severed_chords.append(replace(edge_to_cut, cut=True))
                            removed_ids.add(id(edge_to_cut))

        if removed_ids:
            active_edges = [e for e in active_edges if id(e) not in removed_ids]
            removed_ids.clear()

        # Construct incremental undirected view and degree inventories
        g = nx.Graph()
        g.add_nodes_from(sorted(graph.rooms))
        undirected_edge_map: dict[tuple[int, int], list[LayoutEdge]] = (
            collections.defaultdict(list)
        )
        incoming_counts: dict[tuple[int, int], int] = collections.defaultdict(int)
        for edge in active_edges:
            if edge.dst in graph.rooms:
                incoming_counts[(edge.dst, edge.direction)] += 1
            if edge.src != edge.dst:
                pair = (min(edge.src, edge.dst), max(edge.src, edge.dst))
                undirected_edge_map[pair].append(edge)

        bidir_degree: dict[int, int] = collections.defaultdict(int)
        for pair, edges in sorted(undirected_edge_map.items()):
            u_pair, v_pair = pair
            g.add_edge(u_pair, v_pair)
            if _is_bidirectional_or_corridor(u_pair, v_pair, edges):
                bidir_degree[u_pair] += 1
                bidir_degree[v_pair] += 1

        initial_fanout_hubs = _find_divergent_one_way_hubs(
            undirected_edge_map, bidir_degree
        )

        def _remove_edges(edges_to_remove: Sequence[LayoutEdge]) -> None:
            touched_pairs: set[tuple[int, int]] = set()
            remove_batch: set[int] = set()
            for edge in edges_to_remove:
                eid = id(edge)
                if eid in removed_ids:
                    continue
                removed_ids.add(eid)
                remove_batch.add(eid)
                if edge.dst in graph.rooms:
                    incoming_counts[(edge.dst, edge.direction)] -= 1
                if edge.src != edge.dst:
                    touched_pairs.add((min(edge.src, edge.dst), max(edge.src, edge.dst)))
            for touched_pair in touched_pairs:
                old_edges = undirected_edge_map[touched_pair]
                was_bidir = _is_bidirectional_or_corridor(
                    touched_pair[0], touched_pair[1], old_edges
                )
                remaining = [e for e in old_edges if id(e) not in remove_batch]
                if not remaining:
                    del undirected_edge_map[touched_pair]
                    if g.has_edge(touched_pair[0], touched_pair[1]):
                        g.remove_edge(touched_pair[0], touched_pair[1])
                    if was_bidir:
                        bidir_degree[touched_pair[0]] -= 1
                        bidir_degree[touched_pair[1]] -= 1
                else:
                    undirected_edge_map[touched_pair] = remaining
                    if was_bidir and not _is_bidirectional_or_corridor(
                        touched_pair[0], touched_pair[1], remaining
                    ):
                        bidir_degree[touched_pair[0]] -= 1
                        bidir_degree[touched_pair[1]] -= 1

        # Resolve 2-node parallel multi-edge axis contradictions up front
        for pair in sorted(list(undirected_edge_map)):
            if pair[0] not in graph.rooms or pair[1] not in graph.rooms:
                continue
            while pair in undirected_edge_map and _pair_needs_parallel_scc(
                undirected_edge_map[pair]
            ):
                pair_rooms = {
                    pair[0]: graph.rooms[pair[0]],
                    pair[1]: graph.rooms[pair[1]],
                }
                pair_scc = _find_global_axis_warp_cycle_with_axis(
                    pair_rooms, undirected_edge_map[pair]
                )
                if pair_scc is None:
                    break
                scc_cycle, _scc_axis = pair_scc
                edge_to_cut = min(
                    scc_cycle,
                    key=lambda e: (
                        1 if (e.metadata and e.metadata.get("external_relationship")) else 0,
                        1 if _is_corridor_edge(e) else 0,
                        e.weight,
                        -e.src,
                        -e.dst,
                        -int(e.direction),
                    ),
                )
                severed_chords.append(replace(edge_to_cut, cut=True))
                _remove_edges([edge_to_cut])

        # Resolve cycle-basis and per-axis Tarjan SCC contradictions independently per BCC
        initial_bccs = sorted(
            (frozenset(b) for b in nx.biconnected_components(g) if len(b) >= 3),
            key=lambda b: (-len(b), min(b)),
        )
        for init_bcc in initial_bccs:
            stack: list[frozenset[int]] = [init_bcc]
            while stack:
                nodes = stack.pop()
                if len(nodes) < 3:
                    continue
                sub_g = nx.Graph()
                sub_g.add_nodes_from(sorted(nodes))
                sub_edges_list: list[LayoutEdge] = []
                for u in sorted(nodes):
                    for v in sorted(g.neighbors(u)):
                        if v in nodes and u < v:
                            sub_g.add_edge(u, v)
                            sub_edges_list.extend(undirected_edge_map[(u, v)])

                sub_bccs = sorted(
                    (frozenset(b) for b in nx.biconnected_components(sub_g) if len(b) >= 3),
                    key=lambda b: (-len(b), min(b)),
                )
                if len(sub_bccs) != 1 or sub_bccs[0] != nodes:
                    for bcc in reversed(sub_bccs):
                        stack.append(bcc)
                    continue

                sub_rooms = {v: graph.rooms[v] for v in nodes if v in graph.rooms}
                cycles = nx.cycle_basis(sub_g, root=min(nodes))
                found_warp = False
                if cycles:
                    cycles.sort(key=lambda c: (len(c), sorted(c)))
                    for cycle in cycles:
                        p = len(cycle)
                        cycle_vectors: list[tuple[int, int, int]] = []
                        cycle_indep: list[bool] = []
                        cycle_steps_valid = True

                        for i in range(p):
                            u = cycle[i]
                            v = cycle[(i + 1) % p]
                            pair = (min(u, v), max(u, v))
                            edges_between = undirected_edge_map[pair]

                            fwd_edges = [
                                e for e in edges_between if e.src == u and e.dst == v
                            ]
                            edge = fwd_edges[0] if fwd_edges else edges_between[0]
                            reverse = not bool(fwd_edges)

                            try:
                                vec = get_edge_displacement(edge)
                                if reverse:
                                    vec = invert_displacement(vec)
                            except ValueError:
                                cycle_steps_valid = False
                                break
                            cycle_vectors.append(vec)
                            cycle_indep.append(_edge_has_independent_axes(edge))

                        if not cycle_steps_valid:
                            continue

                        expanded_vectors = _expand_cycle_vectors(cycle_vectors, cycle_indep)
                        if not is_euclidean_satisfiable(expanded_vectors):
                            found_warp = True
                            failing_axes = _find_failing_axes(expanded_vectors)
                            candidate_pairs = [
                                (
                                    min(cycle[i], cycle[(i + 1) % p]),
                                    max(cycle[i], cycle[(i + 1) % p]),
                                )
                                for i in range(p)
                            ]
                            best_pair = _select_best_chord_pair(
                                candidate_pairs,
                                undirected_edge_map,
                                incoming_counts,
                                bidir_degree,
                                g,
                                failing_axes=failing_axes,
                                rooms=sub_rooms,
                                active_edges=sub_edges_list,
                                cycle_len=len(cycle),
                                initial_fanout_hubs=initial_fanout_hubs,
                            )
                            edges_to_sever = list(undirected_edge_map[best_pair])
                            _sever_chord_pair(
                                best_pair=best_pair,
                                edges_to_sever=edges_to_sever,
                                failing_axes=failing_axes,
                                virtual_rooms=graph.virtual_rooms,
                                severed_chords=severed_chords,
                                active_edges=list(edges_to_sever),
                                cycle_len=len(cycle),
                                incoming_counts=incoming_counts,
                            )
                            _remove_edges(edges_to_sever)
                            stack.append(nodes)
                            break

                if not found_warp:
                    scc_result = _find_global_axis_warp_cycle_with_axis(
                        sub_rooms, sub_edges_list
                    )
                    if scc_result is None:
                        continue
                    scc_cycle, scc_axis = scc_result
                    candidate_pairs = [
                        (min(e.src, e.dst), max(e.src, e.dst)) for e in scc_cycle
                    ]
                    if len(set(candidate_pairs)) == 1:
                        edge_to_cut = min(
                            scc_cycle,
                            key=lambda e: (
                                1 if (e.metadata and e.metadata.get("external_relationship")) else 0,
                                1 if _is_corridor_edge(e) else 0,
                                e.weight,
                                -e.src,
                                -e.dst,
                                -int(e.direction),
                            ),
                        )
                        severed_chords.append(replace(edge_to_cut, cut=True))
                        _remove_edges([edge_to_cut])
                    else:
                        scc_vectors = _extract_directed_cycle_vectors(
                            scc_cycle, scc_axis
                        )
                        scc_indep = [_edge_has_independent_axes(e) for e in scc_cycle]
                        failing_axes = _find_failing_axes(
                            _expand_cycle_vectors(scc_vectors, scc_indep)
                        )
                        best_pair = _select_best_chord_pair(
                            candidate_pairs,
                            undirected_edge_map,
                            incoming_counts,
                            bidir_degree,
                            g,
                            failing_axes=failing_axes,
                            rooms=sub_rooms,
                            active_edges=sub_edges_list,
                            cycle_len=len(scc_cycle),
                            initial_fanout_hubs=initial_fanout_hubs,
                        )
                        edges_to_sever = list(undirected_edge_map[best_pair])
                        _sever_chord_pair(
                            best_pair=best_pair,
                            edges_to_sever=edges_to_sever,
                            failing_axes=failing_axes,
                            virtual_rooms=graph.virtual_rooms,
                            severed_chords=severed_chords,
                            active_edges=list(edges_to_sever),
                            cycle_len=len(scc_cycle),
                            incoming_counts=incoming_counts,
                        )
                        _remove_edges(edges_to_sever)
                    stack.append(nodes)

        if removed_ids:
            active_edges = [e for e in active_edges if id(e) not in removed_ids]

        _sever_imbalanced_one_way_portals(
            graph.rooms,
            active_edges,
            severed_chords,
            virtual_rooms=graph.virtual_rooms,
            initial_fanout_hubs=initial_fanout_hubs,
        )

        active_edges = _deduplicate_same_ray_entrances(
            graph, active_edges, severed_chords, virtual_only=True
        )

        simplified_graph = LayoutGraph(
            rooms=dict(graph.rooms),
            edges=tuple(active_edges),
            coord_unit=graph.coord_unit,
            virtual_rooms=graph.virtual_rooms,
            axis_constraints=graph.axis_constraints,
        )
        return SimplifiedGraph(
            graph=simplified_graph,
            severed_chords=tuple(severed_chords),
        )


class ChainedSimplifier:
    """Sequentially executes multiple graph simplifiers, accumulating corridors and severed chords."""

    def __init__(self, simplifiers: Sequence[GraphSimplifier]) -> None:
        self.simplifiers = tuple(simplifiers)

    def simplify(
        self,
        graph: LayoutGraph,
        options: LayoutOptions | None = None,
    ) -> SimplifiedGraph:
        """Run all configured simplifiers sequentially on the layout graph."""
        current_graph = graph
        all_corridors: list[CorridorSegment] = []
        all_severed: list[LayoutEdge] = []

        opts = options if options is not None else LayoutOptions()
        for simplifier in self.simplifiers:
            simplified = simplifier.simplify(current_graph, opts)
            current_graph = simplified.graph
            all_corridors.extend(simplified.corridors)
            all_severed.extend(simplified.severed_chords)

        deduped_edges = _deduplicate_same_ray_entrances(
            current_graph,
            list(current_graph.edges),
            all_severed,
            virtual_only=False,
        )
        current_graph = replace(current_graph, edges=tuple(deduped_edges))

        combined = SimplifiedGraph(
            graph=current_graph,
            corridors=tuple(all_corridors),
            severed_chords=tuple(all_severed),
        )
        unsevered = uncompact_severed_corridors(graph, combined)
        if unsevered is not combined:
            post_severed = list(unsevered.severed_chords)
            post_edges = _deduplicate_same_ray_entrances(
                unsevered.graph,
                list(unsevered.graph.edges),
                post_severed,
                virtual_only=False,
            )
            if len(post_edges) != len(unsevered.graph.edges):
                unsevered = SimplifiedGraph(
                    graph=replace(unsevered.graph, edges=tuple(post_edges)),
                    corridors=unsevered.corridors,
                    severed_chords=tuple(post_severed),
                )
        return uncompact_forced_crossing_corridors(graph, unsevered)
