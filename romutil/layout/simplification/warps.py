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
)
from romutil.layout.protocols import GraphSimplifier
from romutil.layout.simplification.hallways import uncompact_forced_crossing_corridors
from romutil.models import Direction
from romutil.types import LayoutOptions

_DIRECTION_OFFSETS: dict[Direction, tuple[int, int, int]] = {
    Direction.north: (0, 1, 0),
    Direction.south: (0, -1, 0),
    Direction.east: (1, 0, 0),
    Direction.west: (-1, 0, 0),
    Direction.up: (0, 0, 1),
    Direction.down: (0, 0, -1),
    Direction.northeast: (1, 1, 0),
    Direction.northwest: (-1, 1, 0),
    Direction.southeast: (1, -1, 0),
    Direction.southwest: (-1, -1, 0),
}


def direction_to_displacement(direction: int | Direction) -> tuple[int, int, int]:
    """Convert an exit direction or integer into a 3D displacement vector (dx, dy, dz).

    Args:
        direction: Direction enum member or integer representation.

    Returns:
        3D unit integer displacement tuple (dx, dy, dz).

    Raises:
        ValueError: If direction is not a recognized Direction value.
    """
    if isinstance(direction, Direction):
        d = direction
    else:
        d = Direction(direction)
    return _DIRECTION_OFFSETS[d]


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


def _deduplicate_virtual_room_entrances(
    graph: LayoutGraph,
    active_edges: list[LayoutEdge],
    severed_chords: list[LayoutEdge],
) -> list[LayoutEdge]:
    """Sever duplicate same-direction incoming edges into virtual anchor rooms."""
    if not graph.virtual_rooms:
        return active_edges

    g = nx.Graph()
    g.add_nodes_from(graph.rooms)
    undirected_edge_map: dict[tuple[int, int], list[LayoutEdge]] = collections.defaultdict(list)
    buckets: dict[tuple[int, int], list[LayoutEdge]] = collections.defaultdict(list)

    for edge in active_edges:
        if edge.src != edge.dst:
            g.add_edge(edge.src, edge.dst)
            pair = (min(edge.src, edge.dst), max(edge.src, edge.dst))
            undirected_edge_map[pair].append(edge)
        if (
            edge.dst in graph.virtual_rooms
            and edge.src in graph.rooms
            and edge.src != edge.dst
        ):
            buckets[(edge.dst, int(edge.direction))].append(edge)

    severed_ids: set[int] = set()
    for v_dst, direction in sorted(buckets):
        bucket_edges = buckets[(v_dst, direction)]
        by_src: dict[int, list[LayoutEdge]] = collections.defaultdict(list)
        for edge in bucket_edges:
            by_src[edge.src].append(edge)
        if len(by_src) < 2:
            continue

        def _source_priority(src: int) -> tuple[bool, int, int, int]:
            pair = (min(src, v_dst), max(src, v_dst))
            pair_edges = undirected_edge_map.get(pair, [])
            bidir_or_corridor = _is_bidirectional_or_corridor(
                pair[0], pair[1], pair_edges
            )
            max_weight = max(e.weight for e in by_src[src])
            deg_src = int(g.degree(src))
            return (bidir_or_corridor, max_weight, deg_src, -src)

        best_src = max(by_src, key=_source_priority)
        for edge in bucket_edges:
            if edge.src != best_src:
                severed_chords.append(replace(edge, cut=True))
                severed_ids.add(id(edge))

    if not severed_ids:
        return active_edges
    return [edge for edge in active_edges if id(edge) not in severed_ids]


def _select_best_chord_pair(
    candidate_pairs: Sequence[tuple[int, int]],
    undirected_edge_map: Mapping[tuple[int, int], Sequence[LayoutEdge]],
    incoming_counts: Mapping[tuple[int, int], int],
    bidir_degree: Mapping[int, int],
    g: nx.Graph,
) -> tuple[int, int]:
    """Select the minimal-impact cycle chord to sever based on reciprocity, weight, and degree."""

    def chord_score(
        pair: tuple[int, int],
    ) -> tuple[int, int, int, int, int, int, int, tuple[int, int]]:
        u_node, v_node = pair
        edges = undirected_edge_map.get(pair, [])
        is_bidirectional = _is_bidirectional_or_corridor(u_node, v_node, edges)
        reciprocity_rank = 1 if is_bidirectional else 0
        min_weight = min((e.weight for e in edges), default=1)
        max_parallel = max(
            (incoming_counts.get((e.dst, e.direction), 0) for e in edges), default=1
        )
        parallel_rank = 0 if max_parallel > 1 else 1
        b_sum = bidir_degree.get(u_node, 0) + bidir_degree.get(v_node, 0)
        deg_sum = int(g.degree(u_node)) + int(g.degree(v_node))
        max_deg = max(int(g.degree(u_node)), int(g.degree(v_node)))
        return (
            reciprocity_rank,
            min_weight,
            parallel_rank,
            -max_parallel,
            b_sum,
            deg_sum,
            max_deg,
            pair,
        )

    return min(candidate_pairs, key=chord_score)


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
    sorted_rooms = sorted(rooms)
    for axis in (0, 1, 2):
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
            try:
                disp = direction_to_displacement(edge.direction)
            except ValueError:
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
        if not contradictions:
            continue

        best_cycle: list[LayoutEdge] | None = None
        best_key: tuple[int, tuple[tuple[int, int, int], ...]] | None = None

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
            key = (
                len(cycle_edges),
                tuple((e.src, e.dst, int(e.direction)) for e in cycle_edges),
            )
            if best_key is None or key < best_key:
                best_key = key
                best_cycle = cycle_edges

        if best_cycle is not None:
            return best_cycle

    return None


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

        # Check for non-Euclidean self-loops (1-cycles)
        for edge in list(active_edges):
            if edge.src == edge.dst:
                try:
                    disp = direction_to_displacement(edge.direction)
                    satisfiable = is_euclidean_satisfiable([disp])
                except ValueError:
                    satisfiable = False
                if not satisfiable:
                    severed_edge = replace(edge, cut=True)
                    severed_chords.append(severed_edge)
                    active_edges.remove(edge)

        # Check for non-Euclidean 2-cycles (antiparallel edges between same pair of rooms)
        pair_to_edges: dict[tuple[int, int], list[LayoutEdge]] = collections.defaultdict(list)
        for edge in active_edges:
            pair = (min(edge.src, edge.dst), max(edge.src, edge.dst))
            pair_to_edges[pair].append(edge)

        for pair, pair_edges in sorted(pair_to_edges.items()):
            if len(pair_edges) < 2:
                continue
            for i in range(len(pair_edges)):
                for j in range(i + 1, len(pair_edges)):
                    e1 = pair_edges[i]
                    e2 = pair_edges[j]
                    if e1 not in active_edges or e2 not in active_edges:
                        continue
                    try:
                        d1 = direction_to_displacement(e1.direction)
                        d2 = direction_to_displacement(e2.direction)
                    except ValueError:
                        continue
                    if e1.src == e2.dst and e1.dst == e2.src:
                        if not is_euclidean_satisfiable([d1, d2]):
                            edge_to_cut = e2 if e2.weight <= e1.weight else e1
                            severed_edge = replace(edge_to_cut, cut=True)
                            severed_chords.append(severed_edge)
                            active_edges.remove(edge_to_cut)

        while True:
            # Construct undirected view of remaining active edges
            g = nx.Graph()
            for vnum in graph.rooms:
                g.add_node(vnum)

            undirected_edge_map: dict[tuple[int, int], list[LayoutEdge]] = (
                collections.defaultdict(list)
            )
            for edge in active_edges:
                if edge.src != edge.dst:
                    g.add_edge(edge.src, edge.dst)
                    pair = (min(edge.src, edge.dst), max(edge.src, edge.dst))
                    undirected_edge_map[pair].append(edge)

            # Count active incoming edges by destination and direction to identify
            # parallel-convergent exits (e.g. multiple distinct rooms entering the same
            # pit sink or transit room along the same cardinal direction).
            incoming_counts: dict[tuple[int, int], int] = collections.defaultdict(int)
            for e in active_edges:
                if e.dst in graph.rooms:
                    incoming_counts[(e.dst, e.direction)] += 1

            # Calculate node degree in reciprocal physical street network
            bidir_degree: dict[int, int] = collections.defaultdict(int)
            for pair, edges in undirected_edge_map.items():
                u_pair, v_pair = pair
                if _is_bidirectional_or_corridor(u_pair, v_pair, edges):
                    bidir_degree[u_pair] += 1
                    bidir_degree[v_pair] += 1

            cycles = _extract_canonical_cycle_basis(g)
            found_warp = False
            if cycles:
                # Deterministic ordering of cycles by length and vertex IDs
                cycles.sort(key=lambda c: (len(c), sorted(c)))

                for cycle in cycles:
                    p = len(cycle)
                    cycle_vectors: list[tuple[int, int, int]] = []
                    cycle_steps_valid = True

                    for i in range(p):
                        u = cycle[i]
                        v = cycle[(i + 1) % p]
                        pair = (min(u, v), max(u, v))
                        edges_between = undirected_edge_map[pair]

                        fwd_edges = [e for e in edges_between if e.src == u and e.dst == v]
                        edge = fwd_edges[0] if fwd_edges else edges_between[0]
                        reverse = not bool(fwd_edges)

                        try:
                            vec = direction_to_displacement(edge.direction)
                            if reverse:
                                vec = (-vec[0], -vec[1], -vec[2])
                        except ValueError:
                            cycle_steps_valid = False
                            break
                        cycle_vectors.append(vec)

                    if not cycle_steps_valid:
                        continue

                    if not is_euclidean_satisfiable(cycle_vectors):
                        found_warp = True

                        # Select minimal chord in the cycle to sever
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
                        )
                        edges_to_sever = list(undirected_edge_map[best_pair])

                        for edge in edges_to_sever:
                            severed_edge = replace(edge, cut=True)
                            severed_chords.append(severed_edge)
                            active_edges.remove(edge)

                        # Recompute cycle basis with the severed chord removed
                        break

            if not found_warp:
                scc_cycle = _find_global_axis_warp_cycle(graph.rooms, active_edges)
                if scc_cycle is None:
                    break
                candidate_pairs = [
                    (min(e.src, e.dst), max(e.src, e.dst)) for e in scc_cycle
                ]
                unique_pairs = set(candidate_pairs)
                if len(unique_pairs) == 1:
                    edge_to_cut = min(
                        scc_cycle,
                        key=lambda e: (
                            1 if _is_corridor_edge(e) else 0,
                            e.weight,
                            -e.src,
                            -e.dst,
                            -int(e.direction),
                        ),
                    )
                    severed_chords.append(replace(edge_to_cut, cut=True))
                    active_edges.remove(edge_to_cut)
                else:
                    best_pair = _select_best_chord_pair(
                        candidate_pairs,
                        undirected_edge_map,
                        incoming_counts,
                        bidir_degree,
                        g,
                    )
                    for edge in list(undirected_edge_map[best_pair]):
                        severed_chords.append(replace(edge, cut=True))
                        active_edges.remove(edge)

        active_edges = _deduplicate_virtual_room_entrances(
            graph, active_edges, severed_chords
        )

        simplified_graph = LayoutGraph(
            rooms=dict(graph.rooms),
            edges=tuple(active_edges),
            coord_unit=graph.coord_unit,
            virtual_rooms=graph.virtual_rooms,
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

        return uncompact_forced_crossing_corridors(
            graph,
            SimplifiedGraph(
                graph=current_graph,
                corridors=tuple(all_corridors),
                severed_chords=tuple(all_severed),
            ),
        )
