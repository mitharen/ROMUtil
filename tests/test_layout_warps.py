"""Comprehensive unit tests for non-Euclidean warp cycle detection and minimal chord severing."""

from __future__ import annotations

from pathlib import Path

import pytest

from romutil.layout import (
    ChainedSimplifier,
    CorridorSegment,
    GraphSimplifier,
    HallwayCompactor,
    LayoutEdge,
    LayoutGraph,
    SimplifiedGraph,
    WarpSeverer,
    direction_to_displacement,
    is_euclidean_satisfiable,
)
from romutil.models import Direction, Exit, Room
from romutil.parser import parse_file
from romutil.types import LayoutOptions, WorldGraph


def _make_room(vnum: int, exits: list[Exit] | None = None) -> Room:
    """Helper to construct a Room with given exits."""
    return Room(
        vnum=vnum,
        name=f"Room {vnum}",
        description="",
        exits=tuple(exits or []),
    )


class TestDirectionToDisplacement:
    """Unit tests for direction_to_displacement."""

    def test_all_enum_directions(self) -> None:
        expected = {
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
        for direction, offset in expected.items():
            assert direction_to_displacement(direction) == offset
            assert direction_to_displacement(int(direction)) == offset

    def test_invalid_direction_raises_value_error(self) -> None:
        with pytest.raises(ValueError):
            direction_to_displacement(-1)
        with pytest.raises(ValueError):
            direction_to_displacement(10)
        with pytest.raises(ValueError):
            direction_to_displacement(99)


class TestIsEuclideanSatisfiable:
    """Unit tests for is_euclidean_satisfiable."""

    def test_empty_cycle(self) -> None:
        assert is_euclidean_satisfiable([]) is False

    def test_single_vector(self) -> None:
        assert is_euclidean_satisfiable([(0, 0, 0)]) is True
        assert is_euclidean_satisfiable([(0, 1, 0)]) is False
        assert is_euclidean_satisfiable([(0, -1, 0)]) is False
        assert is_euclidean_satisfiable([(1, 0, 0)]) is False
        assert is_euclidean_satisfiable([(-1, 0, 0)]) is False
        assert is_euclidean_satisfiable([(0, 0, 1)]) is False
        assert is_euclidean_satisfiable([(0, 0, -1)]) is False

    def test_standard_euclidean_square(self) -> None:
        """Square (N, E, S, W): closes with uniform lengths L_e = 1."""
        square = [(0, 1, 0), (1, 0, 0), (0, -1, 0), (-1, 0, 0)]
        assert is_euclidean_satisfiable(square) is True

    def test_elastic_rectangle(self) -> None:
        """Elastic rectangle (2 North, 1 East, 1 South, 1 West): stretch South to 2."""
        elastic = [(0, 1, 0), (0, 1, 0), (1, 0, 0), (0, -1, 0), (-1, 0, 0)]
        assert is_euclidean_satisfiable(elastic) is True

    def test_non_euclidean_loop_4_north(self) -> None:
        """4 North exits returning to start: purely positive motion on Y."""
        loop = [(0, 1, 0), (0, 1, 0), (0, 1, 0), (0, 1, 0)]
        assert is_euclidean_satisfiable(loop) is False

    def test_3d_warp_loop_pure_up(self) -> None:
        """3D warp loop (pure Up exits forming cycle): purely positive motion on Z."""
        loop = [(0, 0, 1), (0, 0, 1), (0, 0, 1)]
        assert is_euclidean_satisfiable(loop) is False

    def test_axis_aligned_negative_motion_only(self) -> None:
        """Pure negative motion along axes must fail."""
        assert is_euclidean_satisfiable([(0, -1, 0), (0, -1, 0)]) is False
        assert is_euclidean_satisfiable([(-1, 0, 0), (-1, 0, 0)]) is False
        assert is_euclidean_satisfiable([(0, 0, -1), (0, 0, -1)]) is False

    def test_axis_aligned_stretchable_3d(self) -> None:
        """Cycle with 2 Up, 1 Down can stretch Down to 2 to close."""
        vectors = [(0, 0, 1), (0, 0, 1), (0, 0, -1)]
        assert is_euclidean_satisfiable(vectors) is True

    def test_diagonal_satisfiable_cycles(self) -> None:
        """Diagonal loops that close directly or stretch."""
        # Simple diagonal reciprocal
        assert is_euclidean_satisfiable([(1, 1, 0), (-1, -1, 0)]) is True
        # Diagonal couple: NE (1, 1, 0), NW (-1, 1, 0), S (0, -1, 0)
        # Stretches S to 2: (1, 1, 0) + (-1, 1, 0) + 2 * (0, -1, 0) = (0, 0, 0)
        assert is_euclidean_satisfiable([(1, 1, 0), (-1, 1, 0), (0, -1, 0)]) is True
        # NE, NW, 2 S
        assert is_euclidean_satisfiable([(1, 1, 0), (-1, 1, 0), (0, -1, 0), (0, -1, 0)]) is True

    def test_diagonal_unsatisfiable_cycles(self) -> None:
        """Diagonal cycles where axes couple and require non-positive or impossible lengths."""
        # NE, NW, SE: requires L_1 = 0, so no positive solution exists
        assert is_euclidean_satisfiable([(1, 1, 0), (-1, 1, 0), (1, -1, 0)]) is False
        # Vectors strictly inside halfspace x + y > 0
        halfspace = [(1, 0, 0), (0, 1, 0), (-1, 2, 0), (2, -1, 0)]
        assert is_euclidean_satisfiable(halfspace) is False


class TestWarpSeverer:
    """Unit tests for WarpSeverer simplifier."""

    def test_protocol_conformance(self) -> None:
        severer = WarpSeverer()
        assert isinstance(severer, GraphSimplifier)

    def test_empty_graph(self) -> None:
        severer = WarpSeverer()
        empty_lg = LayoutGraph(rooms={}, edges=())
        simplified = severer.simplify(empty_lg, LayoutOptions())
        assert simplified.graph.rooms == {}
        assert simplified.graph.edges == ()
        assert simplified.severed_chords == ()

    def test_graph_without_edges(self) -> None:
        severer = WarpSeverer()
        rooms = {1: _make_room(1), 2: _make_room(2)}
        lg = LayoutGraph(rooms=rooms, edges=())
        simplified = severer.simplify(lg)
        assert simplified.graph.rooms == rooms
        assert simplified.graph.edges == ()
        assert simplified.severed_chords == ()

    def test_non_euclidean_self_loop(self) -> None:
        """Self loop with North exit must be severed."""
        rooms = {1: _make_room(1, [Exit(direction=0, dst_vnum=1)])}
        edges = [LayoutEdge(src=1, dst=1, direction=0)]
        lg = LayoutGraph(rooms=rooms, edges=edges)

        severer = WarpSeverer()
        simplified = severer.simplify(lg)

        assert len(simplified.severed_chords) == 1
        assert simplified.severed_chords[0].src == 1
        assert simplified.severed_chords[0].dst == 1
        assert simplified.severed_chords[0].cut is True
        assert len(simplified.graph.edges) == 0

    def test_self_loop_with_invalid_direction_severed(self) -> None:
        """Self loop with invalid direction must also be severed."""
        rooms = {1: _make_room(1, [Exit(direction=99, dst_vnum=1)])}
        edges = [LayoutEdge(src=1, dst=1, direction=99)]
        lg = LayoutGraph(rooms=rooms, edges=edges)

        severer = WarpSeverer()
        simplified = severer.simplify(lg)

        assert len(simplified.severed_chords) == 1
        assert simplified.severed_chords[0].cut is True

    def test_standard_euclidean_square_no_cuts(self) -> None:
        """Standard Euclidean square (N, E, S, W): 0 chords cut."""
        # 1 -> 2 (East), 2 -> 3 (North), 3 -> 4 (West), 4 -> 1 (South)
        rooms = {
            1: _make_room(1, [Exit(direction=1, dst_vnum=2)]),
            2: _make_room(2, [Exit(direction=0, dst_vnum=3)]),
            3: _make_room(3, [Exit(direction=3, dst_vnum=4)]),
            4: _make_room(4, [Exit(direction=2, dst_vnum=1)]),
        }
        edges = [
            LayoutEdge(src=1, dst=2, direction=1),
            LayoutEdge(src=2, dst=3, direction=0),
            LayoutEdge(src=3, dst=4, direction=3),
            LayoutEdge(src=4, dst=1, direction=2),
        ]
        lg = LayoutGraph(rooms=rooms, edges=edges)

        severer = WarpSeverer()
        simplified = severer.simplify(lg, LayoutOptions())

        assert len(simplified.severed_chords) == 0
        assert len(simplified.graph.edges) == 4

    def test_elastic_rectangle_no_cuts(self) -> None:
        """Elastic rectangle (2 North, 1 East, 1 South, 1 West): 0 chords cut."""
        # 1 -> 2 (North), 2 -> 3 (North), 3 -> 4 (East), 4 -> 5 (South), 5 -> 1 (West)
        rooms = {
            1: _make_room(1, [Exit(direction=0, dst_vnum=2)]),
            2: _make_room(2, [Exit(direction=0, dst_vnum=3)]),
            3: _make_room(3, [Exit(direction=1, dst_vnum=4)]),
            4: _make_room(4, [Exit(direction=2, dst_vnum=5)]),
            5: _make_room(5, [Exit(direction=3, dst_vnum=1)]),
        }
        edges = [
            LayoutEdge(src=1, dst=2, direction=0),
            LayoutEdge(src=2, dst=3, direction=0),
            LayoutEdge(src=3, dst=4, direction=1),
            LayoutEdge(src=4, dst=5, direction=2),
            LayoutEdge(src=5, dst=1, direction=3),
        ]
        lg = LayoutGraph(rooms=rooms, edges=edges)

        severer = WarpSeverer()
        simplified = severer.simplify(lg)

        assert len(simplified.severed_chords) == 0
        assert len(simplified.graph.edges) == 5

    def test_non_euclidean_loop_4_north_severed(self) -> None:
        """Non-Euclidean loop (4 North exits returning to start): exactly 1 chord severed."""
        # 1 -> 2 (North), 2 -> 3 (North), 3 -> 4 (North), 4 -> 1 (North)
        rooms = {
            1: _make_room(1, [Exit(direction=0, dst_vnum=2)]),
            2: _make_room(2, [Exit(direction=0, dst_vnum=3)]),
            3: _make_room(3, [Exit(direction=0, dst_vnum=4)]),
            4: _make_room(4, [Exit(direction=0, dst_vnum=1)]),
        }
        edges = [
            LayoutEdge(src=1, dst=2, direction=0),
            LayoutEdge(src=2, dst=3, direction=0),
            LayoutEdge(src=3, dst=4, direction=0),
            LayoutEdge(src=4, dst=1, direction=0),
        ]
        lg = LayoutGraph(rooms=rooms, edges=edges)

        severer = WarpSeverer()
        simplified = severer.simplify(lg)

        assert len(simplified.severed_chords) == 1
        severed = simplified.severed_chords[0]
        assert severed.cut is True
        assert len(simplified.graph.edges) == 3
        # The remaining edges must form a path (no cycles left)
        assert severed not in simplified.graph.edges

    def test_3d_warp_loop_pure_up_severed(self) -> None:
        """3D warp loop (pure Up exits forming cycle): exactly 1 chord severed."""
        # 1 -> 2 (Up), 2 -> 3 (Up), 3 -> 1 (Up)
        rooms = {
            1: _make_room(1, [Exit(direction=4, dst_vnum=2)]),
            2: _make_room(2, [Exit(direction=4, dst_vnum=3)]),
            3: _make_room(3, [Exit(direction=4, dst_vnum=1)]),
        }
        edges = [
            LayoutEdge(src=1, dst=2, direction=4),
            LayoutEdge(src=2, dst=3, direction=4),
            LayoutEdge(src=3, dst=1, direction=4),
        ]
        lg = LayoutGraph(rooms=rooms, edges=edges)

        severer = WarpSeverer()
        simplified = severer.simplify(lg)

        assert len(simplified.severed_chords) == 1
        severed = simplified.severed_chords[0]
        assert severed.cut is True
        assert len(simplified.graph.edges) == 2

    def test_sever_prefers_non_compacted_edge(self) -> None:
        """WarpSeverer should prefer severing a weight-1 edge over a compacted macro-edge."""
        # Triangle 1 -> 2 (weight 3), 2 -> 3 (weight 1), 3 -> 1 (weight 1), all pure North
        rooms = {
            1: _make_room(1),
            2: _make_room(2),
            3: _make_room(3),
        }
        edges = [
            LayoutEdge(src=1, dst=2, direction=0, weight=3),
            LayoutEdge(src=2, dst=3, direction=0, weight=1),
            LayoutEdge(src=3, dst=1, direction=0, weight=1),
        ]
        lg = LayoutGraph(rooms=rooms, edges=edges)

        severer = WarpSeverer()
        simplified = severer.simplify(lg)

        assert len(simplified.severed_chords) == 1
        severed = simplified.severed_chords[0]
        # Should have severed one of the weight=1 edges, not the weight=3 edge
        assert severed.weight == 1
        assert (severed.src, severed.dst) != (1, 2)

    def test_sever_prefers_peripheral_low_degree_nodes(self) -> None:
        """WarpSeverer should prefer severing a peripheral low-degree chord over higher-degree nodes."""
        # Cycle: 1 - 2 - 3 - 4 - 1 (all pure North)
        # Hubs: 1 and 2 also connect to external nodes 10, 20 (deg 3)
        # Nodes 3 and 4 have degree 2
        rooms = {
            1: _make_room(1),
            2: _make_room(2),
            3: _make_room(3),
            4: _make_room(4),
            10: _make_room(10),
            20: _make_room(20),
        }
        edges = [
            LayoutEdge(src=1, dst=2, direction=0),
            LayoutEdge(src=2, dst=3, direction=0),
            LayoutEdge(src=3, dst=4, direction=0),
            LayoutEdge(src=4, dst=1, direction=0),
            # Branches on 1 and 2
            LayoutEdge(src=1, dst=10, direction=1),
            LayoutEdge(src=2, dst=20, direction=1),
        ]
        lg = LayoutGraph(rooms=rooms, edges=edges)

        severer = WarpSeverer()
        simplified = severer.simplify(lg)

        assert len(simplified.severed_chords) == 1
        severed = simplified.severed_chords[0]
        # (3, 4) has degrees 2+2=4, whereas other cycle edges have 3+2=5 or 3+3=6
        assert {severed.src, severed.dst} == {3, 4}

    def test_bidirectional_loop_severing(self) -> None:
        """Reciprocal edges between endpoints of severed chord are both severed."""
        rooms = {
            1: _make_room(1),
            2: _make_room(2),
            3: _make_room(3),
        }
        # Non-Euclidean pure Up in one direction, pure Down in other
        edges = [
            LayoutEdge(src=1, dst=2, direction=4),
            LayoutEdge(src=2, dst=1, direction=5),
            LayoutEdge(src=2, dst=3, direction=4),
            LayoutEdge(src=3, dst=2, direction=5),
            LayoutEdge(src=3, dst=1, direction=4),
            LayoutEdge(src=1, dst=3, direction=5),
        ]
        lg = LayoutGraph(rooms=rooms, edges=edges)

        severer = WarpSeverer()
        simplified = severer.simplify(lg)

        # One chord pair is severed, which contains 2 directed edges
        assert len(simplified.severed_chords) == 2
        for severed in simplified.severed_chords:
            assert severed.cut is True
            assert severed not in simplified.graph.edges

    def test_reverse_edge_traversal(self) -> None:
        """Cycle where one edge is traversed against its directed orientation."""
        # 1 -> 2 (North), 2 -> 3 (North), 1 -> 3 (South)
        # Undirected cycle: 1 - 2 - 3 - 1
        # Tracing 1 -> 2 (N), 2 -> 3 (N), 3 -> 1 (reverse of 1 -> 3 which is S, so -S = N)
        # Cycle is pure North -> non-Euclidean warp!
        rooms = {
            1: _make_room(1),
            2: _make_room(2),
            3: _make_room(3),
        }
        edges = [
            LayoutEdge(src=1, dst=2, direction=0),
            LayoutEdge(src=2, dst=3, direction=0),
            LayoutEdge(src=1, dst=3, direction=2),
        ]
        lg = LayoutGraph(rooms=rooms, edges=edges)

        severer = WarpSeverer()
        simplified = severer.simplify(lg)

        assert len(simplified.severed_chords) == 1
        assert simplified.severed_chords[0].cut is True

    def test_cycle_with_invalid_direction_skipped(self) -> None:
        """A cycle with an invalid direction is safely skipped."""
        rooms = {1: _make_room(1), 2: _make_room(2), 3: _make_room(3)}
        edges = [
            LayoutEdge(src=1, dst=2, direction=0),
            LayoutEdge(src=2, dst=3, direction=99),  # invalid direction
            LayoutEdge(src=3, dst=1, direction=0),
        ]
        lg = LayoutGraph(rooms=rooms, edges=edges)

        severer = WarpSeverer()
        simplified = severer.simplify(lg)

        # Cycle skipped, 0 severed chords
        assert len(simplified.severed_chords) == 0

    def test_multiple_non_euclidean_warps(self) -> None:
        """Two disjoint non-Euclidean loops both have a chord severed."""
        rooms = {
            1: _make_room(1),
            2: _make_room(2),
            3: _make_room(3),
            10: _make_room(10),
            11: _make_room(11),
            12: _make_room(12),
        }
        edges = [
            # Loop 1: pure North on 1, 2, 3
            LayoutEdge(src=1, dst=2, direction=0),
            LayoutEdge(src=2, dst=3, direction=0),
            LayoutEdge(src=3, dst=1, direction=0),
            # Loop 2: pure Up on 10, 11, 12
            LayoutEdge(src=10, dst=11, direction=4),
            LayoutEdge(src=11, dst=12, direction=4),
            LayoutEdge(src=12, dst=10, direction=4),
        ]
        lg = LayoutGraph(rooms=rooms, edges=edges)

        severer = WarpSeverer()
        simplified = severer.simplify(lg)

        assert len(simplified.severed_chords) == 2
        severed_nodes = [{e.src, e.dst} for e in simplified.severed_chords]
        # One from loop 1, one from loop 2
        assert any(nodes.issubset({1, 2, 3}) for nodes in severed_nodes)
        assert any(nodes.issubset({10, 11, 12}) for nodes in severed_nodes)

    def test_sever_prefers_parallel_convergent_exits_over_through_path(self) -> None:
        """WarpSeverer prioritizes severing parallel-convergent one-way exits entering a common sink."""
        # Collinear through-path: 1 -> 2 (South), 2 -> 3 (South)
        # Parallel drop exits: 1 -> 99 (West), 2 -> 99 (West), 3 -> 99 (West)
        # Non-Euclidean cycles are created: [1, 2, 99], [2, 3, 99].
        # The parallel entries into 99 must be severed instead of through-path edges (1, 2) or (2, 3).
        rooms = {
            1: _make_room(1),
            2: _make_room(2),
            3: _make_room(3),
            99: _make_room(99),
        }
        edges = [
            LayoutEdge(src=1, dst=2, direction=2),
            LayoutEdge(src=2, dst=3, direction=2),
            LayoutEdge(src=1, dst=99, direction=3),
            LayoutEdge(src=2, dst=99, direction=3),
            LayoutEdge(src=3, dst=99, direction=3),
        ]
        lg = LayoutGraph(rooms=rooms, edges=edges)

        severer = WarpSeverer()
        simplified = severer.simplify(lg)

        active_pairs = {(e.src, e.dst) for e in simplified.graph.edges}
        assert (1, 2) in active_pairs
        assert (2, 3) in active_pairs

        severed_pairs = {(e.src, e.dst) for e in simplified.severed_chords}
        assert (1, 99) in severed_pairs or (2, 99) in severed_pairs or (3, 99) in severed_pairs
        assert len(simplified.severed_chords) == 2

    def test_sewer_area_parallel_convergent_pit_chords(self) -> None:
        """Verify parallel drop exits into pit sink 7114 are severed, preserving the eastern ledge."""
        fixtures_dir = Path(__file__).parent / "fixtures" / "areas"
        area = parse_file(fixtures_dir / "sewer.are")
        world_graph = WorldGraph.from_area_data(area)
        layout_graph = LayoutGraph.from_world_graph(world_graph)

        severer = WarpSeverer()
        simplified = severer.simplify(layout_graph)

        severed_pairs = {(c.src, c.dst) for c in simplified.severed_chords}
        assert (7117, 7114) in severed_pairs
        assert (7118, 7114) in severed_pairs
        assert (7119, 7114) in severed_pairs

        active_pairs = {(e.src, e.dst) for e in simplified.graph.edges}
        assert (7116, 7117) in active_pairs
        assert (7117, 7118) in active_pairs
        assert (7118, 7119) in active_pairs
        assert (7119, 7120) in active_pairs


class TestChainedSimplifier:
    """Unit tests for ChainedSimplifier."""

    def test_protocol_conformance(self) -> None:
        chain = ChainedSimplifier([])
        assert isinstance(chain, GraphSimplifier)

    def test_empty_chain(self) -> None:
        chain = ChainedSimplifier([])
        rooms = {1: _make_room(1)}
        lg = LayoutGraph(rooms=rooms, edges=())
        simplified = chain.simplify(lg)
        assert simplified.graph.rooms == rooms
        assert simplified.corridors == ()
        assert simplified.severed_chords == ()

    def test_chain_hallways_and_warps(self) -> None:
        """Combines HallwayCompactor and WarpSeverer: corridors and severed chords both populated."""
        # Corridor: 1 <-> 2 <-> 3 (North / South, room 2 is degree-2 collinear)
        # Warp loop: 10 -> 11 -> 12 -> 10 (pure Up)
        rooms = {
            1: _make_room(1, [Exit(direction=0, dst_vnum=2)]),
            2: _make_room(2, [Exit(direction=2, dst_vnum=1), Exit(direction=0, dst_vnum=3)]),
            3: _make_room(3, [Exit(direction=2, dst_vnum=2)]),
            10: _make_room(10, [Exit(direction=4, dst_vnum=11)]),
            11: _make_room(11, [Exit(direction=4, dst_vnum=12)]),
            12: _make_room(12, [Exit(direction=4, dst_vnum=10)]),
        }
        edges = [
            # Hallway edges
            LayoutEdge(src=1, dst=2, direction=0),
            LayoutEdge(src=2, dst=1, direction=2),
            LayoutEdge(src=2, dst=3, direction=0),
            LayoutEdge(src=3, dst=2, direction=2),
            # Warp loop edges
            LayoutEdge(src=10, dst=11, direction=4),
            LayoutEdge(src=11, dst=12, direction=4),
            LayoutEdge(src=12, dst=10, direction=4),
        ]
        lg = LayoutGraph(rooms=rooms, edges=edges)

        chain = ChainedSimplifier([HallwayCompactor(), WarpSeverer()])
        simplified = chain.simplify(lg, LayoutOptions())

        # Verify corridors populated by HallwayCompactor
        assert len(simplified.corridors) == 1
        corridor = simplified.corridors[0]
        assert corridor.start_vnum == 1
        assert corridor.end_vnum == 3
        assert corridor.intermediate_vnums == (2,)

        # Verify room 2 collapsed from simplified graph
        assert 2 not in simplified.graph.rooms
        assert set(simplified.graph.rooms.keys()) == {1, 3, 10, 11, 12}

        # Verify severed chords populated by WarpSeverer
        assert len(simplified.severed_chords) == 1
        severed = simplified.severed_chords[0]
        assert severed.cut is True
        assert {severed.src, severed.dst}.issubset({10, 11, 12})
        assert severed not in simplified.graph.edges


class TestWarpSevererVirtualAndCanonicalCycles:
    """Verify WarpSeverer virtual-room deduplication, canonical cycle basis, and sentinel handling."""

    def test_virtual_room_dedup_keeps_one_per_direction_and_preserves_virtual_rooms(self) -> None:
        """Hybrid incoming edges (1 --N--> 9000, 2 --E--> 9000, 3 --E--> 9000) keep 1->9000 and best E->9000."""
        rooms = {
            1: _make_room(1),
            2: _make_room(2),
            3: _make_room(3),
            9000: _make_room(9000),
        }
        edges = [
            LayoutEdge(src=1, dst=9000, direction=int(Direction.north)),
            LayoutEdge(src=2, dst=9000, direction=int(Direction.east)),
            LayoutEdge(src=3, dst=9000, direction=int(Direction.east)),
        ]
        lg = LayoutGraph(rooms=rooms, edges=edges, virtual_rooms=frozenset({9000}))

        simplified = WarpSeverer().simplify(lg)
        assert simplified.graph.virtual_rooms == frozenset({9000})
        active = {(e.src, e.dst, e.direction) for e in simplified.graph.edges if not e.cut}
        assert (1, 9000, int(Direction.north)) in active
        assert (2, 9000, int(Direction.east)) in active
        assert (3, 9000, int(Direction.east)) not in active
        assert len(simplified.severed_chords) == 1
        assert simplified.severed_chords[0].src == 3
        assert simplified.severed_chords[0].dst == 9000
        assert simplified.severed_chords[0].cut is True

    def test_virtual_room_dedup_prioritizes_degree_and_weight(self) -> None:
        """Higher-weight and higher-degree sources win over lower-vnum leaves when deduplicating."""
        rooms = {i: _make_room(i) for i in (1, 2, 3, 20, 21, 9000)}
        edges = [
            # Source 2 has higher degree (20, 21) than source 1
            LayoutEdge(src=1, dst=9000, direction=int(Direction.east), weight=1),
            LayoutEdge(src=2, dst=9000, direction=int(Direction.east), weight=1),
            LayoutEdge(src=2, dst=20, direction=int(Direction.south)),
            LayoutEdge(src=2, dst=21, direction=int(Direction.north)),
            # Source 3 has higher weight than source 2
            LayoutEdge(src=3, dst=9000, direction=int(Direction.east), weight=3),
        ]
        lg = LayoutGraph(rooms=rooms, edges=edges, virtual_rooms=frozenset({9000}))
        simplified = WarpSeverer().simplify(lg)

        kept_east = [
            e for e in simplified.graph.edges
            if e.dst == 9000 and e.direction == int(Direction.east) and not e.cut
        ]
        assert len(kept_east) == 1
        assert kept_east[0].src == 3
        severed_srcs = {e.src for e in simplified.severed_chords}
        assert severed_srcs == {1, 2}

    def test_canonical_cycle_basis_invariant_under_added_articulation_wing(self) -> None:
        """Attaching a low-VNUM biconnected articulation wing does not alter warp cuts in another block."""
        # Biconnected warp block on {10, 11, 12, 13}: 10 <-> 11 <-> 12 <-> 13 (Euclidean square) + chord 10 -> 12 (North)
        base_rooms = {v: _make_room(v) for v in (10, 11, 12, 13)}
        base_edges = [
            LayoutEdge(src=10, dst=11, direction=int(Direction.north)),
            LayoutEdge(src=11, dst=10, direction=int(Direction.south)),
            LayoutEdge(src=11, dst=12, direction=int(Direction.east)),
            LayoutEdge(src=12, dst=11, direction=int(Direction.west)),
            LayoutEdge(src=12, dst=13, direction=int(Direction.south)),
            LayoutEdge(src=13, dst=12, direction=int(Direction.north)),
            LayoutEdge(src=13, dst=10, direction=int(Direction.west)),
            LayoutEdge(src=10, dst=13, direction=int(Direction.east)),
            # Non-Euclidean one-way chord creating warp cycles inside {10, 11, 12, 13}
            LayoutEdge(src=10, dst=12, direction=int(Direction.north)),
        ]
        base_lg = LayoutGraph(rooms=base_rooms, edges=base_edges)
        base_cuts = {
            (e.src, e.dst, e.direction)
            for e in WarpSeverer().simplify(base_lg).severed_chords
        }
        assert len(base_cuts) >= 1

        # Attach an unrelated Euclidean biconnected wing with very low VNUMs {1, 2, 3, 4} at articulation 10
        wing_rooms = {**base_rooms, **{v: _make_room(v) for v in (1, 2, 3, 4)}}
        wing_edges = list(base_edges) + [
            LayoutEdge(src=10, dst=1, direction=int(Direction.down)),
            LayoutEdge(src=1, dst=10, direction=int(Direction.up)),
            LayoutEdge(src=1, dst=2, direction=int(Direction.north)),
            LayoutEdge(src=2, dst=1, direction=int(Direction.south)),
            LayoutEdge(src=2, dst=3, direction=int(Direction.east)),
            LayoutEdge(src=3, dst=2, direction=int(Direction.west)),
            LayoutEdge(src=3, dst=4, direction=int(Direction.south)),
            LayoutEdge(src=4, dst=3, direction=int(Direction.north)),
            LayoutEdge(src=4, dst=1, direction=int(Direction.west)),
            LayoutEdge(src=1, dst=4, direction=int(Direction.east)),
        ]
        # Reverse insertion order to verify order independence as well
        wing_lg = LayoutGraph(rooms=wing_rooms, edges=list(reversed(wing_edges)))
        wing_cuts = {
            (e.src, e.dst, e.direction)
            for e in WarpSeverer().simplify(wing_lg).severed_chords
        }
        assert wing_cuts == base_cuts

    def test_negative_sentinel_exits_do_not_sever_cross_area_oneway_chain(self) -> None:
        """Shared -1 sentinel exits across disconnected subgraphs do not sever a one-way connecting chain."""
        # Area A (100 <-> 101 with -1 stub), Area B (200 <-> 201 with -1 stub), linked via 101 -> 300 -> 201
        r100 = _make_room(100, [Exit(Direction.east, 101)])
        r101 = _make_room(
            101,
            [
                Exit(Direction.west, 100),
                Exit(Direction.north, -1),
                Exit(Direction.down, 300),
            ],
        )
        r300 = _make_room(300, [Exit(Direction.down, 201)])
        r201 = _make_room(
            201,
            [
                Exit(Direction.east, 200),
                Exit(Direction.west, -1),
            ],
        )
        r200 = _make_room(200, [Exit(Direction.west, 201)])

        rooms = {r.vnum: r for r in (r100, r101, r300, r201, r200)}
        wg = WorldGraph(rooms=rooms, exits=tuple(ex for r in rooms.values() for ex in r.exits))
        lg = LayoutGraph.from_world_graph(wg)

        simplified = WarpSeverer().simplify(lg)
        assert simplified.severed_chords == ()
        active_pairs = {(e.src, e.dst) for e in simplified.graph.edges if not e.cut}
        assert (101, 300) in active_pairs
        assert (300, 201) in active_pairs


class TestGlobalAxisSccWarpDetection:
    """Verify global per-axis Tarjan SCC warp verification and single-pair parallel edge cuts."""

    def test_global_scc_z_axis_warp_missed_by_cycle_basis(self) -> None:
        """Detects and severs a multi-cycle Z-axis contradiction whose basis cycles are each satisfiable."""
        import networkx as nx

        from romutil.layout.simplification.warps import (
            _extract_canonical_cycle_basis,
            _find_global_axis_warp_cycle,
        )

        rooms = {v: _make_room(v) for v in (1, 2, 3, 4, 5, 6)}
        edges = (
            LayoutEdge(src=1, dst=2, direction=int(Direction.up)),
            LayoutEdge(src=2, dst=3, direction=int(Direction.up)),
            LayoutEdge(src=3, dst=1, direction=int(Direction.down)),
            LayoutEdge(src=1, dst=4, direction=int(Direction.up)),
            LayoutEdge(src=4, dst=5, direction=int(Direction.north)),
            LayoutEdge(src=5, dst=3, direction=int(Direction.south)),
            LayoutEdge(src=2, dst=6, direction=int(Direction.east)),
            LayoutEdge(src=6, dst=4, direction=int(Direction.west)),
        )
        g = nx.Graph()
        g.add_nodes_from(rooms)
        emap: dict[tuple[int, int], list[LayoutEdge]] = {}
        for edge in edges:
            g.add_edge(edge.src, edge.dst)
            emap.setdefault((min(edge.src, edge.dst), max(edge.src, edge.dst)), []).append(edge)

        basis_cycles = _extract_canonical_cycle_basis(g)
        assert len(basis_cycles) == 3
        for cycle in basis_cycles:
            vecs = []
            for idx in range(len(cycle)):
                u, v = cycle[idx], cycle[(idx + 1) % len(cycle)]
                es = emap[(min(u, v), max(u, v))]
                fwd = [e for e in es if e.src == u and e.dst == v]
                chosen = fwd[0] if fwd else es[0]
                disp = direction_to_displacement(chosen.direction)
                if not fwd:
                    disp = (-disp[0], -disp[1], -disp[2])
                vecs.append(disp)
            assert is_euclidean_satisfiable(vecs) is True

        scc_cycle = _find_global_axis_warp_cycle(rooms, edges)
        assert scc_cycle is not None
        assert len(scc_cycle) == 5

        lg = LayoutGraph(rooms=rooms, edges=edges)
        simplified = WarpSeverer().simplify(lg)
        assert len(simplified.severed_chords) == 1
        assert simplified.severed_chords[0].cut is True
        assert _find_global_axis_warp_cycle(rooms, simplified.graph.edges) is None

    def test_global_scc_x_and_y_axis_warps_missed_by_cycle_basis(self) -> None:
        """Detects and resolves multi-cycle X-axis and Y-axis SCC warps missed by single-tree cycle bases."""
        from romutil.layout.simplification.warps import _find_global_axis_warp_cycle

        rooms = {v: _make_room(v) for v in (1, 2, 3, 4, 5, 6)}
        configs = [
            (Direction.east, Direction.west, Direction.north, Direction.south, Direction.up, Direction.down),
            (Direction.north, Direction.south, Direction.east, Direction.west, Direction.up, Direction.down),
        ]
        for d_pos, d_neg, a_pos, a_neg, b_pos, b_neg in configs:
            edges = (
                LayoutEdge(src=1, dst=2, direction=int(d_pos)),
                LayoutEdge(src=2, dst=3, direction=int(d_pos)),
                LayoutEdge(src=3, dst=1, direction=int(d_neg)),
                LayoutEdge(src=1, dst=4, direction=int(d_pos)),
                LayoutEdge(src=4, dst=5, direction=int(a_pos)),
                LayoutEdge(src=5, dst=3, direction=int(a_neg)),
                LayoutEdge(src=2, dst=6, direction=int(b_pos)),
                LayoutEdge(src=6, dst=4, direction=int(b_neg)),
            )
            assert _find_global_axis_warp_cycle(rooms, edges) is not None
            simplified = WarpSeverer().simplify(LayoutGraph(rooms=rooms, edges=edges))
            assert len(simplified.severed_chords) == 1
            assert _find_global_axis_warp_cycle(rooms, simplified.graph.edges) is None

    def test_global_scc_parallel_multi_edge_severs_single_edge_and_preserves_connectivity(self) -> None:
        """Parallel multi-edge contradictions cut only one conflicting edge, keeping endpoints connected."""
        from romutil.layout.simplification.warps import _find_global_axis_warp_cycle

        rooms = {1: _make_room(1), 2: _make_room(2), 3: _make_room(3)}
        # Parallel 1 -> 2 (north) and 1 -> 2 (up) form a 2-edge Y/Z contradiction with zero graph cycles.
        # An additional invalid-direction edge and an extra tree branch 2 -> 3 verify clean handling.
        e_corridor = LayoutEdge(
            src=1,
            dst=2,
            direction=int(Direction.north),
            weight=2,
            metadata={"is_corridor": True},
        )
        e_conflict = LayoutEdge(src=1, dst=2, direction=int(Direction.up), weight=1)
        e_invalid = LayoutEdge(src=2, dst=3, direction=999, weight=1)
        e_branch = LayoutEdge(src=2, dst=3, direction=int(Direction.east), weight=1)

        lg = LayoutGraph(
            rooms=rooms,
            edges=(e_corridor, e_conflict, e_invalid, e_branch),
        )
        assert _find_global_axis_warp_cycle(rooms, lg.edges) is not None

        simplified = WarpSeverer().simplify(lg)
        assert len(simplified.severed_chords) == 1
        assert simplified.severed_chords[0].src == 1
        assert simplified.severed_chords[0].dst == 2
        assert simplified.severed_chords[0].direction == int(Direction.up)
        assert simplified.severed_chords[0].cut is True

        active_1_2 = [e for e in simplified.graph.edges if {e.src, e.dst} == {1, 2} and not e.cut]
        assert len(active_1_2) == 1
        assert active_1_2[0].direction == int(Direction.north)
        assert _find_global_axis_warp_cycle(rooms, simplified.graph.edges) is None


class TestGeneralizedSingleAxisWarpRamps:
    """Verify single-axis warp detection, orthogonal chord preference, and contradiction reduction."""

    @staticmethod
    def _bidir_chain(pairs: list[tuple[int, int, Direction, int]]) -> tuple[LayoutEdge, ...]:
        out: list[LayoutEdge] = []
        for u, v, d, w in pairs:
            out.append(LayoutEdge(src=u, dst=v, direction=int(d), weight=w))
            out.append(LayoutEdge(src=v, dst=u, direction=int(d.invert()), weight=w))
        return tuple(out)

    def test_single_axis_warp_prefers_orthogonal_chord_for_x_y_and_z(self) -> None:
        """All three axes select an orthogonal chord and tag warp_ramp_axes while 3-axis fails return ()."""
        from romutil.layout.simplification.warps import _find_failing_axes

        assert _find_failing_axes([(1, 0, 0)]) == (0,)
        assert _find_failing_axes([(0, -1, 0)]) == (1,)
        assert _find_failing_axes([(0, 0, 2)]) == (2,)
        assert _find_failing_axes([(1, 1, 0)]) == (0, 1)
        assert _find_failing_axes([(1, 1, 1)]) == ()

        rooms = {v: _make_room(v) for v in (1, 2, 3)}
        # Each 3-cycle has one on-axis step (1 <-> 2) and two orthogonal steps along another axis.
        configs = [
            (0, Direction.east, Direction.north),
            (1, Direction.north, Direction.east),
            (2, Direction.down, Direction.east),
        ]
        for expected_axis, primary_dir, ortho_dir in configs:
            edges = self._bidir_chain([
                (1, 2, primary_dir, 1),
                (2, 3, ortho_dir, 1),
                (3, 1, ortho_dir.invert(), 1),
            ])
            simplified = WarpSeverer().simplify(LayoutGraph(rooms=rooms, edges=edges))
            assert len(simplified.severed_chords) == 2
            assert all(c.metadata.get("warp_ramp_axes") == (expected_axis,) for c in simplified.severed_chords)
            uncut_1_2 = [e for e in simplified.graph.edges if not e.cut and {e.src, e.dst} == {1, 2}]
            assert len(uncut_1_2) == 2

        # Multi-axis contradiction (fails on X, Y, and Z simultaneously) does not tag warp_ramp_axes.
        multi_edges = self._bidir_chain([
            (1, 2, Direction.east, 1),
            (2, 3, Direction.north, 1),
            (3, 1, Direction.up, 1),
        ])
        multi_simp = WarpSeverer().simplify(LayoutGraph(rooms=rooms, edges=multi_edges))
        assert len(multi_simp.severed_chords) == 2
        assert all("warp_ramp_axes" not in c.metadata for c in multi_simp.severed_chords)

    def test_scc_contradiction_reduction_beats_degree_sum_and_preserves_delegate(self) -> None:
        """Minimizing remaining axis-k SCC contradictions picks shared orthogonal choke over peripheral loops."""
        from romutil.layout.simplification.warps import (
            _count_axis_contradictions,
            _find_global_axis_warp_cycle,
            _find_global_axis_warp_cycle_with_axis,
        )

        rooms = {v: _make_room(v) for v in range(1, 9)}
        edges = self._bidir_chain([
            (1, 2, Direction.south, 1),
            (2, 5, Direction.down, 1),
            (2, 8, Direction.east, 1),  # raises deg(2) so choke (1, 2) has higher degree sum than loop edges
            (5, 6, Direction.west, 1),
            (6, 7, Direction.north, 1),
            (7, 1, Direction.east, 1),
            (5, 3, Direction.east, 1),
            (3, 4, Direction.north, 1),
            (4, 1, Direction.west, 1),
        ])

        assert _count_axis_contradictions(rooms, edges, 2) > 0
        assert _count_axis_contradictions(rooms, edges, 2, excluded_pair=(1, 2)) == 0
        assert _count_axis_contradictions(rooms, edges, 2, excluded_pair=(6, 7)) > 0

        simplified = WarpSeverer().simplify(LayoutGraph(rooms=rooms, edges=edges))
        severed_pairs = {(min(c.src, c.dst), max(c.src, c.dst)) for c in simplified.severed_chords}
        assert severed_pairs == {(1, 2)}
        assert all(c.metadata.get("warp_ramp_axes") == (2,) for c in simplified.severed_chords)
        assert any(not e.cut and {e.src, e.dst} == {2, 5} for e in simplified.graph.edges)
        assert _find_global_axis_warp_cycle(rooms, simplified.graph.edges) is None
        assert _find_global_axis_warp_cycle_with_axis(rooms, simplified.graph.edges) is None

        # Verify delegate equality when a global warp cycle exists.
        scc_edges = self._bidir_chain([
            (1, 2, Direction.down, 1),
            (2, 3, Direction.east, 1),
            (3, 1, Direction.west, 1),
        ])
        with_ax = _find_global_axis_warp_cycle_with_axis(rooms, scc_edges)
        compat = _find_global_axis_warp_cycle(rooms, scc_edges)
        assert with_ax is not None
        assert with_ax[1] == 2
        assert compat == with_ax[0]

    def test_corridor_warp_ramp_preserves_compacted_metadata(self) -> None:
        """Severing a compacted orthogonal corridor as a warp ramp preserves corridor metadata."""
        rooms = {v: _make_room(v) for v in (1, 2, 3)}
        edges = (
            LayoutEdge(src=1, dst=2, direction=int(Direction.down), weight=3),
            LayoutEdge(src=2, dst=1, direction=int(Direction.up), weight=3),
            LayoutEdge(
                src=2,
                dst=3,
                direction=int(Direction.east),
                weight=2,
                metadata={"is_corridor": True, "corridor_rooms": (99,), "transverse_extent": (1, 1)},
            ),
            LayoutEdge(
                src=3,
                dst=2,
                direction=int(Direction.west),
                weight=2,
                metadata={"is_corridor": True, "corridor_rooms": (99,), "transverse_extent": (1, 1)},
            ),
            LayoutEdge(src=3, dst=1, direction=int(Direction.west), weight=3),
            LayoutEdge(src=1, dst=3, direction=int(Direction.east), weight=3),
        )
        simplified = WarpSeverer().simplify(LayoutGraph(rooms=rooms, edges=edges))
        assert len(simplified.severed_chords) == 2
        assert {(min(c.src, c.dst), max(c.src, c.dst)) for c in simplified.severed_chords} == {(2, 3)}
        for chord in simplified.severed_chords:
            assert chord.metadata.get("warp_ramp_axes") == (2,)
            assert chord.metadata.get("is_corridor") is True
            assert chord.metadata.get("transverse_extent") == (1, 1)

    def test_same_ray_dedup_severs_conflicting_oneway_on_real_room(self) -> None:
        """ChainedSimplifier severs a conflicting one-way entrance along a real room's bidirectional street ray."""
        rooms = {v: _make_room(v) for v in (10, 20, 30)}
        edges = (
            LayoutEdge(src=10, dst=20, direction=int(Direction.east)),
            LayoutEdge(src=20, dst=10, direction=int(Direction.west)),
            # One-way incoming West into 10 occupies the same (10, East) ray as 10 <-> 20
            LayoutEdge(src=30, dst=10, direction=int(Direction.west)),
        )
        simplified = ChainedSimplifier([WarpSeverer()]).simplify(LayoutGraph(rooms=rooms, edges=edges))
        active = {(e.src, e.dst, e.direction) for e in simplified.graph.edges if not e.cut}
        assert (10, 20, int(Direction.east)) in active
        assert (20, 10, int(Direction.west)) in active
        assert (30, 10, int(Direction.west)) not in active
        assert len(simplified.severed_chords) == 1
        assert simplified.severed_chords[0].src == 30
        assert simplified.severed_chords[0].dst == 10
        assert simplified.severed_chords[0].cut is True

    def test_same_ray_dedup_prefers_outgoing_edge_on_real_room(self) -> None:
        """When two one-way edges share a real room ray in ChainedSimplifier, outgoing beats incoming."""
        rooms = {v: _make_room(v) for v in (10, 20, 30)}
        edges = (
            # Both 20 and 30 sit on (10, East), with equal weight and degree; 30 has lower VNUM,
            # but 10 -> 20 is outgoing from center 10 so it takes precedence.
            LayoutEdge(src=10, dst=20, direction=int(Direction.east)),
            LayoutEdge(src=30, dst=10, direction=int(Direction.west)),
        )
        simplified = ChainedSimplifier([WarpSeverer()]).simplify(LayoutGraph(rooms=rooms, edges=edges))
        active = {(e.src, e.dst, e.direction) for e in simplified.graph.edges if not e.cut}
        assert (10, 20, int(Direction.east)) in active
        assert (30, 10, int(Direction.west)) not in active
        assert len(simplified.severed_chords) == 1
        assert simplified.severed_chords[0].src == 30
        assert simplified.severed_chords[0].dst == 10
        assert simplified.severed_chords[0].cut is True

    def test_chained_simplifier_same_ray_dedup_uncompacts_severed_corridor(self) -> None:
        """Same-ray deduplication severing a compacted corridor uncompacts it at the blocked end."""
        # Hub 10 has a weighted bidirectional street 10 <-> 20 (East/West, w=5) plus a
        # compacted corridor 10 <-> [11] <-> 12 (East/West); on ray (10, East), 20 outranks
        # 12 by weight, so the compacted corridor is severed and uncompacted with 10 <-> 11
        # cut (since (10, East) is occupied while (12, West) is free).
        rooms = {v: _make_room(v) for v in (10, 11, 12, 20)}
        edges = (
            LayoutEdge(src=10, dst=20, direction=int(Direction.east), weight=5),
            LayoutEdge(src=20, dst=10, direction=int(Direction.west), weight=5),
            LayoutEdge(src=10, dst=11, direction=int(Direction.east), weight=1),
            LayoutEdge(src=11, dst=10, direction=int(Direction.west), weight=1),
            LayoutEdge(src=11, dst=12, direction=int(Direction.east), weight=1),
            LayoutEdge(src=12, dst=11, direction=int(Direction.west), weight=1),
        )
        simplified = ChainedSimplifier([HallwayCompactor(), WarpSeverer()]).simplify(
            LayoutGraph(rooms=rooms, edges=edges)
        )
        assert 11 in simplified.graph.rooms
        assert simplified.corridors == ()
        active = {(e.src, e.dst) for e in simplified.graph.edges if not e.cut}
        assert (10, 20) in active and (20, 10) in active
        assert (11, 12) in active and (12, 11) in active
        assert (10, 11) not in active and (11, 10) not in active
        assert {(e.src, e.dst) for e in simplified.severed_chords} == {(10, 11), (11, 10)}


class TestZImbalancedOneWayPortalSevering:
    """Unit tests for Z-imbalanced one-way portal severing and ladder rung preservation."""

    @staticmethod
    def _bidir(u: int, v: int, direction: Direction) -> tuple[LayoutEdge, LayoutEdge]:
        return (
            LayoutEdge(src=u, dst=v, direction=int(direction), weight=1),
            LayoutEdge(src=v, dst=u, direction=int(direction.invert()), weight=1),
        )

    def test_z_imbalanced_cyclic_one_way_portal_severed(self) -> None:
        """A planar 1-way shortcut closing a long Z-imbalanced cycle (girth >= 10, |dz| >= 3) is severed."""
        rooms = {v: _make_room(v) for v in range(1, 15)}
        edges: list[LayoutEdge] = []
        # 1..5 descend 4 Z levels; 5..13 traverse a planar loop; 13..14 climbs 1 Z level.
        for u, v in ((1, 2), (2, 3), (3, 4), (4, 5)):
            edges.extend(self._bidir(u, v, Direction.down))
        for u, v in ((5, 6), (6, 7), (7, 8), (8, 9)):
            edges.extend(self._bidir(u, v, Direction.east))
        edges.extend(self._bidir(9, 10, Direction.north))
        for u, v in ((10, 11), (11, 12), (12, 13)):
            edges.extend(self._bidir(u, v, Direction.west))
        edges.extend(self._bidir(13, 14, Direction.up))
        # One-way planar portal 14 -> South -> 1 closes the cycle across |cycle_dz| == 3, girth == 13.
        portal = LayoutEdge(src=14, dst=1, direction=int(Direction.south), weight=1)
        edges.append(portal)

        simplified = WarpSeverer().simplify(LayoutGraph(rooms=rooms, edges=tuple(edges)))
        active = {(e.src, e.dst) for e in simplified.graph.edges if not e.cut}
        assert (14, 1) not in active
        assert len(simplified.severed_chords) == 1
        assert simplified.severed_chords[0].src == 14
        assert simplified.severed_chords[0].dst == 1
        assert simplified.severed_chords[0].cut is True

    def test_collinear_deg2_one_way_ladder_rung_preserved(self) -> None:
        """A collinear degree-2 one-way ladder rung is preserved even inside a long Z-imbalanced cycle."""
        rooms = {v: _make_room(v) for v in range(1, 15)}
        edges: list[LayoutEdge] = []
        # Vertical shaft 1 <-> 2 -> 3 <-> 4 <-> 5 where (2 -> 3) is a 1-way collinear rung.
        edges.extend(self._bidir(1, 2, Direction.down))
        edges.append(LayoutEdge(src=2, dst=3, direction=int(Direction.down), weight=1))
        edges.extend(self._bidir(3, 4, Direction.down))
        edges.extend(self._bidir(4, 5, Direction.down))
        # Long planar return path plus 1 bidirectional Up step 14 <-> 1.
        for u, v in ((5, 6), (6, 7), (7, 8), (8, 9)):
            edges.extend(self._bidir(u, v, Direction.east))
        edges.extend(self._bidir(9, 10, Direction.north))
        for u, v in ((10, 11), (11, 12), (12, 13)):
            edges.extend(self._bidir(u, v, Direction.west))
        edges.extend(self._bidir(13, 14, Direction.south))
        edges.extend(self._bidir(14, 1, Direction.up))

        simplified = WarpSeverer().simplify(LayoutGraph(rooms=rooms, edges=tuple(edges)))
        active = {(e.src, e.dst) for e in simplified.graph.edges if not e.cut}
        assert (2, 3) in active
        assert simplified.severed_chords == ()

    def test_z_imbalanced_portal_girth_and_dz_boundaries(self) -> None:
        """One-way portals below girth 10 or |cycle_dz| < 3 are not severed."""
        # Case 1: girth == 9 (< 10) even with |cycle_dz| == 3 (rooms 1..10, 9 edges in alt path)
        rooms_short = {v: _make_room(v) for v in range(1, 11)}
        edges_short: list[LayoutEdge] = []
        for u, v in ((1, 2), (2, 3), (3, 4), (4, 5)):
            edges_short.extend(self._bidir(u, v, Direction.down))
        edges_short.extend(self._bidir(5, 6, Direction.east))
        edges_short.extend(self._bidir(6, 7, Direction.north))
        edges_short.extend(self._bidir(7, 8, Direction.west))
        edges_short.extend(self._bidir(8, 9, Direction.up))
        edges_short.extend(self._bidir(9, 10, Direction.east))
        edges_short.append(
            LayoutEdge(src=10, dst=1, direction=int(Direction.south), weight=1)
        )
        simplified_short = WarpSeverer().simplify(
            LayoutGraph(rooms=rooms_short, edges=tuple(edges_short))
        )
        assert simplified_short.severed_chords == ()

        # Case 2: girth >= 10 with |cycle_dz| == 2 (< 3)
        rooms_small_dz = {v: _make_room(v) for v in range(1, 15)}
        edges_small_dz: list[LayoutEdge] = []
        for u, v in ((1, 2), (2, 3), (3, 4)):
            edges_small_dz.extend(self._bidir(u, v, Direction.down))
        for u, v in ((4, 5), (5, 6), (6, 7), (7, 8), (8, 9)):
            edges_small_dz.extend(self._bidir(u, v, Direction.east))
        edges_small_dz.extend(self._bidir(9, 10, Direction.north))
        for u, v in ((10, 11), (11, 12), (12, 13)):
            edges_small_dz.extend(self._bidir(u, v, Direction.west))
        edges_small_dz.extend(self._bidir(13, 14, Direction.up))
        edges_small_dz.append(
            LayoutEdge(src=14, dst=1, direction=int(Direction.south), weight=1)
        )
        simplified_small_dz = WarpSeverer().simplify(
            LayoutGraph(rooms=rooms_small_dz, edges=tuple(edges_small_dz))
        )
        assert simplified_small_dz.severed_chords == ()


class TestMultiAxisWarpRampsAndImbalancedPortals:
    """Tests for multi-axis warp ramp tagging and axis-uniform imbalanced portals."""

    @staticmethod
    def _build_graph(
        vnums: list[int],
        edges: list[tuple[int, int, Direction, int, bool]],
        virtual_rooms: frozenset[int] = frozenset(),
    ) -> LayoutGraph:
        from romutil.layout.ir import LayoutEdge, LayoutGraph
        from romutil.models import Room

        rooms = {
            v: Room(vnum=v, name=f"Room {v}", description="", exits=())
            for v in vnums
        }
        layout_edges: list[LayoutEdge] = []
        for u, v, d, w, bidir in edges:
            layout_edges.append(
                LayoutEdge(src=u, dst=v, direction=int(d), weight=w)
            )
            if bidir:
                layout_edges.append(
                    LayoutEdge(src=v, dst=u, direction=int(d.invert()), weight=w)
                )
        return LayoutGraph(
            rooms=rooms,
            edges=layout_edges,
            virtual_rooms=virtual_rooms,
        )

    def test_find_failing_axes_multi_and_three_axis_cases(self) -> None:
        from romutil.layout.simplification.warps import _find_failing_axes

        assert _find_failing_axes([(1, 1, 0), (2, 1, 0)]) == (0, 1)
        assert _find_failing_axes([(-1, 0, 2), (-2, 0, 1)]) == (0, 2)
        assert _find_failing_axes([(1, 1, 1), (1, 2, 1)]) == ()
        assert _find_failing_axes([(1, 1, 0), (-1, 1, 0)]) == (1,)

    def test_warp_ramp_chord_normalizes_axes_tuple(self) -> None:
        from romutil.layout.ir import WarpRampChord

        chord = WarpRampChord(
            src=5,
            dst=2,
            direction=int(Direction.up),
            warp_ramp_axes=(2, 0, 2),
        )
        assert chord.warp_ramp_axes == (0, 2)

    def test_two_axis_warp_cycle_tags_both_axes_and_three_axis_skips(self) -> None:
        from romutil.layout.simplification.warps import WarpSeverer

        # 5-cycle failing on X (+2) and Y (+1) while Z sums to 0 (+1 - 1).
        # Leaf stubs on rooms 1 and 5 bias degree tie-breakers toward (3, 4).
        graph_2ax = self._build_graph(
            [1, 2, 3, 4, 5, 101, 102, 103, 104],
            [
                (1, 2, Direction.east, 1, True),
                (2, 3, Direction.north, 1, True),
                (3, 4, Direction.up, 1, True),
                (4, 5, Direction.east, 1, True),
                (5, 1, Direction.down, 1, True),
                (1, 101, Direction.west, 1, True),
                (1, 102, Direction.south, 1, True),
                (5, 103, Direction.north, 1, True),
                (5, 104, Direction.south, 1, True),
            ],
        )
        res_2ax = WarpSeverer().simplify(graph_2ax)
        ramp_chords = [
            e
            for e in res_2ax.severed_chords
            if e.metadata and e.metadata.get("warp_ramp_axes")
        ]
        assert ramp_chords
        assert all(e.metadata["warp_ramp_axes"] == (0, 1) for e in ramp_chords)
        assert {(e.src, e.dst) for e in ramp_chords} == {(3, 4), (4, 3)}

        # 3-cycle failing simultaneously on X, Y, and Z cannot be repaired.
        graph_3ax = self._build_graph(
            [1, 2, 3],
            [
                (1, 2, Direction.east, 1, True),
                (2, 3, Direction.north, 1, True),
                (3, 1, Direction.up, 1, True),
            ],
        )
        res_3ax = WarpSeverer().simplify(graph_3ax)
        assert res_3ax.severed_chords
        assert all(
            not (e.metadata and e.metadata.get("warp_ramp_axes"))
            for e in res_3ax.severed_chords
        )

    def test_short_non_convergent_one_way_ramp_vs_convergent_and_long_cycles(
        self,
    ) -> None:
        from romutil.layout.simplification.warps import WarpSeverer

        # Short (len=4 <= 6), non-convergent (incoming == 1) 1-way Up edge
        # orthogonal to the failing X axis (+2) receives warp_ramp_axes=(0,).
        short_nonconv = self._build_graph(
            [1, 2, 3, 4],
            [
                (1, 2, Direction.up, 1, False),
                (2, 3, Direction.east, 1, True),
                (3, 4, Direction.east, 1, True),
                (4, 1, Direction.down, 1, True),
            ],
        )
        res_short = WarpSeverer().simplify(short_nonconv)
        assert [(e.src, e.dst) for e in res_short.severed_chords] == [(1, 2)]
        assert res_short.severed_chords[0].metadata is not None
        assert res_short.severed_chords[0].metadata.get("warp_ramp_axes") == (0,)

        # Adding another incoming Up portal into room 2 makes (2, Up) convergent.
        convergent = self._build_graph(
            [1, 2, 3, 4, 99],
            [
                (1, 2, Direction.up, 1, False),
                (99, 2, Direction.up, 1, False),
                (2, 3, Direction.east, 1, True),
                (3, 4, Direction.east, 1, True),
                (4, 1, Direction.down, 1, True),
            ],
        )
        res_conv = WarpSeverer().simplify(convergent)
        assert [(e.src, e.dst) for e in res_conv.severed_chords] == [(1, 2)]
        assert not (
            res_conv.severed_chords[0].metadata
            and res_conv.severed_chords[0].metadata.get("warp_ramp_axes")
        )

        # Long cycle (len=7 > 6) keeps its 1-way Up edge untagged.
        long_cycle = self._build_graph(
            [1, 2, 3, 4, 5, 6, 7],
            [
                (1, 2, Direction.up, 1, False),
                (2, 3, Direction.east, 1, True),
                (3, 4, Direction.east, 1, True),
                (4, 5, Direction.east, 1, True),
                (5, 6, Direction.east, 1, True),
                (6, 7, Direction.east, 1, True),
                (7, 1, Direction.down, 1, True),
            ],
        )
        res_long = WarpSeverer().simplify(long_cycle)
        assert [(e.src, e.dst) for e in res_long.severed_chords] == [(1, 2)]
        assert not (
            res_long.severed_chords[0].metadata
            and res_long.severed_chords[0].metadata.get("warp_ramp_axes")
        )

    @pytest.mark.parametrize(
        ("primary_pos", "primary_neg", "ortho_pos", "ortho_neg"),
        [
            (Direction.east, Direction.west, Direction.north, Direction.south),
            (Direction.north, Direction.south, Direction.east, Direction.west),
            (Direction.up, Direction.down, Direction.east, Direction.west),
        ],
    )
    def test_imbalanced_one_way_portal_severed_uniformly_across_axes(
        self,
        primary_pos: Direction,
        primary_neg: Direction,
        ortho_pos: Direction,
        ortho_neg: Direction,
    ) -> None:
        from romutil.layout.simplification.warps import WarpSeverer

        # Girth-12 spine: +6 primary, +3 ortho, -3 ortho, plus 1-way -1 primary return.
        # Both + and - exist along primary and ortho so basis-cycle check accepts it,
        # leaving imbalanced 1-way portal detection (6 vs 1) to sever (12, 0).
        edges: list[tuple[int, int, Direction, int, bool]] = []
        for idx in range(6):
            edges.append((idx, idx + 1, primary_pos, 1, True))
        for idx in range(6, 9):
            edges.append((idx, idx + 1, ortho_pos, 1, True))
        for idx in range(9, 12):
            edges.append((idx, idx + 1, ortho_neg, 1, True))
        edges.append((12, 0, primary_neg, 1, False))

        graph = self._build_graph(list(range(13)), edges)
        res = WarpSeverer().simplify(graph)
        assert [(e.src, e.dst) for e in res.severed_chords] == [(12, 0)]

        # Virtual endpoints must never be severed by imbalanced portal pruning.
        virtual_graph = self._build_graph(
            list(range(13)), edges, virtual_rooms=frozenset({12})
        )
        res_virt = WarpSeverer().simplify(virtual_graph)
        assert res_virt.severed_chords == ()

    def test_stretched_on_axis_corridor_ledge_two_vs_five_is_preserved(self) -> None:
        from romutil.layout.simplification.warps import WarpSeverer

        # 5 positive East steps balanced against 2 negative West steps (ratio 5/2 < 4)
        # across a girth-10 spine must remain unsevered.
        edges: list[tuple[int, int, Direction, int, bool]] = []
        for idx in range(5):
            edges.append((idx, idx + 1, Direction.east, 1, True))
        for idx in range(5, 7):
            edges.append((idx, idx + 1, Direction.north, 1, True))
        for idx in range(7, 9):
            edges.append((idx, idx + 1, Direction.south, 1, True))
        edges.append((9, 10, Direction.west, 1, True))
        edges.append((10, 0, Direction.west, 1, False))

        graph = self._build_graph(list(range(11)), edges)
        res = WarpSeverer().simplify(graph)
        assert res.severed_chords == ()


class TestLongCycleTeleportPortalAndBccSevering:
    """Tests for long-cycle teleport portal selection, fan-out hubs, and BCC helpers."""

    @staticmethod
    def _build_graph(
        vnums: list[int],
        edges: list[tuple[int, int, Direction, int, bool]],
    ) -> LayoutGraph:
        rooms = {v: _make_room(v) for v in vnums}
        layout_edges: list[LayoutEdge] = []
        for u, v, d, w, bidir in edges:
            layout_edges.append(
                LayoutEdge(src=u, dst=v, direction=int(d), weight=w)
            )
            if bidir:
                layout_edges.append(
                    LayoutEdge(src=v, dst=u, direction=int(d.invert()), weight=w)
                )
        return LayoutGraph(rooms=rooms, edges=layout_edges)

    def test_long_cycle_recall_chain_severs_hub_portal_not_passage(self) -> None:
        """On a >= 10 cycle with a 1-way passage chain into a hub, the hub-incident recall edge is severed."""
        # Hub 100 has 3 extra bidirectional spurs (101..103) and anchors a 12-cycle:
        # 100 <-> 10 (Up), 10 <-> 11 (Up), 11..18 (East, 7 steps),
        # then 1-way chain 18 -> 20 (West), 20 -> 21 (West), 21 -> 100 (Up).
        # Pure positive Z (+3) fails Euclidean closure; (21, 100) must sever over (18, 20) or (20, 21).
        edges: list[tuple[int, int, Direction, int, bool]] = [
            (100, 101, Direction.south, 1, True),
            (100, 102, Direction.north, 1, True),
            (100, 103, Direction.west, 1, True),
            (100, 10, Direction.up, 1, True),
            (10, 11, Direction.up, 1, True),
            (11, 12, Direction.east, 1, True),
            (12, 13, Direction.east, 1, True),
            (13, 14, Direction.east, 1, True),
            (14, 15, Direction.east, 1, True),
            (15, 16, Direction.east, 1, True),
            (16, 17, Direction.east, 1, True),
            (17, 18, Direction.east, 1, True),
            (18, 20, Direction.west, 1, False),
            (20, 21, Direction.west, 1, False),
            (21, 100, Direction.up, 1, False),
        ]
        vnums = [100, 101, 102, 103, *range(10, 19), 20, 21]
        res = WarpSeverer().simplify(self._build_graph(vnums, edges))

        severed_pairs = {(e.src, e.dst) for e in res.severed_chords}
        active_pairs = {(e.src, e.dst) for e in res.graph.edges if not e.cut}
        assert severed_pairs == {(21, 100)}
        assert (18, 20) in active_pairs
        assert (20, 21) in active_pairs

    def test_long_cycle_prefers_high_degree_drop_over_low_degree_doorway(self) -> None:
        """On a >= 10 non-Euclidean cycle, a high-degree interior drop severs ahead of a low-degree doorway."""
        # Hub 100 (with 4 spurs) <-> 110 (Up), 1-way doorway 110 -> 120 (North),
        # planar Area B spine 120..127 (East/South), 1-way drop 127 -> 100 (Up).
        # Cycle length is 10 with pure positive Z; (127, 100) has max_deg=6 vs doorway (110, 120) max_deg=2.
        edges: list[tuple[int, int, Direction, int, bool]] = [
            (100, 101, Direction.west, 1, True),
            (100, 102, Direction.south, 1, True),
            (100, 103, Direction.east, 1, True),
            (100, 104, Direction.north, 1, True),
            (100, 110, Direction.up, 1, True),
            (110, 120, Direction.north, 1, False),
            (120, 121, Direction.east, 1, True),
            (121, 122, Direction.east, 1, True),
            (122, 123, Direction.east, 1, True),
            (123, 124, Direction.south, 1, True),
            (124, 125, Direction.west, 1, True),
            (125, 126, Direction.west, 1, True),
            (126, 127, Direction.west, 1, True),
            (127, 100, Direction.up, 1, False),
        ]
        vnums = [100, 101, 102, 103, 104, 110, *range(120, 128)]
        res = WarpSeverer().simplify(self._build_graph(vnums, edges))

        assert {(e.src, e.dst) for e in res.severed_chords} == {(127, 100)}
        assert (110, 120) in {(e.src, e.dst) for e in res.graph.edges if not e.cut}

    def test_divergent_one_way_fanout_hub_severs_all_outgoing_keeps_entry(self) -> None:
        """A zero-bidirectional >=3-way teleport hub severs all outgoing portals while retaining its entry."""
        # Spine hub 10 connects three long loops back through teleport hub 500 (entry 10 -> 500):
        # 1) 1..10 spine (1..5 Down, 5..10 East) with 500 -> 1 (Down): 11-cycle failing Z.
        # 2) 10..19 spine (10..14 East, 14..19 North) with 500 -> 19 (South): 11-cycle failing Y.
        # 3) 10 -> 20 (North) -> 21..22 (West) -> 23..30 (South, 8 steps) -> 31..33 (East) with 500 -> 33 (North):
        #    girth-15 balanced-sign loop caught by imbalanced portal pruning (+Y=10 vs -Y=2).
        edges: list[tuple[int, int, Direction, int, bool]] = [
            # Entry to divergent hub 500
            (10, 500, Direction.south, 1, False),
            # Wing 1 (Z-failing 11-cycle)
            (1, 2, Direction.down, 1, True),
            (2, 3, Direction.down, 1, True),
            (3, 4, Direction.down, 1, True),
            (4, 5, Direction.down, 1, True),
            (5, 6, Direction.east, 1, True),
            (6, 7, Direction.east, 1, True),
            (7, 8, Direction.east, 1, True),
            (8, 9, Direction.east, 1, True),
            (9, 10, Direction.east, 1, True),
            (500, 1, Direction.down, 1, False),
            # Wing 2 (Y-failing 11-cycle)
            (10, 11, Direction.east, 1, True),
            (11, 12, Direction.east, 1, True),
            (12, 13, Direction.east, 1, True),
            (13, 14, Direction.east, 1, True),
            (14, 15, Direction.north, 1, True),
            (15, 16, Direction.north, 1, True),
            (16, 17, Direction.north, 1, True),
            (17, 18, Direction.north, 1, True),
            (18, 19, Direction.north, 1, True),
            (500, 19, Direction.south, 1, False),
            # Wing 3 (Y-imbalanced long cycle: +Y=10 vs -Y=2)
            (10, 20, Direction.north, 1, True),
            (20, 21, Direction.west, 1, True),
            (21, 22, Direction.west, 1, True),
            (22, 23, Direction.south, 1, True),
            (23, 24, Direction.south, 1, True),
            (24, 25, Direction.south, 1, True),
            (25, 26, Direction.south, 1, True),
            (26, 27, Direction.south, 1, True),
            (27, 28, Direction.south, 1, True),
            (28, 29, Direction.south, 1, True),
            (29, 30, Direction.south, 1, True),
            (30, 31, Direction.east, 1, True),
            (31, 32, Direction.east, 1, True),
            (32, 33, Direction.east, 1, True),
            (500, 33, Direction.north, 1, False),
        ]
        vnums = [*range(1, 34), 500]
        res = WarpSeverer().simplify(self._build_graph(vnums, edges))

        severed_pairs = {(e.src, e.dst) for e in res.severed_chords}
        active_pairs = {(e.src, e.dst) for e in res.graph.edges if not e.cut}
        assert severed_pairs == {(500, 1), (500, 19), (500, 33)}
        assert (10, 500) in active_pairs

    def test_long_cycle_preserves_local_one_way_with_short_alt_path(self) -> None:
        """A long cycle severs its non-local portal rather than a local high-degree drop with a <= 9 hop detour."""
        # Long 12-cycle failing on Z:
        # 1..3 (Up), 3..8 (East), local 1-way drop 8 -> 9 with 4-hop Euclidean detour 8..40..42..9,
        # 9..12 (West), cross-region 1-way portal 12 -> 1 (Up).
        # Extra spurs on 8 and 9 give (8, 9) higher degree than (12, 1), yet (8, 9) has a
        # 4-hop alternative path while (12, 1) does not, so (12, 1) must be severed.
        edges: list[tuple[int, int, Direction, int, bool]] = [
            (1, 2, Direction.up, 1, True),
            (2, 3, Direction.up, 1, True),
            (3, 4, Direction.east, 1, True),
            (4, 5, Direction.east, 1, True),
            (5, 6, Direction.east, 1, True),
            (6, 7, Direction.east, 1, True),
            (7, 8, Direction.east, 1, True),
            # Local 1-way step 8 -> 9 (North) with valid 4-hop Euclidean detour 8..40..42..9
            (8, 9, Direction.north, 1, False),
            (8, 40, Direction.east, 1, True),
            (40, 41, Direction.north, 1, True),
            (41, 42, Direction.west, 1, True),
            (42, 9, Direction.west, 1, True),
            # Extra spurs raising deg(8) and deg(9) above deg(12)/deg(1)
            (8, 81, Direction.south, 1, True),
            (8, 82, Direction.down, 1, True),
            (9, 91, Direction.north, 1, True),
            (9, 92, Direction.up, 1, True),
            # Return and cross-region warp portal 12 -> 1 (Up)
            (9, 10, Direction.west, 1, True),
            (10, 11, Direction.west, 1, True),
            (11, 12, Direction.west, 1, True),
            (12, 1, Direction.up, 1, False),
        ]
        vnums = [*range(1, 13), 40, 41, 42, 81, 82, 91, 92]
        res = WarpSeverer().simplify(self._build_graph(vnums, edges))

        assert {(e.src, e.dst) for e in res.severed_chords} == {(12, 1)}
        assert (8, 9) in {(e.src, e.dst) for e in res.graph.edges if not e.cut}

    def test_short_cycle_still_severs_peripheral_and_helper_boundaries(self) -> None:
        """Short cycles (< 10) retain peripheral severing, and new helpers enforce exact boundary guards."""
        import networkx as nx
        from romutil.layout.simplification.warps import (
            _find_divergent_one_way_hubs,
            _has_short_alternative_path,
            _pair_needs_parallel_scc,
        )

        # Short 4-cycle (1 -> 2 -> 3 -> 4 -> 1) with hubs at 1 and 2 still severs peripheral (3, 4)
        short_edges: list[tuple[int, int, Direction, int, bool]] = [
            (1, 2, Direction.north, 1, False),
            (2, 3, Direction.north, 1, False),
            (3, 4, Direction.north, 1, False),
            (4, 1, Direction.north, 1, False),
            (1, 10, Direction.east, 1, True),
            (1, 11, Direction.west, 1, True),
            (2, 20, Direction.east, 1, True),
            (2, 21, Direction.west, 1, True),
        ]
        res_short = WarpSeverer().simplify(
            self._build_graph([1, 2, 3, 4, 10, 11, 20, 21], short_edges)
        )
        assert {(e.src, e.dst) for e in res_short.severed_chords} == {(3, 4)}

        # _pair_needs_parallel_scc boundary cases
        assert _pair_needs_parallel_scc([LayoutEdge(1, 2, int(Direction.north))]) is False
        assert (
            _pair_needs_parallel_scc(
                [
                    LayoutEdge(1, 2, int(Direction.north)),
                    LayoutEdge(2, 1, int(Direction.south)),
                ]
            )
            is False
        )
        assert (
            _pair_needs_parallel_scc(
                [
                    LayoutEdge(1, 2, int(Direction.north)),
                    LayoutEdge(1, 2, int(Direction.east)),
                ]
            )
            is True
        )
        assert (
            _pair_needs_parallel_scc(
                [
                    LayoutEdge(1, 2, int(Direction.north)),
                    LayoutEdge(2, 1, int(Direction.south)),
                    LayoutEdge(1, 2, int(Direction.up)),
                ]
            )
            is True
        )

        # _has_short_alternative_path within vs beyond cutoff
        path_g = nx.path_graph([1, 2, 3, 4, 5])
        path_g.add_edge(1, 5)
        assert _has_short_alternative_path(path_g, 1, 5, max_hops=4) is True
        assert _has_short_alternative_path(path_g, 1, 5, max_hops=3) is False
        assert _has_short_alternative_path(path_g, 1, 1, max_hops=5) is False
        assert _has_short_alternative_path(path_g, 1, 999, max_hops=5) is False

        # _find_divergent_one_way_hubs requires bdeg == 0 and >= 3 distinct destinations
        umap = {
            (1, 2): [LayoutEdge(1, 2, 0)],
            (1, 3): [LayoutEdge(1, 3, 1)],
            (1, 4): [LayoutEdge(1, 4, 2)],
            (10, 2): [LayoutEdge(10, 2, 0)],
            (10, 3): [LayoutEdge(10, 3, 1)],
            (10, 4): [LayoutEdge(10, 4, 2)],
            (20, 2): [LayoutEdge(20, 2, 0), LayoutEdge(20, 2, 1)],
            (20, 3): [LayoutEdge(20, 3, 2)],
        }
        hubs = _find_divergent_one_way_hubs(umap, {1: 0, 10: 1, 20: 0})
        assert hubs == frozenset({1})


class TestMultiAxisLongGirthPortalSevering:
    """Tests for multi-axis moderate-imbalance long-girth one-way portal severing."""

    @staticmethod
    def _build_cycle_with_one_way_shortcut(
        step_sequence: list[Direction],
        shortcut_dir: Direction,
    ) -> tuple[LayoutGraph, int, int]:
        """Build a bidirectional Euclidean backbone plus one-way shortcut and hub spurs."""
        n_nodes = len(step_sequence) + 1
        rooms = {v: _make_room(v) for v in range(1, n_nodes + 1)}
        # Degree-1 spurs prevent shortcut endpoints from looking like collinear deg-2 rungs.
        rooms[900] = _make_room(900)
        rooms[901] = _make_room(901)
        inv = {
            Direction.north: Direction.south,
            Direction.south: Direction.north,
            Direction.east: Direction.west,
            Direction.west: Direction.east,
            Direction.up: Direction.down,
            Direction.down: Direction.up,
        }
        edges: list[LayoutEdge] = []
        for idx, d in enumerate(step_sequence, start=1):
            edges.append(LayoutEdge(idx, idx + 1, int(d)))
            edges.append(LayoutEdge(idx + 1, idx, int(inv[d])))
        # Spurs orthogonal to shortcut
        edges.extend(
            [
                LayoutEdge(1, 900, int(Direction.north)),
                LayoutEdge(900, 1, int(Direction.south)),
                LayoutEdge(n_nodes, 901, int(Direction.north)),
                LayoutEdge(901, n_nodes, int(Direction.south)),
                LayoutEdge(1, n_nodes, int(shortcut_dir)),
            ]
        )
        return LayoutGraph(rooms=rooms, edges=tuple(edges)), 1, n_nodes

    def test_severs_girth_ge_20_with_two_moderate_axes(self) -> None:
        # Backbone 1->23: X (+7, -2), Y (+7, -2), Z (+2, -2); shortcut 1->23 is up (+1 Z).
        # Full cycle X:(7,2) diff=5 ratio=3.5, Y:(7,2) diff=5 ratio=3.5, Z:(3,2) diff=1.
        steps = (
            [Direction.east] * 7
            + [Direction.west] * 2
            + [Direction.north] * 7
            + [Direction.south] * 2
            + [Direction.up] * 2
            + [Direction.down] * 2
        )
        assert len(steps) == 22
        lg, src, dst = self._build_cycle_with_one_way_shortcut(steps, Direction.up)
        res = WarpSeverer().simplify(lg, LayoutOptions())
        assert (src, dst) in {(e.src, e.dst) for e in res.severed_chords}

    def test_preserves_short_girth_below_20(self) -> None:
        # Backbone len = 18 < 20; X:(6,2) diff=4 ratio=3.0, Y:(6,2) diff=4 ratio=3.0.
        steps = (
            [Direction.east] * 6
            + [Direction.west] * 2
            + [Direction.north] * 6
            + [Direction.south] * 2
            + [Direction.up] * 1
            + [Direction.down] * 1
        )
        assert len(steps) == 18
        lg, src, dst = self._build_cycle_with_one_way_shortcut(steps, Direction.up)
        res = WarpSeverer().simplify(lg, LayoutOptions())
        assert (src, dst) not in {(e.src, e.dst) for e in res.severed_chords}

    def test_preserves_single_moderate_axis_even_with_long_girth(self) -> None:
        # Only X is moderate (7,2); Y is (6,4) ratio=1.5; Z is (3,2).
        steps = (
            [Direction.east] * 7
            + [Direction.west] * 2
            + [Direction.north] * 6
            + [Direction.south] * 4
            + [Direction.up] * 2
            + [Direction.down] * 2
        )
        assert len(steps) == 23
        lg, src, dst = self._build_cycle_with_one_way_shortcut(steps, Direction.up)
        res = WarpSeverer().simplify(lg, LayoutOptions())
        assert (src, dst) not in {(e.src, e.dst) for e in res.severed_chords}

    def test_preserves_moderate_axes_when_diff_below_4(self) -> None:
        # X:(5,2) and Y:(5,2) have ratio=2.5 but diff=3 < 4.
        steps = (
            [Direction.east] * 5
            + [Direction.west] * 2
            + [Direction.north] * 5
            + [Direction.south] * 2
            + [Direction.up] * 3
            + [Direction.down] * 3
        )
        assert len(steps) == 20
        lg, src, dst = self._build_cycle_with_one_way_shortcut(steps, Direction.up)
        res = WarpSeverer().simplify(lg, LayoutOptions())
        assert (src, dst) not in {(e.src, e.dst) for e in res.severed_chords}
