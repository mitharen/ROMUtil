"""Comprehensive unit tests for degree-2 collinear hallway compaction and expansion."""

from __future__ import annotations

import pytest

from romutil.layout import (
    BoundingBox3D,
    ChainedSimplifier,
    CorridorSegment,
    GraphSimplifier,
    HallwayCompactor,
    HierarchicalLayoutSolver,
    IdentityLayoutAssembler,
    LayoutEdge,
    LayoutGraph,
    NodeSolution,
    SimplifiedGraph,
    SolveTree,
    SolveTreeNode,
    TreeBuilder,
    TreeSolution,
    TreeSolver,
    WarpSeverer,
    expand_corridor_coordinates,
)
from romutil.layout.simplification import (
    uncompact_forced_crossing_corridors,
    uncompact_severed_corridors,
)
from romutil.models import AreaHeader, DEFAULT_TERRAIN_SCALES, Direction, Exit, Room, TerrainType, UNIFORM_TERRAIN_SCALES
from romutil.types import (
    Coord3D,
    LayoutOptions,
    SolvedLayout,
    SolverStatus,
    WorldGraph,
)


def _make_bidirectional_corridor(
    vnums: list[int],
    direction_forward: int = 0,
    direction_backward: int = 2,
) -> tuple[dict[int, Room], list[LayoutEdge]]:
    """Helper to construct bidirectional linear chain of rooms."""
    rooms: dict[int, Room] = {}
    edges: list[LayoutEdge] = []

    for i, vnum in enumerate(vnums):
        exits: list[Exit] = []
        if i > 0:
            exits.append(Exit(direction=direction_backward, dst_vnum=vnums[i - 1]))
            edges.append(
                LayoutEdge(
                    src=vnum,
                    dst=vnums[i - 1],
                    direction=direction_backward,
                    weight=1,
                )
            )
        if i < len(vnums) - 1:
            exits.append(Exit(direction=direction_forward, dst_vnum=vnums[i + 1]))
            edges.append(
                LayoutEdge(
                    src=vnum,
                    dst=vnums[i + 1],
                    direction=direction_forward,
                    weight=1,
                )
            )
        rooms[vnum] = Room(vnum=vnum, name=f"Room {vnum}", description="", exits=tuple(exits))

    return rooms, edges


class TestHallwayCompactor:
    """Unit tests for HallwayCompactor simplification stage."""

    def test_protocol_conformance(self) -> None:
        compactor = HallwayCompactor()
        assert isinstance(compactor, GraphSimplifier)

    def test_empty_graph(self) -> None:
        compactor = HallwayCompactor()
        empty_lg = LayoutGraph(rooms={}, edges=())
        simplified = compactor.simplify(empty_lg, LayoutOptions())
        assert simplified.graph.rooms == {}
        assert simplified.graph.edges == ()
        assert simplified.corridors == ()

    def test_straight_chain_compaction_north(self) -> None:
        """1 <-> 2 <-> 3 North: room 2 contracted, macro-edge weight 2, direction North."""
        rooms, edges = _make_bidirectional_corridor([1, 2, 3], direction_forward=0, direction_backward=2)
        lg = LayoutGraph(rooms=rooms, edges=edges)

        compactor = HallwayCompactor()
        simplified = compactor.simplify(lg, LayoutOptions())

        assert set(simplified.graph.rooms.keys()) == {1, 3}
        assert 2 not in simplified.graph.rooms

        # Macro-edge created with weight 2 and direction North (0)
        assert len(simplified.graph.edges) == 1
        macro_edge = simplified.graph.edges[0]
        assert macro_edge.src == 1
        assert macro_edge.dst == 3
        assert macro_edge.direction == 0
        assert macro_edge.weight == 2

        # CorridorSegment recorded
        assert len(simplified.corridors) == 1
        corridor = simplified.corridors[0]
        assert corridor.start_vnum == 1
        assert corridor.end_vnum == 3
        assert corridor.direction == 0
        assert corridor.intermediate_vnums == (2,)

    def test_longer_chain_compaction(self) -> None:
        """1 <-> 2 <-> 3 <-> 4 <-> 5 East: 2, 3, 4 contracted, macro-edge weight 4."""
        rooms, edges = _make_bidirectional_corridor([1, 2, 3, 4, 5], direction_forward=1, direction_backward=3)
        lg = LayoutGraph(rooms=rooms, edges=edges)

        compactor = HallwayCompactor()
        simplified = compactor.simplify(lg)

        assert set(simplified.graph.rooms.keys()) == {1, 5}
        assert len(simplified.graph.edges) == 1
        macro_edge = simplified.graph.edges[0]
        assert macro_edge.src == 1
        assert macro_edge.dst == 5
        assert macro_edge.direction == 1
        assert macro_edge.weight == 4

        assert len(simplified.corridors) == 1
        corridor = simplified.corridors[0]
        assert corridor.start_vnum == 1
        assert corridor.end_vnum == 5
        assert corridor.direction == 1
        assert corridor.intermediate_vnums == (2, 3, 4)

    def test_reverse_vnum_canonical_orientation(self) -> None:
        """300 <-> 200 <-> 100 North: start is 100, end is 300, direction South."""
        # 300 forward (North) to 200, 200 forward (North) to 100
        rooms, edges = _make_bidirectional_corridor([300, 200, 100], direction_forward=0, direction_backward=2)
        lg = LayoutGraph(rooms=rooms, edges=edges)

        compactor = HallwayCompactor()
        simplified = compactor.simplify(lg)

        assert set(simplified.graph.rooms.keys()) == {100, 300}
        assert len(simplified.corridors) == 1
        corridor = simplified.corridors[0]
        # start_vnum < end_vnum: 100 < 300, direction South (2)
        assert corridor.start_vnum == 100
        assert corridor.end_vnum == 300
        assert corridor.direction == 2
        assert corridor.intermediate_vnums == (200,)

    def test_corners_are_preserved(self) -> None:
        """Room 2 turning from North to East must NOT be compacted."""
        # 1 <-> 2 North/South, 2 <-> 3 East/West
        r1 = Room(vnum=1, name="R1", description="", exits=(Exit(direction=0, dst_vnum=2),))
        r2 = Room(
            vnum=2,
            name="R2 Corner",
            description="",
            exits=(
                Exit(direction=2, dst_vnum=1),
                Exit(direction=1, dst_vnum=3),
            ),
        )
        r3 = Room(vnum=3, name="R3", description="", exits=(Exit(direction=3, dst_vnum=2),))

        edges = [
            LayoutEdge(src=1, dst=2, direction=0),
            LayoutEdge(src=2, dst=1, direction=2),
            LayoutEdge(src=2, dst=3, direction=1),
            LayoutEdge(src=3, dst=2, direction=3),
        ]
        lg = LayoutGraph(rooms={1: r1, 2: r2, 3: r3}, edges=edges)

        compactor = HallwayCompactor()
        simplified = compactor.simplify(lg)

        # Nothing should be compacted
        assert set(simplified.graph.rooms.keys()) == {1, 2, 3}
        assert simplified.corridors == ()
        assert len(simplified.graph.edges) == 4

    def test_junctions_are_not_compacted(self) -> None:
        """Room 2 with degree > 2 is a junction and must never be compacted."""
        # 2 connected to 1 (South), 3 (North), 4 (East)
        r1 = Room(vnum=1, name="R1", description="", exits=(Exit(direction=0, dst_vnum=2),))
        r2 = Room(
            vnum=2,
            name="R2 Junction",
            description="",
            exits=(
                Exit(direction=2, dst_vnum=1),
                Exit(direction=0, dst_vnum=3),
                Exit(direction=1, dst_vnum=4),
            ),
        )
        r3 = Room(vnum=3, name="R3", description="", exits=(Exit(direction=2, dst_vnum=2),))
        r4 = Room(vnum=4, name="R4", description="", exits=(Exit(direction=3, dst_vnum=2),))

        edges = [
            LayoutEdge(src=1, dst=2, direction=0),
            LayoutEdge(src=2, dst=1, direction=2),
            LayoutEdge(src=2, dst=3, direction=0),
            LayoutEdge(src=3, dst=2, direction=2),
            LayoutEdge(src=2, dst=4, direction=1),
            LayoutEdge(src=4, dst=2, direction=3),
        ]
        lg = LayoutGraph(rooms={1: r1, 2: r2, 3: r3, 4: r4}, edges=edges)

        compactor = HallwayCompactor()
        simplified = compactor.simplify(lg)

        assert set(simplified.graph.rooms.keys()) == {1, 2, 3, 4}
        assert simplified.corridors == ()

    def test_dead_ends_are_not_compacted(self) -> None:
        """Rooms of degree 1 (dead ends) are never compacted."""
        r1 = Room(vnum=1, name="R1", description="", exits=(Exit(direction=0, dst_vnum=2),))
        r2 = Room(vnum=2, name="R2", description="", exits=(Exit(direction=2, dst_vnum=1),))
        edges = [
            LayoutEdge(src=1, dst=2, direction=0),
            LayoutEdge(src=2, dst=1, direction=2),
        ]
        lg = LayoutGraph(rooms={1: r1, 2: r2}, edges=edges)

        compactor = HallwayCompactor()
        simplified = compactor.simplify(lg)

        assert set(simplified.graph.rooms.keys()) == {1, 2}
        assert simplified.corridors == ()

    def test_one_way_exit_rejects_candidate(self) -> None:
        """One-way exits violate bidirectional hallway condition."""
        r1 = Room(vnum=1, name="R1", description="", exits=(Exit(direction=0, dst_vnum=2),))
        # Room 2 exits to 3, but has no exit back to 1
        r2 = Room(vnum=2, name="R2", description="", exits=(Exit(direction=0, dst_vnum=3),))
        r3 = Room(vnum=3, name="R3", description="", exits=(Exit(direction=2, dst_vnum=2),))

        edges = [
            LayoutEdge(src=1, dst=2, direction=0),
            LayoutEdge(src=2, dst=3, direction=0),
            LayoutEdge(src=3, dst=2, direction=2),
        ]
        lg = LayoutGraph(rooms={1: r1, 2: r2, 3: r3}, edges=edges)

        compactor = HallwayCompactor()
        simplified = compactor.simplify(lg)

        assert set(simplified.graph.rooms.keys()) == {1, 2, 3}
        assert simplified.corridors == ()

    def test_inconsistent_reverse_direction_rejects_candidate(self) -> None:
        """Reciprocal edge has non-inverted direction."""
        r1 = Room(vnum=1, name="R1", description="", exits=(Exit(direction=0, dst_vnum=2),))
        r2 = Room(
            vnum=2,
            name="R2",
            description="",
            exits=(
                Exit(direction=1, dst_vnum=1),  # East instead of South!
                Exit(direction=0, dst_vnum=3),
            ),
        )
        r3 = Room(vnum=3, name="R3", description="", exits=(Exit(direction=2, dst_vnum=2),))

        edges = [
            LayoutEdge(src=1, dst=2, direction=0),
            LayoutEdge(src=2, dst=1, direction=1),
            LayoutEdge(src=2, dst=3, direction=0),
            LayoutEdge(src=3, dst=2, direction=2),
        ]
        lg = LayoutGraph(rooms={1: r1, 2: r2, 3: r3}, edges=edges)

        compactor = HallwayCompactor()
        simplified = compactor.simplify(lg)

        assert set(simplified.graph.rooms.keys()) == {1, 2, 3}
        assert simplified.corridors == ()

    def test_invalid_direction_int_rejects_candidate(self) -> None:
        """Unrecognized direction integer outside [0, 9] is rejected."""
        r1 = Room(vnum=1, name="R1", description="", exits=(Exit(direction=99, dst_vnum=2),))
        r2 = Room(vnum=2, name="R2", description="", exits=())
        r3 = Room(vnum=3, name="R3", description="", exits=())
        edges = [
            LayoutEdge(src=1, dst=2, direction=99),
            LayoutEdge(src=2, dst=1, direction=99),
            LayoutEdge(src=2, dst=3, direction=0),
            LayoutEdge(src=3, dst=2, direction=2),
        ]
        lg = LayoutGraph(rooms={1: r1, 2: r2, 3: r3}, edges=edges)

        compactor = HallwayCompactor()
        simplified = compactor.simplify(lg)
        assert simplified.corridors == ()

    def test_external_neighbor_rejects_candidate(self) -> None:
        """Room 2 connected to an external room not in graph.rooms is not compacted."""
        r1 = Room(vnum=1, name="R1", description="", exits=(Exit(direction=0, dst_vnum=2),))
        r2 = Room(
            vnum=2,
            name="R2",
            description="",
            exits=(
                Exit(direction=2, dst_vnum=1),
                Exit(direction=0, dst_vnum=9999),  # 9999 is external
            ),
        )
        edges = [
            LayoutEdge(src=1, dst=2, direction=0),
            LayoutEdge(src=2, dst=1, direction=2),
            LayoutEdge(src=2, dst=9999, direction=0),
            LayoutEdge(src=9999, dst=2, direction=2),
        ]
        lg = LayoutGraph(rooms={1: r1, 2: r2}, edges=edges)

        compactor = HallwayCompactor()
        simplified = compactor.simplify(lg)
        assert simplified.corridors == ()

    def test_room_with_self_loop_not_compacted(self) -> None:
        """Room with a self-loop (degree 2 with 1 neighbor in nx.Graph) is not compacted."""
        r1 = Room(vnum=1, name="R1", description="", exits=(Exit(direction=0, dst_vnum=1),))
        edges = [LayoutEdge(src=1, dst=1, direction=0)]
        lg = LayoutGraph(rooms={1: r1}, edges=edges)

        compactor = HallwayCompactor()
        simplified = compactor.simplify(lg)
        assert simplified.corridors == ()

    def test_two_disjoint_chains(self) -> None:
        """Two separate hallways in the same graph are both compacted."""
        rooms1, edges1 = _make_bidirectional_corridor([1, 2, 3], direction_forward=0, direction_backward=2)
        rooms2, edges2 = _make_bidirectional_corridor([10, 20, 30], direction_forward=1, direction_backward=3)

        combined_rooms = {**rooms1, **rooms2}
        combined_edges = edges1 + edges2
        lg = LayoutGraph(rooms=combined_rooms, edges=combined_edges)

        compactor = HallwayCompactor()
        simplified = compactor.simplify(lg)

        assert set(simplified.graph.rooms.keys()) == {1, 3, 10, 30}
        assert len(simplified.corridors) == 2
        assert simplified.corridors[0].intermediate_vnums == (2,)
        assert simplified.corridors[1].intermediate_vnums == (20,)

    def test_two_chains_meeting_at_corner(self) -> None:
        """Chains meeting at corner room: corner is kept, intermediate rooms compacted."""
        # 1 <-> 2 <-> 3 North; 3 <-> 4 <-> 5 East
        r1 = Room(vnum=1, name="R1", description="", exits=(Exit(direction=0, dst_vnum=2),))
        r2 = Room(
            vnum=2,
            name="R2",
            description="",
            exits=(Exit(direction=2, dst_vnum=1), Exit(direction=0, dst_vnum=3)),
        )
        r3 = Room(
            vnum=3,
            name="R3 Corner",
            description="",
            exits=(Exit(direction=2, dst_vnum=2), Exit(direction=1, dst_vnum=4)),
        )
        r4 = Room(
            vnum=4,
            name="R4",
            description="",
            exits=(Exit(direction=3, dst_vnum=3), Exit(direction=1, dst_vnum=5)),
        )
        r5 = Room(vnum=5, name="R5", description="", exits=(Exit(direction=3, dst_vnum=4),))

        edges = [
            LayoutEdge(src=1, dst=2, direction=0),
            LayoutEdge(src=2, dst=1, direction=2),
            LayoutEdge(src=2, dst=3, direction=0),
            LayoutEdge(src=3, dst=2, direction=2),
            LayoutEdge(src=3, dst=4, direction=1),
            LayoutEdge(src=4, dst=3, direction=3),
            LayoutEdge(src=4, dst=5, direction=1),
            LayoutEdge(src=5, dst=4, direction=3),
        ]
        lg = LayoutGraph(rooms={1: r1, 2: r2, 3: r3, 4: r4, 5: r5}, edges=edges)

        compactor = HallwayCompactor()
        simplified = compactor.simplify(lg)

        # Rooms 2 and 4 compacted; 1, 3 (corner), 5 remain
        assert set(simplified.graph.rooms.keys()) == {1, 3, 5}
        assert len(simplified.corridors) == 2
        assert simplified.corridors[0].start_vnum == 1
        assert simplified.corridors[0].end_vnum == 3
        assert simplified.corridors[0].intermediate_vnums == (2,)

        assert simplified.corridors[1].start_vnum == 3
        assert simplified.corridors[1].end_vnum == 5
        assert simplified.corridors[1].intermediate_vnums == (4,)

    def test_pure_cycle_of_degree_2_nodes(self) -> None:
        """A closed loop of collinear degree-2 nodes has no non-collinear boundary."""
        # 1 <-> 2 <-> 3 <-> 1 (all North/South)
        r1 = Room(
            vnum=1,
            name="R1",
            description="",
            exits=(Exit(direction=0, dst_vnum=2), Exit(direction=2, dst_vnum=3)),
        )
        r2 = Room(
            vnum=2,
            name="R2",
            description="",
            exits=(Exit(direction=2, dst_vnum=1), Exit(direction=0, dst_vnum=3)),
        )
        r3 = Room(
            vnum=3,
            name="R3",
            description="",
            exits=(Exit(direction=2, dst_vnum=2), Exit(direction=0, dst_vnum=1)),
        )
        edges = [
            LayoutEdge(src=1, dst=2, direction=0),
            LayoutEdge(src=2, dst=1, direction=2),
            LayoutEdge(src=2, dst=3, direction=0),
            LayoutEdge(src=3, dst=2, direction=2),
            LayoutEdge(src=3, dst=1, direction=0),
            LayoutEdge(src=1, dst=3, direction=2),
        ]
        lg = LayoutGraph(rooms={1: r1, 2: r2, 3: r3}, edges=edges)

        compactor = HallwayCompactor()
        simplified = compactor.simplify(lg)
        # Should not compact into nothingness
        assert simplified.corridors == ()


class TestCoordinateExpansion:
    """Unit tests for expand_corridor_coordinates interpolation."""

    def test_single_room_interpolation_north(self) -> None:
        corridor = CorridorSegment(start_vnum=1, end_vnum=3, direction=0, intermediate_vnums=(2,))
        coords = expand_corridor_coordinates(
            corridor=corridor,
            start_coord=Coord3D(0, 0, 0),
            end_coord=Coord3D(0, 2, 0),
        )
        assert coords == {2: Coord3D(0, 1, 0)}

    def test_multi_room_interpolation_east(self) -> None:
        corridor = CorridorSegment(
            start_vnum=10,
            end_vnum=50,
            direction=1,
            intermediate_vnums=(20, 30, 40),
        )
        coords = expand_corridor_coordinates(
            corridor=corridor,
            start_coord=Coord3D(10, 5, 0),
            end_coord=Coord3D(14, 5, 0),
        )
        assert coords == {
            20: Coord3D(11, 5, 0),
            30: Coord3D(12, 5, 0),
            40: Coord3D(13, 5, 0),
        }

    def test_multi_room_interpolation_vertical_down(self) -> None:
        corridor = CorridorSegment(
            start_vnum=100,
            end_vnum=400,
            direction=5,
            intermediate_vnums=(200, 300),
        )
        coords = expand_corridor_coordinates(
            corridor=corridor,
            start_coord=Coord3D(0, 0, 9),
            end_coord=Coord3D(0, 0, 6),
        )
        assert coords == {
            200: Coord3D(0, 0, 8),
            300: Coord3D(0, 0, 7),
        }

    def test_empty_corridor_segment(self) -> None:
        corridor = CorridorSegment(start_vnum=1, end_vnum=2, direction=0, intermediate_vnums=())
        coords = expand_corridor_coordinates(
            corridor=corridor,
            start_coord=Coord3D(0, 0, 0),
            end_coord=Coord3D(0, 1, 0),
        )
        assert coords == {}


class TestPipelineIntegration:
    """End-to-end integration tests combining HallwayCompactor and HierarchicalLayoutSolver."""

    def test_end_to_end_pipeline_solves_and_restores_intermediate_rooms(self) -> None:
        """Pipeline solve with HallwayCompactor produces coordinates for all rooms."""
        rooms, edges = _make_bidirectional_corridor([1, 2, 3], direction_forward=0, direction_backward=2)
        world_graph = WorldGraph(
            rooms=rooms,
            exits=tuple(e for r in rooms.values() for e in r.exits),
            header=AreaHeader(filename="hall.are", name="Hall", builder="B", vnum_min=1, vnum_max=3),
        )

        solver = HierarchicalLayoutSolver(simplifier=HallwayCompactor())
        solved = solver.solve(world_graph)

        assert isinstance(solved, SolvedLayout)
        assert set(solved.coordinates.keys()) == {1, 2, 3}
        assert solved.diagnostics.status in (SolverStatus.FEASIBLE, SolverStatus.OPTIMAL)

    def test_end_to_end_with_custom_solver_placements(self) -> None:
        """Verify intermediate room interpolation with explicit solved endpoint coordinates."""
        rooms, edges = _make_bidirectional_corridor([1, 2, 3], direction_forward=0, direction_backward=2)
        world_graph = WorldGraph(
            rooms=rooms,
            exits=tuple(e for r in rooms.values() for e in r.exits),
        )

        class CustomTreeSolver:
            def solve_tree(self, tree: SolveTree, options: LayoutOptions) -> TreeSolution:
                # Place room 1 at (0, 0, 0) and room 3 at (0, 2, 0)
                coords = {1: Coord3D(0, 0, 0), 3: Coord3D(0, 2, 0)}
                node_sol = NodeSolution(
                    node_id="root",
                    local_coordinates=coords,
                    sub_boxes=(BoundingBox3D(min_x=0, max_x=0, min_y=0, max_y=2, min_z=0, max_z=0),),
                )
                return TreeSolution(node_solutions={"root": node_sol})

        solver = HierarchicalLayoutSolver(
            simplifier=HallwayCompactor(),
            tree_solver=CustomTreeSolver(),
        )
        solved = solver.solve(world_graph)

        assert solved.coordinates[1] == Coord3D(0, 0, 0)
        assert solved.coordinates[2] == Coord3D(0, 1, 0)
        assert solved.coordinates[3] == Coord3D(0, 2, 0)

    def test_assembler_missing_endpoint_safely_skipped(self) -> None:
        """If one endpoint coordinate is missing, the corridor expansion is skipped gracefully."""
        assembler = IdentityLayoutAssembler()
        tree = SolveTree(root=SolveTreeNode(node_id="root", node_type="root", rooms=frozenset({1})))
        # Only room 1 is solved, room 3 is missing
        sol = TreeSolution(node_solutions={"root": NodeSolution(node_id="root", local_coordinates={1: Coord3D(0, 0, 0)})})
        corridor = CorridorSegment(start_vnum=1, end_vnum=3, direction=0, intermediate_vnums=(2,))
        simplified = SimplifiedGraph(
            graph=LayoutGraph(rooms={}, edges=()),
            corridors=(corridor,),
        )

        result = assembler.assemble(tree, sol, simplified, LayoutOptions())
        assert 1 in result.coordinates
        assert 2 not in result.coordinates

    def test_mixed_terrain_corridor_compaction_and_weighted_expansion(self) -> None:
        """Mixed 1/2/4 terrain hallway computes exact footprint step lengths, peels step-ups, and expands."""
        # 1 (Forest s=4) <-> 2 (City s=2) <-> 3 (City s=2) <-> 4 (Forest s=4) <-> 5 (Inside s=1) East
        # Endpoint 5 (s=1) is narrower than intermediate 3 (s=2), so step-ups peel leaving 1 <-> [2, 3] <-> 4.
        sectors = {1: 3, 2: 1, 3: 1, 4: 3, 5: 0}
        rooms: dict[int, Room] = {}
        edges: list[LayoutEdge] = []
        vnums = [1, 2, 3, 4, 5]
        for i, vnum in enumerate(vnums):
            exits: list[Exit] = []
            if i > 0:
                exits.append(Exit(direction=3, dst_vnum=vnums[i - 1]))
                edges.append(LayoutEdge(src=vnum, dst=vnums[i - 1], direction=3, weight=1))
            if i < len(vnums) - 1:
                exits.append(Exit(direction=1, dst_vnum=vnums[i + 1]))
                edges.append(LayoutEdge(src=vnum, dst=vnums[i + 1], direction=1, weight=1))
            rooms[vnum] = Room(
                vnum=vnum,
                name=f"Room {vnum}",
                description="",
                sector=sectors[vnum],
                exits=tuple(exits),
            )

        lg = LayoutGraph(rooms=rooms, edges=edges)
        compactor = HallwayCompactor()

        # Uniform scales compact full chain 1 <-> [2, 3, 4] <-> 5 with 1-step weights
        uniform_simp = compactor.simplify(lg, LayoutOptions(terrain_scales=UNIFORM_TERRAIN_SCALES))
        assert uniform_simp.graph.edges[0].weight == 4
        assert uniform_simp.corridors[0].step_lengths == (1, 1, 1, 1)
        assert uniform_simp.corridors[0].transverse_extent == (0, 0)

        # Default 1/2/4 scales peel narrower end room 5 (s=1) -> compact 1 <-> [2, 3] <-> 4 (steps: 6, 4, 6 -> sum=16)
        scaled_simp = compactor.simplify(lg, LayoutOptions(terrain_scales=DEFAULT_TERRAIN_SCALES))
        corr = scaled_simp.corridors[0]
        assert corr.start_vnum == 1 and corr.end_vnum == 4
        assert corr.intermediate_vnums == (2, 3)
        macro_edge = next(e for e in scaled_simp.graph.edges if e.metadata.get("is_compacted"))
        assert macro_edge.weight == 16
        assert corr.step_lengths == (6, 4, 6)
        assert corr.transverse_extent == (2, 1)

        # Exact min span expansion: 0 -> 6 -> 10 -> 16
        exact_coords = expand_corridor_coordinates(corr, Coord3D(0, 0, 0), Coord3D(16, 0, 0))
        assert exact_coords == {2: Coord3D(6, 0, 0), 3: Coord3D(10, 0, 0)}

        # Stretched expansion (delta=18, slack=2 across 3 steps -> +1,+1,+0): gaps 7,5,6
        stretched_coords = expand_corridor_coordinates(corr, Coord3D(0, 0, 0), Coord3D(18, 0, 0))
        assert stretched_coords == {2: Coord3D(7, 0, 0), 3: Coord3D(12, 0, 0)}
        assert stretched_coords[2].x - 0 >= 6
        assert stretched_coords[3].x - stretched_coords[2].x >= 4
        assert 18 - stretched_coords[3].x >= 6


class TestHallwayCompactorVirtualRooms:
    """Verify HallwayCompactor preserves virtual_rooms and excludes them from compaction."""

    def test_virtual_rooms_preserved_and_excluded_from_compaction(self) -> None:
        """Virtual rooms with reciprocal degree-2 collinear edges are never compacted."""
        # Real corridor 1 <-> 2 <-> 3 (North/South) + virtual room 9000 with 10 <-> 9000 <-> 20 (East/West)
        rooms_hall, edges_hall = _make_bidirectional_corridor([1, 2, 3], direction_forward=0, direction_backward=2)
        rooms_virt, edges_virt = _make_bidirectional_corridor([10, 9000, 20], direction_forward=1, direction_backward=3)
        all_rooms = {**rooms_hall, **rooms_virt}
        all_edges = edges_hall + edges_virt

        lg = LayoutGraph(
            rooms=all_rooms,
            edges=all_edges,
            virtual_rooms=frozenset({9000}),
        )
        simplified = HallwayCompactor().simplify(lg, LayoutOptions())

        assert 2 not in simplified.graph.rooms
        assert 9000 in simplified.graph.rooms
        assert simplified.graph.virtual_rooms == frozenset({9000})
        assert len(simplified.corridors) == 1
        assert simplified.corridors[0].intermediate_vnums == (2,)

    def test_virtual_rooms_preserved_when_no_candidates_and_coord_unit_escalates(self) -> None:
        """Early return on no collinear candidates propagates virtual_rooms across coord_unit change."""
        rooms = {
            1: Room(vnum=1, name="City", description="", sector=1),
            9000: Room(vnum=9000, name="<external:9000>", description="", sector=0, terrain=TerrainType.INSIDE),
        }
        lg = LayoutGraph(
            rooms=rooms,
            edges=(LayoutEdge(src=1, dst=9000, direction=0),),
            virtual_rooms=frozenset({9000}),
        )
        simplified = HallwayCompactor().simplify(
            lg,
            LayoutOptions(terrain_scales=DEFAULT_TERRAIN_SCALES),
        )
        assert simplified.corridors == ()
        assert simplified.graph.coord_unit == 2
        assert simplified.graph.virtual_rooms == frozenset({9000})


class TestForcedCrossingUncompaction:
    """Verify uncompact_forced_crossing_corridors and ChainedSimplifier integration."""

    @staticmethod
    def _bidir_edges(pairs: list[tuple[int, int, Direction]]) -> tuple[LayoutEdge, ...]:
        edges: list[LayoutEdge] = []
        for u, v, d in pairs:
            edges.append(LayoutEdge(src=u, dst=v, direction=int(d), weight=1))
            edges.append(LayoutEdge(src=v, dst=u, direction=int(d.invert()), weight=1))
        return tuple(edges)

    def test_chained_simplifier_uncompacts_forced_crossing_leaving_non_straddling_compacted(
        self,
    ) -> None:
        """Forced row-column crossing corridors uncompact while non-straddling segments stay compacted."""
        # Row R: 1 -E-> [101] -E-> 2 -E-> [30] -E-> 3
        # Col C: 10 -N-> [11] -N-> 12
        # Cross constraints force x(1) < x(C) < x(2) < x(3) and y(10) < y(R) < y(12):
        # - 1 -S-> 40 -E-> 10 puts 1 West of C and 10 South of R
        # - 10 -S-> 21 -E-> 20 -N-> 2 puts C West of 2
        # - 2 -N-> 50 -W-> 12 puts 12 North of R
        # Thus 1<->2 and 10<->12 straddle the crossing, whereas 2<->3 lies strictly East of C.
        pairs = [
            (1, 101, Direction.east),
            (101, 2, Direction.east),
            (2, 30, Direction.east),
            (30, 3, Direction.east),
            (10, 11, Direction.north),
            (11, 12, Direction.north),
            (1, 40, Direction.south),
            (40, 10, Direction.east),
            (10, 21, Direction.south),
            (21, 20, Direction.east),
            (20, 2, Direction.north),
            (2, 50, Direction.north),
            (50, 12, Direction.west),
        ]
        all_vnums = {1, 2, 3, 10, 11, 12, 20, 21, 30, 40, 50, 101, 900}
        rooms = {
            v: Room(vnum=v, name=f"R{v}", description="", sector=1, terrain=TerrainType.CITY)
            for v in all_vnums
        }
        lg = LayoutGraph(
            rooms=rooms,
            edges=self._bidir_edges(pairs),
            virtual_rooms=frozenset({900}),
        )

        opts = LayoutOptions(terrain_scales=DEFAULT_TERRAIN_SCALES)
        res = ChainedSimplifier([HallwayCompactor(), WarpSeverer()]).simplify(lg, opts)

        assert res.graph.coord_unit == 2
        assert res.graph.virtual_rooms == frozenset({900})
        assert res.severed_chords == ()

        # Crossing segments (1<->[101]<->2 and 10<->[11]<->12) are restored
        assert 101 in res.graph.rooms
        assert 11 in res.graph.rooms
        active_pairs = {(e.src, e.dst) for e in res.graph.edges if not e.cut}
        assert (1, 101) in active_pairs and (101, 2) in active_pairs
        assert (10, 11) in active_pairs and (11, 12) in active_pairs
        assert not any(
            e.metadata.get("is_compacted") and {e.src, e.dst} in ({1, 2}, {10, 12})
            for e in res.graph.edges
        )

        # Non-straddling segment (2<->[30]<->3) remains compacted
        assert 30 not in res.graph.rooms
        assert len(res.corridors) == 1
        assert res.corridors[0].start_vnum == 2
        assert res.corridors[0].end_vnum == 3
        assert res.corridors[0].intermediate_vnums == (30,)

    def test_uncompact_forced_crossing_noop_on_non_crossing_and_empty_corridors(self) -> None:
        """Planar graphs without forced crossings or without compacted corridors return unchanged."""
        rooms = {
            v: Room(vnum=v, name=f"R{v}", description="", sector=0, terrain=TerrainType.INSIDE)
            for v in (1, 2, 3, 4, 5)
        }
        # Horizontal compacted corridor 1 <-> [2] <-> 3, plus parallel column 4 <-> 5 to the North
        lg = LayoutGraph(
            rooms=rooms,
            edges=self._bidir_edges(
                [
                    (1, 2, Direction.east),
                    (2, 3, Direction.east),
                    (3, 4, Direction.north),
                    (4, 5, Direction.north),
                ]
            ),
        )
        compacted = HallwayCompactor().simplify(lg, LayoutOptions())
        assert len(compacted.corridors) == 2
        assert uncompact_forced_crossing_corridors(lg, compacted) is compacted

        # Empty corridors early exit
        plain = SimplifiedGraph(graph=lg)
        assert uncompact_forced_crossing_corridors(lg, plain) is plain

    def test_uncompact_forced_crossing_residual_warp_guard_noop(self) -> None:
        """Residual strict-axis SCC cycle aborts uncompaction and returns simplified unchanged."""
        # Construct a synthetic SimplifiedGraph with a crossing row and column PLUS a strict-X warp cycle
        rooms = {
            v: Room(vnum=v, name=f"R{v}", description="", sector=0, terrain=TerrainType.INSIDE)
            for v in (1, 2, 10, 12, 20, 21, 40, 50)
        }
        corr = CorridorSegment(
            start_vnum=1,
            end_vnum=2,
            direction=int(Direction.east),
            intermediate_vnums=(101,),
        )
        edges = list(
            self._bidir_edges(
                [
                    (10, 12, Direction.north),
                    (1, 40, Direction.south),
                    (40, 10, Direction.east),
                    (10, 21, Direction.south),
                    (21, 20, Direction.east),
                    (20, 2, Direction.north),
                    (2, 50, Direction.north),
                    (50, 12, Direction.west),
                ]
            )
        )
        # Compacted crossing horizontal corridor 1 -> 2 plus a strict-X warp edge 2 -E-> 1
        edges.append(
            LayoutEdge(
                src=1,
                dst=2,
                direction=int(Direction.east),
                weight=2,
                metadata={"corridor": corr, "is_corridor": True, "is_compacted": True},
            )
        )
        edges.append(LayoutEdge(src=2, dst=1, direction=int(Direction.east), weight=1))

        orig_rooms = {
            **rooms,
            101: Room(vnum=101, name="R101", description="", sector=0, terrain=TerrainType.INSIDE),
        }
        orig_graph = LayoutGraph(rooms=orig_rooms, edges=tuple(edges))
        simp = SimplifiedGraph(
            graph=LayoutGraph(rooms=rooms, edges=tuple(edges)),
            corridors=(corr,),
        )

        assert uncompact_forced_crossing_corridors(orig_graph, simp) is simp


class TestSeveredCorridorUncompaction:
    """Verify uncompact_severed_corridors and ChainedSimplifier integration."""

    @staticmethod
    def _bidir_edges(pairs: list[tuple[int, int, Direction]]) -> tuple[LayoutEdge, ...]:
        edges: list[LayoutEdge] = []
        for u, v, d in pairs:
            edges.append(LayoutEdge(src=u, dst=v, direction=int(d), weight=1))
            edges.append(LayoutEdge(src=v, dst=u, direction=int(d.invert()), weight=1))
        return tuple(edges)

    def test_uncompact_severed_corridors_noop_when_empty_or_only_warp_ramps(self) -> None:
        """Returns simplified unchanged when no non-ramp compacted corridor was severed."""
        rooms = {
            v: Room(vnum=v, name=f"R{v}", description="", sector=0, terrain=TerrainType.INSIDE)
            for v in (1, 2, 3, 99)
        }
        orig = LayoutGraph(
            rooms=rooms,
            edges=self._bidir_edges([(1, 99, Direction.east), (99, 2, Direction.east)]),
        )
        corr = CorridorSegment(
            start_vnum=1,
            end_vnum=2,
            direction=int(Direction.east),
            intermediate_vnums=(99,),
        )
        # No severed chords -> early return
        no_cuts = SimplifiedGraph(
            graph=LayoutGraph(rooms={1: rooms[1], 2: rooms[2]}, edges=()),
            corridors=(corr,),
            severed_chords=(),
        )
        assert uncompact_severed_corridors(orig, no_cuts) is no_cuts

        # Only warp_ramp_axes severed chord -> kept compacted
        ramp_cut = LayoutEdge(
            src=1,
            dst=2,
            direction=int(Direction.east),
            weight=2,
            cut=True,
            metadata={"corridor": corr, "is_corridor": True, "is_compacted": True, "warp_ramp_axes": (2,)},
        )
        ramp_simp = SimplifiedGraph(
            graph=LayoutGraph(rooms={1: rooms[1], 2: rooms[2]}, edges=()),
            corridors=(corr,),
            severed_chords=(ramp_cut,),
        )
        assert uncompact_severed_corridors(orig, ramp_simp) is ramp_simp

    def test_uncompact_severed_corridors_restores_nonramp_and_preserves_warp_ramp(self) -> None:
        """Restores intermediate rooms of severed non-ramp corridors and cuts only terminal hop."""
        rooms = {
            v: Room(vnum=v, name=f"R{v}", description="", sector=0, terrain=TerrainType.INSIDE)
            for v in (1, 2, 3, 4, 10, 11, 12, 20, 21, 22)
        }
        orig = LayoutGraph(
            rooms=rooms,
            edges=self._bidir_edges([
                (1, 2, Direction.east),
                (2, 3, Direction.east),
                (3, 4, Direction.east),
                (10, 11, Direction.north),
                (11, 12, Direction.north),
                (20, 21, Direction.east),
                (21, 22, Direction.east),
            ]),
        )
        corr_nonramp = CorridorSegment(
            start_vnum=1,
            end_vnum=4,
            direction=int(Direction.east),
            intermediate_vnums=(2, 3),
        )
        corr_ramp = CorridorSegment(
            start_vnum=10,
            end_vnum=12,
            direction=int(Direction.north),
            intermediate_vnums=(11,),
        )
        corr_active = CorridorSegment(
            start_vnum=20,
            end_vnum=22,
            direction=int(Direction.east),
            intermediate_vnums=(21,),
        )
        active_edge = LayoutEdge(
            src=20,
            dst=22,
            direction=int(Direction.east),
            weight=2,
            metadata={"corridor": corr_active, "is_corridor": True, "is_compacted": True},
        )
        severed_nonramp = LayoutEdge(
            src=1,
            dst=4,
            direction=int(Direction.east),
            weight=3,
            cut=True,
            metadata={"corridor": corr_nonramp, "is_corridor": True, "is_compacted": True},
        )
        severed_ramp = LayoutEdge(
            src=10,
            dst=12,
            direction=int(Direction.north),
            weight=2,
            cut=True,
            metadata={
                "corridor": corr_ramp,
                "is_corridor": True,
                "is_compacted": True,
                "warp_ramp_axes": (2,),
            },
        )
        simp = SimplifiedGraph(
            graph=LayoutGraph(
                rooms={v: rooms[v] for v in (1, 4, 10, 12, 20, 22)},
                edges=(active_edge,),
            ),
            corridors=(corr_nonramp, corr_ramp, corr_active),
            severed_chords=(severed_nonramp, severed_ramp),
        )

        res = uncompact_severed_corridors(orig, simp)

        # Intermediate rooms 2 and 3 restored; 11 and 21 remain compacted out
        assert {2, 3}.issubset(res.graph.rooms)
        assert 11 not in res.graph.rooms
        assert 21 not in res.graph.rooms

        # Non-terminal edges (1<->2, 2<->3) restored; terminal hop (3<->4) severed
        active_pairs = {(e.src, e.dst, e.direction) for e in res.graph.edges if not e.cut}
        assert (1, 2, int(Direction.east)) in active_pairs
        assert (2, 1, int(Direction.west)) in active_pairs
        assert (2, 3, int(Direction.east)) in active_pairs
        assert (3, 2, int(Direction.west)) in active_pairs
        assert (20, 22, int(Direction.east)) in active_pairs
        assert (3, 4, int(Direction.east)) not in active_pairs
        assert (4, 3, int(Direction.west)) not in active_pairs

        severed_keys = {(e.src, e.dst, e.direction) for e in res.severed_chords}
        assert (3, 4, int(Direction.east)) in severed_keys
        assert (4, 3, int(Direction.west)) in severed_keys
        assert (1, 4, int(Direction.east)) not in severed_keys
        assert (10, 12, int(Direction.north)) in severed_keys

        # Only corr_ramp and corr_active remain compacted
        assert res.corridors == (corr_ramp, corr_active)

    def test_chained_simplifier_uncompacts_severed_nonramp_corridor_end_to_end(self) -> None:
        """ChainedSimplifier restores intermediate rooms when a non-ramp compacted corridor is severed."""
        # Non-Euclidean all-East cycle of three compacted corridors anchored at degree-3 hubs 1, 3, 4:
        # 1 <-> [2] <-> 3 (weight 2), 3 <-> [30] <-> [31] <-> 4 (weight 3), 4 <-> [40] <-> [41] <-> 1 (weight 3)
        pairs = [
            (1, 2, Direction.east),
            (2, 3, Direction.east),
            (3, 30, Direction.east),
            (30, 31, Direction.east),
            (31, 4, Direction.east),
            (4, 40, Direction.east),
            (40, 41, Direction.east),
            (41, 1, Direction.east),
            (1, 100, Direction.south),
            (3, 300, Direction.south),
            (4, 400, Direction.south),
        ]
        rooms = {
            v: Room(vnum=v, name=f"R{v}", description="", sector=0, terrain=TerrainType.INSIDE)
            for v in (1, 2, 3, 4, 30, 31, 40, 41, 100, 300, 400)
        }
        lg = LayoutGraph(rooms=rooms, edges=self._bidir_edges(pairs))

        res = ChainedSimplifier([HallwayCompactor(), WarpSeverer()]).simplify(lg, LayoutOptions())

        # Weight-2 corridor 1 <-> [2] <-> 3 is severed without warp_ramp_axes, so room 2 is restored
        assert 2 in res.graph.rooms
        active_pairs = {(e.src, e.dst) for e in res.graph.edges if not e.cut}
        assert (1, 2) in active_pairs and (2, 1) in active_pairs
        assert (2, 3) not in active_pairs and (3, 2) not in active_pairs
        assert {(e.src, e.dst) for e in res.severed_chords} == {(2, 3), (3, 2)}
        assert {(c.start_vnum, c.end_vnum) for c in res.corridors} == {(1, 4), (3, 4)}

    def test_chained_simplifier_preserves_warp_ramp_compacted_corridor(self) -> None:
        """ChainedSimplifier leaves compacted corridors intact when severed with warp_ramp_axes."""
        # 3D Z-warp cycle: 1 <-> 2 (Down, w=3), 2 <-> [99] <-> 3 (East, w=2), 3 <-> 1 (West, w=3)
        # Wait: make 1 <-> 2 and 3 <-> 1 non-collinear/weighted so 2 <-> [99] <-> 3 is compacted & severed as Z warp ramp.
        rooms = {
            v: Room(vnum=v, name=f"R{v}", description="", sector=0, terrain=TerrainType.INSIDE)
            for v in (1, 2, 3, 99)
        }
        edges = (
            LayoutEdge(src=1, dst=2, direction=int(Direction.down), weight=3),
            LayoutEdge(src=2, dst=1, direction=int(Direction.up), weight=3),
            LayoutEdge(src=2, dst=99, direction=int(Direction.east), weight=1),
            LayoutEdge(src=99, dst=2, direction=int(Direction.west), weight=1),
            LayoutEdge(src=99, dst=3, direction=int(Direction.east), weight=1),
            LayoutEdge(src=3, dst=99, direction=int(Direction.west), weight=1),
            LayoutEdge(src=3, dst=1, direction=int(Direction.west), weight=3),
            LayoutEdge(src=1, dst=3, direction=int(Direction.east), weight=3),
        )
        lg = LayoutGraph(rooms=rooms, edges=edges)
        res = ChainedSimplifier([HallwayCompactor(), WarpSeverer()]).simplify(lg, LayoutOptions())

        assert 99 not in res.graph.rooms
        assert len(res.corridors) == 1
        assert res.corridors[0].intermediate_vnums == (99,)
        assert len(res.severed_chords) == 1
        assert res.severed_chords[0].metadata.get("warp_ramp_axes") == (2,)

    @pytest.mark.parametrize(
        ("terrains", "expected_surface"),
        [
            (
                (TerrainType.CITY, TerrainType.FIELD, TerrainType.FOREST, TerrainType.CITY),
                (True, True),
            ),
            (
                (TerrainType.CITY, TerrainType.INSIDE, TerrainType.FIELD, TerrainType.CITY),
                (False, True),
            ),
            (
                (TerrainType.INSIDE, TerrainType.UNDERGROUND, TerrainType.AIR, TerrainType.INSIDE),
                (False, False),
            ),
        ],
    )
    def test_corridor_segment_intermediate_surface_provenance(
        self,
        terrains: tuple[TerrainType, TerrainType, TerrainType, TerrainType],
        expected_surface: tuple[bool, bool],
    ) -> None:
        """HallwayCompactor records per-intermediate ground-surface flags on CorridorSegment."""
        vnums = [10, 11, 12, 13]
        _rooms, edges = _make_bidirectional_corridor(
            vnums,
            direction_forward=int(Direction.east),
            direction_backward=int(Direction.west),
        )
        rooms = {
            v: Room(vnum=v, name=f"R{v}", description="", terrain=t)
            for v, t in zip(vnums, terrains)
        }
        res = HallwayCompactor().simplify(
            LayoutGraph(rooms=rooms, edges=tuple(edges)), LayoutOptions()
        )
        assert len(res.corridors) == 1
        assert res.corridors[0].intermediate_vnums == (11, 12)
        assert res.corridors[0].intermediate_surface == expected_surface

    def test_corridor_segment_coerces_intermediate_surface_to_bool_tuple(self) -> None:
        """CorridorSegment.__post_init__ normalizes intermediate_surface lists into bool tuples."""
        seg = CorridorSegment(
            start_vnum=1,
            end_vnum=4,
            direction=int(Direction.east),
            intermediate_vnums=(2, 3),
            intermediate_surface=[1, 0],  # type: ignore[arg-type]
        )
        assert seg.intermediate_surface == (True, False)
        assert isinstance(seg.intermediate_surface, tuple)

    def test_uncompact_parallel_corridors_and_fallback_pair_matching(self) -> None:
        """Parallel corridors sharing endpoints uncompact only the severed non-ramp segment; pair fallback works without corridor metadata."""
        rooms = {
            v: Room(vnum=v, name=f"R{v}", description="", sector=0, terrain=TerrainType.INSIDE)
            for v in (10, 20, 11, 12, 13, 14, 15, 16, 30, 31, 32)
        }
        orig = LayoutGraph(
            rooms=rooms,
            edges=self._bidir_edges([
                (10, 11, Direction.east),
                (11, 12, Direction.east),
                (12, 20, Direction.east),
                (10, 13, Direction.up),
                (13, 14, Direction.up),
                (14, 20, Direction.up),
                (10, 15, Direction.north),
                (15, 16, Direction.north),
                (16, 20, Direction.north),
                (30, 31, Direction.east),
                (31, 32, Direction.east),
            ]),
        )
        corr_active = CorridorSegment(10, 20, int(Direction.east), (11, 12))
        corr_severed = CorridorSegment(10, 20, int(Direction.up), (13, 14))
        corr_ramp = CorridorSegment(10, 20, int(Direction.north), (15, 16))
        corr_fallback = CorridorSegment(30, 32, int(Direction.east), (31,))

        active_edge = LayoutEdge(
            src=10,
            dst=20,
            direction=int(Direction.east),
            weight=3,
            metadata={"corridor": corr_active, "is_corridor": True, "is_compacted": True},
        )
        severed_edge = LayoutEdge(
            src=10,
            dst=20,
            direction=int(Direction.up),
            weight=3,
            cut=True,
            metadata={"corridor": corr_severed, "is_corridor": True, "is_compacted": True},
        )
        ramp_edge = LayoutEdge(
            src=10,
            dst=20,
            direction=int(Direction.north),
            weight=3,
            cut=True,
            metadata={
                "corridor": corr_ramp,
                "is_corridor": True,
                "is_compacted": True,
                "warp_ramp_axes": (2,),
            },
        )
        # No "corridor" metadata -> exercises endpoint-pair fallback matching
        fallback_cut = LayoutEdge(
            src=30,
            dst=32,
            direction=int(Direction.east),
            weight=2,
            cut=True,
            metadata={"is_compacted": True},
        )
        simp = SimplifiedGraph(
            graph=LayoutGraph(
                rooms={v: rooms[v] for v in (10, 20, 30, 32)},
                edges=(active_edge,),
            ),
            corridors=(corr_active, corr_severed, corr_ramp, corr_fallback),
            severed_chords=(severed_edge, ramp_edge, fallback_cut),
        )

        res = uncompact_severed_corridors(orig, simp)

        # Only corr_severed (13, 14) and corr_fallback (31) are restored
        assert {13, 14, 31}.issubset(res.graph.rooms)
        assert {11, 12, 15, 16}.isdisjoint(res.graph.rooms)
        assert res.corridors == (corr_active, corr_ramp)
        active_triples = {(e.src, e.dst, e.direction) for e in res.graph.edges if not e.cut}
        assert (10, 20, int(Direction.east)) in active_triples
        assert (10, 13, int(Direction.up)) in active_triples
        assert (13, 14, int(Direction.up)) in active_triples
        assert (14, 20, int(Direction.up)) not in active_triples
        assert (30, 31, int(Direction.east)) in active_triples
        assert (31, 32, int(Direction.east)) not in active_triples
        severed_triples = {(e.src, e.dst, e.direction) for e in res.severed_chords}
        assert (10, 20, int(Direction.north)) in severed_triples
        assert (14, 20, int(Direction.up)) in severed_triples
        assert (31, 32, int(Direction.east)) in severed_triples

    def test_uncompact_severs_ray_blocked_start_end(self) -> None:
        """When start_vnum's ray is occupied and end_vnum's ray is free, cut start_vnum <-> first_inter."""
        # Models 261.wld staircase: 10 -U-> 11 occupies (11, Down), while (14, Up) is free.
        rooms = {
            v: Room(vnum=v, name=f"R{v}", description="", sector=0, terrain=TerrainType.INSIDE)
            for v in (10, 11, 12, 13, 14)
        }
        orig = LayoutGraph(
            rooms=rooms,
            edges=self._bidir_edges([
                (10, 11, Direction.up),
                (11, 12, Direction.down),
                (12, 13, Direction.down),
                (13, 14, Direction.down),
            ]),
        )
        corr = CorridorSegment(11, 14, int(Direction.down), (12, 13))
        kept = LayoutEdge(src=10, dst=11, direction=int(Direction.up), weight=1)
        kept_rev = LayoutEdge(src=11, dst=10, direction=int(Direction.down), weight=1)
        severed = LayoutEdge(
            src=11,
            dst=14,
            direction=int(Direction.down),
            weight=3,
            cut=True,
            metadata={"corridor": corr, "is_corridor": True, "is_compacted": True},
        )
        simp = SimplifiedGraph(
            graph=LayoutGraph(
                rooms={v: rooms[v] for v in (10, 11, 14)},
                edges=(kept, kept_rev),
            ),
            corridors=(corr,),
            severed_chords=(severed,),
        )

        res = uncompact_severed_corridors(orig, simp)

        assert {12, 13}.issubset(res.graph.rooms)
        active = {(e.src, e.dst, e.direction) for e in res.graph.edges if not e.cut}
        assert (11, 12, int(Direction.down)) not in active
        assert (12, 11, int(Direction.up)) not in active
        assert (12, 13, int(Direction.down)) in active
        assert (13, 14, int(Direction.down)) in active
        # Room 11 must have only one active Down edge (to 10, not to 12)
        down_from_11 = [e for e in res.graph.edges if not e.cut and e.src == 11 and e.direction == int(Direction.down)]
        assert [(e.src, e.dst) for e in down_from_11] == [(11, 10)]
        assert {(e.src, e.dst) for e in res.severed_chords} == {(11, 12), (12, 11)}

    def test_chained_simplifier_post_uncompact_dedup_when_both_ends_blocked(self) -> None:
        """When both ends of a severed compacted corridor are ray-blocked, post-uncompaction dedup eliminates duplicate rays."""
        rooms = {
            v: Room(vnum=v, name=f"R{v}", description="", sector=0, terrain=TerrainType.INSIDE)
            for v in (10, 11, 12, 20, 30)
        }
        edges = (
            LayoutEdge(src=10, dst=20, direction=int(Direction.east), weight=5),
            LayoutEdge(src=20, dst=10, direction=int(Direction.west), weight=5),
            LayoutEdge(src=12, dst=30, direction=int(Direction.west), weight=5),
            LayoutEdge(src=30, dst=12, direction=int(Direction.east), weight=5),
            LayoutEdge(src=10, dst=11, direction=int(Direction.east), weight=1),
            LayoutEdge(src=11, dst=10, direction=int(Direction.west), weight=1),
            LayoutEdge(src=11, dst=12, direction=int(Direction.east), weight=1),
            LayoutEdge(src=12, dst=11, direction=int(Direction.west), weight=1),
        )
        res = ChainedSimplifier([HallwayCompactor(), WarpSeverer()]).simplify(
            LayoutGraph(rooms=rooms, edges=edges), LayoutOptions()
        )
        assert 11 in res.graph.rooms
        assert res.corridors == ()
        # No room may carry two active edges along the same ray after simplification
        seen_rays: set[tuple[int, int]] = set()
        for e in res.graph.edges:
            if e.cut:
                continue
            key = (e.src, int(e.direction))
            assert key not in seen_rays, f"Duplicate active ray {key}"
            seen_rays.add(key)
        assert any(e.src == 10 and e.dst == 20 for e in res.graph.edges if not e.cut)
        assert any(e.src == 12 and e.dst == 30 for e in res.graph.edges if not e.cut)
        assert {(e.src, e.dst) for e in res.severed_chords} == {(10, 11), (11, 10), (11, 12), (12, 11)}
