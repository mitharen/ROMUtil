"""Comprehensive unit and integration tests for MILP cluster solver and HierarchicalTreeSolver."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
from unittest.mock import MagicMock, patch

import pytest
from pyomo.opt import SolverStatus as PyomoSolverStatus, TerminationCondition

from romutil.layout import (
    ArticulationPointCut,
    BlockCutTreeBuilder,
    BridgeCut,
    CutType,
    HierarchicalClusterSolver,
    HierarchicalLayoutSolver,
    HierarchicalTreeSolver,
    LayoutEdge,
    LayoutGraph,
    NodeSolution,
    SimplifiedGraph,
    SolveTree,
    SolveTreeNode,
    SplitPairCut,
    SpqrTreeBuilder,
    TreeNodeType,
    TreeSolution,
    TreeSolver,
    build_block_spqr_tree,
    solve_cluster,
)
from romutil.layout.milp.clearance import ClearanceViolation
from romutil.layout.milp.formulation import ClusterFormulation, formulate_cluster_model
from romutil.layout.milp.inventory import (
    ActiveEdge,
    ClusterInventory,
    GatewayCutHandler,
    InterChildBridgeHandler,
    SplitPairHandler,
    derive_child_sub_boxes,
    get_child_boundary_ports,
    inventory_cluster,
)
from romutil.layout.milp.solver import LayoutInfeasibleError, solve_and_extract
from romutil.parser import parse_file
from romutil.layout.geometry import (
    BoundingBox3D,
    Segment3D,
    point_in_segment_interior,
    segment_box_penetration,
    segment_room_penetration,
    segments_intersect_3d,
)
from romutil.models import Direction, Exit, Room
from romutil.types import (
    Coord3D,
    LayoutOptions,
    LayoutSolverError,
    SolvedLayout,
    SolverStatus,
    WorldGraph,
)


def _make_room(vnum: int, exits: list[Exit] | None = None) -> Room:
    """Helper to construct a Room with given exits."""
    return Room(
        vnum=vnum,
        name=f"Room {vnum}",
        description="",
        exits=tuple(exits or []),
    )


def _make_graph(
    rooms: Sequence[int],
    edges: Sequence[tuple[int, int, Direction | int, int]],
    cut_edges: Sequence[tuple[int, int, Direction | int, int]] | None = None,
) -> LayoutGraph:
    """Helper to construct a LayoutGraph."""
    room_defs = {v: _make_room(v) for v in rooms}
    layout_edges: list[LayoutEdge] = []
    for u, v, d, w in edges:
        layout_edges.append(
            LayoutEdge(src=u, dst=v, direction=int(d), weight=w, cut=False)
        )
    if cut_edges:
        for u, v, d, w in cut_edges:
            layout_edges.append(
                LayoutEdge(src=u, dst=v, direction=int(d), weight=w, cut=True)
            )
    return LayoutGraph(rooms=room_defs, edges=tuple(layout_edges))


class TestParentClusterMILP:
    """Unit tests for solve_cluster core mathematical formulation and clearances."""

    def test_empty_parent_and_children(self) -> None:
        """Empty rooms and children returns empty NodeSolution."""
        node = SolveTreeNode(node_id="empty_p", node_type="container", rooms=frozenset())
        graph = LayoutGraph(rooms={}, edges=())
        sol = solve_cluster(node, {}, graph)

        assert sol.node_id == "empty_p"
        assert sol.local_coordinates == {}
        assert sol.bounding_box is None
        assert sol.metadata == {"child_offsets": {}}

    def test_single_room_parent_no_children(self) -> None:
        """Single room parent with no children delegates to leaf solve."""
        node = SolveTreeNode(node_id="single_p", node_type="block", rooms=frozenset({10}))
        graph = _make_graph([10], [])
        sol = solve_cluster(node, {}, graph)

        assert sol.local_coordinates == {10: Coord3D(0, 0, 0)}
        assert sol.bounding_box == BoundingBox3D(0, 0, 0, 0, 0, 0)
        assert sol.metadata == {"child_offsets": {}, "status": SolverStatus.OPTIMAL}

    def test_1cut_gateway_articulation_alignment(self) -> None:
        """1-Cut gateway: parent square with child triangle attached at articulation point.

        Child placed outside parent, gateway aligned, zero collision.
        """
        # Parent square: 1 -E-> 2 -N-> 3 -W-> 4 -S-> 1
        # Articulation anchor: room 2
        # Child triangle: 2 -E-> 5 -N-> 6 -W-> 7 -S-> 2 (or triangle 2 -E-> 5, 5 -N-> 6, 6 -SW-> 2)
        parent_rooms = [1, 2, 3, 4]
        child_rooms = [2, 5, 6]
        all_rooms = [1, 2, 3, 4, 5, 6]

        parent_edges = [
            (1, 2, Direction.east, 1),
            (2, 3, Direction.north, 1),
            (3, 4, Direction.west, 1),
            (4, 1, Direction.south, 1),
        ]
        child_edges = [
            (2, 5, Direction.east, 1),
            (5, 6, Direction.north, 1),
            (6, 2, Direction.southwest, 1),  # closing south-west link
        ]
        all_edges = parent_edges + child_edges
        graph = _make_graph(all_rooms, all_edges)

        child_node = SolveTreeNode(
            node_id="child_tri",
            node_type="leaf",
            rooms=frozenset(child_rooms),
            metadata={"cut_type": "articulation_point", "anchor_vnum": 2},
        )
        child_sol = solve_cluster(child_node, graph)

        parent_node = SolveTreeNode(
            node_id="parent_sq",
            node_type="block",
            rooms=frozenset(parent_rooms),
            children=(child_node,),
        )
        parent_sol = solve_cluster(parent_node, {child_node.node_id: child_sol}, graph)

        # 1. Articulation anchor alignment:
        # In parent frame: parent_coords[2] == child_offset + child_coords[2]
        c_off = parent_sol.metadata["child_offsets"][child_node.node_id]
        c2 = child_sol.local_coordinates[2]
        p2 = parent_sol.local_coordinates[2]
        assert p2.x == c_off.x + c2.x
        assert p2.y == c_off.y + c2.y
        assert p2.z == c_off.z + c2.z

        # 2. Child placed outside parent square:
        # Transform all child rooms into parent frame and verify zero collision with other parent rooms
        placed_child_coords = {
            v: Coord3D(c_off.x + pt.x, c_off.y + pt.y, c_off.z + pt.z)
            for v, pt in child_sol.local_coordinates.items()
        }

        # Parent rooms 1, 3, 4 must not collide with child rooms 5, 6
        for pr in [1, 3, 4]:
            for cr in [5, 6]:
                assert parent_sol.local_coordinates[pr] != placed_child_coords[cr]

        # 3. Macro-box clearance: non-anchor parent rooms (1, 3, 4) cannot lie inside child's sub-boxes
        child_sub_boxes = derive_child_sub_boxes(child_node, child_sol, frozenset(get_child_boundary_ports(child_node)))
        assert child_sub_boxes
        for pr in [1, 3, 4]:
            p_pt = parent_sol.local_coordinates[pr]
            for sb in child_sub_boxes:
                sb_in_parent = BoundingBox3D(
                    min_x=c_off.x + sb.min_x,
                    max_x=c_off.x + sb.max_x,
                    min_y=c_off.y + sb.min_y,
                    max_y=c_off.y + sb.max_y,
                    min_z=c_off.z + sb.min_z,
                    max_z=c_off.z + sb.max_z,
                )
                assert not sb_in_parent.contains_point(p_pt)

    def test_2cut_split_pair_side_by_side(self) -> None:
        """2-Cut split pair: parent container with 2 parallel child paths between poles.

        Children placed side-by-side with non-overlapping bounding boxes.
        """
        # Poles 1 and 2 in parent container
        # Child 1: path through room 3 (1 -N-> 3 -N-> 2)
        # Child 2: path through room 4 (1 -N-> 4 -N-> 2)
        # Doorway edges: (1, 3, North), (3, 2, North), (1, 4, East), (4, 2, North)
        poles = [1, 2]
        c1_rooms = [3]
        c2_rooms = [4]
        all_rooms = [1, 2, 3, 4]

        edges = [
            (1, 3, Direction.north, 1),
            (3, 2, Direction.north, 1),
            (1, 4, Direction.east, 1),
            (4, 2, Direction.north, 1),
        ]
        graph = _make_graph(all_rooms, edges)

        child1 = SolveTreeNode(node_id="path_3", node_type="leaf", rooms=frozenset(c1_rooms))
        child2 = SolveTreeNode(node_id="path_4", node_type="leaf", rooms=frozenset(c2_rooms))

        sol1 = solve_cluster(child1, graph)
        sol2 = solve_cluster(child2, graph)

        parent_node = SolveTreeNode(
            node_id="split_container",
            node_type="split_pair_container",
            rooms=frozenset(poles),
            children=(child1, child2),
            metadata={"cut_type": "split_pair", "poles": (1, 2)},
        )

        parent_sol = solve_cluster(
            parent_node,
            {child1.node_id: sol1, child2.node_id: sol2},
            graph,
        )

        off1 = parent_sol.metadata["child_offsets"][child1.node_id]
        off2 = parent_sol.metadata["child_offsets"][child2.node_id]

        assert sol1.bounding_box is not None and sol2.bounding_box is not None
        b1 = sol1.bounding_box
        b2 = sol2.bounding_box

        box1 = BoundingBox3D(
            min_x=off1.x + b1.min_x,
            max_x=off1.x + b1.max_x,
            min_y=off1.y + b1.min_y,
            max_y=off1.y + b1.max_y,
            min_z=off1.z + b1.min_z,
            max_z=off1.z + b1.max_z,
        )
        box2 = BoundingBox3D(
            min_x=off2.x + b2.min_x,
            max_x=off2.x + b2.max_x,
            min_y=off2.y + b2.min_y,
            max_y=off2.y + b2.max_y,
            min_z=off2.z + b2.min_z,
            max_z=off2.z + b2.max_z,
        )

        # Must not intersect
        assert not box1.intersects(box2)

        # Poles 1 and 2 in parent coordinates
        p1 = parent_sol.local_coordinates[1]
        p2 = parent_sol.local_coordinates[2]
        assert p1 != p2

    def test_2cut_split_pair_with_shared_poles(self) -> None:
        """2-Cut split pair where child subtrees contain the poles aligns poles precisely."""
        poles = (1, 2)
        c1_rooms = [1, 2, 3]
        c2_rooms = [1, 2, 4, 5]
        all_rooms = [1, 2, 3, 4, 5]

        edges = [
            (1, 3, Direction.north, 1),
            (3, 2, Direction.north, 1),
            (1, 4, Direction.east, 1),
            (4, 5, Direction.north, 2),
            (5, 2, Direction.west, 1),
        ]
        graph = _make_graph(all_rooms, edges)

        child1 = SolveTreeNode(node_id="spqr_c1", node_type="series_loop", rooms=frozenset(c1_rooms))
        child2 = SolveTreeNode(node_id="spqr_c2", node_type="series_loop", rooms=frozenset(c2_rooms))

        sol1 = solve_cluster(child1, graph)
        sol2 = solve_cluster(child2, graph)

        parent_node = SolveTreeNode(
            node_id="spqr_p",
            node_type="split_pair_container",
            rooms=frozenset({1, 2}),
            children=(child1, child2),
            metadata={"cut_type": "split_pair", "poles": poles},
        )

        parent_sol = solve_cluster(
            parent_node,
            {child1.node_id: sol1, child2.node_id: sol2},
            graph,
        )

        off1 = parent_sol.metadata["child_offsets"][child1.node_id]
        off2 = parent_sol.metadata["child_offsets"][child2.node_id]

        p1 = parent_sol.local_coordinates[1]
        p2 = parent_sol.local_coordinates[2]

        # Verify pole 1 aligned with both children
        assert p1.x == off1.x + sol1.local_coordinates[1].x
        assert p1.y == off1.y + sol1.local_coordinates[1].y
        assert p1.z == off1.z + sol1.local_coordinates[1].z

        assert p1.x == off2.x + sol2.local_coordinates[1].x
        assert p1.y == off2.y + sol2.local_coordinates[1].y
        assert p1.z == off2.z + sol2.local_coordinates[1].z

        # Verify pole 2 aligned with both children
        assert p2.x == off1.x + sol1.local_coordinates[2].x
        assert p2.y == off1.y + sol1.local_coordinates[2].y
        assert p2.z == off1.z + sol1.local_coordinates[2].z

        assert p2.x == off2.x + sol2.local_coordinates[2].x
        assert p2.y == off2.y + sol2.local_coordinates[2].y
        assert p2.z == off2.z + sol2.local_coordinates[2].z

    def test_child_child_box_separation(self) -> None:
        """Child-child box separation: parent with 2 child subtrees -> bounding boxes strictly non-overlapping."""
        # Parent room 10
        # Child 1: rooms 1, 2 (East) attached to 10 via doorway (10 -E-> 1)
        # Child 2: rooms 3, 4 (North) attached to 10 via doorway (10 -N-> 3)
        parent_rooms = [10]
        c1_rooms = [1, 2]
        c2_rooms = [3, 4]
        all_rooms = [10, 1, 2, 3, 4]

        edges = [
            (10, 1, Direction.east, 1),
            (1, 2, Direction.east, 1),
            (10, 3, Direction.north, 1),
            (3, 4, Direction.north, 1),
        ]
        graph = _make_graph(all_rooms, edges)

        child1 = SolveTreeNode(node_id="child1", node_type="leaf", rooms=frozenset(c1_rooms))
        child2 = SolveTreeNode(node_id="child2", node_type="leaf", rooms=frozenset(c2_rooms))

        sol1 = solve_cluster(child1, graph)
        sol2 = solve_cluster(child2, graph)

        parent_node = SolveTreeNode(
            node_id="parent_node",
            node_type="block",
            rooms=frozenset(parent_rooms),
            children=(child1, child2),
        )

        parent_sol = solve_cluster(
            parent_node,
            {child1.node_id: sol1, child2.node_id: sol2},
            graph,
        )

        off1 = parent_sol.metadata["child_offsets"][child1.node_id]
        off2 = parent_sol.metadata["child_offsets"][child2.node_id]

        assert sol1.bounding_box is not None and sol2.bounding_box is not None
        b1 = sol1.bounding_box
        b2 = sol2.bounding_box

        box1 = BoundingBox3D(
            min_x=off1.x + b1.min_x,
            max_x=off1.x + b1.max_x,
            min_y=off1.y + b1.min_y,
            max_y=off1.y + b1.max_y,
            min_z=off1.z + b1.min_z,
            max_z=off1.z + b1.max_z,
        )
        box2 = BoundingBox3D(
            min_x=off2.x + b2.min_x,
            max_x=off2.x + b2.max_x,
            min_y=off2.y + b2.min_y,
            max_y=off2.y + b2.max_y,
            min_z=off2.z + b2.min_z,
            max_z=off2.z + b2.max_z,
        )

        assert not box1.intersects(box2)

    def test_multi_component_world_root_packing(self) -> None:
        """Multi-component world root (parent with 0 rooms, 2 child components) packed side-by-side without collision."""
        c1_rooms = [1, 2, 3, 4]
        c2_rooms = [5, 6, 7, 8]
        all_rooms = c1_rooms + c2_rooms

        edges = [
            # Comp 1: square
            (1, 2, Direction.east, 1),
            (2, 3, Direction.north, 1),
            (3, 4, Direction.west, 1),
            (4, 1, Direction.south, 1),
            # Comp 2: square
            (5, 6, Direction.east, 1),
            (6, 7, Direction.north, 1),
            (7, 8, Direction.west, 1),
            (8, 5, Direction.south, 1),
        ]
        graph = _make_graph(all_rooms, edges)

        comp1 = SolveTreeNode(node_id="comp1", node_type="leaf", rooms=frozenset(c1_rooms))
        comp2 = SolveTreeNode(node_id="comp2", node_type="leaf", rooms=frozenset(c2_rooms))

        sol1 = solve_cluster(comp1, graph)
        sol2 = solve_cluster(comp2, graph)

        world_root = SolveTreeNode(
            node_id="world_root",
            node_type="world_root",
            rooms=frozenset(),
            children=(comp1, comp2),
        )

        root_sol = solve_cluster(
            world_root,
            {comp1.node_id: sol1, comp2.node_id: sol2},
            graph,
        )

        assert root_sol.local_coordinates == {}
        assert root_sol.bounding_box is not None

        off1 = root_sol.metadata["child_offsets"][comp1.node_id]
        off2 = root_sol.metadata["child_offsets"][comp2.node_id]

        assert sol1.bounding_box is not None and sol2.bounding_box is not None
        b1 = sol1.bounding_box
        b2 = sol2.bounding_box

        box1 = BoundingBox3D(
            min_x=off1.x + b1.min_x,
            max_x=off1.x + b1.max_x,
            min_y=off1.y + b1.min_y,
            max_y=off1.y + b1.max_y,
            min_z=off1.z + b1.min_z,
            max_z=off1.z + b1.max_z,
        )
        box2 = BoundingBox3D(
            min_x=off2.x + b2.min_x,
            max_x=off2.x + b2.max_x,
            min_y=off2.y + b2.min_y,
            max_y=off2.y + b2.max_y,
            min_z=off2.z + b2.min_z,
            max_z=off2.z + b2.max_z,
        )

        assert not box1.intersects(box2)

        # Min corner of overall bounding box must be at (0, 0, 0)
        assert root_sol.bounding_box is not None
        assert (root_sol.bounding_box.min_x, root_sol.bounding_box.min_y, root_sol.bounding_box.min_z) == (0, 0, 0)

    def test_reverse_doorway_edge_alignment(self) -> None:
        """1-Cut doorway edge directed from child to parent (reverse) aligns correctly."""
        # Parent room 10
        # Child rooms [1, 2], edge from child 2 to parent 10: 2 -E-> 10
        parent_rooms = [10]
        child_rooms = [1, 2]
        edges = [
            (1, 2, Direction.east, 1),
            (2, 10, Direction.east, 1),  # child -> parent
        ]
        graph = _make_graph([10, 1, 2], edges)

        child = SolveTreeNode(node_id="c_rev", node_type="leaf", rooms=frozenset(child_rooms))
        child_sol = solve_cluster(child, graph)

        parent_node = SolveTreeNode(
            node_id="p_rev",
            node_type="block",
            rooms=frozenset(parent_rooms),
            children=(child,),
        )
        parent_sol = solve_cluster(parent_node, {child.node_id: child_sol}, graph)

        off = parent_sol.metadata["child_offsets"][child.node_id]
        p10 = parent_sol.local_coordinates[10]
        c2 = child_sol.local_coordinates[2]

        # Room 10 is 1 step East of child room 2: p10.x - (off.x + c2.x) >= 1
        assert p10.x - (off.x + c2.x) >= 1


class TestParentFallbackAndRobustness:
    """Unit tests verifying fail-fast behavior, solver fallback, and error handling."""

    def test_solve_empty_node(self) -> None:
        """Solving completely empty node returns clean empty NodeSolution."""
        node = SolveTreeNode(node_id="empty_test", node_type="container", rooms=frozenset())
        graph = LayoutGraph(rooms={}, edges=())
        sol = solve_cluster(node, {}, graph)
        assert sol.local_coordinates == {}
        assert sol.bounding_box is None

    def test_solve_single_room_no_children(self) -> None:
        """Single room container with no children places room at origin directly."""
        node = SolveTreeNode(node_id="single_test", node_type="leaf", rooms=frozenset({10}))
        graph = LayoutGraph(rooms={10: _make_room(10)}, edges=())
        sol = solve_cluster(node, {}, graph)
        assert sol.local_coordinates == {10: Coord3D(0, 0, 0)}

    def test_solver_unavailable_raises_error(self) -> None:
        """Invalid solver name raises LayoutSolverError."""
        parent_rooms = [1, 2]
        child_rooms = [3, 4]
        edges = [
            (1, 2, Direction.east, 1),
            (2, 3, Direction.north, 1),
            (3, 4, Direction.north, 1),
        ]
        graph = _make_graph([1, 2, 3, 4], edges)
        child = SolveTreeNode(node_id="c_fb", node_type="leaf", rooms=frozenset(child_rooms))
        child_sol = solve_cluster(child, graph)

        parent = SolveTreeNode(
            node_id="p_fb",
            node_type="block",
            rooms=frozenset(parent_rooms),
            children=(child,),
        )
        with pytest.raises(LayoutSolverError):
            solve_cluster(
                parent,
                {child.node_id: child_sol},
                graph,
                solver_name="nonexistent_solver_xyz",
            )

    def test_solver_factory_exception_raises_error(self) -> None:
        """Exception during pyo.SolverFactory raises LayoutSolverError."""
        parent_rooms = [1, 2]
        edges = [(1, 2, Direction.east, 1)]
        graph = _make_graph(parent_rooms, edges)
        child = SolveTreeNode(node_id="c_exc", node_type="leaf", rooms=frozenset({3}))
        child_sol = NodeSolution(node_id="c_exc", local_coordinates={3: Coord3D(0, 0, 0)}, sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),))

        parent = SolveTreeNode(node_id="p_exc", node_type="block", rooms=frozenset(parent_rooms), children=(child,))

        with patch("pyomo.environ.SolverFactory", side_effect=RuntimeError("Solver init failure")):
            with pytest.raises(LayoutSolverError):
                solve_cluster(parent, {child.node_id: child_sol}, graph)

    def test_solve_cluster_unexpected_exception_wrapping(self) -> None:
        """Unexpected non-LayoutSolverError exceptions in solve_cluster are wrapped in LayoutSolverError."""
        node = SolveTreeNode(node_id="p_unexp", node_type="leaf", rooms=frozenset({1, 2}))
        graph = _make_graph([1, 2], [(1, 2, Direction.east, 1)])
        with patch("romutil.layout.milp.cluster.formulate_cluster_model", side_effect=RuntimeError("Simulated formulation error")):
            with pytest.raises(LayoutSolverError, match="MILP solver failed for cluster 'p_unexp': Simulated formulation error"):
                solve_cluster(node, {}, graph)

    def test_solver_infeasible_status_raises_error(self) -> None:
        """Infeasible solver status cleanly raises LayoutSolverError."""
        parent_rooms = [1, 2]
        edges = [(1, 2, Direction.east, 1)]
        graph = _make_graph(parent_rooms, edges)
        child = SolveTreeNode(node_id="c_inf", node_type="leaf", rooms=frozenset({3}))
        child_sol = NodeSolution(node_id="c_inf", local_coordinates={3: Coord3D(0, 0, 0)}, sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),))

        parent = SolveTreeNode(node_id="p_inf", node_type="block", rooms=frozenset(parent_rooms), children=(child,))

        mock_solver = MagicMock()
        mock_solver.available.return_value = True
        mock_results = MagicMock()
        mock_results.solver.status = PyomoSolverStatus.error
        mock_results.solver.termination_condition = TerminationCondition.infeasible
        mock_solver.solve.return_value = mock_results

        with patch("pyomo.environ.SolverFactory", return_value=mock_solver):
            with pytest.raises(LayoutSolverError):
                solve_cluster(parent, {child.node_id: child_sol}, graph)

    def test_solver_none_coordinate_value_raises_error(self) -> None:
        """pyo.value returning None raises LayoutSolverError."""
        parent_rooms = [1, 2]
        edges = [(1, 2, Direction.east, 1)]
        graph = _make_graph(parent_rooms, edges)
        child = SolveTreeNode(node_id="c_none", node_type="leaf", rooms=frozenset({3}))
        child_sol = NodeSolution(node_id="c_none", local_coordinates={3: Coord3D(0, 0, 0)}, sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),))

        parent = SolveTreeNode(node_id="p_none", node_type="block", rooms=frozenset(parent_rooms), children=(child,))

        mock_solver = MagicMock()
        mock_solver.available.return_value = True
        mock_results = MagicMock()
        mock_results.solver.status = PyomoSolverStatus.ok
        mock_results.solver.termination_condition = TerminationCondition.optimal
        mock_solver.solve.return_value = mock_results

        with patch("pyomo.environ.SolverFactory", return_value=mock_solver):
            with patch("pyomo.environ.value", return_value=None):
                with pytest.raises(LayoutSolverError):
                    solve_cluster(parent, {child.node_id: child_sol}, graph)

    def test_timeout_options_configuration(self) -> None:
        """Options timeout_seconds are passed to CBC and GLPK solvers."""
        parent_rooms = [1, 2]
        edges = [(1, 2, Direction.east, 1)]
        graph = _make_graph(parent_rooms, edges)
        child = SolveTreeNode(node_id="c_to", node_type="leaf", rooms=frozenset({3}))
        child_sol = NodeSolution(node_id="c_to", local_coordinates={3: Coord3D(0, 0, 0)}, sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),))
        parent = SolveTreeNode(node_id="p_to", node_type="block", rooms=frozenset(parent_rooms), children=(child,))
        opts = LayoutOptions(timeout_seconds=30)

        mock_cbc = MagicMock()
        mock_cbc.available.return_value = True
        mock_cbc.options = {}
        mock_results = MagicMock()
        mock_results.solver.status = PyomoSolverStatus.ok
        mock_results.solver.termination_condition = TerminationCondition.optimal
        mock_cbc.solve.return_value = mock_results

        with patch("pyomo.environ.SolverFactory", return_value=mock_cbc):
            with patch("pyomo.environ.value", side_effect=[0, 0, 0, 1, 0, 0, 2, 0, 0]):
                solve_cluster(parent, {child.node_id: child_sol}, graph, options=opts, solver_name="cbc")
                assert mock_cbc.options.get("seconds") == 30

        mock_glpk = MagicMock()
        mock_glpk.available.return_value = True
        mock_glpk.options = {}
        mock_glpk.solve.return_value = mock_results

        with patch("pyomo.environ.SolverFactory", return_value=mock_glpk):
            with patch("pyomo.environ.value", side_effect=[0, 0, 0, 1, 0, 0, 2, 0, 0]):
                solve_cluster(parent, {child.node_id: child_sol}, graph, options=opts, solver_name="glpk")
                assert mock_glpk.options.get("tmlim") == 30

    def test_unconnected_overlapping_boxes_separated_by_milp(self) -> None:
        """MILP separates multiple unconnected children whose default placements collide."""
        c1 = SolveTreeNode(node_id="fb_c1", node_type="leaf", rooms=frozenset({1}))
        c2 = SolveTreeNode(node_id="fb_c2", node_type="leaf", rooms=frozenset({2}))
        sol1 = NodeSolution(node_id="fb_c1", local_coordinates={1: Coord3D(0, 0, 0)}, sub_boxes=(BoundingBox3D(0, 1, 0, 1, 0, 1),))
        sol2 = NodeSolution(node_id="fb_c2", local_coordinates={2: Coord3D(0, 0, 0)}, sub_boxes=(BoundingBox3D(0, 1, 0, 1, 0, 1),))

        parent = SolveTreeNode(node_id="p_fb_boxes", node_type="container", rooms=frozenset(), children=(c1, c2))
        graph = LayoutGraph(rooms={}, edges=())

        sol = solve_cluster(parent, {c1.node_id: sol1, c2.node_id: sol2}, graph)
        off1 = sol.metadata["child_offsets"]["fb_c1"]
        off2 = sol.metadata["child_offsets"]["fb_c2"]

        box1 = (off1.x, off1.x + 1, off1.y, off1.y + 1, off1.z, off1.z + 1)
        box2 = (off2.x, off2.x + 1, off2.y, off2.y + 1, off2.z, off2.z + 1)
        overlap = not (
            box1[1] < box2[0] or box1[0] > box2[1]
            or box1[3] < box2[2] or box1[2] > box2[3]
            or box1[5] < box2[4] or box1[4] > box2[5]
        )
        assert not overlap

    def test_stretched_gateway_corridor_avoids_piercing_third_party_room(self) -> None:
        """A stretched gateway corridor avoids piercing a third-party parent room along its line of sight."""
        parent_rooms = [1, 2]
        child_rooms = [3]
        all_rooms = [1, 2, 3]

        edges = [(1, 3, Direction.east, 4)]
        graph = _make_graph(all_rooms, edges)

        child_node = SolveTreeNode(
            node_id="child_box",
            node_type="leaf",
            rooms=frozenset(child_rooms),
        )
        child_sol = NodeSolution(
            node_id="child_box",
            local_coordinates={3: Coord3D(0, 0, 0)},
            sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),),
        )

        parent_node = SolveTreeNode(
            node_id="parent_cluster",
            node_type="block",
            rooms=frozenset(parent_rooms),
            children=(child_node,),
        )

        sol = solve_cluster(parent_node, {child_node.node_id: child_sol}, graph)

        p1 = sol.local_coordinates[1]
        p2 = sol.local_coordinates[2]
        c_off = sol.metadata["child_offsets"][child_node.node_id]
        p3 = Coord3D(c_off.x, c_off.y, c_off.z)

        gateway_seg = Segment3D(p1, p3)

        assert not point_in_segment_interior(p2, gateway_seg)
        assert not segment_room_penetration(gateway_seg, p2)

    def test_gateway_corridor_avoids_piercing_sibling_child_box(self) -> None:
        """A gateway corridor entering child k avoids piercing sibling child macro-box j."""
        parent_rooms = [1]
        child_k_rooms = [2]
        child_j_rooms = [3, 4]
        all_rooms = [1, 2, 3, 4]

        edges = [
            (1, 2, Direction.east, 4),
            (3, 4, Direction.north, 1),
        ]
        graph = _make_graph(all_rooms, edges)

        child_k = SolveTreeNode(node_id="child_k", node_type="leaf", rooms=frozenset(child_k_rooms))
        child_k_sol = NodeSolution(
            node_id="child_k",
            local_coordinates={2: Coord3D(0, 0, 0)},
            sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),),
        )

        child_j = SolveTreeNode(node_id="child_j", node_type="leaf", rooms=frozenset(child_j_rooms))
        child_j_sol = NodeSolution(
            node_id="child_j",
            local_coordinates={3: Coord3D(0, 0, 0), 4: Coord3D(0, 1, 0)},
            sub_boxes=(BoundingBox3D(0, 0, 0, 1, 0, 0),),
        )

        parent_node = SolveTreeNode(
            node_id="parent_siblings",
            node_type="block",
            rooms=frozenset(parent_rooms),
            children=(child_k, child_j),
        )

        sol = solve_cluster(
            parent_node,
            {child_k.node_id: child_k_sol, child_j.node_id: child_j_sol},
            graph,
        )

        p1 = sol.local_coordinates[1]
        off_k = sol.metadata["child_offsets"][child_k.node_id]
        p2 = Coord3D(off_k.x, off_k.y, off_k.z)

        gateway_seg = Segment3D(p1, p2)

        off_j = sol.metadata["child_offsets"][child_j.node_id]
        box_j = BoundingBox3D(
            min_x=off_j.x,
            max_x=off_j.x,
            min_y=off_j.y,
            max_y=off_j.y + 1,
            min_z=off_j.z,
            max_z=off_j.z,
        )

        assert not segment_box_penetration(gateway_seg, box_j)

    def test_crossing_perpendicular_corridors_separated_in_3d(self) -> None:
        """Perpendicular non-incident doorway corridors separate onto distinct Z coordinates or non-overlapping spans."""
        parent_rooms = [1, 3]
        child_1_rooms = [2]
        child_2_rooms = [4]
        all_rooms = [1, 2, 3, 4]

        edges = [
            (1, 2, Direction.east, 4),
            (3, 4, Direction.north, 4),
        ]
        graph = _make_graph(all_rooms, edges)

        child_1 = SolveTreeNode(node_id="c1", node_type="leaf", rooms=frozenset(child_1_rooms))
        child_1_sol = NodeSolution(
            node_id="c1",
            local_coordinates={2: Coord3D(0, 0, 0)},
            sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),),
        )

        child_2 = SolveTreeNode(node_id="c2", node_type="leaf", rooms=frozenset(child_2_rooms))
        child_2_sol = NodeSolution(
            node_id="c2",
            local_coordinates={4: Coord3D(0, 0, 0)},
            sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),),
        )

        parent_node = SolveTreeNode(
            node_id="p_cross",
            node_type="block",
            rooms=frozenset(parent_rooms),
            children=(child_1, child_2),
        )

        sol = solve_cluster(
            parent_node,
            {child_1.node_id: child_1_sol, child_2.node_id: child_2_sol},
            graph,
        )

        p1 = sol.local_coordinates[1]
        off1 = sol.metadata["child_offsets"][child_1.node_id]
        p2 = Coord3D(off1.x, off1.y, off1.z)

        p3 = sol.local_coordinates[3]
        off2 = sol.metadata["child_offsets"][child_2.node_id]
        p4 = Coord3D(off2.x, off2.y, off2.z)

        seg1 = Segment3D(p1, p2)
        seg2 = Segment3D(p3, p4)

        assert not segments_intersect_3d(seg1, seg2)

    def test_crossing_doorway_and_internal_corridor_separated_in_3d(self) -> None:
        """Perpendicular doorway corridor and internal parent street separate cleanly."""
        parent_rooms = [1, 3, 4]
        child_rooms = [2]
        all_rooms = [1, 2, 3, 4]

        edges = [
            (3, 4, Direction.north, 4),
            (1, 2, Direction.east, 4),
        ]
        graph = _make_graph(all_rooms, edges)

        child = SolveTreeNode(node_id="c_gw", node_type="leaf", rooms=frozenset(child_rooms))
        child_sol = NodeSolution(
            node_id="c_gw",
            local_coordinates={2: Coord3D(0, 0, 0)},
            sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),),
        )

        parent_node = SolveTreeNode(
            node_id="p_gw_int",
            node_type="block",
            rooms=frozenset(parent_rooms),
            children=(child,),
        )

        sol = solve_cluster(parent_node, {child.node_id: child_sol}, graph)

        p1 = sol.local_coordinates[1]
        off = sol.metadata["child_offsets"][child.node_id]
        p2 = Coord3D(off.x, off.y, off.z)

        p3 = sol.local_coordinates[3]
        p4 = sol.local_coordinates[4]

        gw_seg = Segment3D(p1, p2)
        int_seg = Segment3D(p3, p4)

        assert not segments_intersect_3d(gw_seg, int_seg)

    def test_milp_corridor_clearance_and_sibling_box_avoidance(self) -> None:
        """MILP solver places child boxes without corridor piercing."""
        parent_rooms = [1, 2]
        all_rooms = [1, 2, 3, 4]

        edges = [
            (2, 1, Direction.north, 1),
            (1, 3, Direction.east, 3),
            (2, 4, Direction.east, 3),
        ]
        graph = _make_graph(all_rooms, edges)

        c1 = SolveTreeNode(node_id="fb_c1", node_type="leaf", rooms=frozenset({3}))
        c2 = SolveTreeNode(node_id="fb_c2", node_type="leaf", rooms=frozenset({4}))
        sol1 = NodeSolution(node_id="fb_c1", local_coordinates={3: Coord3D(0, 0, 0)}, sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),))
        sol2 = NodeSolution(node_id="fb_c2", local_coordinates={4: Coord3D(0, 0, 0)}, sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),))

        parent = SolveTreeNode(node_id="p_fb_corr", node_type="block", rooms=frozenset(parent_rooms), children=(c1, c2))

        sol = solve_cluster(parent, {c1.node_id: sol1, c2.node_id: sol2}, graph)

        p1 = sol.local_coordinates[1]
        p2 = sol.local_coordinates[2]
        off1 = sol.metadata["child_offsets"]["fb_c1"]
        off2 = sol.metadata["child_offsets"]["fb_c2"]

        seg1 = Segment3D(p1, Coord3D(off1.x, off1.y, off1.z))
        seg2 = Segment3D(p2, Coord3D(off2.x, off2.y, off2.z))

        assert not point_in_segment_interior(p2, seg1)
        assert not point_in_segment_interior(p1, seg2)
        assert not segments_intersect_3d(seg1, seg2)

    def test_gateway_corridor_directions_west_south_vertical(self) -> None:
        """Gateway corridors along West, South, and Up/Down directions enforce clearance."""
        for d in [Direction.west, Direction.south, Direction.up, Direction.down]:
            parent_rooms = [1, 2]
            child_rooms = [3]
            all_rooms = [1, 2, 3]
            edges = [(1, 3, d, 4)]
            graph = _make_graph(all_rooms, edges)

            child_node = SolveTreeNode(node_id=f"c_{d.name}", node_type="leaf", rooms=frozenset(child_rooms))
            child_sol = NodeSolution(
                node_id=f"c_{d.name}",
                local_coordinates={3: Coord3D(0, 0, 0)},
                sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),),
            )

            parent_node = SolveTreeNode(
                node_id=f"p_{d.name}",
                node_type="block",
                rooms=frozenset(parent_rooms),
                children=(child_node,),
            )

            sol = solve_cluster(parent_node, {child_node.node_id: child_sol}, graph)
            p1 = sol.local_coordinates[1]
            p2 = sol.local_coordinates[2]
            c_off = sol.metadata["child_offsets"][child_node.node_id]
            p3 = Coord3D(c_off.x, c_off.y, c_off.z)

            seg = Segment3D(p1, p3)
            assert not point_in_segment_interior(p2, seg)

    def test_gateway_corridor_sibling_box_other_directions(self) -> None:
        """Gateway corridor vs sibling box for West, South, Up, Down directions."""
        for d in [Direction.west, Direction.south, Direction.up, Direction.down]:
            parent_rooms = [1]
            edges = [(1, 2, d, 4)]
            graph = _make_graph([1, 2, 3], edges)

            child_k = SolveTreeNode(node_id="ck", node_type="leaf", rooms=frozenset({2}))
            child_k_sol = NodeSolution(
                node_id="ck",
                local_coordinates={2: Coord3D(0, 0, 0)},
                sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),),
            )

            child_j = SolveTreeNode(node_id="cj", node_type="leaf", rooms=frozenset({3}))
            child_j_sol = NodeSolution(
                node_id="cj",
                local_coordinates={3: Coord3D(0, 0, 0)},
                sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),),
            )

            parent_node = SolveTreeNode(
                node_id="p_sib_dir",
                node_type="block",
                rooms=frozenset(parent_rooms),
                children=(child_k, child_j),
            )

            sol = solve_cluster(parent_node, {"ck": child_k_sol, "cj": child_j_sol}, graph)
            p1 = sol.local_coordinates[1]
            off_k = sol.metadata["child_offsets"]["ck"]
            p2 = Coord3D(off_k.x, off_k.y, off_k.z)
            seg = Segment3D(p1, p2)

            off_j = sol.metadata["child_offsets"]["cj"]
            box_j = BoundingBox3D(off_j.x, off_j.x, off_j.y, off_j.y, off_j.z, off_j.z)
            assert not segment_box_penetration(seg, box_j)

    def test_crossing_perpendicular_vertical_corridors(self) -> None:
        """Crossing separation between vertical and horizontal corridors."""
        parent_rooms = [1, 3]
        edges = [
            (1, 2, Direction.east, 4),
            (3, 4, Direction.up, 4),
        ]
        graph = _make_graph([1, 2, 3, 4], edges)

        c1 = SolveTreeNode(node_id="c1", node_type="leaf", rooms=frozenset({2}))
        c1_sol = NodeSolution(node_id="c1", local_coordinates={2: Coord3D(0, 0, 0)}, sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),))

        c2 = SolveTreeNode(node_id="c2", node_type="leaf", rooms=frozenset({4}))
        c2_sol = NodeSolution(node_id="c2", local_coordinates={4: Coord3D(0, 0, 0)}, sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),))

        parent = SolveTreeNode(node_id="p_v_cross", node_type="block", rooms=frozenset(parent_rooms), children=(c1, c2))
        sol = solve_cluster(parent, {"c1": c1_sol, "c2": c2_sol}, graph)

        p1 = sol.local_coordinates[1]
        off1 = sol.metadata["child_offsets"]["c1"]
        p2 = Coord3D(off1.x, off1.y, off1.z)

        p3 = sol.local_coordinates[3]
        off2 = sol.metadata["child_offsets"]["c2"]
        p4 = Coord3D(off2.x, off2.y, off2.z)

        seg1 = Segment3D(p1, p2)
        seg2 = Segment3D(p3, p4)
        assert not segments_intersect_3d(seg1, seg2)


class TestHierarchicalTreeSolver:
    """Unit tests for HierarchicalTreeSolver implementing TreeSolver."""

    def test_implements_tree_solver_protocol(self) -> None:
        """HierarchicalTreeSolver is an instance of TreeSolver."""
        solver = HierarchicalTreeSolver()
        assert isinstance(solver, TreeSolver)

    def test_solve_single_leaf_tree(self) -> None:
        """HierarchicalTreeSolver solves a single leaf root tree."""
        rooms = [1, 2]
        edges = [(1, 2, Direction.east, 1)]
        graph = _make_graph(rooms, edges)
        root = SolveTreeNode(node_id="root", node_type="leaf", rooms=frozenset(rooms))
        tree = SolveTree(root=root, components=(root,), graph=graph)

        solver = HierarchicalTreeSolver()
        solution = solver.solve_tree(tree)

        assert "root" in solution.node_solutions
        root_sol = solution.node_solutions["root"]
        assert root_sol.local_coordinates[1] == Coord3D(0, 0, 0)
        assert root_sol.local_coordinates[2] == Coord3D(1, 0, 0)

    def test_solve_nested_hierarchy(self) -> None:
        """HierarchicalTreeSolver bottom-up solves leaves first, then parent container."""
        rooms_leaf = [1, 2]
        rooms_parent = [10]
        all_rooms = rooms_leaf + rooms_parent
        edges = [
            (10, 1, Direction.east, 1),
            (1, 2, Direction.north, 1),
        ]
        graph = _make_graph(all_rooms, edges)

        child = SolveTreeNode(node_id="child", node_type="leaf", rooms=frozenset(rooms_leaf))
        parent = SolveTreeNode(
            node_id="parent",
            node_type="block",
            rooms=frozenset(rooms_parent),
            children=(child,),
        )
        tree = SolveTree(root=parent, components=(parent,), graph=graph)

        solver = HierarchicalTreeSolver()
        solution = solver.solve_tree(tree)

        assert "child" in solution.node_solutions
        assert "parent" in solution.node_solutions

        p_sol = solution.node_solutions["parent"]
        assert 10 in p_sol.local_coordinates
        assert "child" in p_sol.metadata["child_offsets"]

    def test_solve_tree_without_graph(self) -> None:
        """HierarchicalTreeSolver synthesizes layout graph when none is provided."""
        root = SolveTreeNode(node_id="root_no_graph", node_type="leaf", rooms=frozenset({100}))
        tree = SolveTree(root=root, components=(root,), graph=None)

        solver = HierarchicalTreeSolver()
        solution = solver.solve_tree(tree)

        assert "root_no_graph" in solution.node_solutions
        assert solution.node_solutions["root_no_graph"].local_coordinates[100] == Coord3D(0, 0, 0)

    def test_solve_tree_detached_component(self) -> None:
        """HierarchicalTreeSolver solves detached components in tree.components."""
        root = SolveTreeNode(node_id="root", node_type="leaf", rooms=frozenset({1}))
        detached = SolveTreeNode(node_id="detached", node_type="leaf", rooms=frozenset({2}))
        tree = SolveTree(root=root, components=(root, detached))

        solver = HierarchicalTreeSolver()
        solution = solver.solve_tree(tree)

        assert "root" in solution.node_solutions
        assert "detached" in solution.node_solutions


class TestHierarchicalLayoutIntegration:
    """End-to-end integration tests using HierarchicalLayoutSolver with SPQR and BlockCut tree builders."""

    def test_integration_spqr_and_hierarchical_solver(self) -> None:
        """HierarchicalLayoutSolver with SpqrTreeBuilder and HierarchicalTreeSolver solves complex nested hierarchy."""
        # 4-room cycle (triconnected block) with a 5th room attached via articulation point at 2
        # 1 -E-> 2 -N-> 3 -W-> 4 -S-> 1, plus 2 -E-> 5
        r1 = Room(vnum=1, name="R1", description="", exits=(Exit(direction=Direction.east, dst_vnum=2), Exit(direction=Direction.north, dst_vnum=4)))
        r2 = Room(vnum=2, name="R2", description="", exits=(Exit(direction=Direction.west, dst_vnum=1), Exit(direction=Direction.north, dst_vnum=3), Exit(direction=Direction.east, dst_vnum=5)))
        r3 = Room(vnum=3, name="R3", description="", exits=(Exit(direction=Direction.south, dst_vnum=2), Exit(direction=Direction.west, dst_vnum=4)))
        r4 = Room(vnum=4, name="R4", description="", exits=(Exit(direction=Direction.east, dst_vnum=3), Exit(direction=Direction.south, dst_vnum=1)))
        r5 = Room(vnum=5, name="R5", description="", exits=(Exit(direction=Direction.west, dst_vnum=2),))

        rooms = {1: r1, 2: r2, 3: r3, 4: r4, 5: r5}
        all_exits = tuple(r1.exits + r2.exits + r3.exits + r4.exits + r5.exits)
        world_graph = WorldGraph(rooms=rooms, exits=all_exits)

        solver = HierarchicalLayoutSolver(
            tree_builder=SpqrTreeBuilder(),
            tree_solver=HierarchicalTreeSolver(),
        )
        layout = solver.solve(world_graph)

        assert isinstance(layout, SolvedLayout)
        assert layout.diagnostics.status in (SolverStatus.FEASIBLE, SolverStatus.OPTIMAL)
        assert len(layout.coordinates) == 5

    def test_integration_block_cut_and_hierarchical_solver(self) -> None:
        """HierarchicalLayoutSolver with BlockCutTreeBuilder and HierarchicalTreeSolver solves cut-vertex graph."""
        r1 = Room(vnum=1, name="R1", description="", exits=(Exit(direction=Direction.east, dst_vnum=2),))
        r2 = Room(
            vnum=2,
            name="R2",
            description="",
            exits=(
                Exit(direction=Direction.west, dst_vnum=1),
                Exit(direction=Direction.north, dst_vnum=3),
                Exit(direction=Direction.south, dst_vnum=4),
            ),
        )
        r3 = Room(vnum=3, name="R3", description="", exits=(Exit(direction=Direction.south, dst_vnum=2),))
        r4 = Room(vnum=4, name="R4", description="", exits=(Exit(direction=Direction.north, dst_vnum=2),))

        rooms = {1: r1, 2: r2, 3: r3, 4: r4}
        world_graph = WorldGraph(rooms=rooms, exits=tuple(r1.exits + r2.exits + r3.exits + r4.exits))

        solver = HierarchicalLayoutSolver(
            tree_builder=BlockCutTreeBuilder(),
            tree_solver=HierarchicalTreeSolver(),
        )
        layout = solver.solve(world_graph)

        assert len(layout.coordinates) == 4
        assert layout.diagnostics.status in (SolverStatus.FEASIBLE, SolverStatus.OPTIMAL)


class TestParentComprehensiveEdgeCoverage:
    """Tests targeting specific solver edge cases and error handling to ensure fail-fast semantics."""

    def test_hierarchical_cluster_solver_delegate(self) -> None:
        """HierarchicalClusterSolver wraps solve_cluster cleanly."""
        solver = HierarchicalClusterSolver(solver_name="cbc")
        node = SolveTreeNode(node_id="pcs_single", node_type="leaf", rooms=frozenset({1}))
        graph = LayoutGraph(rooms={1: _make_room(1)}, edges=())
        sol = solver.solve(node, {}, graph)
        assert sol.local_coordinates == {1: Coord3D(0, 0, 0)}

    def test_milp_solver_unavailable_branch(self) -> None:
        """When solver.available() returns False in solve_cluster, LayoutSolverError is raised."""
        child = SolveTreeNode(node_id="c_unavail", node_type="leaf", rooms=frozenset({2}))
        parent = SolveTreeNode(node_id="p_unavail", node_type="block", rooms=frozenset({1}), children=(child,))
        graph = _make_graph([1, 2], [])
        c_sol = NodeSolution(node_id="c_unavail", local_coordinates={2: Coord3D(0, 0, 0)}, sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),))

        mock_solver = MagicMock()
        mock_solver.available.return_value = False
        with patch("pyomo.environ.SolverFactory", return_value=mock_solver):
            with pytest.raises(LayoutSolverError):
                solve_cluster(parent, {"c_unavail": c_sol}, graph)

    def test_milp_common_room_anchor_inferred(self) -> None:
        """MILP infers articulation anchor when parent and child share 1 room without anchor_vnum in metadata."""
        child = SolveTreeNode(node_id="c_common", node_type="leaf", rooms=frozenset({2, 3}))
        parent = SolveTreeNode(node_id="p_common", node_type="block", rooms=frozenset({1, 2}), children=(child,))
        edges = [
            LayoutEdge(src=1, dst=2, direction=Direction.east, weight=1),
            LayoutEdge(src=2, dst=3, direction=Direction.north, weight=1),
        ]
        graph = LayoutGraph(rooms={v: _make_room(v) for v in [1, 2, 3]}, edges=tuple(edges))
        c_sol = NodeSolution(node_id="c_common", local_coordinates={2: Coord3D(0, 0, 0), 3: Coord3D(0, 1, 0)}, sub_boxes=(BoundingBox3D(0, 0, 0, 1, 0, 0),))
        sol = solve_cluster(parent, {"c_common": c_sol}, graph)
        assert 1 in sol.local_coordinates
        assert 2 in sol.local_coordinates

    def test_milp_invalid_direction_parent_and_doorway_edges(self) -> None:
        """MILP skips invalid direction edges in internal and doorway loops."""
        parent_rooms = [1, 2]
        edges = [
            LayoutEdge(src=1, dst=2, direction=999, weight=1),  # Invalid internal edge
            LayoutEdge(src=1, dst=3, direction=999, weight=1),  # Invalid doorway edge
            LayoutEdge(src=4, dst=2, direction=999, weight=1),  # Invalid reverse doorway
            LayoutEdge(src=1, dst=3, direction=Direction.east, weight=1, cut=True),  # Cut edge
            LayoutEdge(src=1, dst=3, direction=Direction.east, weight=1, cut=False), # Valid doorway
        ]
        graph = LayoutGraph(rooms={v: _make_room(v) for v in [1, 2, 3, 4]}, edges=tuple(edges))
        child1 = SolveTreeNode(node_id="c1", node_type="leaf", rooms=frozenset({3}))
        child2 = SolveTreeNode(node_id="c2", node_type="leaf", rooms=frozenset({4}))
        c_sol1 = NodeSolution(node_id="c1", local_coordinates={3: Coord3D(0, 0, 0)}, sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),))
        c_sol2 = NodeSolution(node_id="c2", local_coordinates={4: Coord3D(0, 0, 0)}, sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),))

        parent = SolveTreeNode(
            node_id="p_edges",
            node_type="block",
            rooms=frozenset(parent_rooms),
            children=(child1, child2),
        )
        sol = solve_cluster(parent, {"c1": c_sol1, "c2": c_sol2}, graph)
        assert len(sol.local_coordinates) == 2

    def test_milp_child_missing_solution_and_no_bbox(self) -> None:
        """MILP handles children without solutions or without bounding boxes."""
        c_no_sol = SolveTreeNode(node_id="c_no_sol", node_type="leaf", rooms=frozenset({10}))
        c_no_box = SolveTreeNode(node_id="c_no_box", node_type="leaf", rooms=frozenset())
        sol_no_box = NodeSolution(node_id="c_no_box", local_coordinates={})

        parent = SolveTreeNode(
            node_id="p_no_box",
            node_type="block",
            rooms=frozenset({1}),
            children=(c_no_sol, c_no_box),
        )
        graph = _make_graph([1, 10], [])
        sol = solve_cluster(parent, {"c_no_box": sol_no_box}, graph)
        assert 1 in sol.local_coordinates

    def test_milp_none_value_child_offset_raises_error(self) -> None:
        """pyo.value returning None for child offset raises LayoutSolverError."""
        child = SolveTreeNode(node_id="c_none", node_type="leaf", rooms=frozenset({2}))
        parent = SolveTreeNode(node_id="p_none_c", node_type="block", rooms=frozenset({1}), children=(child,))
        c_sol = NodeSolution(node_id="c_none", local_coordinates={2: Coord3D(0, 0, 0)}, sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),))
        graph = _make_graph([1, 2], [])

        mock_solver = MagicMock()
        mock_solver.available.return_value = True
        mock_results = MagicMock()
        mock_results.solver.status = PyomoSolverStatus.ok
        mock_results.solver.termination_condition = TerminationCondition.optimal
        mock_solver.solve.return_value = mock_results

        # Return numbers for parent x, y, z, then None for child cx
        with patch("pyomo.environ.SolverFactory", return_value=mock_solver):
            with patch("pyomo.environ.value", side_effect=[0, 0, 0, None, 0, 0]):
                with pytest.raises(LayoutSolverError):
                    solve_cluster(parent, {"c_none": c_sol}, graph)

    def test_milp_solve_exception_raises_error(self) -> None:
        """Exception during solver.solve raises LayoutSolverError."""
        child = SolveTreeNode(node_id="c_exc_solve", node_type="leaf", rooms=frozenset({2}))
        parent = SolveTreeNode(node_id="p_exc_solve", node_type="block", rooms=frozenset({1}), children=(child,))
        c_sol = NodeSolution(node_id="c_exc_solve", local_coordinates={2: Coord3D(0, 0, 0)}, sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),))
        graph = _make_graph([1, 2], [])

        mock_solver = MagicMock()
        mock_solver.available.return_value = True
        mock_solver.solve.side_effect = RuntimeError("Solve crashed")

        with patch("pyomo.environ.SolverFactory", return_value=mock_solver):
            with pytest.raises(LayoutSolverError):
                solve_cluster(parent, {"c_exc_solve": c_sol}, graph)

    def test_parent_room_placed_in_concave_child_void(self) -> None:
        """Integration test demonstrating parent room placement inside child concavity.

        When an L-shaped child cluster has empty cells inside its bounding box,
        concave sub-box decomposition allows a parent room to be placed inside the
        concave void without artificial separation conflict or layout dilation.
        """
        # Child cluster: rooms 1, 2, 3 forming an L-shape
        # 1 -E-> 2, 1 -N-> 3
        child_rooms = [1, 2, 3]
        child_edges = [
            (1, 2, Direction.east, 1),
            (1, 3, Direction.north, 1),
        ]
        graph_child = _make_graph(child_rooms, child_edges)
        child_node = SolveTreeNode(
            node_id="child_l",
            node_type="leaf",
            rooms=frozenset(child_rooms),
            metadata={"cut_type": "articulation_point", "anchor_vnum": 2},
        )
        child_sol = solve_cluster(child_node, graph_child)

        # Excluding docking gateway anchor room 2 leaves rooms 1 and 3 in keep-out sub-boxes
        assert child_sol.bounding_box == BoundingBox3D(0, 1, 0, 1, 0, 0)
        child_sub_boxes = derive_child_sub_boxes(child_node, child_sol, frozenset(get_child_boundary_ports(child_node)))
        assert len(child_sub_boxes) == 1

        # Parent cluster: rooms 2 and 4 with edge 2 -N-> 4
        # Room 2 is the gateway anchor. Room 4 is a non-anchor parent room that wants to
        # occupy (1, 1, 0), which lies inside child's bounding box but outside both sub-boxes.
        parent_rooms = [2, 4]
        parent_edges = [
            (2, 4, Direction.north, 1),
        ]
        all_rooms = [1, 2, 3, 4]
        all_edges = child_edges + parent_edges
        graph_parent = _make_graph(all_rooms, all_edges)
        parent_node = SolveTreeNode(
            node_id="parent_p",
            node_type="block",
            rooms=frozenset(parent_rooms),
            children=(child_node,),
        )
        parent_sol = solve_cluster(parent_node, {child_node.node_id: child_sol}, graph_parent)

        # Verify parent solved with optimal status
        assert parent_sol.metadata.get("status") == SolverStatus.OPTIMAL

        c_off = parent_sol.metadata["child_offsets"]["child_l"]
        placed_child_coords = {
            v: Coord3D(c_off.x + pt.x, c_off.y + pt.y, c_off.z + pt.z)
            for v, pt in child_sol.local_coordinates.items()
        }
        p_r4 = parent_sol.local_coordinates[4]

        # 1. Zero collision with any child room
        for cv, cpt in placed_child_coords.items():
            assert p_r4 != cpt

        # 2. Room 4 is inside the overall convex bounding box of the child
        child_bbox = child_sol.bounding_box
        assert child_bbox is not None
        child_full_box = BoundingBox3D(
            min_x=c_off.x + child_bbox.min_x,
            max_x=c_off.x + child_bbox.max_x,
            min_y=c_off.y + child_bbox.min_y,
            max_y=c_off.y + child_bbox.max_y,
            min_z=c_off.z + child_bbox.min_z,
            max_z=c_off.z + child_bbox.max_z,
        )
        assert child_full_box.contains_point(p_r4)

        # 3. Room 4 is outside all decomposed sub-boxes of the child
        for sb in child_sub_boxes:
            sb_in_parent = BoundingBox3D(
                min_x=c_off.x + sb.min_x,
                max_x=c_off.x + sb.max_x,
                min_y=c_off.y + sb.min_y,
                max_y=c_off.y + sb.max_y,
                min_z=c_off.z + sb.min_z,
                max_z=c_off.z + sb.max_z,
            )
            assert not sb_in_parent.contains_point(p_r4)

        # 4. Edge length from 2 to 4 is exactly 1 (no dilation)
        p_r2 = parent_sol.local_coordinates[2]
        dist = abs(p_r4.x - p_r2.x) + abs(p_r4.y - p_r2.y) + abs(p_r4.z - p_r2.z)
        assert dist == 1

    def test_hierarchical_solver_caching_and_nested_room_collection(self) -> None:
        """HierarchicalTreeSolver returns cached solutions and collects rooms across nested children when graph is None."""
        leaf1 = SolveTreeNode(node_id="l1", node_type="leaf", rooms=frozenset({1}))
        leaf2 = SolveTreeNode(node_id="l2", node_type="leaf", rooms=frozenset({2}))
        # Parent contains leaf1 twice to test cache branch
        parent = SolveTreeNode(node_id="p_nested", node_type="block", rooms=frozenset({3}), children=(leaf1, leaf1, leaf2))
        tree = SolveTree(root=parent, components=(parent,), graph=None)

        solver = HierarchicalTreeSolver()
        solution = solver.solve_tree(tree)
        assert "l1" in solution.node_solutions
        assert "l2" in solution.node_solutions
        assert "p_nested" in solution.node_solutions


class TestDirectlyObservableCutAlignment:
    """Tests verifying directly observable split-pair, articulation, and bridge alignments."""

    def test_r_node_parent_aligns_s_node_split_child(self) -> None:
        """R-node parent aligns S-node child at split poles without falling through."""
        # Parent R-node contains rooms 1, 2, 3
        # S-node child attaches at poles (1, 2) and contains rooms 1, 2, 4
        s_child = SolveTreeNode(
            node_id="s_child",
            node_type=TreeNodeType.SERIES_LOOP,
            rooms=frozenset({1, 2, 4}),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "poles": (1, 2),
                "cut_contract": SplitPairCut(poles=(1, 2)),
            },
        )
        r_parent = SolveTreeNode(
            node_id="r_parent",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2, 3}),
            children=(s_child,),
        )

        child_sol = NodeSolution(
            node_id="s_child",
            local_coordinates={
                1: Coord3D(0, 0, 0),
                2: Coord3D(0, 2, 0),
                4: Coord3D(0, 1, 0),
            },
            sub_boxes=(BoundingBox3D(0, 0, 0, 2, 0, 0),),
        )

        graph = _make_graph(
            rooms=[1, 2, 3, 4],
            edges=[
                (1, 3, Direction.east, 1),
                (3, 2, Direction.north, 2),
            ],
        )

        parent_sol = solve_cluster(r_parent, {"s_child": child_sol}, graph)

        child_offsets = parent_sol.metadata.get("child_offsets", {})
        assert "s_child" in child_offsets
        c_offset = child_offsets["s_child"]

        # Pole 1 in parent must align with child pole 1: model.x[1] == cx + pc1.x
        p1_coord = parent_sol.local_coordinates[1]
        assert p1_coord.x == c_offset.x + 0
        assert p1_coord.y == c_offset.y + 0
        assert p1_coord.z == c_offset.z + 0

    def test_parent_aligns_articulation_point_child_via_contract(self) -> None:
        """Parent container aligns articulation child using typed ArticulationPointCut."""
        art_child = SolveTreeNode(
            node_id="art_child",
            node_type=TreeNodeType.BLOCK,
            rooms=frozenset({2, 5}),
            metadata={
                "cut_type": CutType.ARTICULATION_POINT,
                "anchor_vnum": 2,
                "cut_contract": ArticulationPointCut(anchor_vnum=2),
            },
        )
        parent = SolveTreeNode(
            node_id="parent_art",
            node_type=TreeNodeType.BLOCK,
            rooms=frozenset({1, 2}),
            children=(art_child,),
        )

        child_sol = NodeSolution(
            node_id="art_child",
            local_coordinates={
                2: Coord3D(1, 1, 0),
                5: Coord3D(2, 1, 0),
            },
            sub_boxes=(BoundingBox3D(1, 2, 1, 1, 0, 0),),
        )

        graph = _make_graph(
            rooms=[1, 2, 5],
            edges=[(1, 2, Direction.north, 1)],
        )

        parent_sol = solve_cluster(parent, {"art_child": child_sol}, graph)
        c_offset = parent_sol.metadata["child_offsets"]["art_child"]
        p2_coord = parent_sol.local_coordinates[2]

        assert p2_coord.x == c_offset.x + 1
        assert p2_coord.y == c_offset.y + 1
        assert p2_coord.z == c_offset.z + 0

    def test_parent_aligns_bridge_child_via_contract(self) -> None:
        """Parent container aligns bridge child using typed BridgeCut."""
        bridge_child = SolveTreeNode(
            node_id="br_child",
            node_type=TreeNodeType.BLOCK,
            rooms=frozenset({10, 11}),
            metadata={
                "cut_type": CutType.BRIDGE,
                "bridge_edge": (2, 10),
                "direction": int(Direction.north),
                "weight": 2,
                "cut_contract": BridgeCut(bridge_edge=(2, 10), direction=int(Direction.north), weight=2),
            },
        )
        parent = SolveTreeNode(
            node_id="parent_br",
            node_type=TreeNodeType.BLOCK,
            rooms=frozenset({1, 2}),
            children=(bridge_child,),
        )

        child_sol = NodeSolution(
            node_id="br_child",
            local_coordinates={
                10: Coord3D(0, 0, 0),
                11: Coord3D(1, 0, 0),
            },
            sub_boxes=(BoundingBox3D(0, 1, 0, 0, 0, 0),),
        )

        graph = _make_graph(
            rooms=[1, 2, 10, 11],
            edges=[(1, 2, Direction.east, 1)],
        )

        parent_sol = solve_cluster(parent, {"br_child": child_sol}, graph)
        c_offset = parent_sol.metadata["child_offsets"]["br_child"]
        p2_coord = parent_sol.local_coordinates[2]
        c10_world = Coord3D(c_offset.x + 0, c_offset.y + 0, c_offset.z + 0)

        # Bridge constraint: (cx + c10.x) - x[2] == L * dx(0) -> x aligns
        # (cy + c10.y) - y[2] == L * dy(1) >= 2 -> child is north of room 2
        assert c10_world.x == p2_coord.x
        assert c10_world.y >= p2_coord.y + 2

    def test_split_pair_rigid_boundary_ports(self) -> None:
        """Split-pair child maintains rigid boundary port coordinates under parent layout."""
        # Split-pair container with poles 1 and 2
        # Child contains rooms 1, 2, 3 with nominal span 2 along North
        s_child = SolveTreeNode(
            node_id="s_child",
            node_type=TreeNodeType.SERIES_LOOP,
            rooms=frozenset({1, 2, 3}),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "poles": (1, 2),
                "cut_contract": SplitPairCut(poles=(1, 2)),
            },
        )
        child_sol = NodeSolution(
            node_id="s_child",
            local_coordinates={
                1: Coord3D(0, 0, 0),
                2: Coord3D(0, 2, 0),
                3: Coord3D(0, 1, 0),
            },
            sub_boxes=(BoundingBox3D(0, 0, 0, 2, 0, 0),),
        )

        parent = SolveTreeNode(
            node_id="split_parent",
            node_type=TreeNodeType.SPLIT_PAIR_CONTAINER,
            rooms=frozenset({1, 2, 4, 5}),
            children=(s_child,),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "poles": (1, 2),
                "cut_contract": SplitPairCut(poles=(1, 2)),
            },
        )

        # Parent has intermediate path forcing distance between 1 and 2 to be at least 5
        graph = _make_graph(
            rooms=[1, 2, 3, 4, 5],
            edges=[
                (1, 4, Direction.east, 1),
                (4, 5, Direction.north, 5),
                (5, 2, Direction.west, 1),
            ],
        )

        parent_sol = solve_cluster(parent, {"s_child": child_sol}, graph)
        p1 = parent_sol.local_coordinates[1]
        p2 = parent_sol.local_coordinates[2]
        c_off = parent_sol.metadata["child_offsets"]["s_child"]

        # Pole 1 is pinned at child origin
        assert p1.x == c_off.x + child_sol.local_coordinates[1].x
        assert p1.y == c_off.y + child_sol.local_coordinates[1].y
        assert p1.z == c_off.z + child_sol.local_coordinates[1].z

        # Pole 2 stretches along north axis beyond nominal child span (2 -> >= 5)
        assert p2.x == p1.x
        assert p2.z == p1.z
        assert p2.y >= p1.y + 5

    def test_child_child_bridge_elastic_edge(self) -> None:
        """Child-child bridge edge positions sibling child relative to aligned child."""
        c1 = SolveTreeNode(
            node_id="c1",
            node_type=TreeNodeType.BLOCK,
            rooms=frozenset({10, 11}),
        )
        c2 = SolveTreeNode(
            node_id="c2",
            node_type=TreeNodeType.BLOCK,
            rooms=frozenset({20, 21}),
            metadata={
                "cut_type": CutType.BRIDGE,
                "bridge_edge": (11, 20),
                "direction": int(Direction.north),
                "weight": 3,
                "cut_contract": BridgeCut(bridge_edge=(11, 20), direction=int(Direction.north), weight=3),
            },
        )
        parent = SolveTreeNode(
            node_id="parent_two_children",
            node_type=TreeNodeType.BLOCK,
            rooms=frozenset(),
            children=(c1, c2),
        )

        c1_sol = NodeSolution(
            node_id="c1",
            local_coordinates={10: Coord3D(0, 0, 0), 11: Coord3D(1, 0, 0)},
            sub_boxes=(BoundingBox3D(0, 1, 0, 0, 0, 0),),
        )
        c2_sol = NodeSolution(
            node_id="c2",
            local_coordinates={20: Coord3D(0, 0, 0), 21: Coord3D(0, 1, 0)},
            sub_boxes=(BoundingBox3D(0, 0, 0, 1, 0, 0),),
        )

        graph = _make_graph(
            rooms=[10, 11, 20, 21],
            edges=[(10, 11, Direction.east, 1), (20, 21, Direction.north, 1)],
        )

        parent_sol = solve_cluster(parent, {"c1": c1_sol, "c2": c2_sol}, graph)
        off1 = parent_sol.metadata["child_offsets"]["c1"]
        off2 = parent_sol.metadata["child_offsets"]["c2"]

        pos_11 = Coord3D(off1.x + 1, off1.y + 0, off1.z + 0)
        pos_20 = Coord3D(off2.x + 0, off2.y + 0, off2.z + 0)

        # Bridge North with length >= 3
        assert pos_20.x == pos_11.x
        assert pos_20.y >= pos_11.y + 3
        assert pos_20.z == pos_11.z

    def test_split_pair_sibling_alignment_without_parent_rooms(self) -> None:
        """Multiple split-pair children align at shared pole in container without parent rooms."""
        c1 = SolveTreeNode(
            node_id="c1",
            node_type=TreeNodeType.BLOCK,
            rooms=frozenset({100, 101}),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "poles": (100, 101),
                "cut_contract": SplitPairCut(poles=(100, 101)),
            },
        )
        c2 = SolveTreeNode(
            node_id="c2",
            node_type=TreeNodeType.BLOCK,
            rooms=frozenset({100, 101}),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "poles": (100, 101),
                "cut_contract": SplitPairCut(poles=(100, 101)),
            },
        )
        parent = SolveTreeNode(
            node_id="split_container",
            node_type=TreeNodeType.SPLIT_PAIR_CONTAINER,
            rooms=frozenset(),
            children=(c1, c2),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "poles": (100, 101),
                "cut_contract": SplitPairCut(poles=(100, 101)),
            },
        )
        sol1 = NodeSolution(
            node_id="c1",
            local_coordinates={100: Coord3D(0, 0, 0), 101: Coord3D(1, 0, 0)},
            sub_boxes=(BoundingBox3D(0, 1, 0, 0, 0, 0),),
        )
        sol2 = NodeSolution(
            node_id="c2",
            local_coordinates={100: Coord3D(0, 0, 0), 101: Coord3D(0, 2, 0)},
            sub_boxes=(BoundingBox3D(0, 0, 0, 2, 0, 0),),
        )
        graph = _make_graph(rooms=[100, 101], edges=[(100, 101, Direction.east, 1)])
        parent_sol = solve_cluster(parent, {"c1": sol1, "c2": sol2}, graph)
        off1 = parent_sol.metadata["child_offsets"]["c1"]
        off2 = parent_sol.metadata["child_offsets"]["c2"]
        # Both children align at shared pole 100
        assert off1.x + sol1.local_coordinates[100].x == off2.x + sol2.local_coordinates[100].x

    def test_split_pair_boundary_port_external_parent_edges(self) -> None:
        """Parent rooms connect to child boundary port when pole is not in parent room set."""
        child = SolveTreeNode(
            node_id="c_split",
            node_type=TreeNodeType.BLOCK,
            rooms=frozenset({200, 201, 202}),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "poles": (200, 201),
                "cut_contract": SplitPairCut(poles=(200, 201)),
            },
        )
        parent = SolveTreeNode(
            node_id="parent_cluster",
            node_type=TreeNodeType.BLOCK,
            rooms=frozenset({300, 301}),
            children=(child,),
        )
        child_sol = NodeSolution(
            node_id="c_split",
            local_coordinates={
                200: Coord3D(0, 0, 0),
                201: Coord3D(2, 0, 0),
                202: Coord3D(1, 1, 0),
            },
            sub_boxes=(BoundingBox3D(0, 2, 0, 1, 0, 0),),
        )
        graph = _make_graph(
            rooms=[200, 201, 202, 300, 301],
            edges=[
                (300, 200, Direction.east, 1),
                (201, 301, Direction.east, 1),
            ],
        )
        parent_sol = solve_cluster(parent, {"c_split": child_sol}, graph)
        c_off = parent_sol.metadata["child_offsets"]["c_split"]
        p300 = parent_sol.local_coordinates[300]
        p301 = parent_sol.local_coordinates[301]
        port200 = Coord3D(c_off.x + 0, c_off.y + 0, c_off.z + 0)
        port201 = Coord3D(c_off.x + 2, c_off.y + 0, c_off.z + 0)
        assert port200.x >= p300.x + 1
        assert p301.x >= port201.x + 1

    def test_tree_solver_canonical_export(self) -> None:
        """romutil.layout.milp.tree canonically exports HierarchicalTreeSolver."""
        from romutil.layout.milp.tree import HierarchicalTreeSolver as TreeSolverClass
        assert TreeSolverClass is HierarchicalTreeSolver

    def test_inter_child_split_pair_boundary_port_edges(self) -> None:
        """Inter-child edge connects boundary ports of two split-pair children."""
        c1 = SolveTreeNode(
            node_id="c1",
            node_type=TreeNodeType.BLOCK,
            rooms=frozenset({10, 11}),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "poles": (10, 11),
                "cut_contract": SplitPairCut(poles=(10, 11)),
            },
        )
        c2 = SolveTreeNode(
            node_id="c2",
            node_type=TreeNodeType.BLOCK,
            rooms=frozenset({20, 21}),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "poles": (20, 21),
                "cut_contract": SplitPairCut(poles=(20, 21)),
            },
        )
        parent = SolveTreeNode(
            node_id="p_split_bridge",
            node_type=TreeNodeType.SPLIT_PAIR_CONTAINER,
            rooms=frozenset(),
            children=(c1, c2),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "poles": (10, 21),
                "cut_contract": SplitPairCut(poles=(10, 21)),
            },
        )
        c1_sol = NodeSolution(
            node_id="c1",
            local_coordinates={10: Coord3D(0, 0, 0), 11: Coord3D(1, 0, 0)},
            sub_boxes=(BoundingBox3D(0, 1, 0, 0, 0, 0),),
        )
        c2_sol = NodeSolution(
            node_id="c2",
            local_coordinates={20: Coord3D(0, 0, 0), 21: Coord3D(1, 0, 0)},
            sub_boxes=(BoundingBox3D(0, 1, 0, 0, 0, 0),),
        )
        graph = _make_graph(
            rooms=[10, 11, 20, 21],
            edges=[(11, 20, Direction.east, 2)],
        )
        parent_sol = solve_cluster(parent, {"c1": c1_sol, "c2": c2_sol}, graph)
        off1 = parent_sol.metadata["child_offsets"]["c1"]
        off2 = parent_sol.metadata["child_offsets"]["c2"]
        p11 = Coord3D(off1.x + 1, off1.y, off1.z)
        p20 = Coord3D(off2.x + 0, off2.y, off2.z)
        assert p20.x >= p11.x + 2

    def test_child_bounding_box_strictly_excludes_boundary_ports(self) -> None:
        """Child keep-out sub-boxes strictly exclude boundary ports within parent context."""
        split_child = SolveTreeNode(
            node_id="split_child",
            node_type=TreeNodeType.BLOCK,
            rooms=frozenset({1, 2, 3}),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "poles": (1, 2),
                "cut_contract": SplitPairCut(poles=(1, 2)),
            },
        )
        graph = _make_graph(
            rooms=[1, 2, 3],
            edges=[
                (1, 3, Direction.east, 1),
                (3, 2, Direction.east, 1),
            ],
        )
        child_sol = solve_cluster(split_child, {}, graph)
        # Pole 1 and Pole 2 are excluded from derived keep-out sub-boxes; only interior room 3 determines keep-out box
        sub_boxes = derive_child_sub_boxes(split_child, child_sol, frozenset({1, 2}))
        assert len(sub_boxes) == 1
        loc3 = child_sol.local_coordinates[3]
        assert sub_boxes[0] == BoundingBox3D(loc3.x, loc3.x, loc3.y, loc3.y, loc3.z, loc3.z)

    def test_child_bounding_box_none_when_all_rooms_are_boundary_ports(self) -> None:
        """Child keep-out sub-boxes are empty when all constituent rooms are boundary gateway ports."""
        pole_only_child = SolveTreeNode(
            node_id="pole_only",
            node_type=TreeNodeType.BLOCK,
            rooms=frozenset({10, 20}),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "poles": (10, 20),
                "cut_contract": SplitPairCut(poles=(10, 20)),
            },
        )
        graph = _make_graph(rooms=[10, 20], edges=[(10, 20, Direction.north, 1)])
        sol = solve_cluster(pole_only_child, {}, graph)
        sub_boxes = derive_child_sub_boxes(pole_only_child, sol, frozenset({10, 20}))
        assert sub_boxes == ()

    def test_equated_sibling_children_do_not_add_conflicting_directional_edge(self) -> None:
        """Sibling children equated at a shared pole do not accumulate conflicting directional active edges."""
        # Two children sharing pole 100, where an edge exists between their local ports
        c1 = SolveTreeNode(
            node_id="c1",
            node_type=TreeNodeType.BLOCK,
            rooms=frozenset({100, 101}),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "poles": (100, 101),
                "cut_contract": SplitPairCut(poles=(100, 101)),
            },
        )
        c2 = SolveTreeNode(
            node_id="c2",
            node_type=TreeNodeType.BLOCK,
            rooms=frozenset({100, 102}),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "poles": (100, 102),
                "cut_contract": SplitPairCut(poles=(100, 102)),
            },
        )
        parent = SolveTreeNode(
            node_id="parent_container",
            node_type=TreeNodeType.SPLIT_PAIR_CONTAINER,
            rooms=frozenset({100}),
            children=(c1, c2),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "poles": (100, 101),
            },
        )
        c1_sol = NodeSolution(
            node_id="c1",
            local_coordinates={100: Coord3D(0, 0, 0), 101: Coord3D(2, 0, 0)},
            sub_boxes=(BoundingBox3D(2, 2, 0, 0, 0, 0),),
        )
        c2_sol = NodeSolution(
            node_id="c2",
            local_coordinates={100: Coord3D(0, 0, 0), 102: Coord3D(0, 2, 0)},
            sub_boxes=(BoundingBox3D(0, 0, 2, 2, 0, 0),),
        )
        graph = _make_graph(
            rooms=[100, 101, 102],
            edges=[
                (100, 101, Direction.east, 2),
                (100, 102, Direction.north, 2),
            ],
        )
        sol = solve_cluster(parent, {"c1": c1_sol, "c2": c2_sol}, graph)
        assert sol.metadata["child_offsets"]["c1"] == sol.metadata["child_offsets"]["c2"]


class TestClusterPrimitives:
    """Unit tests for solve_cluster edge cases and core geometric topologies."""

    def test_empty_cluster(self) -> None:
        """Empty room collection returns an empty NodeSolution."""
        node = SolveTreeNode(node_id="empty", node_type="leaf", rooms=frozenset())
        graph = LayoutGraph(rooms={}, edges=())
        sol = solve_cluster(node, {}, graph)

        assert sol.node_id == "empty"
        assert sol.local_coordinates == {}
        assert sol.bounding_box is None

    def test_single_room_cluster(self) -> None:
        """Single room cluster returns origin (0, 0, 0)."""
        node = SolveTreeNode(node_id="single", node_type="leaf", rooms=frozenset({42}))
        graph = _make_graph([42], [])
        sol = solve_cluster(node, {}, graph)

        assert sol.node_id == "single"
        assert sol.local_coordinates == {42: Coord3D(0, 0, 0)}
        assert sol.bounding_box == BoundingBox3D(0, 0, 0, 0, 0, 0)

    def test_solve_cluster_default_arguments(self) -> None:
        """Calling solve_cluster without child_solutions or graph uses sensible empty defaults."""
        node = SolveTreeNode(node_id="single_default", node_type="leaf", rooms=frozenset({10}))
        sol = solve_cluster(node)
        assert sol.local_coordinates == {10: Coord3D(0, 0, 0)}

    def test_solve_cluster_graph_as_second_positional_arg(self) -> None:
        """Calling solve_cluster(node, graph) positionally delegates graph properly."""
        node = SolveTreeNode(node_id="single_pos", node_type="leaf", rooms=frozenset({20}))
        graph = _make_graph([20], [])
        sol = solve_cluster(node, graph)
        assert sol.local_coordinates == {20: Coord3D(0, 0, 0)}

    def test_simple_two_room_corridor(self) -> None:
        """Simple 2-room corridor (East) -> coordinates (0, 0, 0) and (1, 0, 0)."""
        node = SolveTreeNode(node_id="corridor", node_type="leaf", rooms=frozenset({1, 2}))
        graph = _make_graph([1, 2], [(1, 2, Direction.east, 1), (2, 1, Direction.west, 1)])
        sol = solve_cluster(node, {}, graph)

        assert sol.local_coordinates[1] == Coord3D(0, 0, 0)
        assert sol.local_coordinates[2] == Coord3D(1, 0, 0)
        assert sol.bounding_box == BoundingBox3D(0, 1, 0, 0, 0, 0)

    def test_rectilinear_loop_square(self) -> None:
        """Rectilinear loop (4-room cycle North, East, South, West) -> exact compact square layout."""
        # 1 -N-> 2 -E-> 3 -S-> 4 -W-> 1
        rooms = [1, 2, 3, 4]
        edges = [
            (1, 2, Direction.north, 1),
            (2, 3, Direction.east, 1),
            (3, 4, Direction.south, 1),
            (4, 1, Direction.west, 1),
        ]
        node = SolveTreeNode(node_id="cycle4", node_type="series_loop", rooms=frozenset(rooms))
        graph = _make_graph(rooms, edges)
        sol = solve_cluster(node, {}, graph)

        # Expected coordinates normalized:
        # 1: (0, 0, 0), 2: (0, 1, 0), 3: (1, 1, 0), 4: (1, 0, 0)
        coords = sol.local_coordinates
        assert coords[1] == Coord3D(0, 0, 0)
        assert coords[2] == Coord3D(0, 1, 0)
        assert coords[3] == Coord3D(1, 1, 0)
        assert coords[4] == Coord3D(1, 0, 0)
        assert sol.bounding_box == BoundingBox3D(0, 1, 0, 1, 0, 0)

    def test_3d_cube_layer_separation(self) -> None:
        """3D cube or vertical steps (with Up/Down exits) -> vertical layer separation."""
        rooms = [1, 2, 3]
        edges = [
            (1, 2, Direction.up, 1),
            (2, 3, Direction.east, 1),
        ]
        node = SolveTreeNode(node_id="tower", node_type="leaf", rooms=frozenset(rooms))
        graph = _make_graph(rooms, edges)
        sol = solve_cluster(node, {}, graph)

        coords = sol.local_coordinates
        assert coords[1] == Coord3D(0, 0, 0)
        assert coords[2] == Coord3D(0, 0, 1)
        assert coords[3] == Coord3D(1, 0, 1)
        assert sol.bounding_box == BoundingBox3D(0, 1, 0, 0, 0, 1)

    def test_hard_room_non_overlap(self) -> None:
        """Hard non-overlap collision test: rooms cannot overlap at the same (x, y, z)."""
        # Graph with 3 disconnected rooms with no edges between them
        rooms = [10, 20, 30]
        node = SolveTreeNode(node_id="disconnected", node_type="leaf", rooms=frozenset(rooms))
        graph = _make_graph(rooms, [])
        sol = solve_cluster(node, {}, graph)

        placed_points = list(sol.local_coordinates.values())
        # All points must be distinct
        assert len(placed_points) == len(set(placed_points))
        assert len(placed_points) == 3

    def test_elastic_loop_closure(self) -> None:
        """Elastic loop closure: rectangle with 2 North, 1 East, 1 South, 1 West stretches South by 1."""
        # 1 -N-> 2 -N-> 3 -E-> 4 -S-> 5 -W-> 1
        rooms = [1, 2, 3, 4, 5]
        edges = [
            (1, 2, Direction.north, 1),
            (2, 3, Direction.north, 1),
            (3, 4, Direction.east, 1),
            (4, 5, Direction.south, 1),
            (5, 1, Direction.west, 1),
        ]
        node = SolveTreeNode(node_id="elastic", node_type="series_loop", rooms=frozenset(rooms))
        graph = _make_graph(rooms, edges)
        sol = solve_cluster(node, {}, graph)

        coords = sol.local_coordinates
        # All positions must be distinct and non-overlapping
        assert len(coords) == 5
        assert len(set(coords.values())) == 5
        # Room 1 is (0, 0, 0)
        assert coords[1] == Coord3D(0, 0, 0)
        assert coords[2] == Coord3D(0, 1, 0)
        assert coords[3] == Coord3D(0, 2, 0)
        assert coords[4] == Coord3D(1, 2, 0)
        assert coords[5] == Coord3D(1, 0, 0)
        # Verify edge 4->5 stretched by 1 (distance in Y is 2 instead of 1)
        assert coords[4].y - coords[5].y == 2
        assert coords[4].x == coords[5].x

    def test_cut_edges_ignored(self) -> None:
        """Edges with cut=True are ignored by cluster solver."""
        rooms = [1, 2]
        edges = [(1, 2, Direction.east, 1)]
        cut_edges = [(2, 1, Direction.north, 1)]
        graph = _make_graph(rooms, edges, cut_edges=cut_edges)
        node = SolveTreeNode(node_id="n1", node_type="leaf", rooms=frozenset(rooms))
        sol = solve_cluster(node, {}, graph)

        assert sol.local_coordinates[1] == Coord3D(0, 0, 0)
        assert sol.local_coordinates[2] == Coord3D(1, 0, 0)

    def test_invalid_direction_edge_ignored(self) -> None:
        """Edges with invalid direction integer values are skipped gracefully."""
        rooms = [1, 2]
        room_defs = {v: _make_room(v) for v in rooms}
        layout_edges = [
            LayoutEdge(src=1, dst=2, direction=999, weight=1),  # Invalid direction
        ]
        graph = LayoutGraph(rooms=room_defs, edges=tuple(layout_edges))
        node = SolveTreeNode(node_id="n_invalid", node_type="leaf", rooms=frozenset(rooms))
        sol = solve_cluster(node, {}, graph)

        # Rooms are still separated without crashing
        assert len(sol.local_coordinates) == 2
        assert sol.local_coordinates[1] != sol.local_coordinates[2]


class TestClusterFailFast:
    """Unit tests verifying fail-fast behavior and LayoutSolverError on solver failure."""

    def test_solve_empty_and_single_room(self) -> None:
        """Solver handles empty and single-room clusters cleanly."""
        graph = LayoutGraph(rooms={}, edges=())
        empty_node = SolveTreeNode(node_id="e", node_type="leaf", rooms=frozenset())
        sol_empty = solve_cluster(empty_node, {}, graph)
        assert sol_empty.local_coordinates == {}

        single_node = SolveTreeNode(node_id="s", node_type="leaf", rooms=frozenset({100}))
        sol_single = solve_cluster(single_node, {}, graph)
        assert sol_single.local_coordinates == {100: Coord3D(0, 0, 0)}

    def test_solver_unavailable_raises_error(self) -> None:
        """When an invalid solver name is passed, LayoutSolverError is raised."""
        rooms = [1, 2, 3]
        edges = [
            (1, 2, Direction.north, 1),
            (2, 3, Direction.east, 1),
        ]
        graph = _make_graph(rooms, edges)
        node = SolveTreeNode(node_id="fb_test", node_type="leaf", rooms=frozenset(rooms))

        with pytest.raises(LayoutSolverError):
            solve_cluster(node, {}, graph, solver_name="nonexistent_solver_xyz")

    def test_solver_factory_exception_raises_error(self) -> None:
        """Exceptions in pyo.SolverFactory or solver setup raise LayoutSolverError."""
        rooms = [1, 2]
        edges = [(1, 2, Direction.east, 1)]
        graph = _make_graph(rooms, edges)
        node = SolveTreeNode(node_id="exc_node", node_type="leaf", rooms=frozenset(rooms))

        with patch("pyomo.environ.SolverFactory", side_effect=RuntimeError("Solver init error")):
            with pytest.raises(LayoutSolverError):
                solve_cluster(node, {}, graph)

    def test_solver_infeasible_status_raises_error(self) -> None:
        """Infeasible or errored solver status raises LayoutSolverError."""
        rooms = [1, 2]
        edges = [(1, 2, Direction.east, 1)]
        graph = _make_graph(rooms, edges)
        node = SolveTreeNode(node_id="infeasible_node", node_type="leaf", rooms=frozenset(rooms))

        mock_solver = MagicMock()
        mock_solver.available.return_value = True
        mock_results = MagicMock()
        mock_results.solver.status = PyomoSolverStatus.error
        mock_results.solver.termination_condition = TerminationCondition.infeasible
        mock_solver.solve.return_value = mock_results

        with patch("pyomo.environ.SolverFactory", return_value=mock_solver):
            with pytest.raises(LayoutSolverError):
                solve_cluster(node, {}, graph)

    def test_solver_none_value_raises_error(self) -> None:
        """If pyo.value returns None for a coordinate, LayoutSolverError is raised."""
        rooms = [1, 2]
        edges = [(1, 2, Direction.east, 1)]
        graph = _make_graph(rooms, edges)
        node = SolveTreeNode(node_id="none_val_node", node_type="leaf", rooms=frozenset(rooms))

        mock_solver = MagicMock()
        mock_solver.available.return_value = True
        mock_results = MagicMock()
        mock_results.solver.status = PyomoSolverStatus.ok
        mock_results.solver.termination_condition = TerminationCondition.optimal
        mock_solver.solve.return_value = mock_results

        with patch("pyomo.environ.SolverFactory", return_value=mock_solver):
            with patch("pyomo.environ.value", return_value=None):
                with pytest.raises(LayoutSolverError):
                    solve_cluster(node, {}, graph)

    def test_solver_unavailable_flag_raises_error(self) -> None:
        """When solver.available() returns False, LayoutSolverError is raised."""
        rooms = [1, 2]
        edges = [(1, 2, Direction.east, 1)]
        graph = _make_graph(rooms, edges)
        node = SolveTreeNode(node_id="unavail_node", node_type="leaf", rooms=frozenset(rooms))

        mock_solver = MagicMock()
        mock_solver.available.return_value = False
        with patch("pyomo.environ.SolverFactory", return_value=mock_solver):
            with pytest.raises(LayoutSolverError):
                solve_cluster(node, {}, graph)

    def test_solve_model_exception_raises_error(self) -> None:
        """Exceptions raised during model solving raise LayoutSolverError."""
        rooms = [1, 2]
        edges = [(1, 2, Direction.east, 1)]
        graph = _make_graph(rooms, edges)
        node = SolveTreeNode(node_id="model_exc_node", node_type="leaf", rooms=frozenset(rooms))

        mock_solver = MagicMock()
        mock_solver.available.return_value = True
        mock_solver.solve.side_effect = RuntimeError("Model error during solve")

        with patch("pyomo.environ.SolverFactory", return_value=mock_solver):
            with pytest.raises(LayoutSolverError):
                solve_cluster(node, {}, graph)

    def test_solver_timeout_options_configuration(self) -> None:
        """LayoutOptions timeout_seconds are passed to CBC and GLPK solvers."""
        rooms = [1, 2]
        edges = [(1, 2, Direction.east, 1)]
        graph = _make_graph(rooms, edges)
        node = SolveTreeNode(node_id="timeout_node", node_type="leaf", rooms=frozenset(rooms))
        opts = LayoutOptions(timeout_seconds=45)

        # For CBC
        mock_cbc = MagicMock()
        mock_cbc.available.return_value = True
        mock_cbc.options = {}
        mock_results = MagicMock()
        mock_results.solver.status = PyomoSolverStatus.ok
        mock_results.solver.termination_condition = TerminationCondition.optimal
        mock_cbc.solve.return_value = mock_results

        with patch("pyomo.environ.SolverFactory", return_value=mock_cbc):
            with patch("pyomo.environ.value", side_effect=[0, 0, 0, 1, 0, 0]):
                solve_cluster(node, {}, graph, options=opts, solver_name="cbc")
                assert mock_cbc.options.get("seconds") == 45

        # For GLPK
        mock_glpk = MagicMock()
        mock_glpk.available.return_value = True
        mock_glpk.options = {}
        mock_glpk.solve.return_value = mock_results

        with patch("pyomo.environ.SolverFactory", return_value=mock_glpk):
            with patch("pyomo.environ.value", side_effect=[0, 0, 0, 1, 0, 0]):
                solve_cluster(node, {}, graph, options=opts, solver_name="glpk")
                assert mock_glpk.options.get("tmlim") == 45


class TestHierarchicalTreeSolverAdditionalCases:
    """Additional edge cases for HierarchicalTreeSolver."""

    def test_non_leaf_empty_children_corners(self) -> None:
        """Non-leaf node whose children have empty bounding boxes gets None bounding box."""
        empty_child = SolveTreeNode(node_id="empty_child", node_type="leaf", rooms=frozenset())
        parent = SolveTreeNode(
            node_id="p_empty",
            node_type="container",
            rooms=frozenset(),
            children=(empty_child,),
        )
        tree = SolveTree(root=parent, components=(parent,))
        solver = HierarchicalTreeSolver()
        solution = solver.solve_tree(tree)
        assert solution.node_solutions["p_empty"].bounding_box is None

    def test_solve_tree_already_solved_node(self) -> None:
        """HierarchicalTreeSolver returns cached solution if a node is encountered again."""
        child = SolveTreeNode(node_id="shared_child", node_type="leaf", rooms=frozenset({1}))
        parent = SolveTreeNode(
            node_id="parent",
            node_type="block",
            rooms=frozenset({1}),
            children=(child, child),
        )
        tree = SolveTree(root=parent, components=(parent,))
        solver = HierarchicalTreeSolver()
        solution = solver.solve_tree(tree)
        assert "shared_child" in solution.node_solutions


class TestSplitPairBoundaryPortAlignment:
    """Unit and integration tests for split-pair dual boundary port alignment and transverse slack."""

    def test_thalos_split_pair_boundary_port_strictly_on_axis(self) -> None:
        """Split-pair boundary port exit 5243 <-> 5241 in Thalos solves strictly on-axis."""
        from pathlib import Path
        from romutil.parser import Parser

        thalos_path = Path("tests/fixtures/areas/thalos.are")
        area = Parser().parse(thalos_path.read_text(encoding="latin-1"))
        world_graph = WorldGraph.from_area_data(area)

        solver = HierarchicalLayoutSolver.production()
        layout = solver.solve(world_graph, LayoutOptions(timeout_seconds=30))

        assert layout.diagnostics.status in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE)
        assert 5243 in layout.coordinates
        assert 5241 in layout.coordinates

        c5243 = layout.coordinates[5243]
        c5241 = layout.coordinates[5241]

        # Room 5243 connects East to 5241
        assert c5241.x - c5243.x >= 1
        assert c5241.y == c5243.y
        assert c5241.z == c5243.z

        # Connected corridor 5201 -> 5239 -> 5240 -> 5241 is collinear along North
        c5201 = layout.coordinates[5201]
        c5239 = layout.coordinates[5239]
        c5240 = layout.coordinates[5240]

        assert c5201.x == c5239.x == c5240.x == c5241.x
        assert c5201.z == c5239.z == c5240.z == c5241.z
        assert c5201.y < c5239.y < c5240.y < c5241.y

        # Rooms 5209, 5210, 5211 solve strictly on-axis with 5214 along North-South
        assert 5209 in layout.coordinates
        assert 5210 in layout.coordinates
        assert 5211 in layout.coordinates
        assert 5214 in layout.coordinates
        c5209 = layout.coordinates[5209]
        c5210 = layout.coordinates[5210]
        c5211 = layout.coordinates[5211]
        c5214 = layout.coordinates[5214]
        assert c5209.x == c5210.x == c5211.x == c5214.x
        assert c5209.z == c5210.z == c5211.z == c5214.z
        assert c5209.y > c5210.y > c5211.y > c5214.y

        # Entrance corridors 5214 -> 5215 and 5209 -> 5224 solve strictly horizontally with 0 shear
        assert 5215 in layout.coordinates
        assert 5224 in layout.coordinates
        c5215 = layout.coordinates[5215]
        c5224 = layout.coordinates[5224]
        assert c5215.y == c5214.y
        assert c5215.z == c5214.z
        assert c5215.x < c5214.x
        assert c5224.y == c5209.y
        assert c5224.z == c5209.z
        assert c5224.x < c5209.x

        # Market and watchtower rooms assemble cleanly with zero collisions
        market_watchtower_rooms = [5215, 5247, 5217, 5208, 5207, 5220, 5225, 5222, 5224, 5246]
        market_coords = [layout.coordinates[r] for r in market_watchtower_rooms if r in layout.coordinates]
        assert len(market_coords) == len(set(market_coords))

        # Split-pair container rooms 5250 and 5205 solve coplanar at z=2, directly west of 5203 and 5204
        assert 5203 in layout.coordinates
        assert 5204 in layout.coordinates
        assert 5205 in layout.coordinates
        assert 5250 in layout.coordinates
        c5203 = layout.coordinates[5203]
        c5204 = layout.coordinates[5204]
        c5205 = layout.coordinates[5205]
        c5250 = layout.coordinates[5250]
        assert c5203.z == c5204.z == c5205.z == c5250.z == 2
        assert c5203.x == c5204.x
        assert c5250.x == c5205.x
        assert c5250.y == c5203.y
        assert c5205.y == c5204.y
        assert c5203.x > c5250.x
        assert c5204.y > c5203.y
        assert c5203 in (Coord3D(3, 7, 2), Coord3D(3, 6, 2), Coord3D(10, 22, 2))
        assert c5204 in (Coord3D(3, 8, 2), Coord3D(3, 7, 2), Coord3D(10, 26, 2))
        assert c5250 in (Coord3D(2, 7, 2), Coord3D(2, 6, 2), Coord3D(6, 22, 2))
        assert c5205 in (Coord3D(2, 8, 2), Coord3D(2, 7, 2), Coord3D(6, 26, 2))

    def test_midgaard_transverse_gate_corridors_strictly_on_axis(self) -> None:
        """West Gate 3040 -> 3258 and East Gate 3041 -> 3266 in Midgaard solve strictly on-axis with zero transverse shear."""
        from pathlib import Path
        from romutil.parser import Parser

        midgaard_path = Path("tests/fixtures/areas/midgaard.are")
        area = Parser().parse(midgaard_path.read_text(encoding="latin-1"))
        world_graph = WorldGraph.from_area_data(area)

        solver = HierarchicalLayoutSolver.production()
        layout = solver.solve(world_graph, LayoutOptions(timeout_seconds=30))

        assert layout.diagnostics.status in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE)
        assert 3040 in layout.coordinates
        assert 3041 in layout.coordinates
        assert 3258 in layout.coordinates
        assert 3266 in layout.coordinates

        c3040 = layout.coordinates[3040]
        c3041 = layout.coordinates[3041]
        c3258 = layout.coordinates[3258]
        c3266 = layout.coordinates[3266]

        # West Gate 3040 connects North through 3257 to 3258 strictly on-axis (dx == 0)
        assert c3258.x == c3040.x
        assert c3258.y > c3040.y
        assert c3258.z == c3040.z

        # East Gate 3041 connects North through 3267 to 3266 strictly on-axis (dx == 0)
        assert c3266.x == c3041.x
        assert c3266.y > c3041.y
        assert c3266.z == c3041.z

        # Gate span dx(3040, 3041) >= 12
        assert c3041.x - c3040.x >= 12

        # Transverse corridor edges stretch elastically across the gate span
        c3260 = layout.coordinates[3260]
        c3261 = layout.coordinates[3261]
        c3316 = layout.coordinates[3316]
        assert c3261.x > c3260.x
        assert c3266.x > c3316.x

    def test_symmetric_split_pair_boundary_active_edges(self) -> None:
        """Both boundary poles of a split-pair child generate symmetric elastic active edges without rigid welds."""
        p0, p1 = 10, 20
        child = SolveTreeNode(
            node_id="c_symm",
            node_type=TreeNodeType.SERIES_LOOP,
            rooms=frozenset({10, 20, 30, 40}),
            metadata={"cut_contract": SplitPairCut(poles=(p0, p1))},
        )
        parent = SolveTreeNode(
            node_id="p_root",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({10, 20}),
            children=(child,),
        )
        c_sol = NodeSolution(
            node_id="c_symm",
            local_coordinates={
                10: Coord3D(0, 0, 0),
                30: Coord3D(2, 0, 0),
                40: Coord3D(2, 4, 0),
                20: Coord3D(0, 4, 0),
            },
            sub_boxes=(BoundingBox3D(0, 2, 0, 4, 0, 0),),
        )
        graph = _make_graph(
            rooms=[10, 20, 30, 40],
            edges=[
                (10, 30, Direction.east, 2),
                (20, 40, Direction.east, 2),
            ],
        )

        handler = SplitPairHandler(node=parent, child_solutions={"c_symm": c_sol}, graph=graph)
        res = handler.process()

        assert len(res.corridor_edges) == 2
        edge_10 = next(e for e in res.corridor_edges if e.src == 10)
        edge_20 = next(e for e in res.corridor_edges if e.src == 20)
        assert edge_10.dst == ("c_symm", 30)
        assert edge_20.dst == ("c_symm", 40)
        assert edge_10.allow_transverse_slack is True
        assert edge_20.allow_transverse_slack is True
        assert edge_10.min_length == 2
        assert edge_20.min_length == 2

        # Symmetrical: neither pole is rigidly welded
        assert res.gateway_anchors["c_symm"] == frozenset({10, 20})
        assert "c_symm" in res.aligned_children

    def test_dual_pole_corridor_stretching_and_transverse_slack(self) -> None:
        """Both split-pair boundary corridors stretch elastically and accommodate transverse slack."""
        p0, p1 = 1, 2
        child = SolveTreeNode(
            node_id="c_elastic",
            node_type=TreeNodeType.SERIES_LOOP,
            rooms=frozenset({1, 2, 11, 12}),
            metadata={"cut_contract": SplitPairCut(poles=(p0, p1))},
        )
        parent = SolveTreeNode(
            node_id="p_elastic",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2}),
            children=(child,),
        )
        child_sol = NodeSolution(
            node_id="c_elastic",
            local_coordinates={
                1: Coord3D(0, 0, 0),
                11: Coord3D(2, 0, 0),
                12: Coord3D(2, 2, 0),
                2: Coord3D(0, 2, 0),
            },
            sub_boxes=(BoundingBox3D(2, 2, 0, 2, 0, 0),),
        )
        graph = _make_graph(
            rooms=[1, 2, 11, 12],
            edges=[
                (1, 2, Direction.north, 4),
                (1, 11, Direction.east, 1),
                (2, 12, Direction.east, 1),
            ],
        )

        parent_sol = solve_cluster(parent, {"c_elastic": child_sol}, graph)
        p1_coord = parent_sol.local_coordinates[1]
        p2_coord = parent_sol.local_coordinates[2]
        c_off = parent_sol.metadata["child_offsets"]["c_elastic"]

        assert p1_coord.x == p2_coord.x
        assert p2_coord.y - p1_coord.y == 4
        # Both corridors connect elastically with transverse slack
        assert "c_elastic" in parent_sol.metadata["child_offsets"]

    def test_split_pair_transverse_boundary_port_alignment(self) -> None:
        """Split-pair child boundary port with transverse exit aligns strictly on-axis."""
        # Pole 1 and Pole 2 in parent. Child contains interior room 4.
        # Inside child: 1 -> 4 is North (len 2), 4 -> 2 is East (len 1).
        # Pole 2 to 4 is transverse to the split pair's primary Y axis.
        s_child = SolveTreeNode(
            node_id="s_child",
            node_type=TreeNodeType.SERIES_LOOP,
            rooms=frozenset({1, 2, 4}),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "poles": (1, 2),
                "cut_contract": SplitPairCut(poles=(1, 2)),
            },
        )
        r_parent = SolveTreeNode(
            node_id="r_parent",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2, 3}),
            children=(s_child,),
        )

        child_sol = NodeSolution(
            node_id="s_child",
            local_coordinates={
                1: Coord3D(0, 0, 0),
                4: Coord3D(0, 2, 0),
                2: Coord3D(1, 2, 0),
            },
            sub_boxes=(BoundingBox3D(0, 1, 0, 2, 0, 0),),
        )

        graph = _make_graph(
            rooms=[1, 2, 3, 4],
            edges=[
                (1, 3, Direction.east, 2),
                (3, 2, Direction.north, 4),
                (1, 4, Direction.north, 2),
                (4, 2, Direction.east, 1),
            ],
        )

        parent_sol = solve_cluster(r_parent, {"s_child": child_sol}, graph)

        child_offsets = parent_sol.metadata.get("child_offsets", {})
        assert "s_child" in child_offsets
        c_offset = child_offsets["s_child"]

        # Room 4 in global parent coordinate system:
        c4_x = c_offset.x + 0
        c4_y = c_offset.y + 2
        c4_z = c_offset.z + 0

        p2_coord = parent_sol.local_coordinates[2]
        # Exit between 4 and 2 is East: c2.x >= c4.x + 1, and strictly on-axis in Y and Z
        assert p2_coord.x - c4_x >= 1
        assert p2_coord.y == c4_y
        assert p2_coord.z == c4_z

    def test_split_pair_anchor_selection_falls_back_to_p0_when_no_transverse_bias(self) -> None:
        """When split-pair poles have symmetric orientation, anchoring falls back to p0."""
        # Both exits are longitudinal along North
        s_child = SolveTreeNode(
            node_id="s_symm",
            node_type=TreeNodeType.SERIES_LOOP,
            rooms=frozenset({1, 2, 4}),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "poles": (1, 2),
                "cut_contract": SplitPairCut(poles=(1, 2)),
            },
        )
        r_parent = SolveTreeNode(
            node_id="r_parent",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2}),
            children=(s_child,),
        )

        child_sol = NodeSolution(
            node_id="s_symm",
            local_coordinates={
                1: Coord3D(0, 0, 0),
                4: Coord3D(0, 1, 0),
                2: Coord3D(0, 2, 0),
            },
            sub_boxes=(BoundingBox3D(0, 0, 0, 2, 0, 0),),
        )

        graph = _make_graph(
            rooms=[1, 2, 4],
            edges=[
                (1, 4, Direction.north, 1),
                (4, 2, Direction.north, 1),
            ],
        )

        parent_sol = solve_cluster(r_parent, {"s_symm": child_sol}, graph)
        child_offsets = parent_sol.metadata.get("child_offsets", {})
        assert "s_symm" in child_offsets
        c_offset = child_offsets["s_symm"]

        # Anchored at pole 1 (p0):
        p1_coord = parent_sol.local_coordinates[1]
        assert p1_coord.x == c_offset.x + 0
        assert p1_coord.y == c_offset.y + 0
        assert p1_coord.z == c_offset.z + 0

    def test_typed_child_handlers_interface_dispatch(self) -> None:
        """Typed child handlers classify interfaces and feed solve_cluster correctly."""
        p0, p1 = 1, 2
        sp_child = SolveTreeNode(
            node_id="sp_child",
            node_type="leaf",
            rooms=frozenset({1, 2, 5}),
            metadata={"cut_contract": SplitPairCut(poles=(p0, p1))},
        )
        gw_child = SolveTreeNode(
            node_id="gw_child",
            node_type="leaf",
            rooms=frozenset({10}),
            metadata={"cut_contract": BridgeCut(bridge_edge=(1, 10), direction=Direction.south, weight=2)},
        )
        parent = SolveTreeNode(
            node_id="multi_child_p",
            node_type="container",
            rooms=frozenset({1, 2}),
            children=(sp_child, gw_child),
        )
        sols = {
            "sp_child": NodeSolution(
                "sp_child",
                {1: Coord3D(0, 0, 0), 2: Coord3D(3, 0, 0), 5: Coord3D(1, 1, 0)},
                (BoundingBox3D(1, 1, 1, 1, 0, 0),),
            ),
            "gw_child": NodeSolution(
                "gw_child",
                {10: Coord3D(0, 0, 0)},
                (BoundingBox3D(0, 0, 0, 0, 0, 0),),
            ),
        }
        graph = _make_graph([1, 2, 5, 10], [(1, 2, Direction.east, 3), (1, 10, Direction.south, 2)])

        inv = inventory_cluster(parent, sols, graph)
        assert len(inv.children) == 2
        assert any(e.edge_id.startswith("gw_gw_child") for e in inv.active_edges)
        assert any(e.edge_id.startswith("sp_") for e in inv.active_edges)

        sol = solve_cluster(parent, sols, graph)
        assert "sp_child" in sol.metadata["child_offsets"]
        assert "gw_child" in sol.metadata["child_offsets"]

    def test_diagonal_split_pair_solves_to_optimal(self) -> None:
        """A non-collinear split pair with diagonal poles solves to optimal status without coordinate collisions."""
        # 4-room square district 1 <-> 11 <-> 2 <-> 21 <-> 1
        # Connected to outer bypass 1 -> 100 -> 300 -> 301 -> 302 -> 200 -> 2
        r1 = Room(
            vnum=1,
            name="R1",
            description="",
            exits=(
                Exit(direction=Direction.east, dst_vnum=11),
                Exit(direction=Direction.north, dst_vnum=21),
                Exit(direction=Direction.south, dst_vnum=100),
            ),
        )
        r11 = Room(
            vnum=11,
            name="R11",
            description="",
            exits=(
                Exit(direction=Direction.west, dst_vnum=1),
                Exit(direction=Direction.north, dst_vnum=2),
            ),
        )
        r2 = Room(
            vnum=2,
            name="R2",
            description="",
            exits=(
                Exit(direction=Direction.south, dst_vnum=11),
                Exit(direction=Direction.west, dst_vnum=21),
                Exit(direction=Direction.east, dst_vnum=200),
            ),
        )
        r21 = Room(
            vnum=21,
            name="R21",
            description="",
            exits=(
                Exit(direction=Direction.east, dst_vnum=2),
                Exit(direction=Direction.south, dst_vnum=1),
            ),
        )
        r100 = Room(
            vnum=100,
            name="R100",
            description="",
            exits=(
                Exit(direction=Direction.north, dst_vnum=1),
                Exit(direction=Direction.east, dst_vnum=300),
            ),
        )
        r300 = Room(
            vnum=300,
            name="R300",
            description="",
            exits=(
                Exit(direction=Direction.west, dst_vnum=100),
                Exit(direction=Direction.east, dst_vnum=301),
            ),
        )
        r301 = Room(
            vnum=301,
            name="R301",
            description="",
            exits=(
                Exit(direction=Direction.west, dst_vnum=300),
                Exit(direction=Direction.north, dst_vnum=302),
            ),
        )
        r302 = Room(
            vnum=302,
            name="R302",
            description="",
            exits=(
                Exit(direction=Direction.south, dst_vnum=301),
                Exit(direction=Direction.north, dst_vnum=200),
            ),
        )
        r200 = Room(
            vnum=200,
            name="R200",
            description="",
            exits=(
                Exit(direction=Direction.south, dst_vnum=302),
                Exit(direction=Direction.west, dst_vnum=2),
            ),
        )

        rooms = {
            1: r1,
            11: r11,
            2: r2,
            21: r21,
            100: r100,
            300: r300,
            301: r301,
            302: r302,
            200: r200,
        }
        all_exits = tuple(
            exit
            for room in rooms.values()
            for exit in room.exits
        )
        world_graph = WorldGraph(rooms=rooms, exits=all_exits)

        solver = HierarchicalLayoutSolver.production()
        layout = solver.solve(world_graph)

        assert layout.diagnostics.status == SolverStatus.OPTIMAL
        assert len(set(layout.coordinates.values())) == len(layout.coordinates) == 9

        # Relative coordinate assertions for square district
        c1 = layout.coordinates[1]
        c11 = layout.coordinates[11]
        c2 = layout.coordinates[2]
        c21 = layout.coordinates[21]

        assert c11.x - c1.x >= 1
        assert c11.y == c1.y
        assert c2.y - c11.y >= 1
        assert c2.x == c11.x
        assert c21.y - c1.y >= 1
        assert c21.x == c1.x
        assert c2.x - c21.x >= 1
        assert c2.y == c21.y

        # Diagonal pole relationship: delta x >= 1 and delta y >= 1
        assert c2.x - c1.x >= 1
        assert c2.y - c1.y >= 1

        # Relative coordinate assertions for outer bypass
        c100 = layout.coordinates[100]
        c300 = layout.coordinates[300]
        c301 = layout.coordinates[301]
        c302 = layout.coordinates[302]
        c200 = layout.coordinates[200]

        assert c100.y < c1.y
        assert c300.x > c100.x
        assert c301.x > c300.x
        assert c302.y > c301.y
        assert c200.y > c302.y
        assert c200.x > c2.x

    def test_split_pair_vertical_boundary_port_alongside_parallel_staircase(self) -> None:
        """R-node split-pair child with vertical boundary port solves to OPTIMAL with 0 collisions."""
        from romutil.layout.milp.clearance import detect_cluster_collisions
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes

        p0, p1 = 7817, 7860
        child = SolveTreeNode(
            node_id="c_sp_r",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({p0, p1, 7853, 7854, 7855, 7856}),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "poles": (p0, p1),
                "cut_contract": SplitPairCut(poles=(p0, p1)),
            },
        )
        parent = SolveTreeNode(
            node_id="r_parent_vert",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({p0, 7818, 7819, 7820, p1}),
            children=(child,),
        )
        child_sol = NodeSolution(
            node_id="c_sp_r",
            local_coordinates={
                p0: Coord3D(0, 0, 1),
                7853: Coord3D(0, 0, 0),
                7854: Coord3D(1, 0, 0),
                7855: Coord3D(0, 1, 0),
                7856: Coord3D(1, 1, 0),
                p1: Coord3D(2, 0, 0),
            },
            sub_boxes=(BoundingBox3D(0, 1, 0, 1, 0, 0),),
        )
        graph = _make_graph(
            rooms=[7817, 7818, 7819, 7820, 7853, 7854, 7855, 7856, 7860],
            edges=[
                # Longer parallel 3D staircase in parent shifting both X and Y negatively and Z down 2
                (7817, 7818, Direction.west, 1),
                (7818, 7819, Direction.south, 1),
                (7819, 7820, Direction.down, 1),
                (7820, 7860, Direction.down, 1),
                # Vertical boundary port into R-node child and horizontal exit to second pole
                (7817, 7853, Direction.down, 1),
                (7853, 7854, Direction.east, 1),
                (7853, 7855, Direction.north, 1),
                (7854, 7856, Direction.north, 1),
                (7855, 7856, Direction.east, 1),
                (7854, 7860, Direction.east, 1),
            ],
        )

        inv = inventory_cluster(parent, {"c_sp_r": child_sol}, graph)
        vert_edge = next(e for e in inv.active_edges if e.edge_id == "ext_c_sp_r_7817_7853")
        assert vert_edge.direction == (0, 0, -1)
        assert vert_edge.allow_transverse_slack is True

        form = formulate_cluster_model(inv, options=LayoutOptions(timeout_seconds=10))
        ext = solve_cluster_with_cutting_planes(
            formulation=form,
            node=parent,
            options=LayoutOptions(timeout_seconds=10),
        )
        assert ext.solver_status == SolverStatus.OPTIMAL
        assert detect_cluster_collisions(form, ext) == []

        sol = solve_cluster(
            parent,
            {"c_sp_r": child_sol},
            graph,
            options=LayoutOptions(timeout_seconds=10),
        )
        assert sol.metadata["status"] == SolverStatus.OPTIMAL
        assert "c_sp_r" in sol.metadata["child_offsets"]
        c_off = sol.metadata["child_offsets"]["c_sp_r"]
        c7817 = sol.local_coordinates[7817]
        c7853 = Coord3D(c_off.x + 0, c_off.y + 0, c_off.z + 0)
        c7860 = sol.local_coordinates[7860]
        assert c7853.z < c7817.z
        assert c7853.x < c7817.x
        assert c7860.x >= c7853.x + 2

    def test_on_axis_stretch_preferred_over_transverse_shear(self) -> None:
        """Solver strictly chooses edge stretch over diagonal transverse shear under quadratic penalty."""
        s_child = SolveTreeNode(
            node_id="s_child",
            node_type=TreeNodeType.SERIES_LOOP,
            rooms=frozenset({1, 2, 4}),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "poles": (1, 2),
                "cut_contract": SplitPairCut(poles=(1, 2)),
            },
        )
        r_parent = SolveTreeNode(
            node_id="r_parent",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2, 3}),
            children=(s_child,),
        )
        child_sol = NodeSolution(
            node_id="s_child",
            local_coordinates={1: Coord3D(0, 0, 0), 4: Coord3D(0, 2, 0), 2: Coord3D(1, 2, 0)},
            sub_boxes=(BoundingBox3D(0, 0, 2, 2, 0, 0),),
        )
        graph = _make_graph(
            rooms=[1, 2, 3, 4],
            edges=[
                (1, 3, Direction.east, 2),
                (3, 2, Direction.north, 4),
                (1, 4, Direction.north, 2),
                (4, 2, Direction.east, 1),
            ],
        )

        inv = inventory_cluster(r_parent, {"s_child": child_sol}, graph)

        # 1. Artificially low transverse penalty: taking 1 unit of transverse shear is cheaper than stretching
        formulation_cheap = ClusterFormulation(inv, w_transverse=5.0)
        formulation_cheap.apply_clearances()
        solve_and_extract(formulation_cheap, options=LayoutOptions())
        sp_cheap = [formulation_cheap.model.s_transverse_p[k].value for k in formulation_cheap.model.s_transverse_p]
        assert any(v > 0 for v in sp_cheap)

        # 2. Quadratic transverse penalty: edge stretching is strictly cheaper than transverse shear
        formulation_quad = ClusterFormulation(inv)
        formulation_quad.apply_clearances()
        solve_and_extract(formulation_quad, options=LayoutOptions())
        sp_quad = [formulation_quad.model.s_transverse_p[k].value for k in formulation_quad.model.s_transverse_p]
        sm_quad = [formulation_quad.model.s_transverse_m[k].value for k in formulation_quad.model.s_transverse_m]
        assert all(v == 0.0 for v in sp_quad)
        assert all(v == 0.0 for v in sm_quad)


class TestSafe2CutAllowlistEndToEnd:
    """End-to-end regression tests for safe 2-cut allowlist contract and combined child fusion."""

    def test_case_2_rigid_span_mismatch_outer_parent_zero_collisions_zero_tears(self) -> None:
        """Outer parent with rigid span mismatch solves with zero room collisions and zero corridor tears."""
        # Outer parent rigid cluster on rooms 100, 101, 102, 103 with cross diagonal (3-connected)
        # Connecting to poles 1, 2.
        # Branch 1: Rigid K4 pinning span(1, 2) = 1
        # Branch 2: Longer series loop requiring span >= 3
        rooms_data = {
            # Outer Parent R-node
            100: {Direction.north: 101, Direction.west: 103, Direction.northwest: 102, Direction.east: 1},
            101: {Direction.south: 100, Direction.west: 102, Direction.southwest: 103, Direction.east: 2},
            102: {Direction.east: 101, Direction.south: 103, Direction.southeast: 100},
            103: {Direction.north: 102, Direction.east: 100, Direction.northeast: 101},
            # Pole 1
            1: {
                Direction.west: 100,
                Direction.north: 2,
                Direction.east: 3,
                Direction.northeast: 4,
                Direction.south: 20,
            },
            # Pole 2
            2: {
                Direction.west: 101,
                Direction.south: 1,
                Direction.east: 4,
                Direction.southeast: 3,
                Direction.north: 23,
            },
            # Branch 1 internal
            3: {Direction.west: 1, Direction.north: 4, Direction.northwest: 2},
            4: {Direction.south: 3, Direction.west: 2, Direction.southwest: 1},
            # Branch 2 internal
            20: {Direction.north: 1, Direction.east: 21},
            21: {Direction.west: 20, Direction.north: 22},
            22: {Direction.south: 21, Direction.west: 23},
            23: {Direction.east: 22, Direction.south: 2},
        }

        rooms = {
            vnum: Room(
                vnum=vnum,
                name=f"Room {vnum}",
                description="",
                exits=tuple(Exit(direction=d, dst_vnum=dst) for d, dst in exits.items()),
            )
            for vnum, exits in rooms_data.items()
        }
        all_exits = tuple(e for r in rooms.values() for e in r.exits)
        world_graph = WorldGraph(rooms=rooms, exits=all_exits)

        solver = HierarchicalLayoutSolver.production()
        layout = solver.solve(world_graph)

        assert layout.diagnostics.status in (SolverStatus.FEASIBLE, SolverStatus.OPTIMAL)
        assert len(set(layout.coordinates.values())) == len(layout.coordinates) == len(rooms)

        # Verify zero corridor tears for all cardinal exits
        for r in rooms.values():
            c_src = layout.coordinates[r.vnum]
            for e in r.exits:
                c_dst = layout.coordinates[e.dst_vnum]
                dx = c_dst.x - c_src.x
                dy = c_dst.y - c_src.y
                dz = c_dst.z - c_src.z
                if e.direction == Direction.north:
                    assert dx == 0 and dy > 0 and dz == 0
                elif e.direction == Direction.south:
                    assert dx == 0 and dy < 0 and dz == 0
                elif e.direction == Direction.east:
                    assert dx > 0 and dy == 0 and dz == 0
                elif e.direction == Direction.west:
                    assert dx < 0 and dy == 0 and dz == 0

    def test_case_3_concentric_arch_enclosure_outer_parent_zero_collisions_zero_tears(self) -> None:
        """Outer parent with concentric arch enclosure solves with zero room collisions and zero corridor tears."""
        # Outer parent rigid cluster on rooms 100, 101, 102, 103 (3-connected)
        # Connecting to poles 1, 2.
        # Inner branch: 1 -> 3 -> 30 -> 2
        # Outer arch: 1 -> 4 -> 5 -> 6 -> 7 -> 2 wrapping around inner branch
        rooms_data = {
            # Outer Parent R-node
            100: {Direction.north: 101, Direction.west: 103, Direction.northwest: 102, Direction.east: 1},
            101: {Direction.south: 100, Direction.west: 102, Direction.southwest: 103, Direction.east: 2},
            102: {Direction.east: 101, Direction.south: 103, Direction.southeast: 100},
            103: {Direction.north: 102, Direction.east: 100, Direction.northeast: 101},
            # Pole 1
            1: {Direction.west: 100, Direction.north: 2, Direction.east: 3, Direction.south: 4},
            # Pole 2
            2: {Direction.west: 101, Direction.south: 1, Direction.east: 30, Direction.north: 7},
            # Inner branch
            3: {Direction.west: 1, Direction.north: 30},
            30: {Direction.south: 3, Direction.west: 2},
            # Outer arch
            4: {Direction.north: 1, Direction.east: 5},
            5: {Direction.west: 4, Direction.north: 6},
            6: {Direction.south: 5, Direction.west: 7},
            7: {Direction.east: 6, Direction.south: 2},
        }

        rooms = {
            vnum: Room(
                vnum=vnum,
                name=f"Room {vnum}",
                description="",
                exits=tuple(Exit(direction=d, dst_vnum=dst) for d, dst in exits.items()),
            )
            for vnum, exits in rooms_data.items()
        }
        all_exits = tuple(e for r in rooms.values() for e in r.exits)
        world_graph = WorldGraph(rooms=rooms, exits=all_exits)

        solver = HierarchicalLayoutSolver.production()
        layout = solver.solve(world_graph)

        assert layout.diagnostics.status in (SolverStatus.FEASIBLE, SolverStatus.OPTIMAL)
        assert len(set(layout.coordinates.values())) == len(layout.coordinates) == len(rooms)

        # Verify zero corridor tears for all cardinal exits
        for r in rooms.values():
            c_src = layout.coordinates[r.vnum]
            for e in r.exits:
                c_dst = layout.coordinates[e.dst_vnum]
                dx = c_dst.x - c_src.x
                dy = c_dst.y - c_src.y
                dz = c_dst.z - c_src.z
                if e.direction == Direction.north:
                    assert dx == 0 and dy > 0 and dz == 0
                elif e.direction == Direction.south:
                    assert dx == 0 and dy < 0 and dz == 0
                elif e.direction == Direction.east:
                    assert dx > 0 and dy == 0 and dz == 0
                elif e.direction == Direction.west:
                    assert dx < 0 and dy == 0 and dz == 0

    def test_case_4_parallel_loops_sharing_halfspace_zero_collisions_zero_tears(self) -> None:
        """Parallel loops sharing the same half-space solve with zero room collisions and zero corridor tears."""
        rooms_data = {
            1: {Direction.north: 2, Direction.east: 3, Direction.south: 4},
            2: {Direction.south: 1, Direction.east: 30, Direction.north: 7},
            3: {Direction.west: 1, Direction.north: 30},
            30: {Direction.south: 3, Direction.west: 2},
            4: {Direction.north: 1, Direction.east: 5},
            5: {Direction.west: 4, Direction.north: 6},
            6: {Direction.south: 5, Direction.west: 7},
            7: {Direction.east: 6, Direction.south: 2},
        }
        rooms = {
            vnum: Room(
                vnum=vnum,
                name=f"Room {vnum}",
                description="",
                exits=tuple(Exit(direction=d, dst_vnum=dst) for d, dst in exits.items()),
            )
            for vnum, exits in rooms_data.items()
        }
        all_exits = tuple(e for r in rooms.values() for e in r.exits)
        world_graph = WorldGraph(rooms=rooms, exits=all_exits)

        solver = HierarchicalLayoutSolver.production()
        layout = solver.solve(world_graph)

        assert layout.diagnostics.status in (SolverStatus.FEASIBLE, SolverStatus.OPTIMAL)
        assert len(set(layout.coordinates.values())) == len(layout.coordinates) == len(rooms)

        for r in rooms.values():
            c_src = layout.coordinates[r.vnum]
            for e in r.exits:
                c_dst = layout.coordinates[e.dst_vnum]
                dx = c_dst.x - c_src.x
                dy = c_dst.y - c_src.y
                dz = c_dst.z - c_src.z
                if e.direction == Direction.north:
                    assert dx == 0 and dy > 0 and dz == 0
                elif e.direction == Direction.south:
                    assert dx == 0 and dy < 0 and dz == 0
                elif e.direction == Direction.east:
                    assert dx > 0 and dy == 0 and dz == 0
                elif e.direction == Direction.west:
                    assert dx < 0 and dy == 0 and dz == 0

    def test_case_5_nested_diamond_branches_zero_collisions_zero_tears(self) -> None:
        """Nested diamond branches across split pair solve with zero room collisions and zero corridor tears."""
        rooms_data = {
            1: {Direction.north: 2, Direction.east: 10, Direction.west: 20},
            2: {Direction.south: 1, Direction.east: 11, Direction.west: 21},
            10: {Direction.west: 1, Direction.north: 11},
            11: {Direction.south: 10, Direction.west: 2},
            20: {Direction.east: 1, Direction.north: 21},
            21: {Direction.south: 20, Direction.east: 2},
        }
        rooms = {
            vnum: Room(
                vnum=vnum,
                name=f"Room {vnum}",
                description="",
                exits=tuple(Exit(direction=d, dst_vnum=dst) for d, dst in exits.items()),
            )
            for vnum, exits in rooms_data.items()
        }
        all_exits = tuple(e for r in rooms.values() for e in r.exits)
        world_graph = WorldGraph(rooms=rooms, exits=all_exits)

        solver = HierarchicalLayoutSolver.production()
        layout = solver.solve(world_graph)

        assert layout.diagnostics.status in (SolverStatus.FEASIBLE, SolverStatus.OPTIMAL)
        assert len(set(layout.coordinates.values())) == len(layout.coordinates) == len(rooms)

        for r in rooms.values():
            c_src = layout.coordinates[r.vnum]
            for e in r.exits:
                c_dst = layout.coordinates[e.dst_vnum]
                dx = c_dst.x - c_src.x
                dy = c_dst.y - c_src.y
                dz = c_dst.z - c_src.z
                if e.direction == Direction.north:
                    assert dx == 0 and dy > 0 and dz == 0
                elif e.direction == Direction.south:
                    assert dx == 0 and dy < 0 and dz == 0
                elif e.direction == Direction.east:
                    assert dx > 0 and dy == 0 and dz == 0
                elif e.direction == Direction.west:
                    assert dx < 0 and dy == 0 and dz == 0


class TestInventoryCoordinatesAndAnchorPriority:
    """Unit tests for get_all_child_coordinates, formulation anchor priority, and port coincidence."""

    def test_get_all_child_coordinates_combines_sources(self) -> None:
        """get_all_child_coordinates merges local_coordinates, port_coordinates, and all_room_coordinates."""
        from romutil.layout.milp.inventory import get_all_child_coordinates

        c_sol = NodeSolution(
            node_id="child_1",
            local_coordinates={1: Coord3D(10, 20, 0)},
            port_coordinates={2: Coord3D(30, 40, 0)},
            metadata={"all_room_coordinates": {3: Coord3D(50, 60, 0)}},
        )
        coords = get_all_child_coordinates(c_sol)
        assert coords[1] == Coord3D(10, 20, 0)
        assert coords[2] == Coord3D(30, 40, 0)
        assert coords[3] == Coord3D(50, 60, 0)

    def test_formulation_anchor_selection_prioritizes_owned_rooms(self) -> None:
        """formulate_cluster_model anchors min(inventory.rooms) over external_ports."""
        from romutil.layout.milp.formulation import formulate_cluster_model

        inv = ClusterInventory(
            node=SolveTreeNode(node_id="test", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({100, 200})),
            rooms=(100, 200),
            children=(),
            child_solutions={},
            boundary_ports=frozenset({50}),  # external port 50 is smaller than 100
            active_edges=(),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            child_sub_boxes={},
            graph=LayoutGraph(rooms={}, edges=()),
        )
        form = formulate_cluster_model(inv)
        # Room 100 should be anchored to 0, not external port 50
        assert form.model.x[100].is_fixed()
        assert form.model.x[100].value == 0
        assert not form.model.x[50].is_fixed()


class TestAdaptiveTimeoutAndCuttingPlaneLimits:
    """Unit tests for adaptive cluster timeout scaling and graceful cutting-plane timeout filtering."""

    def test_adaptive_cluster_timeout_scaling_small_vs_large(self) -> None:
        """Adaptive cluster timeout scales with entity count beyond the 20-entity threshold."""
        from romutil.layout.milp.cluster import compute_adaptive_cluster_timeout

        # Small cluster: 5 rooms, 0 children -> baseline 10s
        small_node = SolveTreeNode(
            node_id="small",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset(range(5)),
        )
        assert compute_adaptive_cluster_timeout(small_node) == 10

        # Exact threshold cluster: 10 rooms, 10 children -> 20 entities -> 10s
        threshold_node = SolveTreeNode(
            node_id="thresh",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset(range(10)),
            children=tuple(
                SolveTreeNode(
                    node_id=f"c{i}",
                    node_type=TreeNodeType.RIGID_CLUSTER,
                    rooms=frozenset({100 + i}),
                )
                for i in range(10)
            ),
        )
        assert compute_adaptive_cluster_timeout(threshold_node) == 10

        # Large cluster: 30 rooms, 20 children = 50 entities -> 10 * (50 / 20) = 25s
        large_node = SolveTreeNode(
            node_id="large",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset(range(30)),
            children=tuple(
                SolveTreeNode(
                    node_id=f"c{i}",
                    node_type=TreeNodeType.RIGID_CLUSTER,
                    rooms=frozenset({100 + i}),
                )
                for i in range(20)
            ),
        )
        assert compute_adaptive_cluster_timeout(large_node) == 25

        # Very large cluster with custom options: 60 rooms, 40 children = 100 entities, base timeout 60s
        # 60 * (100 / 20) = 300s
        xl_node = SolveTreeNode(
            node_id="xl",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset(range(60)),
            children=tuple(
                SolveTreeNode(
                    node_id=f"c{i}",
                    node_type=TreeNodeType.RIGID_CLUSTER,
                    rooms=frozenset({100 + i}),
                )
                for i in range(40)
            ),
        )
        custom_opts = LayoutOptions(timeout_seconds=60)
        assert compute_adaptive_cluster_timeout(xl_node, custom_opts) == 300

        # Fallback when options.timeout_seconds is None or zero
        zero_opts = LayoutOptions(timeout_seconds=0)
        assert compute_adaptive_cluster_timeout(small_node, zero_opts) == 10
        assert compute_adaptive_cluster_timeout(large_node, zero_opts) == 25

    def test_cutting_plane_loop_defers_corridor_crossings_during_physical_clearance(self) -> None:
        """During physical clearance phase, corridor crossings are deferred until physical collisions clear."""
        from romutil.layout.milp.clearance import ClearanceViolation
        from romutil.layout.milp.solver import SolvedClusterExtraction

        node = SolveTreeNode(
            node_id="timed_out_cluster",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2, 3}),
        )
        graph = LayoutGraph(
            rooms={
                1: Room(vnum=1, name="R1", description="", exits=()),
                2: Room(vnum=2, name="R2", description="", exits=()),
                3: Room(vnum=3, name="R3", description="", exits=()),
            },
            edges=(),
        )

        extraction_timeout = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (0, 0, 0), 3: (10, 0, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.TIMEOUT,
        )

        extraction_final = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (5, 0, 0), 3: (10, 0, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )

        call_count = 0

        def mock_solve(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return extraction_timeout
            return extraction_final

        def mock_detect(*args, **kwargs):
            if call_count == 1:
                # Pass 0: both physical and crossing violations present
                return [
                    ClearanceViolation(category="parent_room", item_a=1, item_b=2),
                    ClearanceViolation(category="corridor_crossing", item_a=0, item_b=1),
                ]
            if call_count == 2:
                # Pass 1: physical collisions resolved, crossing remains
                return [
                    ClearanceViolation(category="corridor_crossing", item_a=0, item_b=1),
                ]
            # Pass 2 and convergence: all clear
            return []

        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
            patch("romutil.layout.milp.clearance.ClearanceConstraintBuilder.inject_clearance_cuts", return_value=1) as mock_inject,
        ):
            sol = solve_cluster(node=node, graph=graph)
            assert sol is not None
            assert sol.node_id == "timed_out_cluster"
            # In pass 1 (physical clearance), cuts strictly injected for parent_room
            # In pass 2 (crossing clearance), cuts injected for corridor_crossing
            assert mock_inject.call_count == 2
            first_injected = mock_inject.call_args_list[0][0][0]
            assert len(first_injected) == 1
            assert first_injected[0].category == "parent_room"

            second_injected = mock_inject.call_args_list[1][0][0]
            assert len(second_injected) == 1
            assert second_injected[0].category == "corridor_crossing"

    def test_cutting_plane_loop_retains_corridor_crossings_on_optimal(self) -> None:
        """When physical collisions are clear, corridor crossings are injected during crossing clearance."""
        from romutil.layout.milp.clearance import ClearanceViolation
        from romutil.layout.milp.solver import SolvedClusterExtraction

        node = SolveTreeNode(
            node_id="optimal_cluster",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2}),
        )
        graph = LayoutGraph(
            rooms={
                1: Room(vnum=1, name="R1", description="", exits=()),
                2: Room(vnum=2, name="R2", description="", exits=()),
            },
            edges=(),
        )

        extraction_optimal = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (5, 0, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )

        call_count = 0

        def mock_solve(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return extraction_optimal

        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions") as mock_detect,
            patch("romutil.layout.milp.clearance.ClearanceConstraintBuilder.inject_clearance_cuts") as mock_inject,
        ):
            mock_detect.side_effect = [
                [ClearanceViolation(category="corridor_crossing", item_a=0, item_b=1)],
                [],
                [],
            ]
            mock_inject.return_value = 1

            sol = solve_cluster(node=node, graph=graph)
            assert sol is not None
            assert mock_inject.call_count == 1
            args, _ = mock_inject.call_args
            assert any(v.category == "corridor_crossing" for v in args[0])


class TestTwoPhaseCuttingPlaneBudget:
    """Comprehensive tests for two-phase cutting-plane budgeting and stagnation exit."""

    def test_monotonic_aggregate_budget_accounting(self) -> None:
        """Remaining solver budget decreases monotonically across successive passes."""
        from romutil.layout.milp.clearance import ClearanceViolation
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes
        from romutil.layout.milp.solver import SolvedClusterExtraction

        node = SolveTreeNode(node_id="budget_node", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({1, 2}))
        mock_formulation = MagicMock()
        mock_formulation.clearance_builder.inject_clearance_cuts.return_value = 1

        pass_timeouts: list[int] = []

        def mock_solve(*args, **kwargs):
            opts = kwargs.get("options")
            if opts:
                pass_timeouts.append(opts.timeout_seconds)
            return SolvedClusterExtraction(
                raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 0)},
                raw_child_offsets={},
                solver_status=SolverStatus.OPTIMAL,
            )

        detect_calls = 0

        def mock_detect(*args, **kwargs):
            nonlocal detect_calls
            detect_calls += 1
            if detect_calls < 3:
                return [ClearanceViolation(category="parent_room", item_a=1, item_b=2)]
            return []

        # Initial call sets t_start, then subsequent calls simulate elapsed loop iterations
        fake_time = [100.0, 100.0, 110.0, 120.0, 130.0, 140.0, 150.0]

        with (
            patch("time.monotonic", side_effect=fake_time),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
        ):
            opts = LayoutOptions(timeout_seconds=15, intermediate_pass_timeout=15)
            solve_cluster_with_cutting_planes(
                formulation=mock_formulation,
                node=node,
                options=opts,
                total_cluster_budget=50.0,
            )

            assert len(pass_timeouts) == 4
            # Pass 0: initial pass, budget is 50 - 0 = 50s
            assert pass_timeouts[0] == 50
            # Pass 1: intermediate pass with 10s elapsed, remaining 40s -> min(40, 15) = 15s
            assert pass_timeouts[1] == 15
            # Pass 2: intermediate pass with 20s elapsed, remaining 30s -> min(30, 15) = 15s
            assert pass_timeouts[2] == 15
            # Pass 3: final convergence pass with 30s elapsed, remaining budget 20s
            assert pass_timeouts[3] == 20

    def test_intermediate_early_incumbent_triggers_final_convergence_pass(self) -> None:
        """When intermediate pass uses max_solutions=1, final pass runs without max_solutions and with heuristics."""
        from romutil.layout.milp.clearance import ClearanceViolation
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes
        from romutil.layout.milp.solver import SolvedClusterExtraction

        node = SolveTreeNode(node_id="conv_node", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({1, 2}))
        mock_formulation = MagicMock()
        mock_formulation.clearance_builder.inject_clearance_cuts.return_value = 1

        solve_calls: list[dict[str, Any]] = []

        def mock_solve(*args, **kwargs):
            solve_calls.append(kwargs)
            if kwargs.get("max_solutions") == 1:
                return SolvedClusterExtraction(
                    raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 0)},
                    raw_child_offsets={},
                    solver_status=SolverStatus.FEASIBLE,
                )
            return SolvedClusterExtraction(
                raw_parent_coords={1: (0, 0, 0), 2: (2, 0, 0)},
                raw_child_offsets={},
                solver_status=SolverStatus.OPTIMAL,
            )

        detect_count = 0

        def mock_detect(*args, **kwargs):
            nonlocal detect_count
            detect_count += 1
            if detect_count == 1:
                # Pass 0: collision detected
                return [ClearanceViolation(category="parent_room", item_a=1, item_b=2)]
            # Pass 1 (intermediate) and Pass 2 (final convergence): no collisions
            return []

        opts = LayoutOptions(
            max_solutions=1,
            intermediate_pass_timeout=10,
            ratio_gap=0.08,
            warmstart=True,
        )
        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
        ):
            ext = solve_cluster_with_cutting_planes(
                formulation=mock_formulation,
                node=node,
                options=opts,
                total_cluster_budget=40.0,
            )
            assert ext.solver_status == SolverStatus.OPTIMAL
            assert len(solve_calls) == 3
            # Call 0: initial pass, max_solutions is None, warmstart is False
            assert solve_calls[0].get("max_solutions") is None
            assert solve_calls[0].get("warmstart") is False
            # Call 1: intermediate pass with cuts injected, max_solutions is 1, warmstart is True
            assert solve_calls[1].get("max_solutions") == 1
            assert solve_calls[1].get("solver_options", {}).get("heuristics") == "on"
            assert solve_calls[1].get("solver_options", {}).get("ratioGap") == 0.08
            assert solve_calls[1].get("warmstart") is True
            # Call 2: final convergence pass, max_solutions is None, warmstart is True
            assert solve_calls[2].get("max_solutions") is None
            assert solve_calls[2].get("solver_options", {}).get("heuristics") == "on"
            assert solve_calls[2].get("solver_options", {}).get("ratioGap") == 0.08
            assert solve_calls[2].get("warmstart") is True

    def test_cutting_plane_warmstart_fallback_when_coordinates_unpopulated(self) -> None:
        """When intermediate pass variables have unpopulated (None) values, warmstart falls back to False."""
        from romutil.layout.milp.clearance import ClearanceViolation
        from romutil.layout.milp.cluster import _has_populated_warmstart_coordinates, solve_cluster_with_cutting_planes
        from romutil.layout.milp.solver import SolvedClusterExtraction

        node = SolveTreeNode(node_id="fallback_node", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({1, 2}))
        mock_formulation = MagicMock()
        mock_formulation.clearance_builder.inject_clearance_cuts.return_value = 1

        # Simulate unpopulated variable on model
        unpopulated_var = MagicMock()
        unpopulated_var.values.return_value = [MagicMock(value=None)]
        mock_formulation.model.x = unpopulated_var

        assert _has_populated_warmstart_coordinates(mock_formulation) is False

        solve_calls: list[dict[str, Any]] = []

        def mock_solve(*args, **kwargs):
            solve_calls.append(kwargs)
            return SolvedClusterExtraction(
                raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 0)},
                raw_child_offsets={},
                solver_status=SolverStatus.OPTIMAL,
            )

        detect_count = 0

        def mock_detect(*args, **kwargs):
            nonlocal detect_count
            detect_count += 1
            if detect_count == 1:
                return [ClearanceViolation(category="parent_room", item_a=1, item_b=2)]
            return []

        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
        ):
            solve_cluster_with_cutting_planes(
                formulation=mock_formulation,
                node=node,
                options=LayoutOptions(warmstart=True),
            )
            assert len(solve_calls) == 3
            # Pass 0: initial pass, warmstart is False
            assert solve_calls[0].get("warmstart") is False
            # Pass 1: cuts injected, but variables unpopulated -> warmstart falls back to False
            assert solve_calls[1].get("warmstart") is False
            # Pass 2: final convergence pass, variables unpopulated -> warmstart falls back to False
            assert solve_calls[2].get("warmstart") is False

    def test_cutting_plane_intermediate_timeout_capped_sensibly(self) -> None:
        """Default intermediate timeout scales with base_timeout but is capped at 60 seconds."""
        from romutil.layout.milp.clearance import ClearanceViolation
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes
        from romutil.layout.milp.solver import SolvedClusterExtraction

        node = SolveTreeNode(node_id="timeout_node", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({1, 2}))
        mock_formulation = MagicMock()
        mock_formulation.clearance_builder.inject_clearance_cuts.return_value = 1

        pass_timeouts: list[int] = []

        def mock_solve(*args, **kwargs):
            opts = kwargs.get("options")
            if opts:
                pass_timeouts.append(opts.timeout_seconds)
            return SolvedClusterExtraction(
                raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 0)},
                raw_child_offsets={},
                solver_status=SolverStatus.OPTIMAL,
            )

        detect_count = 0

        def mock_detect(*args, **kwargs):
            nonlocal detect_count
            detect_count += 1
            if detect_count == 1:
                return [ClearanceViolation(category="parent_room", item_a=1, item_b=2)]
            return []

        # With a large base timeout of 120s and default intermediate_pass_timeout (15s):
        # max(15.0, min(60.0, 120 * 0.67)) = 60s
        opts = LayoutOptions(timeout_seconds=120)
        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
        ):
            solve_cluster_with_cutting_planes(
                formulation=mock_formulation,
                node=node,
                options=opts,
                total_cluster_budget=200.0,
            )
            assert len(pass_timeouts) == 3
            assert pass_timeouts[0] == 200
            assert pass_timeouts[1] == 60
            assert pass_timeouts[2] == 200

    def test_has_populated_warmstart_coordinates_branches(self) -> None:
        """Verify _has_populated_warmstart_coordinates across edge cases and branches."""
        from romutil.layout.milp.cluster import _has_populated_warmstart_coordinates

        # Branch 1: formulation with no model or None model
        assert _has_populated_warmstart_coordinates(MagicMock(model=None)) is False

        # Branch 2: formulation with model lacking certain var names
        mock_form_missing = MagicMock()
        del mock_form_missing.model.cx
        assert _has_populated_warmstart_coordinates(mock_form_missing) is True

        # Branch 3: var_component without callable values()
        mock_form_non_callable = MagicMock()
        mock_form_non_callable.model.x = "non_callable_var"
        assert _has_populated_warmstart_coordinates(mock_form_non_callable) is True

        # Branch 4: iteration raising TypeError/AttributeError
        mock_form_exc = MagicMock()
        mock_var = MagicMock()
        mock_var.values.side_effect = TypeError("Uniterable")
        mock_form_exc.model.x = mock_var
        assert _has_populated_warmstart_coordinates(mock_form_exc) is True

    def test_cutting_plane_warmstart_defaults_to_false_when_options_default(self) -> None:
        """When options.warmstart is False (the default), warmstart remains False on all passes."""
        from romutil.layout.milp.clearance import ClearanceViolation
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes
        from romutil.layout.milp.solver import SolvedClusterExtraction

        node = SolveTreeNode(node_id="no_warmstart_node", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({1, 2}))
        mock_formulation = MagicMock()
        mock_formulation.clearance_builder.inject_clearance_cuts.return_value = 1

        populated_var = MagicMock()
        populated_var.values.return_value = [MagicMock(value=1.0)]
        mock_formulation.model.x = populated_var
        mock_formulation.model.y = populated_var
        mock_formulation.model.z = populated_var
        mock_formulation.model.cx = populated_var
        mock_formulation.model.cy = populated_var
        mock_formulation.model.cz = populated_var
        mock_formulation.model.L = populated_var

        solve_calls: list[dict[str, Any]] = []

        def mock_solve(*args, **kwargs):
            solve_calls.append(kwargs)
            return SolvedClusterExtraction(
                raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 0)},
                raw_child_offsets={},
                solver_status=SolverStatus.OPTIMAL,
            )

        detect_count = 0

        def mock_detect(*args, **kwargs):
            nonlocal detect_count
            detect_count += 1
            if detect_count == 1:
                return [ClearanceViolation(category="parent_room", item_a=1, item_b=2)]
            return []

        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
        ):
            solve_cluster_with_cutting_planes(
                formulation=mock_formulation,
                node=node,
                options=LayoutOptions(),
                total_cluster_budget=50.0,
            )
            assert len(solve_calls) == 3
            assert solve_calls[0].get("warmstart") is False
            assert solve_calls[1].get("warmstart") is False
            assert solve_calls[2].get("warmstart") is False

    def test_crossing_clearance_respects_max_cuts_per_pass(self) -> None:
        """Corridor crossing clearance uses options.max_cuts_per_pass rather than a hardcoded clamp."""
        from romutil.layout.milp.clearance import ClearanceViolation
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes
        from romutil.layout.milp.solver import SolvedClusterExtraction

        node = SolveTreeNode(node_id="crossing_node", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({1, 2}))
        mock_formulation = MagicMock()
        mock_formulation.clearance_builder.inject_clearance_cuts.return_value = 1

        solve_count = 0

        def mock_solve(*args, **kwargs):
            nonlocal solve_count
            solve_count += 1
            return SolvedClusterExtraction(
                raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 0)},
                raw_child_offsets={},
                solver_status=SolverStatus.OPTIMAL,
            )

        detect_count = 0

        def mock_detect(*args, **kwargs):
            nonlocal detect_count
            detect_count += 1
            if detect_count == 1:
                # Pass 0: corridor crossing detected
                return [ClearanceViolation(category="corridor_crossing", item_a=(1, 2), item_b=(3, 4))]
            return []

        opts = LayoutOptions(max_cuts_per_pass=15, timeout_seconds=30)
        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
        ):
            solve_cluster_with_cutting_planes(
                formulation=mock_formulation,
                node=node,
                options=opts,
                total_cluster_budget=50.0,
            )

            mock_formulation.clearance_builder.inject_clearance_cuts.assert_called_once()
            _, kwargs = mock_formulation.clearance_builder.inject_clearance_cuts.call_args
            assert kwargs.get("max_cuts_per_pass") == 15

    def test_intermediate_pass_ratio_gap_respects_options_directly(self) -> None:
        """Intermediate pass ratioGap directly reflects options.ratio_gap without 0.12 override."""
        from romutil.layout.milp.clearance import ClearanceViolation
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes
        from romutil.layout.milp.solver import SolvedClusterExtraction

        node = SolveTreeNode(node_id="rgap_node", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({1, 2}))
        mock_formulation = MagicMock()
        mock_formulation.clearance_builder.inject_clearance_cuts.return_value = 1

        solve_calls: list[dict[str, Any]] = []

        def mock_solve(*args, **kwargs):
            solve_calls.append(kwargs)
            return SolvedClusterExtraction(
                raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 0)},
                raw_child_offsets={},
                solver_status=SolverStatus.OPTIMAL,
            )

        detect_count = 0

        def mock_detect(*args, **kwargs):
            nonlocal detect_count
            detect_count += 1
            if detect_count == 1:
                return [ClearanceViolation(category="parent_room", item_a=1, item_b=2)]
            return []

        # When ratio_gap is default 0.05, intermediate pass uses 0.05 (not 0.12)
        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
        ):
            solve_cluster_with_cutting_planes(
                formulation=mock_formulation,
                node=node,
                options=LayoutOptions(ratio_gap=0.05),
                total_cluster_budget=50.0,
            )
            assert len(solve_calls) == 3
            assert solve_calls[1].get("solver_options", {}).get("ratioGap") == 0.05


    def test_cutting_plane_loop_unresolvable_collisions_raises_error(self) -> None:
        """When clearance builder cannot inject any more cuts, LayoutSolverError is raised."""
        from romutil.layout.milp.clearance import ClearanceViolation
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes
        from romutil.layout.milp.solver import SolvedClusterExtraction

        node = SolveTreeNode(node_id="err_node", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({1, 2}))
        mock_formulation = MagicMock()
        mock_formulation.clearance_builder.inject_clearance_cuts.return_value = 0

        extraction = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (0, 0, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )

        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", return_value=extraction),
            patch(
                "romutil.layout.milp.cluster.detect_cluster_collisions",
                return_value=[ClearanceViolation(category="parent_room", item_a=1, item_b=2)],
            ),
        ):
            with pytest.raises(LayoutSolverError, match="encountered unresolvable geometric collisions"):
                solve_cluster_with_cutting_planes(formulation=mock_formulation, node=node)

    def test_cutting_plane_loop_exhausted_iterations_raises_error(self) -> None:
        """When maximum iterations are exhausted with unresolved hard collisions, LayoutSolverError is raised."""
        from romutil.layout.milp.clearance import ClearanceViolation
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes
        from romutil.layout.milp.solver import SolvedClusterExtraction

        node = SolveTreeNode(node_id="iter_node", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({1, 2}))
        mock_formulation = MagicMock()
        mock_formulation.clearance_builder.inject_clearance_cuts.return_value = 1

        extraction = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (0, 0, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )

        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", return_value=extraction),
            patch(
                "romutil.layout.milp.cluster.detect_cluster_collisions",
                return_value=[ClearanceViolation(category="parent_room", item_a=1, item_b=2)],
            ),
        ):
            with pytest.raises(LayoutSolverError, match="failed to resolve all geometric collisions within 3 iterations"):
                solve_cluster_with_cutting_planes(formulation=mock_formulation, node=node, max_iterations=3)

    def test_cutting_plane_final_pass_collisions_injects_cuts_or_catches_error(self) -> None:
        """Final convergence pass injects cuts if collisions remain or gracefully catches solve errors."""
        from romutil.layout.milp.clearance import ClearanceViolation
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes
        from romutil.layout.milp.solver import SolvedClusterExtraction

        node = SolveTreeNode(node_id="conv_node", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({1, 2}))
        mock_formulation = MagicMock()
        mock_formulation.clearance_builder.inject_clearance_cuts.return_value = 1

        call_idx = 0

        def mock_solve(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal call_idx
            call_idx += 1
            if call_idx == 1:
                return SolvedClusterExtraction({1: (0, 0, 0)}, {}, solver_status=SolverStatus.OPTIMAL)
            if call_idx == 2:
                # Intermediate pass - FEASIBLE
                return SolvedClusterExtraction({1: (0, 0, 0)}, {}, solver_status=SolverStatus.FEASIBLE)
            if call_idx == 3:
                # Final pass with collision -> injects cuts
                return SolvedClusterExtraction({1: (0, 0, 0)}, {}, solver_status=SolverStatus.OPTIMAL)
            if call_idx == 4:
                # Next intermediate pass
                return SolvedClusterExtraction({1: (0, 0, 0)}, {}, solver_status=SolverStatus.FEASIBLE)
            # Final pass raises LayoutSolverError, caught gracefully
            raise LayoutSolverError("Solver failure")

        detect_idx = 0

        def mock_detect(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal detect_idx
            detect_idx += 1
            if detect_idx == 1:
                # Pass 0 collision
                return [ClearanceViolation(category="parent_room", item_a=1, item_b=2)]
            if detect_idx == 2:
                # Intermediate pass 1: no hard collisions -> triggers final convergence solve
                return []
            if detect_idx == 3:
                # Final pass: collision detected -> cuts injected!
                return [ClearanceViolation(category="parent_room", item_a=1, item_b=2)]
            if detect_idx == 4:
                # Intermediate pass 2: no collisions -> triggers final convergence solve (which raises)
                return []
            return []

        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
        ):
            ext = solve_cluster_with_cutting_planes(
                formulation=mock_formulation,
                node=node,
                options=LayoutOptions(max_solutions=1),
            )
            assert ext.solver_status == SolverStatus.FEASIBLE

    def test_solve_cluster_milp_renders_debug_svg(self, tmp_path: Path) -> None:
        """When debug_solve_dir is set, render_cluster_solve_svg is invoked."""
        from romutil.layout.milp.cluster import solve_cluster
        from romutil.layout.milp.solver import SolvedClusterExtraction

        node = SolveTreeNode(node_id="root", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({1, 2}))
        mock_inv = MagicMock()
        mock_inv.children = {}
        mock_form = MagicMock()

        extraction = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )

        with (
            patch("romutil.layout.milp.cluster.inventory_cluster", return_value=mock_inv),
            patch("romutil.layout.milp.cluster.formulate_cluster_model", return_value=mock_form),
            patch("romutil.layout.milp.cluster.solve_cluster_with_cutting_planes", return_value=extraction),
            patch("romutil.layout.milp.cluster.normalize_cluster_solution", return_value=MagicMock()),
            patch("romutil.layout.milp.debug.render_cluster_solve_svg") as mock_render,
        ):
            solve_cluster(
                node=node,
                debug_solve_dir=tmp_path,
            )
            mock_render.assert_called_once()

    def test_solve_cluster_world_root_dispatches_to_pack_world_root_components(self) -> None:
        """solve_cluster routes WORLD_ROOT container nodes directly to sequential component packing."""
        ch = SolveTreeNode(node_id="comp_0", node_type=TreeNodeType.BLOCK, rooms=frozenset({1}))
        node = SolveTreeNode(
            node_id="world_root",
            node_type=TreeNodeType.WORLD_ROOT,
            rooms=frozenset(),
            children=(ch,),
        )
        sol = NodeSolution(node_id="comp_0", local_coordinates={1: Coord3D(0, 0, 0)})
        result = solve_cluster(node=node, child_solutions={"comp_0": sol})
        assert result.node_id == "world_root"
        assert result.metadata["child_offsets"]["comp_0"] == Coord3D(0, 0, 0)
        assert result.metadata["status"] == SolverStatus.OPTIMAL


class TestClusterClearanceStateMachine:
    """Comprehensive tests for the ClusterSolvePhase cutting-plane state machine."""

    def test_state_machine_self_healing_fallback(self) -> None:
        """Verify self-healing fallback: crossing clearance falls back to physical clearance when cuts cause room overlap."""
        from romutil.layout.milp.clearance import ClearanceViolation
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes
        from romutil.layout.milp.solver import SolvedClusterExtraction

        node = SolveTreeNode(node_id="fallback_test", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({1, 2, 3}))
        mock_formulation = MagicMock()
        mock_formulation.clearance_builder.inject_clearance_cuts.return_value = 1

        extraction = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 0), 3: (2, 0, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )

        detect_calls = 0

        def mock_detect(*args, **kwargs):
            nonlocal detect_calls
            detect_calls += 1
            if detect_calls == 1:
                return [ClearanceViolation(category="corridor_crossing", item_a=1, item_b=2)]
            if detect_calls == 2:
                return [ClearanceViolation(category="parent_room", item_a=1, item_b=3)]
            return []

        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", return_value=extraction),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
        ):
            ext = solve_cluster_with_cutting_planes(
                formulation=mock_formulation,
                node=node,
                options=LayoutOptions(),
            )
            assert ext.solver_status == SolverStatus.OPTIMAL
            assert mock_formulation.clearance_builder.inject_clearance_cuts.call_count == 2
            call1 = mock_formulation.clearance_builder.inject_clearance_cuts.call_args_list[0][0][0]
            assert call1[0].category == "corridor_crossing"
            call2 = mock_formulation.clearance_builder.inject_clearance_cuts.call_args_list[1][0][0]
            assert call2[0].category == "parent_room"

    def test_state_machine_convergence_physical_fallback(self) -> None:
        """When physical violations reappear during convergence pass, falls back to PHYSICAL_CLEARANCE."""
        from romutil.layout.milp.clearance import ClearanceViolation
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes
        from romutil.layout.milp.solver import SolvedClusterExtraction

        node = SolveTreeNode(node_id="conv_fallback_test", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({1, 2}))
        mock_formulation = MagicMock()
        mock_formulation.clearance_builder.inject_clearance_cuts.return_value = 1

        extraction = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )

        detect_calls = 0

        def mock_detect(*args, **kwargs):
            nonlocal detect_calls
            detect_calls += 1
            if detect_calls == 1:
                return [ClearanceViolation(category="parent_room", item_a=1, item_b=2)]
            if detect_calls == 2:
                return []
            if detect_calls == 3:
                return [ClearanceViolation(category="parent_room", item_a=1, item_b=2)]
            return []

        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", return_value=extraction),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
        ):
            ext = solve_cluster_with_cutting_planes(
                formulation=mock_formulation,
                node=node,
                options=LayoutOptions(),
            )
            assert ext.solver_status == SolverStatus.OPTIMAL
            assert mock_formulation.clearance_builder.inject_clearance_cuts.call_count == 2

    def test_state_machine_convergence_crossing_fallback(self) -> None:
        """When corridor crossing violations reappear during convergence pass, falls back to CROSSING_CLEARANCE."""
        from romutil.layout.milp.clearance import ClearanceViolation
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes
        from romutil.layout.milp.solver import SolvedClusterExtraction

        node = SolveTreeNode(node_id="conv_cross_test", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({1, 2}))
        mock_formulation = MagicMock()
        mock_formulation.clearance_builder.inject_clearance_cuts.return_value = 1

        extraction = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )

        detect_calls = 0

        def mock_detect(*args, **kwargs):
            nonlocal detect_calls
            detect_calls += 1
            if detect_calls == 1:
                return [ClearanceViolation(category="parent_room", item_a=1, item_b=2)]
            if detect_calls == 2:
                return []
            if detect_calls == 3:
                return [ClearanceViolation(category="corridor_crossing", item_a=0, item_b=1)]
            return []

        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", return_value=extraction),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
        ):
            ext = solve_cluster_with_cutting_planes(
                formulation=mock_formulation,
                node=node,
                options=LayoutOptions(),
            )
            assert ext.solver_status == SolverStatus.OPTIMAL
            assert mock_formulation.clearance_builder.inject_clearance_cuts.call_count == 2
            second_cut = mock_formulation.clearance_builder.inject_clearance_cuts.call_args_list[1][0][0]
            assert second_cut[0].category == "corridor_crossing"

    def test_state_machine_budget_expired_raises_error(self) -> None:
        """When solver budget expires with unresolved violations, LayoutSolverError is raised."""
        from romutil.layout.milp.clearance import ClearanceViolation
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes
        from romutil.layout.milp.solver import SolvedClusterExtraction

        node = SolveTreeNode(node_id="budget_expire_node", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({1, 2}))
        mock_formulation = MagicMock()
        mock_formulation.clearance_builder.inject_clearance_cuts.return_value = 1

        extraction = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )

        fake_time = [100.0, 100.0, 125.0]

        with (
            patch("time.monotonic", side_effect=fake_time),
            patch("romutil.layout.milp.cluster.solve_and_extract", return_value=extraction),
            patch(
                "romutil.layout.milp.cluster.detect_cluster_collisions",
                return_value=[ClearanceViolation(category="parent_room", item_a=1, item_b=2)],
            ),
        ):
            with pytest.raises(LayoutSolverError, match="expired with unresolved collisions"):
                solve_cluster_with_cutting_planes(
                    formulation=mock_formulation,
                    node=node,
                    total_cluster_budget=20.0,
                )

    def test_large_cluster_defaults_to_fast_intermediate_pass_and_respects_override(self) -> None:
        """Clusters with >20 entities default to 8s/0.20 intermediate passes while preserving 0.05 convergence."""
        from romutil.layout.milp.clearance import ClearanceViolation
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes
        from romutil.layout.milp.solver import SolvedClusterExtraction

        large_node = SolveTreeNode(
            node_id="large_cluster",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset(range(1, 26)),
        )
        mock_formulation = MagicMock()
        mock_formulation.clearance_builder.inject_clearance_cuts.return_value = 1

        solve_calls: list[dict[str, Any]] = []

        def mock_solve(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            solve_calls.append(kwargs)
            return SolvedClusterExtraction(
                raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 0)},
                raw_child_offsets={},
                solver_status=SolverStatus.OPTIMAL,
            )

        detect_count = 0

        def mock_detect(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal detect_count
            detect_count += 1
            if detect_count == 1:
                return [ClearanceViolation(category="parent_room", item_a=1, item_b=2)]
            return []

        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
        ):
            solve_cluster_with_cutting_planes(
                formulation=mock_formulation,
                node=large_node,
                options=LayoutOptions(timeout_seconds=120),
                total_cluster_budget=200.0,
            )
            assert len(solve_calls) == 3
            assert solve_calls[0]["options"].timeout_seconds == 200
            assert solve_calls[0]["solver_options"]["ratioGap"] == 0.05
            assert solve_calls[1]["options"].timeout_seconds == 8
            assert solve_calls[1]["solver_options"]["ratioGap"] == 0.20
            assert solve_calls[2]["solver_options"]["ratioGap"] == 0.05

        solve_calls.clear()
        detect_count = 0
        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
        ):
            solve_cluster_with_cutting_planes(
                formulation=mock_formulation,
                node=large_node,
                options=LayoutOptions(
                    timeout_seconds=120,
                    intermediate_pass_timeout=10,
                    intermediate_ratio_gap=0.12,
                ),
                total_cluster_budget=200.0,
            )
            assert solve_calls[1]["options"].timeout_seconds == 10
            assert solve_calls[1]["solver_options"]["ratioGap"] == 0.12

    def test_intermediate_pass_timeout_escalation_and_budget_exhaustion(self) -> None:
        """Intermediate pass failure escalates timeout toward budget and re-raises once exhausted."""
        from romutil.layout.milp.clearance import ClearanceViolation
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes
        from romutil.layout.milp.solver import SolvedClusterExtraction

        large_node = SolveTreeNode(
            node_id="esc_cluster",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset(range(1, 26)),
        )
        mock_formulation = MagicMock()
        mock_formulation.clearance_builder.inject_clearance_cuts.return_value = 1

        recorded_timeouts: list[int] = []
        call_idx = 0

        def mock_solve_escalate(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal call_idx
            call_idx += 1
            recorded_timeouts.append(kwargs["options"].timeout_seconds)
            if call_idx == 2:
                # Pass 1 initial 8s attempt fails -> triggers escalation to 30s on retry (call 3)
                raise LayoutSolverError("No solution within 8s")
            return SolvedClusterExtraction(
                raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 0)},
                raw_child_offsets={},
                solver_status=SolverStatus.OPTIMAL,
            )

        detect_count = 0

        def mock_detect(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal detect_count
            detect_count += 1
            if detect_count == 1:
                return [ClearanceViolation(category="parent_room", item_a=1, item_b=2)]
            return []

        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_escalate),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
        ):
            ext = solve_cluster_with_cutting_planes(
                formulation=mock_formulation,
                node=large_node,
                options=LayoutOptions(timeout_seconds=120),
                total_cluster_budget=100.0,
            )
            assert ext.solver_status == SolverStatus.OPTIMAL
            assert recorded_timeouts == [100, 8, 30, 100]

        # When remaining budget is exhausted (rem <= 2.0), LayoutSolverError is re-raised
        call_idx_exhaust = 0

        def mock_solve_exhaust(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal call_idx_exhaust
            call_idx_exhaust += 1
            if call_idx_exhaust == 1:
                return SolvedClusterExtraction({1: (0, 0, 0)}, {}, SolverStatus.OPTIMAL)
            raise LayoutSolverError("Timeout with no solution")

        fake_time = [100.0, 100.0, 101.0, 118.5]
        with (
            patch("time.monotonic", side_effect=fake_time),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_exhaust),
            patch(
                "romutil.layout.milp.cluster.detect_cluster_collisions",
                return_value=[ClearanceViolation(category="parent_room", item_a=1, item_b=2)],
            ),
        ):
            with pytest.raises(LayoutSolverError, match="Timeout with no solution"):
                solve_cluster_with_cutting_planes(
                    formulation=mock_formulation,
                    node=large_node,
                    total_cluster_budget=20.0,
                )

    def test_convergence_preserves_best_clean_extraction_near_budget_end(self) -> None:
        """Clean incumbent is preserved if convergence reintroduces collisions or crossings with low budget."""
        from romutil.layout.milp.clearance import ClearanceViolation
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes
        from romutil.layout.milp.solver import SolvedClusterExtraction

        node = SolveTreeNode(node_id="clean_node", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({1, 2}))
        mock_formulation = MagicMock()
        mock_formulation.clearance_builder.inject_clearance_cuts.return_value = 1

        clean_ext = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (10, 0, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )
        dirty_conv_ext = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (0, 0, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.TIMEOUT,
        )

        # Case 1: CONVERGENCE reintroduces physical collision when remaining_budget < 1.0
        detect_idx = 0

        def mock_detect_phys(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal detect_idx
            detect_idx += 1
            if detect_idx == 1:
                return [ClearanceViolation(category="parent_room", item_a=1, item_b=2)]
            if detect_idx == 2:
                return []
            return [ClearanceViolation(category="parent_room", item_a=1, item_b=2)]

        solve_idx = 0

        def mock_solve_phys(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal solve_idx
            solve_idx += 1
            return dirty_conv_ext if solve_idx == 3 else clean_ext

        # t_start=0, iter0=1, iter1=2, pre-conv=5, post-conv=9.5 (rem=0.5 < 1.0)
        with (
            patch("time.monotonic", side_effect=[0.0, 1.0, 2.0, 5.0, 9.5]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_phys),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect_phys),
        ):
            ext = solve_cluster_with_cutting_planes(
                formulation=mock_formulation,
                node=node,
                total_cluster_budget=10.0,
            )
            assert ext is clean_ext

        # Case 2: CONVERGENCE reintroduces corridor_crossing when remaining_budget < 15.0
        detect_idx = 0

        def mock_detect_cross(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal detect_idx
            detect_idx += 1
            if detect_idx == 1:
                return [ClearanceViolation(category="parent_room", item_a=1, item_b=2)]
            if detect_idx == 2:
                return []
            return [ClearanceViolation(category="corridor_crossing", item_a=0, item_b=1)]

        solve_idx = 0

        def mock_solve_cross(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal solve_idx
            solve_idx += 1
            return dirty_conv_ext if solve_idx == 3 else clean_ext

        with (
            patch("time.monotonic", side_effect=[0.0, 1.0, 2.0, 10.0, 16.0]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_cross),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect_cross),
        ):
            ext2 = solve_cluster_with_cutting_planes(
                formulation=mock_formulation,
                node=node,
                total_cluster_budget=25.0,
            )
            assert ext2 is clean_ext

    def test_phase2_resolves_compacted_crossing_under_low_budget(self) -> None:
        """Compacted corridor crossings (min_length > 1) continue Phase 2 separation even below 15s remaining."""
        from typing import Any

        from romutil.layout.milp.clearance import ClearanceViolation
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes
        from romutil.layout.milp.solver import SolvedClusterExtraction
        from romutil.types import SolverStatus

        node = SolveTreeNode(
            node_id="compacted_cross_node",
            node_type=TreeNodeType.BLOCK,
            rooms=frozenset({1, 2, 3, 4}),
        )
        ae_compacted = ActiveEdge(
            edge_id="int_1_2",
            src=1,
            dst=2,
            direction=(1, 0, 0),
            min_length=2,
            associated_rooms=frozenset({1, 2}),
            associated_children=frozenset(),
        )
        ae_unit_x = ActiveEdge(
            edge_id="int_1_2_unit",
            src=1,
            dst=2,
            direction=(1, 0, 0),
            min_length=1,
            associated_rooms=frozenset({1, 2}),
            associated_children=frozenset(),
        )
        ae_unit_y = ActiveEdge(
            edge_id="int_3_4",
            src=3,
            dst=4,
            direction=(0, 1, 0),
            min_length=1,
            associated_rooms=frozenset({3, 4}),
            associated_children=frozenset(),
        )

        clean_ext = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (2, 0, 0), 3: (4, 0, 0), 4: (4, 1, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )
        crossing_ext = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 1, 0), 2: (2, 1, 0), 3: (1, 0, 0), 4: (1, 2, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.TIMEOUT,
        )

        # Case 1: Compacted corridor crossing (min_length=2) continues at remaining=5.0 (< 15.0)
        form_comp = MagicMock()
        form_comp.inventory.active_edges = (ae_compacted, ae_unit_y)
        form_comp.clearance_builder.inject_clearance_cuts.return_value = 1
        det_idx = 0

        def mock_detect_comp(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal det_idx
            det_idx += 1
            if det_idx == 1:
                return [ClearanceViolation(category="corridor_crossing", item_a=0, item_b=1)]
            return []

        solve_idx = 0

        def mock_solve_comp(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal solve_idx
            solve_idx += 1
            return crossing_ext if solve_idx == 1 else clean_ext

        with (
            patch("time.monotonic", side_effect=[0.0, 5.0, 5.1, 6.0, 9.5]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_comp),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect_comp),
        ):
            ext = solve_cluster_with_cutting_planes(
                formulation=form_comp,
                node=node,
                total_cluster_budget=10.0,
            )
            assert ext is clean_ext
            assert solve_idx == 3

        # Case 2: Non-compacted unit crossing (min_length=1) skips Phase 2 continuation at remaining=0.5 (< 15.0)
        form_unit = MagicMock()
        form_unit.inventory.active_edges = (ae_unit_x, ae_unit_y)
        form_unit.clearance_builder.inject_clearance_cuts.return_value = 1
        solve_unit_idx = 0

        def mock_solve_unit(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal solve_unit_idx
            solve_unit_idx += 1
            return crossing_ext

        with (
            patch("time.monotonic", side_effect=[0.0, 9.5, 9.6]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_unit),
            patch(
                "romutil.layout.milp.cluster.detect_cluster_collisions",
                return_value=[ClearanceViolation(category="corridor_crossing", item_a=0, item_b=1)],
            ),
        ):
            ext_u = solve_cluster_with_cutting_planes(
                formulation=form_unit,
                node=node,
                total_cluster_budget=10.0,
            )
            assert ext_u is crossing_ext
            assert solve_unit_idx == 1

    def test_zero_shear_first_locks_and_unlocks_cleanly(self) -> None:
        """Locks transverse slack to zero while solving on-axis feasible clusters, unfixing on exit."""
        import romutil.layout.milp.cluster as cluster_mod
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes

        # Parent has 1 -North-> 2; split-pair child c1 connects 1 -East-> 10 -North-> 11 -West-> 2 (on-axis feasible).
        graph = _make_graph(
            [1, 2, 10, 11],
            [
                (1, 2, Direction.north, 1),
                (1, 10, Direction.east, 1),
                (10, 11, Direction.north, 1),
                (11, 2, Direction.west, 1),
            ],
        )
        c1 = SolveTreeNode(
            node_id="c1",
            node_type=TreeNodeType.SERIES_LOOP,
            rooms=frozenset({10, 11}),
            metadata={"cut_type": CutType.SPLIT_PAIR, "poles": (1, 2), "cut_contract": SplitPairCut(poles=(1, 2))},
        )
        parent = SolveTreeNode(
            node_id="p_zero_shear",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2}),
            children=(c1,),
        )
        c1_sol = NodeSolution(
            node_id="c1",
            local_coordinates={10: Coord3D(1, 0, 0), 11: Coord3D(1, 1, 0)},
            port_coordinates={1: Coord3D(0, 0, 0), 2: Coord3D(0, 1, 0)},
        )
        inv = inventory_cluster(node=parent, child_solutions={"c1": c1_sol}, graph=graph)
        formulation = formulate_cluster_model(inventory=inv)
        assert formulation.has_transverse_slack()

        observed_fixed_states: list[bool] = []
        orig_solve = cluster_mod.solve_and_extract

        def spy_solve(*args: Any, **kwargs: Any) -> Any:
            observed_fixed_states.append(
                all(v.fixed for v in formulation.model.s_transverse_p.values())
                and all(v.fixed for v in formulation.model.s_transverse_m.values())
            )
            return orig_solve(*args, **kwargs)

        with patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=spy_solve):
            ext = solve_cluster_with_cutting_planes(
                formulation=formulation,
                node=parent,
                total_cluster_budget=15.0,
            )

        assert observed_fixed_states and all(observed_fixed_states)
        assert ext.solver_status == SolverStatus.OPTIMAL
        assert not any(v.fixed for v in formulation.model.s_transverse_p.values())
        assert not any(v.fixed for v in formulation.model.s_transverse_m.values())
        assert all(
            v.value == 0
            for v in (*formulation.model.s_transverse_p.values(), *formulation.model.s_transverse_m.values())
        )

    def test_zero_shear_first_unlocks_on_infeasible_split_pair_geometry(self) -> None:
        """Unlocks transverse slack when zero-shear alignment is geometrically infeasible."""
        import romutil.layout.milp.cluster as cluster_mod
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes

        # Parent has 1 -East-> 2 (forcing y2 == y1).
        # Child c1 connects 1 -East-> 10, 10 -North-> 20, 20 -East-> 2 (forcing y20 == y10 + 1).
        # With transverse slack locked to 0, y1 == y10 and y2 == y20 contradicts y2 == y1.
        graph = _make_graph(
            [1, 2, 10, 20],
            [
                (1, 2, Direction.east, 1),
                (1, 10, Direction.east, 1),
                (10, 20, Direction.north, 1),
                (20, 2, Direction.east, 1),
            ],
        )
        c1 = SolveTreeNode(
            node_id="c1",
            node_type=TreeNodeType.SERIES_LOOP,
            rooms=frozenset({10, 20}),
            metadata={"cut_type": CutType.SPLIT_PAIR, "poles": (1, 2), "cut_contract": SplitPairCut(poles=(1, 2))},
        )
        parent = SolveTreeNode(
            node_id="p_shear_req",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2}),
            children=(c1,),
        )
        c1_sol = NodeSolution(
            node_id="c1",
            local_coordinates={10: Coord3D(1, 0, 0), 20: Coord3D(1, 1, 0)},
            port_coordinates={1: Coord3D(0, 0, 0), 2: Coord3D(2, 1, 0)},
        )
        inv = inventory_cluster(node=parent, child_solutions={"c1": c1_sol}, graph=graph)
        formulation = formulate_cluster_model(inventory=inv)
        assert formulation.has_transverse_slack()

        lock_states: list[bool] = []
        orig_solve = cluster_mod.solve_and_extract

        def spy_solve(*args: Any, **kwargs: Any) -> Any:
            lock_states.append(all(v.fixed for v in formulation.model.s_transverse_p.values()))
            return orig_solve(*args, **kwargs)

        with patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=spy_solve):
            ext = solve_cluster_with_cutting_planes(
                formulation=formulation,
                node=parent,
                total_cluster_budget=15.0,
            )

        assert lock_states[0] is True
        assert lock_states[1] is False
        assert ext.solver_status == SolverStatus.OPTIMAL

    def test_zero_shear_first_unlocks_when_iteration_gt_0_becomes_infeasible(self) -> None:
        """Unlocks transverse slack if a cutting-plane pass (iteration > 0) hits LayoutInfeasibleError."""
        import romutil.layout.milp.cluster as cluster_mod
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes

        graph = _make_graph(
            [1, 2, 10, 11],
            [
                (1, 2, Direction.north, 1),
                (1, 10, Direction.east, 1),
                (10, 11, Direction.north, 1),
                (11, 2, Direction.west, 1),
            ],
        )
        c1 = SolveTreeNode(
            node_id="c1",
            node_type=TreeNodeType.SERIES_LOOP,
            rooms=frozenset({10, 11}),
            metadata={"cut_type": CutType.SPLIT_PAIR, "poles": (1, 2), "cut_contract": SplitPairCut(poles=(1, 2))},
        )
        parent = SolveTreeNode(
            node_id="p_iter1_inf",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2}),
            children=(c1,),
        )
        c1_sol = NodeSolution(
            node_id="c1",
            local_coordinates={10: Coord3D(1, 0, 0), 11: Coord3D(1, 1, 0)},
            port_coordinates={1: Coord3D(0, 0, 0), 2: Coord3D(0, 1, 0)},
        )
        inv = inventory_cluster(node=parent, child_solutions={"c1": c1_sol}, graph=graph)
        formulation = formulate_cluster_model(inventory=inv)

        dummy_ext = cluster_mod.SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (0, 1, 0)},
            raw_child_offsets={"c1": (0, 0, 0)},
            solver_status=SolverStatus.OPTIMAL,
        )
        call_states: list[bool] = []
        orig_solve = cluster_mod.solve_and_extract

        def mock_solve(*args: Any, **kwargs: Any) -> Any:
            call_states.append(all(v.fixed for v in formulation.model.s_transverse_p.values()))
            if len(call_states) == 1:
                return dummy_ext
            if len(call_states) == 2:
                raise LayoutInfeasibleError("Locked after cut injection")
            return orig_solve(*args, **kwargs)

        det_calls = 0

        def mock_detect(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal det_calls
            det_calls += 1
            if det_calls == 1:
                return [ClearanceViolation(category="room_child", item_a=1, item_b=("c1", 0))]
            return []

        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
        ):
            ext = solve_cluster_with_cutting_planes(
                formulation=formulation,
                node=parent,
                total_cluster_budget=15.0,
            )

        assert call_states[:3] == [True, True, False]
        assert ext.solver_status == SolverStatus.OPTIMAL

    def test_phase2_resolves_compacted_crossings_before_unit_crossings(self) -> None:
        """When compacted and unit crossings coexist, Phase 2 injects only compacted crossings first."""
        from romutil.layout.milp.cluster import SolvedClusterExtraction, solve_cluster_with_cutting_planes

        node = SolveTreeNode(node_id="p_prio", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({1, 2, 3, 4, 5, 6}))
        ae_comp = ActiveEdge("c_1_2", 1, 2, (1, 0, 0), min_length=2, associated_rooms=frozenset({1, 2}), associated_children=frozenset())
        ae_unit_y = ActiveEdge("u_3_4", 3, 4, (0, 1, 0), min_length=1, associated_rooms=frozenset({3, 4}), associated_children=frozenset())
        ae_unit_x = ActiveEdge("u_5_6", 5, 6, (1, 0, 0), min_length=1, associated_rooms=frozenset({5, 6}), associated_children=frozenset())

        clean_ext = SolvedClusterExtraction({1: (0, 0, 0), 2: (2, 0, 0), 3: (4, 0, 0), 4: (4, 1, 0), 5: (6, 0, 0), 6: (7, 0, 0)}, {}, SolverStatus.OPTIMAL)
        mixed_ext = SolvedClusterExtraction({1: (0, 1, 0), 2: (2, 1, 0), 3: (1, 0, 0), 4: (1, 2, 0), 5: (0, 2, 0), 6: (2, 2, 0)}, {}, SolverStatus.OPTIMAL)

        injected_batches: list[list[ClearanceViolation]] = []
        form = MagicMock()
        form.inventory.active_edges = (ae_comp, ae_unit_y, ae_unit_x)

        def record_inject(viols: list[ClearanceViolation], **kwargs: Any) -> int:
            injected_batches.append(list(viols))
            return len(viols)

        form.clearance_builder.inject_clearance_cuts.side_effect = record_inject

        comp_viol = ClearanceViolation(category="corridor_crossing", item_a=0, item_b=1)
        unit_viol = ClearanceViolation(category="corridor_crossing", item_a=2, item_b=1)

        det_calls = 0

        def mock_detect(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal det_calls
            det_calls += 1
            if det_calls == 1:
                return [unit_viol, comp_viol]
            if det_calls == 2:
                return [unit_viol]
            return []

        solve_calls = 0

        def mock_solve(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal solve_calls
            solve_calls += 1
            return mixed_ext if solve_calls < 3 else clean_ext

        with (
            patch("time.monotonic", side_effect=[0.0, 1.0, 2.0, 3.0, 4.0]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
        ):
            ext = solve_cluster_with_cutting_planes(formulation=form, node=node, total_cluster_budget=60.0)

        assert ext is clean_ext
        assert injected_batches[0] == [comp_viol]
        assert injected_batches[1] == [unit_viol]

    def test_unit_crossing_infeasibility_preserves_zero_shear_physical_layout(self) -> None:
        """If unit-edge crossing cuts fail at zero shear, reverts to zero-shear physical layout without unlocking shear."""
        from romutil.layout.milp.cluster import SolvedClusterExtraction, solve_cluster_with_cutting_planes

        # Build a ClusterFormulation with transverse slack where zero shear is physically clean
        # on iteration 1, unit crossing cuts fail on iteration 2 without unlocking shear.
        graph = _make_graph(
            [1, 2, 10, 11],
            [
                (1, 2, Direction.north, 1),
                (1, 10, Direction.east, 1),
                (10, 11, Direction.north, 1),
                (11, 2, Direction.west, 1),
            ],
        )
        c1 = SolveTreeNode(
            node_id="c1",
            node_type=TreeNodeType.SERIES_LOOP,
            rooms=frozenset({10, 11}),
            metadata={"cut_type": CutType.SPLIT_PAIR, "poles": (1, 2), "cut_contract": SplitPairCut(poles=(1, 2))},
        )
        parent = SolveTreeNode(
            node_id="p_unit_cross_preserve",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2}),
            children=(c1,),
        )
        c1_sol = NodeSolution(
            node_id="c1",
            local_coordinates={10: Coord3D(1, 0, 0), 11: Coord3D(1, 1, 0)},
            port_coordinates={1: Coord3D(0, 0, 0), 2: Coord3D(0, 1, 0)},
        )
        inv = inventory_cluster(node=parent, child_solutions={"c1": c1_sol}, graph=graph)

        for exc in (LayoutInfeasibleError("Non-planar unit crossing"), LayoutSolverError("Timeout non-integer")):
            formulation = formulate_cluster_model(inventory=inv)
            assert formulation.has_transverse_slack()
            zero_shear_ext = SolvedClusterExtraction(
                raw_parent_coords={1: (0, 0, 0), 2: (0, 1, 0)},
                raw_child_offsets={"c1": (0, 0, 0)},
                solver_status=SolverStatus.OPTIMAL,
            )
            unlock_calls = 0
            orig_unlock = formulation.unlock_transverse_slack

            def count_unlock(*args: Any, **kwargs: Any) -> None:
                nonlocal unlock_calls
                unlock_calls += 1
                orig_unlock(*args, **kwargs)

            solve_attempt = 0

            def mock_solve(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
                nonlocal solve_attempt
                solve_attempt += 1
                if solve_attempt == 1:
                    return zero_shear_ext
                raise exc

            # Pretend iteration 1 has a unit-edge crossing on index 0 & 1 (both min_length=1)
            unit_cross = ClearanceViolation(category="corridor_crossing", item_a=0, item_b=1)

            with (
                patch("time.monotonic", side_effect=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
                patch.object(formulation, "unlock_transverse_slack", side_effect=count_unlock),
                patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
                patch("romutil.layout.milp.cluster.detect_cluster_collisions", return_value=[unit_cross]),
            ):
                ext = solve_cluster_with_cutting_planes(
                    formulation=formulation,
                    node=parent,
                    total_cluster_budget=60.0,
                )

            assert ext is zero_shear_ext
            # Only the finally-block cleanup unlock ran (zero mid-solve shear unlock!)
            assert unlock_calls == 1

    def test_compacted_crossings_prioritizes_pendant_gateway_bridges(self) -> None:
        """_compacted_crossings includes degree-1 pendant gw_ edges while excluding multi-edge gw_ and unit internal edges."""
        from romutil.layout.milp.cluster import (
            _compacted_crossings,
            _has_compacted_crossing,
            _pendant_gateway_edge_indices,
        )

        ae_pendant_gw = ActiveEdge(
            "gw_c1_1_10",
            1,
            ("c1", 10),
            (1, 0, 0),
            min_length=1,
            associated_rooms=frozenset({1}),
            associated_children=frozenset({"c1"}),
        )
        ae_non_pendant_gw_a = ActiveEdge(
            "gw_c2_2_20",
            2,
            ("c2", 20),
            (0, 1, 0),
            min_length=1,
            associated_rooms=frozenset({2}),
            associated_children=frozenset({"c2"}),
        )
        ae_non_pendant_gw_b = ActiveEdge(
            "gw_c2_3_21",
            3,
            ("c2", 21),
            (1, 0, 0),
            min_length=1,
            associated_rooms=frozenset({3}),
            associated_children=frozenset({"c2"}),
        )
        ae_unit_int = ActiveEdge(
            "int_4_5",
            4,
            5,
            (0, 1, 0),
            min_length=1,
            associated_rooms=frozenset({4, 5}),
            associated_children=frozenset(),
        )
        ae_compacted = ActiveEdge(
            "int_6_7",
            6,
            7,
            (1, 0, 0),
            min_length=2,
            associated_rooms=frozenset({6, 7}),
            associated_children=frozenset(),
        )
        active_edges = (
            ae_pendant_gw,
            ae_non_pendant_gw_a,
            ae_non_pendant_gw_b,
            ae_unit_int,
            ae_compacted,
        )

        assert _pendant_gateway_edge_indices(active_edges) == frozenset({0})

        viol_pendant = ClearanceViolation(category="corridor_crossing", item_a=0, item_b=3)
        viol_non_pendant_unit = ClearanceViolation(category="corridor_crossing", item_a=1, item_b=3)
        viol_non_pendant_pair = ClearanceViolation(category="corridor_crossing", item_a=1, item_b=2)
        viol_compacted = ClearanceViolation(category="corridor_crossing", item_a=4, item_b=3)

        all_viols = [viol_pendant, viol_non_pendant_unit, viol_non_pendant_pair, viol_compacted]
        assert _compacted_crossings(all_viols, active_edges) == [viol_pendant, viol_compacted]
        assert _has_compacted_crossing([viol_non_pendant_unit, viol_non_pendant_pair], active_edges) is False
        assert _has_compacted_crossing([viol_pendant], active_edges) is True

    @staticmethod
    def _build_mandatory_crossing_test_context(
        node_id: str,
    ) -> tuple[
        SolveTreeNode,
        MagicMock,
        list[tuple[list[ClearanceViolation], Any]],
        tuple[ClearanceViolation, ClearanceViolation, ClearanceViolation, ClearanceViolation],
    ]:
        """Construct shared node, formulation mock, and violation tuple for co-injection tests."""
        node = SolveTreeNode(
            node_id=node_id,
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2, 3, 4, 5, 6, 7}),
        )
        ae_compacted = ActiveEdge(
            edge_id="int_1_2",
            src=1,
            dst=2,
            direction=(1, 0, 0),
            min_length=2,
            associated_rooms=frozenset({1, 2}),
            associated_children=frozenset(),
        )
        ae_pendant_gw = ActiveEdge(
            edge_id="gw_c1_3_10",
            src=3,
            dst=("c1", 10),
            direction=(0, 1, 0),
            min_length=1,
            associated_rooms=frozenset({3}),
            associated_children=frozenset({"c1"}),
        )
        ae_unit_x = ActiveEdge(
            edge_id="int_4_5",
            src=4,
            dst=5,
            direction=(1, 0, 0),
            min_length=1,
            associated_rooms=frozenset({4, 5}),
            associated_children=frozenset(),
        )
        ae_unit_y = ActiveEdge(
            edge_id="int_6_7",
            src=6,
            dst=7,
            direction=(0, 1, 0),
            min_length=1,
            associated_rooms=frozenset({6, 7}),
            associated_children=frozenset(),
        )

        form = MagicMock()
        form.inventory.active_edges = (ae_compacted, ae_pendant_gw, ae_unit_x, ae_unit_y)
        injected_calls: list[tuple[list[ClearanceViolation], Any]] = []

        def record_inject(viols: Sequence[ClearanceViolation], **kwargs: Any) -> int:
            injected_calls.append((list(viols), kwargs.get("extraction")))
            return len(viols)

        form.clearance_builder.inject_clearance_cuts.side_effect = record_inject

        violations = (
            ClearanceViolation(category="parent_room", item_a=1, item_b=4),
            ClearanceViolation(category="corridor_crossing", item_a=0, item_b=3),
            ClearanceViolation(category="corridor_crossing", item_a=1, item_b=2),
            ClearanceViolation(category="corridor_crossing", item_a=2, item_b=3),
        )
        return node, form, injected_calls, violations

    def test_physical_clearance_co_injects_mandatory_crossings_and_defers_unit_crossings(self) -> None:
        """PHYSICAL_CLEARANCE co-injects mandatory crossings with physical collisions and defers unit crossings."""
        from romutil.layout.milp.cluster import SolvedClusterExtraction, solve_cluster_with_cutting_planes

        node, form, injected_calls, (phys_viol, comp_cross, pendant_cross, unit_cross) = (
            self._build_mandatory_crossing_test_context("phys_co_inject")
        )

        dirty_coords = {1: (0, 0, 0), 2: (2, 0, 0), 3: (3, 0, 0), 4: (0, 0, 0), 5: (1, 0, 0), 6: (0, 1, 0), 7: (0, 2, 0)}
        clean_coords = {1: (0, 0, 0), 2: (2, 0, 0), 3: (3, 0, 0), 4: (4, 0, 0), 5: (5, 0, 0), 6: (6, 0, 0), 7: (6, 1, 0)}
        ext_0 = SolvedClusterExtraction(dirty_coords, {"c1": (3, 1, 0)}, SolverStatus.TIMEOUT)
        ext_1 = SolvedClusterExtraction(
            {1: (0, 0, 0), 2: (2, 0, 0), 3: (3, 0, 0), 4: (4, 0, 0), 5: (5, 0, 0), 6: (4, -1, 0), 7: (4, 1, 0)},
            {"c1": (3, 1, 0)},
            SolverStatus.FEASIBLE,
        )
        clean_ext = SolvedClusterExtraction(clean_coords, {"c1": (3, 1, 0)}, SolverStatus.OPTIMAL)

        det_calls = 0

        def mock_detect(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal det_calls
            det_calls += 1
            if det_calls == 1:
                return [phys_viol, unit_cross, comp_cross, pendant_cross]
            if det_calls == 2:
                return [unit_cross]
            return []

        solve_calls = 0

        def mock_solve(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal solve_calls
            solve_calls += 1
            if solve_calls == 1:
                return ext_0
            if solve_calls == 2:
                return ext_1
            return clean_ext

        with (
            patch("time.monotonic", side_effect=[float(i) for i in range(10)]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
        ):
            ext = solve_cluster_with_cutting_planes(
                formulation=form,
                node=node,
                total_cluster_budget=60.0,
            )

        assert ext is clean_ext
        assert len(injected_calls) == 2
        assert injected_calls[0][0] == [phys_viol, comp_cross, pendant_cross]
        assert injected_calls[0][1] is ext_0
        assert injected_calls[1][0] == [unit_cross]
        assert injected_calls[1][1] is None

    def test_convergence_physical_fallback_co_injects_mandatory_crossings(self) -> None:
        """CONVERGENCE physical fallback co-injects mandatory crossings while excluding unit crossings."""
        from romutil.layout.milp.cluster import SolvedClusterExtraction, solve_cluster_with_cutting_planes

        node, form, injected_calls, (phys_viol, comp_cross, pendant_cross, unit_cross) = (
            self._build_mandatory_crossing_test_context("conv_co_inject")
        )

        dirty_coords = {1: (0, 0, 0), 2: (2, 0, 0), 3: (3, 0, 0), 4: (0, 0, 0), 5: (1, 0, 0), 6: (0, 1, 0), 7: (0, 2, 0)}
        clean_coords = {1: (0, 0, 0), 2: (2, 0, 0), 3: (3, 0, 0), 4: (4, 0, 0), 5: (5, 0, 0), 6: (6, 0, 0), 7: (6, 1, 0)}
        feasible_ext = SolvedClusterExtraction(clean_coords, {"c1": (3, 1, 0)}, SolverStatus.FEASIBLE)
        dirty_conv_ext = SolvedClusterExtraction(dirty_coords, {"c1": (3, 1, 0)}, SolverStatus.OPTIMAL)
        clean_ext = SolvedClusterExtraction(clean_coords, {"c1": (3, 1, 0)}, SolverStatus.OPTIMAL)

        det_calls = 0

        def mock_detect(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal det_calls
            det_calls += 1
            if det_calls == 2:
                return [phys_viol, unit_cross, comp_cross, pendant_cross]
            return []

        solve_calls = 0

        def mock_solve(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal solve_calls
            solve_calls += 1
            if solve_calls == 1:
                return feasible_ext
            if solve_calls == 2:
                return dirty_conv_ext
            return clean_ext

        with (
            patch("time.monotonic", side_effect=[float(i) for i in range(10)]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
        ):
            ext = solve_cluster_with_cutting_planes(
                formulation=form,
                node=node,
                total_cluster_budget=60.0,
            )

        assert ext is clean_ext
        assert len(injected_calls) == 1
        assert injected_calls[0][0] == [phys_viol, comp_cross, pendant_cross]
        assert injected_calls[0][1] is dirty_conv_ext

    def test_adaptive_intermediate_ratio_gap_relaxes_after_timeouts_unless_explicit(self) -> None:
        """Intermediate ratioGap relaxes 0.20 -> 0.50 -> 0.80 after intermediate TIMEOUTs unless explicitly set."""
        from romutil.layout.milp.cluster import SolvedClusterExtraction, solve_cluster_with_cutting_planes

        large_node = SolveTreeNode(
            node_id="adaptive_rgap_node",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset(range(1, 26)),
        )
        mock_formulation = MagicMock()
        mock_formulation.clearance_builder.inject_clearance_cuts.return_value = 1

        solve_calls: list[dict[str, Any]] = []
        call_idx = 0

        def mock_solve(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal call_idx
            call_idx += 1
            solve_calls.append(kwargs)
            status = SolverStatus.TIMEOUT if call_idx <= 4 else SolverStatus.OPTIMAL
            return SolvedClusterExtraction(
                raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 0)},
                raw_child_offsets={},
                solver_status=status,
            )

        det_idx = 0

        def mock_detect(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal det_idx
            det_idx += 1
            if det_idx <= 4:
                return [ClearanceViolation(category="parent_room", item_a=1, item_b=2)]
            return []

        # Default intermediate_ratio_gap=None relaxes 0.20 -> 0.50 -> 0.80 after intermediate TIMEOUTs,
        # while Pass 0 (even on TIMEOUT) and CONVERGENCE stay at ratio_gap=0.05.
        with (
            patch("time.monotonic", side_effect=[float(i) for i in range(20)]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
        ):
            ext = solve_cluster_with_cutting_planes(
                formulation=mock_formulation,
                node=large_node,
                options=LayoutOptions(ratio_gap=0.05),
                total_cluster_budget=200.0,
            )

        assert ext.solver_status == SolverStatus.OPTIMAL
        assert [c["solver_options"]["ratioGap"] for c in solve_calls] == [0.05, 0.20, 0.50, 0.80, 0.80, 0.05]

        # Explicit intermediate_ratio_gap is preserved without timeout-driven relaxation.
        solve_calls.clear()
        call_idx = 0
        det_idx = 0
        with (
            patch("time.monotonic", side_effect=[float(i) for i in range(20)]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
        ):
            ext_explicit = solve_cluster_with_cutting_planes(
                formulation=mock_formulation,
                node=large_node,
                options=LayoutOptions(ratio_gap=0.05, intermediate_ratio_gap=0.15),
                total_cluster_budget=200.0,
            )

        assert ext_explicit.solver_status == SolverStatus.OPTIMAL
        assert [c["solver_options"]["ratioGap"] for c in solve_calls] == [0.05, 0.15, 0.15, 0.15, 0.15, 0.05]

    def test_intermediate_cbc_threads_single_on_medium_clusters_and_multithreaded_otherwise(self) -> None:
        """Intermediate CBC passes use threads=1 for <=50 entities and min(4, cpu_count) for >50, Pass 0, and CONVERGENCE."""
        from romutil.layout.milp.cluster import SolvedClusterExtraction, solve_cluster_with_cutting_planes

        mock_formulation = MagicMock()
        mock_formulation.clearance_builder.inject_clearance_cuts.return_value = 1

        for n_rooms, expected_inter_threads in ((50, 1), (51, 4)):
            node = SolveTreeNode(
                node_id=f"threads_node_{n_rooms}",
                node_type=TreeNodeType.RIGID_CLUSTER,
                rooms=frozenset(range(1, n_rooms + 1)),
            )
            solve_calls: list[dict[str, Any]] = []
            det_idx = 0

            def mock_solve(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
                solve_calls.append(kwargs)
                return SolvedClusterExtraction(
                    raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 0)},
                    raw_child_offsets={},
                    solver_status=SolverStatus.OPTIMAL,
                )

            def mock_detect(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
                nonlocal det_idx
                det_idx += 1
                if det_idx == 1:
                    return [ClearanceViolation(category="parent_room", item_a=1, item_b=2)]
                return []

            with (
                patch("romutil.layout.milp.cluster.os.cpu_count", return_value=8),
                patch("time.monotonic", side_effect=[float(i) for i in range(10)]),
                patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
                patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
            ):
                solve_cluster_with_cutting_planes(
                    formulation=mock_formulation,
                    node=node,
                    options=LayoutOptions(),
                    total_cluster_budget=100.0,
                )

            assert len(solve_calls) == 3
            assert [c["solver_options"]["threads"] for c in solve_calls] == [4, expected_inter_threads, 4]

    def test_tail_budget_intermediate_solver_error_returns_verified_incumbent(self) -> None:
        """Tail-budget intermediate LayoutSolverError (rem <= 2.0) returns verified clean or physical incumbent."""
        from romutil.layout.milp.cluster import SolvedClusterExtraction, solve_cluster_with_cutting_planes

        ae_unit_x = ActiveEdge("int_1_2", 1, 2, (1, 0, 0), min_length=1, associated_rooms=frozenset({1, 2}), associated_children=frozenset())
        ae_unit_y = ActiveEdge("int_3_4", 3, 4, (0, 1, 0), min_length=1, associated_rooms=frozenset({3, 4}), associated_children=frozenset())

        # Case 1: Only best_physical_extraction exists (CONVERGENCE fallback re-enters PHYSICAL_CLEARANCE).
        node_phys = SolveTreeNode(
            node_id="tail_phys_node",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2, 3, 4}),
        )
        form_phys = MagicMock()
        form_phys.inventory.active_edges = (ae_unit_x, ae_unit_y)
        form_phys.clearance_builder.inject_clearance_cuts.return_value = 1

        phys_ext = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 1, 0), 2: (1, 1, 0), 3: (0, 0, 0), 4: (0, 2, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.FEASIBLE,
        )
        dirty_conv_ext = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (0, 0, 0), 3: (0, 0, 0), 4: (0, 1, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.TIMEOUT,
        )

        solve_idx_phys = 0

        def mock_solve_phys(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal solve_idx_phys
            solve_idx_phys += 1
            if solve_idx_phys == 1:
                return phys_ext
            if solve_idx_phys == 2:
                return dirty_conv_ext
            raise LayoutSolverError("Tail budget intermediate timeout")

        det_idx_phys = 0

        def mock_detect_phys(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal det_idx_phys
            det_idx_phys += 1
            if det_idx_phys == 1:
                return [ClearanceViolation(category="corridor_crossing", item_a=0, item_b=1)]
            return [ClearanceViolation(category="parent_room", item_a=1, item_b=2)]

        with (
            patch("time.monotonic", side_effect=[0.0, 10.0, 12.0, 15.0, 17.0, 18.5]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_phys),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect_phys),
        ):
            ext_phys = solve_cluster_with_cutting_planes(
                formulation=form_phys,
                node=node_phys,
                total_cluster_budget=20.0,
            )

        assert ext_phys is phys_ext

        # Case 2: best_clean_extraction exists (CONVERGENCE fallback re-enters PHYSICAL_CLEARANCE).
        node_clean = SolveTreeNode(
            node_id="tail_clean_node",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2}),
        )
        form_clean = MagicMock()
        form_clean.inventory.active_edges = (ae_unit_x,)
        form_clean.clearance_builder.inject_clearance_cuts.return_value = 1

        clean_ext = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.FEASIBLE,
        )
        solve_idx_clean = 0

        def mock_solve_clean(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal solve_idx_clean
            solve_idx_clean += 1
            if solve_idx_clean == 1:
                return clean_ext
            if solve_idx_clean == 2:
                return dirty_conv_ext
            raise LayoutSolverError("Tail budget intermediate timeout")

        det_idx_clean = 0

        def mock_detect_clean(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal det_idx_clean
            det_idx_clean += 1
            if det_idx_clean == 1:
                return []
            return [ClearanceViolation(category="parent_room", item_a=1, item_b=2)]

        with (
            patch("time.monotonic", side_effect=[0.0, 0.0, 10.0, 15.0, 17.0, 18.5]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_clean),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect_clean),
        ):
            ext_clean = solve_cluster_with_cutting_planes(
                formulation=form_clean,
                node=node_clean,
                total_cluster_budget=20.0,
            )

        assert ext_clean is clean_ext

    def test_pre_unit_convergence_runs_at_ratio_gap_and_protects_against_unit_crossing_infeasibility(self) -> None:
        """Pre-unit-crossing convergence tightens relaxed intermediate solutions before risky unit-crossing cuts."""
        from romutil.layout.milp.cluster import SolvedClusterExtraction, solve_cluster_with_cutting_planes

        large_node = SolveTreeNode(
            node_id="pre_unit_conv_node",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset(range(1, 23)),
        )
        ae_unit_x = ActiveEdge("int_1_2", 1, 2, (1, 0, 0), min_length=1, associated_rooms=frozenset({1, 2}), associated_children=frozenset())
        ae_unit_y = ActiveEdge("int_3_4", 3, 4, (0, 1, 0), min_length=1, associated_rooms=frozenset({3, 4}), associated_children=frozenset())

        form = MagicMock()
        form.inventory.active_edges = (ae_unit_x, ae_unit_y)
        form.clearance_builder.inject_clearance_cuts.return_value = 1

        dirty_ext = SolvedClusterExtraction({1: (0, 0, 0), 2: (0, 0, 0)}, {}, SolverStatus.TIMEOUT)
        relaxed_ext = SolvedClusterExtraction({1: (0, 0, 0), 2: (1, 0, 0), 3: (0, 0, 0), 4: (0, 1, 0)}, {}, SolverStatus.FEASIBLE)
        converged_ext = SolvedClusterExtraction({1: (0, 0, 0), 2: (2, 0, 0), 3: (1, -1, 0), 4: (1, 1, 0)}, {}, SolverStatus.OPTIMAL)
        clean_conv_ext = SolvedClusterExtraction({1: (0, 0, 0), 2: (2, 0, 0), 3: (5, 0, 0), 4: (5, 1, 0)}, {}, SolverStatus.OPTIMAL)

        phys_viol = ClearanceViolation(category="parent_room", item_a=1, item_b=2)
        unit_viol = ClearanceViolation(category="corridor_crossing", item_a=0, item_b=1)

        # Case 1: Pre-unit convergence preserves converged incumbent when unit-edge crossing cuts later prove infeasible.
        solve_calls: list[dict[str, Any]] = []

        def mock_solve_infeasible(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            solve_calls.append(kwargs)
            idx = len(solve_calls)
            if idx == 1:
                return dirty_ext
            if idx == 2:
                return relaxed_ext
            if idx == 3:
                return converged_ext
            raise LayoutInfeasibleError("Non-planar unit crossing")

        det_idx = 0

        def mock_detect_infeasible(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal det_idx
            det_idx += 1
            if det_idx == 1:
                return [phys_viol]
            return [unit_viol]

        with (
            patch("time.monotonic", side_effect=[float(i) for i in range(15)]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_infeasible),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect_infeasible),
        ):
            ext = solve_cluster_with_cutting_planes(
                formulation=form,
                node=large_node,
                options=LayoutOptions(ratio_gap=0.05),
                total_cluster_budget=60.0,
            )

        assert ext is converged_ext
        assert len(solve_calls) == 4
        assert solve_calls[1]["solver_options"]["ratioGap"] == 0.20
        assert solve_calls[2]["solver_options"]["ratioGap"] == 0.05
        assert solve_calls[2]["max_solutions"] is None

        # Case 2: Pre-unit convergence resolves transient crossing cleanly without injecting unit-crossing cuts.
        form_clean = MagicMock()
        form_clean.inventory.active_edges = (ae_unit_x, ae_unit_y)
        form_clean.clearance_builder.inject_clearance_cuts.return_value = 1
        solve_calls_clean: list[dict[str, Any]] = []

        def mock_solve_clean(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            solve_calls_clean.append(kwargs)
            idx = len(solve_calls_clean)
            if idx == 1:
                return dirty_ext
            if idx == 2:
                return relaxed_ext
            return clean_conv_ext

        det_idx_clean = 0

        def mock_detect_clean(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal det_idx_clean
            det_idx_clean += 1
            if det_idx_clean == 1:
                return [phys_viol]
            if det_idx_clean == 2:
                return [unit_viol]
            return []

        with (
            patch("time.monotonic", side_effect=[float(i) for i in range(15)]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_clean),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect_clean),
        ):
            ext_clean = solve_cluster_with_cutting_planes(
                formulation=form_clean,
                node=large_node,
                options=LayoutOptions(ratio_gap=0.05),
                total_cluster_budget=60.0,
            )

        assert ext_clean is clean_conv_ext
        assert len(solve_calls_clean) == 3
        assert form_clean.clearance_builder.inject_clearance_cuts.call_count == 1

    def test_pre_unit_convergence_reenters_clearance_on_physical_or_mandatory_violations(self) -> None:
        """Violations uncovered during pre-unit-crossing convergence are injected and re-enter clearance."""
        from romutil.layout.milp.cluster import SolvedClusterExtraction, solve_cluster_with_cutting_planes

        large_node = SolveTreeNode(
            node_id="pre_unit_reenter_node",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset(range(1, 23)),
        )
        ae_comp = ActiveEdge("int_1_2", 1, 2, (1, 0, 0), min_length=2, associated_rooms=frozenset({1, 2}), associated_children=frozenset())
        ae_unit_x = ActiveEdge("int_3_4", 3, 4, (1, 0, 0), min_length=1, associated_rooms=frozenset({3, 4}), associated_children=frozenset())
        ae_unit_y = ActiveEdge("int_5_6", 5, 6, (0, 1, 0), min_length=1, associated_rooms=frozenset({5, 6}), associated_children=frozenset())

        phys_viol = ClearanceViolation(category="parent_room", item_a=1, item_b=3)
        comp_viol = ClearanceViolation(category="corridor_crossing", item_a=0, item_b=2)
        unit_viol = ClearanceViolation(category="corridor_crossing", item_a=1, item_b=2)

        dirty_ext = SolvedClusterExtraction({1: (0, 0, 0), 3: (0, 0, 0)}, {}, SolverStatus.TIMEOUT)
        inter_ext = SolvedClusterExtraction({1: (0, 0, 0), 3: (5, 0, 0)}, {}, SolverStatus.FEASIBLE)
        conv_bad_ext = SolvedClusterExtraction({1: (0, 0, 0), 3: (1, 0, 0)}, {}, SolverStatus.OPTIMAL)
        final_clean_ext = SolvedClusterExtraction({1: (0, 0, 0), 3: (10, 0, 0)}, {}, SolverStatus.OPTIMAL)

        # Case 1: Pre-unit convergence uncovers physical collision + mandatory crossing -> passes extraction=conv_bad_ext.
        injected_phys: list[tuple[list[ClearanceViolation], Any]] = []
        form_phys = MagicMock()
        form_phys.inventory.active_edges = (ae_comp, ae_unit_x, ae_unit_y)

        def record_phys_inject(viols: Sequence[ClearanceViolation], **kw: Any) -> int:
            injected_phys.append((list(viols), kw.get("extraction")))
            return len(viols)

        form_phys.clearance_builder.inject_clearance_cuts.side_effect = record_phys_inject

        solve_idx = 0

        def mock_solve_phys(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal solve_idx
            solve_idx += 1
            if solve_idx == 1:
                return dirty_ext
            if solve_idx == 2:
                return inter_ext
            if solve_idx == 3:
                return conv_bad_ext
            return final_clean_ext

        det_idx = 0

        def mock_detect_phys(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal det_idx
            det_idx += 1
            if det_idx == 1:
                return [phys_viol]
            if det_idx == 2:
                return [unit_viol]
            if det_idx == 3:
                return [phys_viol, comp_viol, unit_viol]
            return []

        with (
            patch("time.monotonic", side_effect=[float(i) for i in range(15)]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_phys),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect_phys),
        ):
            ext1 = solve_cluster_with_cutting_planes(
                formulation=form_phys,
                node=large_node,
                options=LayoutOptions(ratio_gap=0.05),
                total_cluster_budget=60.0,
            )

        assert ext1 is final_clean_ext
        assert injected_phys[1][0] == [phys_viol, comp_viol]
        assert injected_phys[1][1] is conv_bad_ext

        # Case 2: Pre-unit convergence uncovers mandatory crossing without physical collisions -> extraction=None.
        injected_comp: list[tuple[list[ClearanceViolation], Any]] = []
        form_comp = MagicMock()
        form_comp.inventory.active_edges = (ae_comp, ae_unit_x, ae_unit_y)

        def record_comp_inject(viols: Sequence[ClearanceViolation], **kw: Any) -> int:
            injected_comp.append((list(viols), kw.get("extraction")))
            return len(viols)

        form_comp.clearance_builder.inject_clearance_cuts.side_effect = record_comp_inject

        solve_idx = 0
        det_idx = 0

        def mock_detect_comp(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal det_idx
            det_idx += 1
            if det_idx == 1:
                return [phys_viol]
            if det_idx == 2:
                return [unit_viol]
            if det_idx == 3:
                return [comp_viol, unit_viol]
            return []

        with (
            patch("time.monotonic", side_effect=[float(i) for i in range(15)]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_phys),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect_comp),
        ):
            ext2 = solve_cluster_with_cutting_planes(
                formulation=form_comp,
                node=large_node,
                options=LayoutOptions(ratio_gap=0.05),
                total_cluster_budget=60.0,
            )

        assert ext2 is final_clean_ext
        assert injected_comp[1][0] == [comp_viol]
        assert injected_comp[1][1] is None

        # Case 3: Pre-unit convergence uncovers physical collision with 0 injectable cuts -> preserves physical incumbent.
        form_no_cuts = MagicMock()
        form_no_cuts.inventory.active_edges = (ae_comp, ae_unit_x, ae_unit_y)
        form_no_cuts.clearance_builder.inject_clearance_cuts.side_effect = [1, 0]
        solve_idx = 0
        det_idx = 0

        with (
            patch("time.monotonic", side_effect=[float(i) for i in range(15)]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_phys),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect_phys),
        ):
            ext3 = solve_cluster_with_cutting_planes(
                formulation=form_no_cuts,
                node=large_node,
                options=LayoutOptions(ratio_gap=0.05),
                total_cluster_budget=60.0,
            )

        assert ext3 is inter_ext

        # Case 4: Pre-unit convergence LayoutSolverError sets physical_converged and returns physical incumbent under < 15s remaining.
        form_err = MagicMock()
        form_err.inventory.active_edges = (ae_unit_x, ae_unit_y)
        form_err.clearance_builder.inject_clearance_cuts.return_value = 1
        solve_err_idx = 0

        def mock_solve_conv_err(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal solve_err_idx
            solve_err_idx += 1
            if solve_err_idx == 1:
                return dirty_ext
            if solve_err_idx == 2:
                return inter_ext
            raise LayoutSolverError("Pre-unit convergence timed out")

        det_err_idx = 0

        def mock_detect_conv_err(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal det_err_idx
            det_err_idx += 1
            if det_err_idx == 1:
                return [phys_viol]
            return [unit_viol]

        with (
            patch("time.monotonic", side_effect=[0.0, 1.0, 48.0, 49.0, 50.0]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_conv_err),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect_conv_err),
        ):
            ext4 = solve_cluster_with_cutting_planes(
                formulation=form_err,
                node=large_node,
                options=LayoutOptions(ratio_gap=0.05),
                total_cluster_budget=60.0,
            )

        assert ext4 is inter_ext

    def test_unit_crossing_cuts_skipped_below_budget_floor(self) -> None:
        """Optional unit-edge crossing cuts are not injected when remaining_budget is below unit_crossing_budget_floor."""
        from romutil.layout.milp.cluster import SolvedClusterExtraction, solve_cluster_with_cutting_planes

        node = SolveTreeNode(
            node_id="unit_budget_gate_node",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset(range(1, 23)),
        )
        ae_unit_x = ActiveEdge("int_1_2", 1, 2, (1, 0, 0), min_length=1, associated_rooms=frozenset({1, 2}), associated_children=frozenset())
        ae_unit_y = ActiveEdge("int_3_4", 3, 4, (0, 1, 0), min_length=1, associated_rooms=frozenset({3, 4}), associated_children=frozenset())

        unit_viol = ClearanceViolation(category="corridor_crossing", item_a=0, item_b=1)
        phys_viol = ClearanceViolation(category="parent_room", item_a=1, item_b=3)

        dirty_ext = SolvedClusterExtraction({1: (0, 0, 0), 3: (0, 0, 0)}, {}, SolverStatus.TIMEOUT)
        inter_ext = SolvedClusterExtraction({1: (0, 0, 0), 3: (1, 0, 0)}, {}, SolverStatus.TIMEOUT)
        conv_ext = SolvedClusterExtraction({1: (0, 0, 0), 3: (2, 0, 0)}, {}, SolverStatus.OPTIMAL)

        injected_calls: list[list[ClearanceViolation]] = []
        form = MagicMock()
        form.inventory.active_edges = (ae_unit_x, ae_unit_y)

        def record_unit_gate_inject(viols: Sequence[ClearanceViolation], **kw: Any) -> int:
            injected_calls.append(list(viols))
            return len(viols)

        form.clearance_builder.inject_clearance_cuts.side_effect = record_unit_gate_inject

        solve_idx = 0

        def mock_solve(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal solve_idx
            solve_idx += 1
            if solve_idx == 1:
                return dirty_ext
            if solve_idx == 2:
                return inter_ext
            return conv_ext

        det_idx = 0

        def mock_detect(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal det_idx
            det_idx += 1
            if det_idx == 1:
                return [phys_viol]
            return [unit_viol]

        # total_cluster_budget=60.0 -> unit_crossing_budget_floor=15.0.
        # Pass 1 starts at t=48.0 (rem=12.0), pre-unit convergence starts at t=49.0 (rem=11.0),
        # and finishes at t=50.0 (rem=10.0 < 15.0) -> unit crossing cuts are NOT injected.
        with (
            patch("time.monotonic", side_effect=[0.0, 1.0, 48.0, 49.0, 50.0]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
        ):
            ext = solve_cluster_with_cutting_planes(
                formulation=form,
                node=node,
                options=LayoutOptions(ratio_gap=0.05),
                total_cluster_budget=60.0,
            )

        assert ext is conv_ext
        assert injected_calls == [[phys_viol]]

    def test_sticky_intermediate_timeout_escalation_and_explicit_override(self) -> None:
        """Intermediate retries stickily raise intermediate_timeout up to 30s unless explicitly overridden."""
        from romutil.layout.milp.cluster import SolvedClusterExtraction, solve_cluster_with_cutting_planes

        large_node = SolveTreeNode(
            node_id="sticky_timeout_node",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset(range(1, 26)),
        )
        phys_viol = ClearanceViolation(category="parent_room", item_a=1, item_b=2)
        clean_ext = SolvedClusterExtraction({1: (0, 0, 0), 2: (2, 0, 0)}, {}, SolverStatus.OPTIMAL)

        # Case 1: Default intermediate_timeout (8.0) escalates 8 -> 15 -> 22 -> 30 across retries.
        form = MagicMock()
        form.clearance_builder.inject_clearance_cuts.return_value = 1
        recorded_timeouts: list[int] = []
        fail_on_call = {2, 4, 6}
        call_idx = 0

        def mock_solve_sticky(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal call_idx
            call_idx += 1
            recorded_timeouts.append(kwargs["options"].timeout_seconds)
            if call_idx in fail_on_call:
                raise LayoutSolverError("Intermediate retry needed")
            return clean_ext

        det_idx = 0

        def mock_detect_sticky(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal det_idx
            det_idx += 1
            if det_idx <= 4:
                return [phys_viol]
            return []

        with (
            patch("time.monotonic", return_value=0.0),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_sticky),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect_sticky),
        ):
            ext = solve_cluster_with_cutting_planes(
                formulation=form,
                node=large_node,
                options=LayoutOptions(timeout_seconds=120),
                total_cluster_budget=200.0,
            )

        assert ext.solver_status == SolverStatus.OPTIMAL
        assert recorded_timeouts == [200, 8, 30, 15, 30, 22, 44, 30, 200]

        # Case 2: Explicit intermediate_pass_timeout=10 prevents sticky escalation.
        recorded_timeouts.clear()
        call_idx = 0
        det_idx = 0
        fail_on_call = {2}

        def mock_detect_explicit(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal det_idx
            det_idx += 1
            if det_idx <= 2:
                return [phys_viol]
            return []

        with (
            patch("time.monotonic", return_value=0.0),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_sticky),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect_explicit),
        ):
            solve_cluster_with_cutting_planes(
                formulation=form,
                node=large_node,
                options=LayoutOptions(timeout_seconds=120, intermediate_pass_timeout=10),
                total_cluster_budget=200.0,
            )

        assert recorded_timeouts == [200, 10, 30, 10, 200]

        # Case 3: Small cluster (<= 20 entities) with intermediate_timeout > 30s (40.2s) never shrinks to 30s.
        small_node = SolveTreeNode(
            node_id="sticky_small_node",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset(range(1, 6)),
        )
        recorded_timeouts.clear()
        call_idx = 0
        det_idx = 0
        fail_on_call = {2}

        with (
            patch("time.monotonic", return_value=0.0),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_sticky),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect_explicit),
        ):
            solve_cluster_with_cutting_planes(
                formulation=form,
                node=small_node,
                options=LayoutOptions(timeout_seconds=60),
                total_cluster_budget=200.0,
            )

        assert recorded_timeouts == [200, 40, 80, 40, 200]

    def test_extract_objective_value_and_monotonic_incumbent_tracking(self) -> None:
        """_extract_objective_value safely reads model.obj and incumbent tracking keeps lower-objective layouts."""
        from romutil.layout.milp.cluster import (
            SolvedClusterExtraction,
            _extract_objective_value,
            solve_cluster_with_cutting_planes,
        )

        # 1. _extract_objective_value branches: non-ClusterFormulation, missing obj, uninitialized, valid scalar, bool.
        assert _extract_objective_value(MagicMock()) is None
        assert _extract_objective_value(None) is None

        graph = _make_graph([1, 2], [(1, 2, Direction.east, 1)])
        node = SolveTreeNode(node_id="obj_track_node", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({1, 2}))
        inv = inventory_cluster(node=node, child_solutions={}, graph=graph)

        form_uninit = formulate_cluster_model(inventory=inv)
        assert _extract_objective_value(form_uninit) is None

        form_uninit.model.s_stretch_1[0].set_value(2.0)
        form_uninit.model.s_stretch_2[0].set_value(0.0)
        form_uninit.model.s_stretch_3[0].set_value(0.0)
        assert _extract_objective_value(form_uninit) == pytest.approx(20.0)

        with patch("romutil.layout.milp.cluster.pyo.value", return_value=True):
            assert _extract_objective_value(form_uninit) is None

        del form_uninit.model.obj
        assert _extract_objective_value(form_uninit) is None

        # 2. Final CONVERGENCE with strictly higher objective preserves lower-objective clean extraction.
        form_clean = formulate_cluster_model(inventory=inv)
        clean_low_ext = SolvedClusterExtraction({1: (0, 0, 0), 2: (2, 0, 0)}, {}, SolverStatus.FEASIBLE)
        conv_high_ext = SolvedClusterExtraction({1: (0, 0, 0), 2: (4, 0, 0)}, {}, SolverStatus.TIMEOUT)

        def set_stretch(val: float) -> None:
            form_clean.model.s_stretch_1[0].set_value(val)
            form_clean.model.s_stretch_2[0].set_value(0.0)
            form_clean.model.s_stretch_3[0].set_value(0.0)

        solve_step = 0

        def mock_solve_clean_obj(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal solve_step
            solve_step += 1
            if solve_step == 1:
                set_stretch(1.0)  # obj = 10.0
                return clean_low_ext
            set_stretch(2.0)  # obj = 20.0 > 10.0
            return conv_high_ext

        with (
            patch("time.monotonic", side_effect=[float(i) for i in range(10)]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_clean_obj),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", return_value=[]),
        ):
            ext_clean = solve_cluster_with_cutting_planes(
                formulation=form_clean,
                node=node,
                options=LayoutOptions(max_solutions=1),
                total_cluster_budget=60.0,
            )

        assert ext_clean is clean_low_ext

        # 3. Intermediate higher-objective physical pass does not displace lower-objective physical incumbent.
        form_phys = formulate_cluster_model(inventory=inv)
        phys_low_ext = SolvedClusterExtraction({1: (0, 0, 0), 2: (2, 0, 0)}, {}, SolverStatus.OPTIMAL)
        phys_high_ext = SolvedClusterExtraction({1: (0, 0, 0), 2: (4, 0, 0)}, {}, SolverStatus.OPTIMAL)
        unit_viol = ClearanceViolation(category="corridor_crossing", item_a=0, item_b=1)

        solve_step = 0

        def mock_solve_phys_obj(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal solve_step
            solve_step += 1
            if solve_step == 1:
                form_phys.model.s_stretch_1[0].set_value(0.5)  # obj = 5.0
                form_phys.model.s_stretch_2[0].set_value(0.0)
                form_phys.model.s_stretch_3[0].set_value(0.0)
                return phys_low_ext
            if solve_step == 2:
                form_phys.model.s_stretch_1[0].set_value(2.0)  # obj = 20.0 > 5.0
                form_phys.model.s_stretch_2[0].set_value(0.0)
                form_phys.model.s_stretch_3[0].set_value(0.0)
                return phys_high_ext
            raise LayoutInfeasibleError("Unit crossing infeasible")

        with (
            patch("time.monotonic", side_effect=[float(i) for i in range(15)]),
            patch.object(form_phys.clearance_builder, "inject_clearance_cuts", return_value=1),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_phys_obj),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", return_value=[unit_viol]),
        ):
            ext_phys = solve_cluster_with_cutting_planes(
                formulation=form_phys,
                node=node,
                total_cluster_budget=60.0,
            )

        assert ext_phys is phys_low_ext

        # 4. Intermediate higher-objective clean pass does not displace lower-objective clean incumbent.
        form_inter_clean = formulate_cluster_model(inventory=inv)
        inter_clean_low = SolvedClusterExtraction({1: (0, 0, 0), 2: (2, 0, 0)}, {}, SolverStatus.FEASIBLE)
        inter_conv_bad = SolvedClusterExtraction({1: (0, 0, 0), 2: (0, 0, 0)}, {}, SolverStatus.TIMEOUT)
        inter_clean_high = SolvedClusterExtraction({1: (0, 0, 0), 2: (5, 0, 0)}, {}, SolverStatus.FEASIBLE)
        phys_viol = ClearanceViolation(category="parent_room", item_a=1, item_b=2)

        solve_step = 0

        def mock_solve_inter_clean(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal solve_step
            solve_step += 1
            if solve_step == 1:
                form_inter_clean.model.s_stretch_1[0].set_value(1.0)  # obj = 10.0
                form_inter_clean.model.s_stretch_2[0].set_value(0.0)
                form_inter_clean.model.s_stretch_3[0].set_value(0.0)
                return inter_clean_low
            if solve_step == 2:
                return inter_conv_bad
            if solve_step == 3:
                form_inter_clean.model.s_stretch_1[0].set_value(2.0)  # obj = 20.0 > 10.0
                form_inter_clean.model.s_stretch_2[0].set_value(0.0)
                form_inter_clean.model.s_stretch_3[0].set_value(0.0)
                return inter_clean_high
            raise LayoutSolverError("Final convergence timeout")

        det_step = 0

        def mock_detect_inter_clean(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal det_step
            det_step += 1
            if det_step == 2:
                return [phys_viol]
            return []

        with (
            patch("time.monotonic", side_effect=[float(i) for i in range(15)]),
            patch.object(form_inter_clean.clearance_builder, "inject_clearance_cuts", return_value=1),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_inter_clean),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect_inter_clean),
        ):
            ext_inter_clean = solve_cluster_with_cutting_planes(
                formulation=form_inter_clean,
                node=node,
                options=LayoutOptions(max_solutions=1),
                total_cluster_budget=60.0,
            )

        assert ext_inter_clean is inter_clean_low

    def test_unit_crossing_fallback_prefers_clean_over_lower_obj_physical_incumbent(self) -> None:
        """Unit-crossing fallback guards prefer best_clean_extraction over a lower-objective crossing physical incumbent."""
        from romutil.layout.milp.cluster import SolvedClusterExtraction, solve_cluster_with_cutting_planes

        graph = _make_graph([1, 2], [(1, 2, Direction.east, 1)])
        node = SolveTreeNode(node_id="prefer_clean_node", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({1, 2}))
        inv = inventory_cluster(node=node, child_solutions={}, graph=graph)

        phys_low_ext = SolvedClusterExtraction({1: (0, 0, 0), 2: (1, 0, 0)}, {}, SolverStatus.OPTIMAL)
        clean_high_ext = SolvedClusterExtraction({1: (0, 0, 0), 2: (3, 0, 0)}, {}, SolverStatus.OPTIMAL)
        conv_cross_ext = SolvedClusterExtraction({1: (0, 0, 0), 2: (4, 0, 0)}, {}, SolverStatus.OPTIMAL)
        dirty_phys_ext = SolvedClusterExtraction({1: (0, 0, 0), 2: (0, 0, 0)}, {}, SolverStatus.FEASIBLE)

        unit_viol = ClearanceViolation(category="corridor_crossing", item_a=0, item_b=1)
        phys_viol = ClearanceViolation(category="parent_room", item_a=1, item_b=2)

        for fallback_mode in ("infeasible", "solver_error", "zero_cuts"):
            form = formulate_cluster_model(inventory=inv)

            def set_stretch(val: float) -> None:
                form.model.s_stretch_1[0].set_value(val)
                form.model.s_stretch_2[0].set_value(0.0)
                form.model.s_stretch_3[0].set_value(0.0)

            solve_step = 0

            def mock_solve(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
                nonlocal solve_step
                solve_step += 1
                if solve_step == 1:
                    set_stretch(0.5)  # obj = 5.0 (crossing physical incumbent)
                    return phys_low_ext
                if solve_step == 2:
                    set_stretch(2.0)  # obj = 20.0 > 5.0 (clean incumbent)
                    return clean_high_ext
                if solve_step == 3:
                    set_stretch(3.0)  # final CONVERGENCE reintroduces unit crossing
                    return conv_cross_ext
                if fallback_mode == "infeasible":
                    raise LayoutInfeasibleError("Infeasible unit crossing")
                if fallback_mode == "solver_error":
                    raise LayoutSolverError("Timeout on unit crossing")
                return dirty_phys_ext

            det_step = 0

            def mock_detect(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
                nonlocal det_step
                det_step += 1
                if det_step == 1:
                    return [unit_viol]
                if det_step == 2:
                    return []
                if det_step == 3:
                    return [unit_viol]
                return [phys_viol]

            inject_returns = [1, 1, 0] if fallback_mode == "zero_cuts" else [1, 1]
            # Tail budget (rem = 1.5 <= 2.0 on step 4) forces solver_error immediate fallback.
            times = (
                [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 58.5]
                if fallback_mode == "solver_error"
                else [float(i) for i in range(15)]
            )

            with (
                patch("time.monotonic", side_effect=times),
                patch.object(form.clearance_builder, "inject_clearance_cuts", side_effect=inject_returns),
                patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
                patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
            ):
                ext = solve_cluster_with_cutting_planes(
                    formulation=form,
                    node=node,
                    total_cluster_budget=60.0,
                )

            assert ext is clean_high_ext, f"Failed for fallback_mode={fallback_mode}"

    def test_pre_unit_convergence_pass_scope_and_low_budget_clean_preservation(self) -> None:
        """Pass 0 and non-CBC passes skip redundant pre-unit convergence; <1s CONVERGENCE preserves best_clean_extraction."""
        from romutil.layout.milp.cluster import SolvedClusterExtraction, solve_cluster_with_cutting_planes

        unit_viol = ClearanceViolation(category="corridor_crossing", item_a=0, item_b=1)
        phys_viol = ClearanceViolation(category="parent_room", item_a=1, item_b=2)

        # Case 1: Pass 0 (max_solutions overridden to None) with OPTIMAL + unit crossing skips pre-unit convergence.
        small_node = SolveTreeNode(node_id="pass0_scope", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({1, 2}))
        form_small = MagicMock()
        form_small.inventory.active_edges = ()
        form_small.clearance_builder.inject_clearance_cuts.return_value = 1

        ext_opt = SolvedClusterExtraction({1: (0, 0, 0), 2: (1, 0, 0)}, {}, SolverStatus.OPTIMAL)
        solve_calls: list[dict[str, Any]] = []

        def mock_solve_pass0(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            solve_calls.append(kwargs)
            return ext_opt

        det_calls = 0

        def mock_detect_pass0(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal det_calls
            det_calls += 1
            return [unit_viol] if det_calls == 1 else []

        with (
            patch("time.monotonic", side_effect=[float(i) for i in range(10)]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_pass0),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect_pass0),
        ):
            ext = solve_cluster_with_cutting_planes(
                formulation=form_small,
                node=small_node,
                options=LayoutOptions(max_solutions=1),
                total_cluster_budget=60.0,
            )

        assert ext is ext_opt
        assert len(solve_calls) == 3  # Pass 0 -> Pass 1 (unit cut) -> final CONVERGENCE (no extra pre-unit pass)
        assert solve_calls[0]["max_solutions"] is None
        assert solve_calls[1]["max_solutions"] == 1

        # Case 2: Non-CBC solver on >20-entity cluster does not treat CBC intermediate_ratio_gap as active relaxation.
        large_node = SolveTreeNode(node_id="non_cbc_scope", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset(range(1, 25)))
        form_glpk = MagicMock()
        form_glpk.inventory.active_edges = ()
        form_glpk.clearance_builder.inject_clearance_cuts.return_value = 1
        solve_calls.clear()
        det_calls = 0

        def mock_detect_glpk(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal det_calls
            det_calls += 1
            if det_calls == 1:
                return [phys_viol]
            if det_calls == 2:
                return [unit_viol]
            return []

        with (
            patch("time.monotonic", side_effect=[float(i) for i in range(10)]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_pass0),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect_glpk),
        ):
            ext_glpk = solve_cluster_with_cutting_planes(
                formulation=form_glpk,
                node=large_node,
                options=LayoutOptions(ratio_gap=0.05),
                solver_name="glpk",
                total_cluster_budget=60.0,
            )

        assert ext_glpk is ext_opt
        assert len(solve_calls) == 4  # Pass 0 -> Pass 1 (phys) -> Pass 2 (unit) -> final CONVERGENCE

        # Case 3: When remaining_budget < 1.0 entering final CONVERGENCE, best_clean_extraction is preserved over higher-obj extraction.
        graph = _make_graph([1, 2], [(1, 2, Direction.east, 1)])
        inv = inventory_cluster(node=small_node, child_solutions={}, graph=graph)
        form_low_rem = formulate_cluster_model(inventory=inv)
        clean_low = SolvedClusterExtraction({1: (0, 0, 0), 2: (2, 0, 0)}, {}, SolverStatus.FEASIBLE)
        conv_bad = SolvedClusterExtraction({1: (0, 0, 0), 2: (0, 0, 0)}, {}, SolverStatus.TIMEOUT)
        clean_high = SolvedClusterExtraction({1: (0, 0, 0), 2: (5, 0, 0)}, {}, SolverStatus.FEASIBLE)

        step = 0

        def mock_solve_low_rem(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal step
            step += 1
            if step == 1:
                form_low_rem.model.s_stretch_1[0].set_value(1.0)
                form_low_rem.model.s_stretch_2[0].set_value(0.0)
                form_low_rem.model.s_stretch_3[0].set_value(0.0)
                return clean_low
            if step == 2:
                return conv_bad
            form_low_rem.model.s_stretch_1[0].set_value(2.0)
            form_low_rem.model.s_stretch_2[0].set_value(0.0)
            form_low_rem.model.s_stretch_3[0].set_value(0.0)
            return clean_high

        det_step = 0

        def mock_detect_low_rem(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal det_step
            det_step += 1
            if det_step == 2:
                return [phys_viol]
            return []

        with (
            # t_start=0, iter0=1, pre-conv1=2, post-phys-cuts=3, iter1=4, pre-conv2=59.5 (rem=0.5 < 1.0)
            patch("time.monotonic", side_effect=[0.0, 1.0, 2.0, 3.0, 4.0, 59.5]),
            patch.object(form_low_rem.clearance_builder, "inject_clearance_cuts", return_value=1),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_low_rem),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect_low_rem),
        ):
            ext_low_rem = solve_cluster_with_cutting_planes(
                formulation=form_low_rem,
                node=small_node,
                options=LayoutOptions(max_solutions=1),
                total_cluster_budget=60.0,
            )

        assert ext_low_rem is clean_low


class TestStagedVerticalShearAndSubBoxTimeout:
    """Verify 3-stage vertical-first shear escalation, capped sheared convergence, and sub-box scaling."""

    def test_staged_vertical_first_shear_escalation_with_infeasible_cuts_and_cleanup(self) -> None:
        """Escalates 0 -> 1 -> 2 with proven_infeasible lower-bound cuts and cleans up on exit."""
        from romutil.layout.milp.cluster import SolvedClusterExtraction, solve_cluster_with_cutting_planes

        node = SolveTreeNode(node_id="staged_shear", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({1, 2, 3}))
        ae_vert = ActiveEdge(
            edge_id="e_vert",
            src=1,
            dst=2,
            direction=(0, 0, 1),
            min_length=1,
            associated_rooms=frozenset({1, 2}),
            associated_children=frozenset(),
            allow_transverse_slack=True,
        )
        ae_horiz = ActiveEdge(
            edge_id="e_horiz",
            src=2,
            dst=3,
            direction=(1, 0, 0),
            min_length=1,
            associated_rooms=frozenset({2, 3}),
            associated_children=frozenset(),
            allow_transverse_slack=True,
        )
        inv = ClusterInventory(
            node=node,
            rooms=(1, 2, 3),
            children=(),
            child_solutions={},
            boundary_ports=frozenset(),
            active_edges=(ae_vert, ae_horiz),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
        )
        form = ClusterFormulation(inventory=inv)

        observed: list[tuple[bool, bool, bool, bool]] = []
        clean_ext = SolvedClusterExtraction({1: (0, 0, 0), 2: (0, 0, 1), 3: (1, 0, 1)}, {}, SolverStatus.OPTIMAL)

        def mock_solve(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            vert_fixed = all(
                v.fixed
                for axis in ("x", "y")
                for v in form._edge_transverse_slack[("e_vert", axis)]
            )
            horiz_fixed = all(v.fixed for v in form._edge_transverse_slack[("e_horiz", "y")])
            has_lb = hasattr(form.model, "transverse_slack_lb")
            has_hlb = hasattr(form.model, "horizontal_transverse_slack_lb")
            observed.append((vert_fixed, horiz_fixed, has_lb, has_hlb))
            if len(observed) == 1:
                raise LayoutInfeasibleError("Stage 0 zero-shear infeasible")
            if len(observed) == 2:
                raise LayoutInfeasibleError("Stage 1 vertical-only shear infeasible")
            return clean_ext

        with (
            patch("time.monotonic", side_effect=[float(i) for i in range(10)]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", return_value=[]),
        ):
            ext = solve_cluster_with_cutting_planes(
                formulation=form,
                node=node,
                total_cluster_budget=30.0,
            )

        assert ext is clean_ext
        assert observed == [
            (True, True, False, False),
            (False, True, True, False),
            (False, False, True, True),
        ]
        # finally: cleans up both temporary lower-bound cuts and leaves all slack variables unfixed
        assert not hasattr(form.model, "transverse_slack_lb")
        assert not hasattr(form.model, "horizontal_transverse_slack_lb")
        assert not any(v.fixed for pair in form._edge_transverse_slack.values() for v in pair)

        # Case 2: Stage 1 (vertical shear) succeeds -> stops at stage 1, finally unlocks remaining horizontal slack
        form_s1 = ClusterFormulation(inventory=inv)
        s1_calls = 0

        def mock_solve_stage1(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal s1_calls
            s1_calls += 1
            if s1_calls == 1:
                raise LayoutInfeasibleError("Stage 0 infeasible")
            assert not any(
                v.fixed
                for axis in ("x", "y")
                for v in form_s1._edge_transverse_slack[("e_vert", axis)]
            )
            assert all(v.fixed for v in form_s1._edge_transverse_slack[("e_horiz", "y")])
            assert hasattr(form_s1.model, "transverse_slack_lb")
            assert not hasattr(form_s1.model, "horizontal_transverse_slack_lb")
            return clean_ext

        with (
            patch("time.monotonic", side_effect=[float(i) for i in range(10)]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_stage1),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", return_value=[]),
        ):
            ext_s1 = solve_cluster_with_cutting_planes(
                formulation=form_s1,
                node=node,
                total_cluster_budget=30.0,
            )

        assert ext_s1 is clean_ext
        assert s1_calls == 2
        assert not hasattr(form_s1.model, "transverse_slack_lb")
        assert not any(v.fixed for pair in form_s1._edge_transverse_slack.values() for v in pair)

    def test_convergence_timeout_capped_only_when_shear_unlocked_mid_solve(self) -> None:
        """CONVERGENCE budget is capped to max(30, base_timeout) only when shear was unlocked mid-solve."""
        from romutil.layout.milp.cluster import SolvedClusterExtraction, solve_cluster_with_cutting_planes

        node = SolveTreeNode(node_id="conv_cap", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({1, 2}))
        ae_horiz = ActiveEdge(
            edge_id="e_horiz",
            src=1,
            dst=2,
            direction=(1, 0, 0),
            min_length=1,
            associated_rooms=frozenset({1, 2}),
            associated_children=frozenset(),
            allow_transverse_slack=True,
        )
        inv = ClusterInventory(
            node=node,
            rooms=(1, 2),
            children=(),
            child_solutions={},
            boundary_ports=frozenset(),
            active_edges=(ae_horiz,),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
        )
        clean_ext = SolvedClusterExtraction({1: (0, 0, 0), 2: (1, 0, 0)}, {}, SolverStatus.OPTIMAL)

        # Case 1: Zero-shear solve (slack_stage == 0) receives full uncapped remaining budget in CONVERGENCE.
        form_zero = ClusterFormulation(inventory=inv)
        timeouts_zero: list[int] = []

        def mock_solve_zero(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            timeouts_zero.append(kwargs["options"].timeout_seconds)
            return clean_ext

        with (
            patch("time.monotonic", side_effect=[0.0, 1.0, 2.0]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_zero),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", return_value=[]),
        ):
            solve_cluster_with_cutting_planes(
                formulation=form_zero,
                node=node,
                options=LayoutOptions(timeout_seconds=10, max_solutions=1),
                total_cluster_budget=120.0,
            )

        assert timeouts_zero == [119, 118]

        # Case 2: Shear unlocked mid-solve (slack_stage > 0) caps CONVERGENCE timeout to max(30, base_timeout) = 30.
        form_sheared = ClusterFormulation(inventory=inv)
        timeouts_sheared: list[int] = []

        def mock_solve_sheared(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            timeouts_sheared.append(kwargs["options"].timeout_seconds)
            if len(timeouts_sheared) == 1:
                raise LayoutInfeasibleError("Force shear unlock")
            return clean_ext

        with (
            patch("time.monotonic", side_effect=[0.0, 1.0, 2.0]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_sheared),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", return_value=[]),
        ):
            solve_cluster_with_cutting_planes(
                formulation=form_sheared,
                node=node,
                options=LayoutOptions(timeout_seconds=10, max_solutions=1),
                total_cluster_budget=120.0,
            )

        # Pass 0 (119s) -> Infeasible -> Retry with shear (119s) -> CONVERGENCE capped to 30s!
        assert timeouts_sheared == [119, 119, 30]

    def test_adaptive_cluster_timeout_accounts_for_sub_boxes(self) -> None:
        """compute_adaptive_cluster_timeout scales with n_sub_boxes // 4 and solve_cluster forwards it."""
        from romutil.layout.milp.cluster import compute_adaptive_cluster_timeout

        node = SolveTreeNode(
            node_id="sb_scale",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset(range(5)),
            children=(
                SolveTreeNode(node_id="c0", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({100})),
                SolveTreeNode(node_id="c1", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({101})),
            ),
        )
        assert compute_adaptive_cluster_timeout(node, n_sub_boxes=0) == 10
        # n_entities = 5 + max(2, 160 // 4) = 45 -> int(10 * (45 / 20)) = 22
        assert compute_adaptive_cluster_timeout(node, n_sub_boxes=160) == 22

        # Verify solve_cluster computes n_sub_boxes from inventory and forwards updated timeout
        c0_sbs = tuple(BoundingBox3D(i * 2, i * 2, 0, 0, 0, 0) for i in range(40))
        c1_sbs = tuple(BoundingBox3D(i * 2, i * 2, 2, 2, 0, 0) for i in range(40))
        c_sols = {
            "c0": NodeSolution("c0", {100: Coord3D(0, 0, 0)}, sub_boxes=c0_sbs),
            "c1": NodeSolution("c1", {101: Coord3D(0, 2, 0)}, sub_boxes=c1_sbs),
        }
        graph = _make_graph([0, 1, 2, 3, 4, 100, 101], [])
        captured_budgets: list[float] = []

        def fake_cutting_planes(*args: Any, **kwargs: Any) -> Any:
            from romutil.layout.milp.cluster import SolvedClusterExtraction

            captured_budgets.append(kwargs["total_cluster_budget"])
            return SolvedClusterExtraction(
                raw_parent_coords={i: (i, 0, 0) for i in range(5)},
                raw_child_offsets={"c0": (0, 5, 0), "c1": (0, 10, 0)},
                solver_status=SolverStatus.OPTIMAL,
            )

        with patch(
            "romutil.layout.milp.cluster.solve_cluster_with_cutting_planes",
            side_effect=fake_cutting_planes,
        ):
            solve_cluster(node=node, child_solutions=c_sols, graph=graph, options=LayoutOptions(timeout_seconds=10))

        # 80 sub-boxes -> n_entities = 5 + max(2, 80 // 4) = 25 -> int(10 * 25 / 20) = 12
        assert captured_budgets == [12.0]

    def test_solve_cluster_sheared_convergence_caps_below_sub_box_scaled_budget(self) -> None:
        """solve_cluster preserves caller base_timeout so sheared CONVERGENCE caps below scaled t_cluster."""
        from romutil.layout.milp.cluster import SolvedClusterExtraction

        node = SolveTreeNode(
            node_id="sb_sheared_cap",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset(range(1, 11)),
            children=(
                SolveTreeNode(
                    node_id="c0",
                    node_type=TreeNodeType.SERIES_LOOP,
                    rooms=frozenset({100}),
                    metadata={"cut_type": CutType.SPLIT_PAIR, "poles": (1, 2), "cut_contract": SplitPairCut(poles=(1, 2))},
                ),
                SolveTreeNode(node_id="c1", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({101})),
            ),
        )
        c0_sbs = tuple(BoundingBox3D(i * 2, i * 2, 10, 10, 0, 0) for i in range(140))
        c1_sbs = tuple(BoundingBox3D(i * 2, i * 2, 20, 20, 0, 0) for i in range(140))
        c_sols = {
            "c0": NodeSolution(
                "c0",
                {100: Coord3D(0, 10, 0)},
                port_coordinates={1: Coord3D(0, 0, 0), 2: Coord3D(2, 0, 0)},
                sub_boxes=c0_sbs,
            ),
            "c1": NodeSolution("c1", {101: Coord3D(0, 20, 0)}, sub_boxes=c1_sbs),
        }
        graph = _make_graph([*range(1, 11), 100, 101], [(1, 2, Direction.east, 1)])
        clean_ext = SolvedClusterExtraction(
            raw_parent_coords={i: (i, 0, 0) for i in range(1, 11)},
            raw_child_offsets={"c0": (0, 0, 0), "c1": (0, 30, 0)},
            solver_status=SolverStatus.OPTIMAL,
        )
        recorded_timeouts: list[int] = []

        def mock_solve(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            recorded_timeouts.append(kwargs["options"].timeout_seconds)
            if len(recorded_timeouts) == 1:
                raise LayoutInfeasibleError("Trigger shear unlock mid-solve")
            return clean_ext

        with (
            patch("time.monotonic", side_effect=[0.0, 1.0, 2.0]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", return_value=[]),
        ):
            solve_cluster(
                node=node,
                child_solutions=c_sols,
                graph=graph,
                options=LayoutOptions(timeout_seconds=10, max_solutions=1),
            )

        # n_sub_boxes=280 -> n_entities=10 + 70 = 80 -> t_cluster = 40s (rem=39, 38).
        # Caller base_timeout=10s is preserved so sheared CONVERGENCE caps at max(30, 10) = 30s < 38s.
        assert recorded_timeouts == [39, 39, 30]


class TestLexicographicShearedStretchPolishCluster:
    """Verify lexicographic fixed-shear pure-stretch polishing during cluster convergence."""

    @staticmethod
    def _build_triangle_sheared_formulation(
        *,
        w_transverse: float | None = 1_000_000.0,
    ) -> tuple[SolveTreeNode, ClusterFormulation]:
        node = SolveTreeNode(
            node_id="sheared_polish_tri",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2, 3}),
        )
        edges = (
            ActiveEdge(
                edge_id="e12",
                src=1,
                dst=2,
                direction=(1, 0, 0),
                min_length=1,
                associated_rooms=frozenset({1, 2}),
                associated_children=frozenset(),
                allow_transverse_slack=False,
            ),
            ActiveEdge(
                edge_id="e23",
                src=2,
                dst=3,
                direction=(0, 1, 0),
                min_length=1,
                associated_rooms=frozenset({2, 3}),
                associated_children=frozenset(),
                allow_transverse_slack=False,
            ),
            ActiveEdge(
                edge_id="e13",
                src=1,
                dst=3,
                direction=(0, 1, 0),
                min_length=1,
                associated_rooms=frozenset({1, 3}),
                associated_children=frozenset(),
                allow_transverse_slack=True,
            ),
        )
        inv = ClusterInventory(
            node=node,
            rooms=(1, 2, 3),
            children=(),
            child_solutions={},
            boundary_ports=frozenset(),
            active_edges=edges,
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
        )
        return node, ClusterFormulation(inventory=inv, w_transverse=w_transverse)

    def test_run_convergence_solve_activates_fixed_shear_polish_on_sheared_formulation(self) -> None:
        """_run_convergence_solve enables fixed-shear pure-stretch polish only with sheared ClusterFormulation."""
        from romutil.layout.milp.cluster import SolvedClusterExtraction, _run_convergence_solve

        _node, form = self._build_triangle_sheared_formulation()
        form.unlock_transverse_slack()
        ref_ext = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 1, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )
        observed_states: list[tuple[bool, bool, bool, int | None, int | None]] = []

        def mock_solve(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            sp, sm = form._edge_transverse_slack[("e13", "x")]
            observed_states.append(
                (
                    hasattr(form.model, "_stretch_polish_obj"),
                    bool(form.model.obj.active),
                    bool(sp.fixed and sm.fixed),
                    sp.value,
                    sm.value,
                )
            )
            return ref_ext

        with patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve):
            _run_convergence_solve(
                formulation=form,
                options=LayoutOptions(timeout_seconds=10),
                solver_name="cbc",
                ratio_gap=0.05,
                remaining_budget=10.0,
                reference_extraction=ref_ext,
            )
            # Without reference_extraction, polish is not triggered
            _run_convergence_solve(
                formulation=form,
                options=LayoutOptions(timeout_seconds=10),
                solver_name="cbc",
                ratio_gap=0.05,
                remaining_budget=10.0,
                reference_extraction=None,
            )
            # Non-ClusterFormulation mock skips polish safely
            mock_form = MagicMock()
            _run_convergence_solve(
                formulation=mock_form,
                options=LayoutOptions(timeout_seconds=10),
                solver_name="cbc",
                ratio_gap=0.05,
                remaining_budget=10.0,
                reference_extraction=ref_ext,
            )

        assert observed_states[0] == (True, False, True, 1, 0)
        assert observed_states[1] == (False, True, False, 1, 0)
        assert not hasattr(form.model, "_stretch_polish_obj")
        assert form.model.obj.active
        sp, sm = form._edge_transverse_slack[("e13", "x")]
        assert not sp.fixed and not sm.fixed

    def test_cutting_planes_invokes_stretch_polish_on_iter0_escalation_and_pre_unit_convergence(self) -> None:
        """Polishes stretch on iter-0 shear escalation CONVERGENCE and pre-unit-crossing CONVERGENCE."""
        from romutil.layout.milp.cluster import (
            SolvedClusterExtraction,
            _extract_objective_value,
            solve_cluster_with_cutting_planes,
        )

        # Case 1: Iteration 0 escalates to nonzero shear with zero collisions -> enters CONVERGENCE
        # with fixed-shear stretch polish, beating unpolished incumbent via _extract_objective_value.
        node_c1, form_c1 = self._build_triangle_sheared_formulation(w_transverse=1_000_000.0)
        unpol_ext = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (3, 0, 0), 3: (3, 1, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )
        pol_ext = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (3, 0, 0), 3: (3, 1, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )
        c1_calls = 0
        c1_polish_active: list[bool] = []

        def _set_stretch(form: ClusterFormulation, s1_edge0: float) -> None:
            for idx in range(3):
                form.model.s_stretch_1[idx].set_value(s1_edge0 if idx == 0 else 0.0)
                form.model.s_stretch_2[idx].set_value(0.0)
                form.model.s_stretch_3[idx].set_value(0.0)

        def mock_solve_c1(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal c1_calls
            c1_calls += 1
            if c1_calls == 1:
                raise LayoutInfeasibleError("Stage 0 infeasible")
            is_polished = hasattr(form_c1.model, "_stretch_polish_obj")
            c1_polish_active.append(is_polished)
            sp, sm = form_c1._edge_transverse_slack[("e13", "x")]
            if c1_calls == 2:
                assert not is_polished
                assert hasattr(form_c1.model, "transverse_slack_lb")
                assert form_c1.model.transverse_slack_lb.active
                _set_stretch(form_c1, 2.0)
                sp.set_value(3.0)
                sm.set_value(0.0)
                return unpol_ext
            assert is_polished
            assert not form_c1.model.obj.active
            assert not form_c1.model.transverse_slack_lb.active
            assert sp.fixed and sp.value == 3 and sm.fixed and sm.value == 0
            _set_stretch(form_c1, 0.5)
            return pol_ext

        with (
            patch("time.monotonic", side_effect=[0.0, 1.0, 2.0]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_c1),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", return_value=[]),
        ):
            ext_c1 = solve_cluster_with_cutting_planes(
                formulation=form_c1,
                node=node_c1,
                options=LayoutOptions(timeout_seconds=10),
                total_cluster_budget=60.0,
            )

        assert ext_c1 is pol_ext
        assert c1_polish_active == [False, True]
        assert _extract_objective_value(form_c1) == pytest.approx(5.0 + 1_000_000.0 * 3.0)
        assert form_c1.model.obj.active
        assert not hasattr(form_c1.model, "_stretch_polish_obj")
        assert not hasattr(form_c1.model, "transverse_slack_lb")

        # Case 2: Pre-unit-crossing CONVERGENCE inside CROSSING_CLEARANCE activates fixed-shear polish.
        node_c2, form_c2 = self._build_triangle_sheared_formulation(w_transverse=1_000_000.0)
        phys_ext = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 1, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )
        cross_ext = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (2, 0, 0), 3: (2, 1, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.FEASIBLE,
        )
        clean_ext = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (2, 0, 0), 3: (2, 1, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )
        phys_viol = ClearanceViolation(category="parent_room", item_a=1, item_b=2)
        unit_viol = ClearanceViolation(category="corridor_crossing", item_a=0, item_b=1)

        c2_solve_calls = 0
        c2_polish_flags: list[bool] = []

        def mock_solve_c2(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal c2_solve_calls
            c2_solve_calls += 1
            if c2_solve_calls == 1:
                raise LayoutInfeasibleError("Stage 0 infeasible")
            is_polished = hasattr(form_c2.model, "_stretch_polish_obj")
            c2_polish_flags.append(is_polished)
            if c2_solve_calls == 2:
                return phys_ext
            if c2_solve_calls == 3:
                return cross_ext
            sp, sm = form_c2._edge_transverse_slack[("e13", "x")]
            assert is_polished
            assert not form_c2.model.obj.active
            assert sp.fixed and sp.value == 2 and sm.fixed and sm.value == 0
            _set_stretch(form_c2, 1.0)
            return clean_ext

        c2_det_calls = 0

        def mock_detect_c2(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal c2_det_calls
            c2_det_calls += 1
            if c2_det_calls == 1:
                return [phys_viol]
            if c2_det_calls == 2:
                return [unit_viol]
            return []

        with (
            patch("time.monotonic", side_effect=[float(i) for i in range(10)]),
            patch.object(form_c2.clearance_builder, "inject_clearance_cuts", return_value=1),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_c2),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect_c2),
        ):
            ext_c2 = solve_cluster_with_cutting_planes(
                formulation=form_c2,
                node=node_c2,
                options=LayoutOptions(timeout_seconds=10, max_solutions=1),
                total_cluster_budget=60.0,
            )

        assert ext_c2 is clean_ext
        assert c2_polish_flags == [False, False, True]
        assert _extract_objective_value(form_c2) == pytest.approx(10.0 + 1_000_000.0 * 2.0)

    def test_real_cbc_sheared_cluster_polishes_stretch_despite_large_w_transverse(self) -> None:
        """Real CBC sheared cluster polishes suboptimal stretch where w_transverse swamps ratio_gap."""
        import os

        import pyomo.environ as pyo

        from romutil.layout.milp.clearance import detect_cluster_collisions
        from romutil.layout.milp.cluster import (
            _build_cbc_solver_options,
            _extract_objective_value,
            solve_cluster_with_cutting_planes,
        )

        rooms = (1, 2, 3, 4, 5, 6, 7, 8)
        edges = (
            ActiveEdge("e12", 1, 2, (1, 0, 0), 1, frozenset({1, 2}), frozenset(), allow_transverse_slack=False),
            ActiveEdge("e23", 2, 3, (0, 1, 0), 1, frozenset({2, 3}), frozenset(), allow_transverse_slack=False),
            ActiveEdge("e13", 1, 3, (0, 1, 0), 1, frozenset({1, 3}), frozenset(), allow_transverse_slack=True),
            ActiveEdge("e34", 3, 4, (1, 0, 0), 1, frozenset({3, 4}), frozenset(), allow_transverse_slack=False),
            ActiveEdge("e45", 4, 5, (0, -1, 0), 2, frozenset({4, 5}), frozenset(), allow_transverse_slack=False),
            ActiveEdge("e16", 1, 6, (0, -1, 0), 1, frozenset({1, 6}), frozenset(), allow_transverse_slack=False),
            ActiveEdge("e67", 6, 7, (1, 0, 0), 10, frozenset({6, 7}), frozenset(), allow_transverse_slack=False),
            ActiveEdge("e78", 7, 8, (0, 1, 0), 1, frozenset({7, 8}), frozenset(), allow_transverse_slack=False),
        )
        node = SolveTreeNode(
            node_id="real_cbc_sheared_polish",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset(rooms),
        )
        inv = ClusterInventory(
            node=node,
            rooms=rooms,
            children=(),
            child_solutions={},
            boundary_ports=frozenset(),
            active_edges=edges,
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
        )

        # Baseline single-pass CBC solve with w_transverse=1e6 stops within ratio_gap=0.05 at stretch=20.
        form_unpol = ClusterFormulation(inventory=inv, w_transverse=1_000_000.0)
        form_unpol.apply_clearances()
        form_unpol.unlock_transverse_slack()
        unpol_ext = solve_and_extract(
            formulation=form_unpol,
            options=LayoutOptions(timeout_seconds=10, ratio_gap=0.05),
            solver_options=_build_cbc_solver_options(
                ratio_gap=0.05,
                threads=min(4, os.cpu_count() or 1),
            ),
        )
        unpol_stretch = float(pyo.value(form_unpol._stretch_expr))
        unpol_obj = _extract_objective_value(form_unpol)
        assert unpol_ext.solver_status == SolverStatus.OPTIMAL
        assert unpol_obj is not None

        # Cutting-plane solver escalates on iter 0 and polishes pure stretch in CONVERGENCE down to 10.
        form_pol = ClusterFormulation(inventory=inv, w_transverse=1_000_000.0)
        form_pol.apply_clearances()
        pol_ext = solve_cluster_with_cutting_planes(
            formulation=form_pol,
            node=node,
            options=LayoutOptions(timeout_seconds=10, ratio_gap=0.05),
            total_cluster_budget=15.0,
        )
        pol_stretch = float(pyo.value(form_pol._stretch_expr))
        pol_obj = _extract_objective_value(form_pol)

        assert pol_ext.solver_status == SolverStatus.OPTIMAL
        assert detect_cluster_collisions(form_pol, pol_ext) == []
        assert pol_stretch < unpol_stretch
        assert pol_stretch == pytest.approx(10.0)
        assert pol_obj is not None
        assert pol_obj == pytest.approx(pol_stretch + 1_000_000.0)
        assert pol_obj < unpol_obj
        assert not hasattr(form_pol.model, "_stretch_polish_obj")
        assert form_pol.model.obj.active
        assert not hasattr(form_pol.model, "transverse_slack_lb")
        assert not any(v.fixed for pair in form_pol._edge_transverse_slack.values() for v in pair)



class TestLargeClusterBoundedStage1AndIterativePolish:
    """Verify bounded Stage-1 vertical shear and iterative fixed-shear polish on >20-entity clusters."""

    @staticmethod
    def _build_large_mixed_slack_formulation(
        *,
        n_rooms: int = 22,
        coord_unit: int = 1,
        w_transverse: float = 1_000_000.0,
    ) -> tuple[SolveTreeNode, ClusterFormulation]:
        rooms = tuple(range(1, n_rooms + 1))
        node = SolveTreeNode(
            node_id=f"large_mixed_{n_rooms}_cu{coord_unit}",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset(rooms),
        )
        ae_vert = ActiveEdge(
            edge_id="e_vert",
            src=1,
            dst=2,
            direction=(0, 0, 1),
            min_length=1,
            associated_rooms=frozenset({1, 2}),
            associated_children=frozenset(),
            allow_transverse_slack=True,
        )
        ae_horiz = ActiveEdge(
            edge_id="e_horiz",
            src=2,
            dst=3,
            direction=(1, 0, 0),
            min_length=1,
            associated_rooms=frozenset({2, 3}),
            associated_children=frozenset(),
            allow_transverse_slack=True,
        )
        chain_edges = tuple(
            ActiveEdge(
                edge_id=f"e_{i}_{i + 1}",
                src=i,
                dst=i + 1,
                direction=(1, 0, 0),
                min_length=1,
                associated_rooms=frozenset({i, i + 1}),
                associated_children=frozenset(),
                allow_transverse_slack=False,
            )
            for i in range(3, n_rooms)
        )
        inv = ClusterInventory(
            node=node,
            rooms=rooms,
            children=(),
            child_solutions={},
            boundary_ports=frozenset(),
            active_edges=(ae_vert, ae_horiz, *chain_edges),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            coord_unit=coord_unit,
        )
        return node, ClusterFormulation(inventory=inv, w_transverse=w_transverse)

    @staticmethod
    def _set_stretch(form: ClusterFormulation, s1_edge0: float, s2_edge0: float = 0.0) -> None:
        for idx in form.model.s_stretch_1:
            form.model.s_stretch_1[idx].set_value(s1_edge0 if idx == 0 else 0.0)
            form.model.s_stretch_2[idx].set_value(s2_edge0 if idx == 0 else 0.0)
            form.model.s_stretch_3[idx].set_value(0.0)

    def test_large_cluster_stage1_bounds_vertical_shear_before_unbounded_stage1_and_stage2(self) -> None:
        """Large (>20) clusters cap Stage-1 vertical shear to 4*coord_unit, then relax to unbounded Stage 1 before Stage 2."""
        import pyomo.environ as pyo

        from romutil.layout.milp.cluster import SolvedClusterExtraction, solve_cluster_with_cutting_planes

        zero_shear_coords = {1: (0, 0, 0), 2: (0, 0, 1), **{r: (r - 2, 0, 1) for r in range(3, 23)}}
        clean_ext = SolvedClusterExtraction(zero_shear_coords, {}, SolverStatus.OPTIMAL)

        for coord_unit in (1, 2):
            node, form = self._build_large_mixed_slack_formulation(n_rooms=22, coord_unit=coord_unit)
            observed: list[tuple[bool, bool, bool, bool, bool, int | None]] = []

            def mock_solve(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
                vert_fixed = all(
                    v.fixed
                    for axis in ("x", "y")
                    for v in form._edge_transverse_slack[("e_vert", axis)]
                )
                horiz_fixed = all(v.fixed for v in form._edge_transverse_slack[("e_horiz", "y")])
                has_lb = hasattr(form.model, "transverse_slack_lb")
                has_hlb = hasattr(form.model, "horizontal_transverse_slack_lb")
                has_ub = hasattr(form.model, "transverse_slack_ub")
                ub_val = int(pyo.value(form.model.transverse_slack_ub.upper)) if has_ub else None
                observed.append((vert_fixed, horiz_fixed, has_lb, has_hlb, has_ub, ub_val))
                if len(observed) == 1:
                    raise LayoutInfeasibleError("Stage 0 zero-shear infeasible")
                if len(observed) == 2:
                    raise LayoutInfeasibleError("Bounded Stage 1 infeasible")
                if len(observed) == 3:
                    raise LayoutInfeasibleError("Unbounded Stage 1 infeasible")
                return clean_ext

            with (
                patch("time.monotonic", side_effect=[float(i) for i in range(10)]),
                patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
                patch("romutil.layout.milp.cluster.detect_cluster_collisions", return_value=[]),
            ):
                ext = solve_cluster_with_cutting_planes(
                    formulation=form,
                    node=node,
                    total_cluster_budget=30.0,
                )

            assert ext is clean_ext
            assert observed == [
                (True, True, False, False, False, None),
                (False, True, True, False, True, 4 * coord_unit),
                (False, True, True, False, False, None),
                (False, False, True, True, False, None),
            ]
            assert not hasattr(form.model, "transverse_slack_ub")
            assert not hasattr(form.model, "transverse_slack_lb")
            assert not hasattr(form.model, "horizontal_transverse_slack_lb")
            assert not any(v.fixed for pair in form._edge_transverse_slack.values() for v in pair)

        # Also verify cleanup when bounded Stage 1 succeeds directly without relaxing to Stage 2
        node_b1, form_b1 = self._build_large_mixed_slack_formulation(n_rooms=22, coord_unit=2)
        b1_seen_ub: list[int | None] = []

        def mock_solve_b1(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            if not b1_seen_ub:
                b1_seen_ub.append(None)
                raise LayoutInfeasibleError("Stage 0 infeasible")
            assert hasattr(form_b1.model, "transverse_slack_ub")
            b1_seen_ub.append(int(pyo.value(form_b1.model.transverse_slack_ub.upper)))
            return clean_ext

        with (
            patch("time.monotonic", side_effect=[float(i) for i in range(10)]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_b1),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", return_value=[]),
        ):
            ext_b1 = solve_cluster_with_cutting_planes(
                formulation=form_b1,
                node=node_b1,
                total_cluster_budget=30.0,
            )

        assert ext_b1 is clean_ext
        assert b1_seen_ub == [None, 8]
        assert not hasattr(form_b1.model, "transverse_slack_ub")
        assert not hasattr(form_b1.model, "transverse_slack_lb")
        assert not any(v.fixed for pair in form_b1._edge_transverse_slack.values() for v in pair)

    def test_iterative_polish_clears_compact_collisions_escalates_timeout_and_skips_redundant_phase2(self) -> None:
        """Large sheared _run_convergence_solve clears compact collisions, escalates Phase 1 timeout, and refines in Phase 2."""
        import os

        from romutil.layout.milp.cluster import (
            SolvedClusterExtraction,
            _extract_objective_value,
            _run_convergence_solve,
        )

        node, form = self._build_large_mixed_slack_formulation(n_rooms=22)
        form.unlock_vertical_transverse_slack()
        sheared_coords = {1: (0, 0, 0), 2: (1, 0, 1), **{r: (r - 1, 0, 1) for r in range(3, 23)}}
        ref_ext = SolvedClusterExtraction(sheared_coords, {}, SolverStatus.FEASIBLE)
        coll_ext = SolvedClusterExtraction(sheared_coords, {}, SolverStatus.FEASIBLE)
        phase1_clean = SolvedClusterExtraction(sheared_coords, {}, SolverStatus.FEASIBLE)
        phase2_clean = SolvedClusterExtraction(sheared_coords, {}, SolverStatus.OPTIMAL)
        phys_viol = ClearanceViolation(category="parent_room", item_a=1, item_b=3)

        calls: list[tuple[int, float, int, bool]] = []
        solve_step = 0

        def mock_solve(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal solve_step
            solve_step += 1
            sopts = kwargs["solver_options"]
            calls.append(
                (
                    kwargs["options"].timeout_seconds,
                    sopts["ratioGap"],
                    sopts["threads"],
                    hasattr(form.model, "_stretch_polish_obj"),
                )
            )
            if solve_step == 1:
                raise LayoutSolverError("Phase 1 15s timeout")
            if solve_step == 2:
                self._set_stretch(form, 3.0)
                return coll_ext
            if solve_step == 3:
                self._set_stretch(form, 2.0)
                return phase1_clean
            self._set_stretch(form, 0.5)
            return phase2_clean

        det_step = 0

        def mock_detect(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal det_step
            det_step += 1
            if det_step == 1:
                return [phys_viol]
            return []

        with (
            patch("time.monotonic", side_effect=[0.0, 0.0, 15.0, 15.0, 20.0, 22.0]),
            patch.object(form.clearance_builder, "inject_clearance_cuts", return_value=1) as mock_inject,
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
        ):
            res = _run_convergence_solve(
                formulation=form,
                options=LayoutOptions(timeout_seconds=60),
                solver_name="cbc",
                ratio_gap=0.05,
                remaining_budget=60.0,
                reference_extraction=ref_ext,
            )

        assert res is phase2_clean
        assert calls == [
            (15, 0.20, 1, True),
            (30, 0.20, 1, True),
            (30, 0.20, 1, True),
            (38, 0.05, min(4, os.cpu_count() or 1), True),
        ]
        mock_inject.assert_called_once_with([phys_viol], extraction=coll_ext)
        assert _extract_objective_value(form) == pytest.approx(5.0 + 1_000_000.0)
        assert form.model.obj.active
        assert not hasattr(form.model, "_stretch_polish_obj")

        # Phase 1 OPTIMAL with ratio_gap >= 0.20 skips redundant Phase 2
        solve_step_skip = 0

        def mock_solve_skip(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal solve_step_skip
            solve_step_skip += 1
            self._set_stretch(form, 1.0)
            return phase2_clean

        with (
            patch("time.monotonic", side_effect=[0.0, 0.0]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_skip),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", return_value=[]),
        ):
            res_skip = _run_convergence_solve(
                formulation=form,
                options=LayoutOptions(timeout_seconds=60),
                solver_name="cbc",
                ratio_gap=0.20,
                remaining_budget=60.0,
                reference_extraction=ref_ext,
            )

        assert res_skip is phase2_clean
        assert solve_step_skip == 1

        # Cluster with <= 20 entities stays on single-pass polish without calling time.monotonic
        _small_node, small_form = self._build_large_mixed_slack_formulation(n_rooms=20)
        small_form.unlock_vertical_transverse_slack()
        small_coords = {1: (0, 0, 0), 2: (1, 0, 1), **{r: (r - 1, 0, 1) for r in range(3, 21)}}
        small_ref = SolvedClusterExtraction(small_coords, {}, SolverStatus.FEASIBLE)
        with (
            patch("time.monotonic", side_effect=AssertionError("unexpected time.monotonic call")),
            patch("romutil.layout.milp.cluster.solve_and_extract", return_value=small_ref) as mock_small,
        ):
            res_small = _run_convergence_solve(
                formulation=small_form,
                options=LayoutOptions(timeout_seconds=30),
                solver_name="cbc",
                ratio_gap=0.05,
                remaining_budget=30.0,
                reference_extraction=small_ref,
            )
        assert res_small is small_ref
        assert mock_small.call_count == 1

    def test_iterative_polish_restores_stretch_snapshot_when_phase2_fails_collides_or_regresses(self) -> None:
        """Phase 2 failures, unresolvable collisions, or stretch regressions restore Phase-1 stretch snapshot."""
        from romutil.layout.milp.cluster import (
            SolvedClusterExtraction,
            _extract_objective_value,
            _run_convergence_solve,
        )

        sheared_coords = {1: (0, 0, 0), 2: (1, 0, 1), **{r: (r - 1, 0, 1) for r in range(3, 23)}}
        ref_ext = SolvedClusterExtraction(sheared_coords, {}, SolverStatus.FEASIBLE)
        phase1_clean = SolvedClusterExtraction(sheared_coords, {}, SolverStatus.FEASIBLE)
        phase2_cand = SolvedClusterExtraction(sheared_coords, {}, SolverStatus.OPTIMAL)
        phys_viol = ClearanceViolation(category="parent_room", item_a=1, item_b=3)

        # Case A: Phase 2 collides with 0 cuts injectable after mutating stretch vars
        _node_a, form_a = self._build_large_mixed_slack_formulation(n_rooms=22)
        form_a.unlock_vertical_transverse_slack()
        step_a = 0

        def mock_solve_a(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal step_a
            step_a += 1
            if step_a == 1:
                self._set_stretch(form_a, 1.0)
                return phase1_clean
            self._set_stretch(form_a, 2.0, 3.0)
            return phase2_cand

        det_a = 0

        def mock_detect_a(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal det_a
            det_a += 1
            return [] if det_a == 1 else [phys_viol]

        with (
            patch("time.monotonic", side_effect=[0.0, 0.0, 1.0]),
            patch.object(form_a.clearance_builder, "inject_clearance_cuts", return_value=0),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_a),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect_a),
        ):
            res_a = _run_convergence_solve(
                formulation=form_a,
                options=LayoutOptions(timeout_seconds=60),
                solver_name="cbc",
                ratio_gap=0.05,
                remaining_budget=60.0,
                reference_extraction=ref_ext,
            )
        assert res_a is phase1_clean
        assert _extract_objective_value(form_a) == pytest.approx(10.0 + 1_000_000.0)

        # Case B: Phase 2 raises LayoutSolverError after mutating stretch vars
        _node_b, form_b = self._build_large_mixed_slack_formulation(n_rooms=22)
        form_b.unlock_vertical_transverse_slack()
        step_b = 0

        def mock_solve_b(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal step_b
            step_b += 1
            if step_b == 1:
                self._set_stretch(form_b, 1.0)
                return phase1_clean
            self._set_stretch(form_b, 2.0, 2.0)
            raise LayoutSolverError("Phase 2 timeout")

        with (
            patch("time.monotonic", side_effect=[0.0, 0.0, 1.0]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_b),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", return_value=[]),
        ):
            res_b = _run_convergence_solve(
                formulation=form_b,
                options=LayoutOptions(timeout_seconds=60),
                solver_name="cbc",
                ratio_gap=0.05,
                remaining_budget=60.0,
                reference_extraction=ref_ext,
            )
        assert res_b is phase1_clean
        assert _extract_objective_value(form_b) == pytest.approx(10.0 + 1_000_000.0)

        # Case C: Phase 2 returns clean candidate with strictly worse stretch
        _node_c, form_c = self._build_large_mixed_slack_formulation(n_rooms=22)
        form_c.unlock_vertical_transverse_slack()
        step_c = 0

        def mock_solve_c(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal step_c
            step_c += 1
            if step_c == 1:
                self._set_stretch(form_c, 1.0)
                return phase1_clean
            self._set_stretch(form_c, 2.0)
            return phase2_cand

        with (
            patch("time.monotonic", side_effect=[0.0, 0.0, 1.0]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_c),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", return_value=[]),
        ):
            res_c = _run_convergence_solve(
                formulation=form_c,
                options=LayoutOptions(timeout_seconds=60),
                solver_name="cbc",
                ratio_gap=0.05,
                remaining_budget=60.0,
                reference_extraction=ref_ext,
            )
        assert res_c is phase1_clean
        assert _extract_objective_value(form_c) == pytest.approx(10.0 + 1_000_000.0)

    def test_iterative_polish_failure_raises_and_cutting_planes_preserves_verified_incumbent(self) -> None:
        """Iterative polish raises LayoutSolverError when no clean candidate exists so cutting planes keeps its incumbent."""
        from romutil.layout.milp.cluster import (
            SolvedClusterExtraction,
            _run_convergence_solve,
            solve_cluster_with_cutting_planes,
        )

        sheared_coords = {1: (0, 0, 0), 2: (1, 0, 1), **{r: (r - 1, 0, 1) for r in range(3, 23)}}
        ref_ext = SolvedClusterExtraction(sheared_coords, {}, SolverStatus.FEASIBLE)
        phys_viol = ClearanceViolation(category="parent_room", item_a=1, item_b=3)

        # Direct call raises LayoutSolverError when Phase 1 finds no clean candidate and restores model state
        _node_err, form_err = self._build_large_mixed_slack_formulation(n_rooms=22)
        form_err.unlock_vertical_transverse_slack()
        with (
            patch("time.monotonic", side_effect=[0.0, 0.0]),
            patch.object(form_err.clearance_builder, "inject_clearance_cuts", return_value=0),
            patch("romutil.layout.milp.cluster.solve_and_extract", return_value=ref_ext),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", return_value=[phys_viol]),
            pytest.raises(LayoutSolverError, match="did not find a clean candidate within budget"),
        ):
            _run_convergence_solve(
                formulation=form_err,
                options=LayoutOptions(timeout_seconds=30),
                solver_name="cbc",
                ratio_gap=0.05,
                remaining_budget=30.0,
                reference_extraction=ref_ext,
            )
        assert form_err.model.obj.active
        assert not hasattr(form_err.model, "_stretch_polish_obj")
        assert not any(v.fixed for pair in form_err._edge_transverse_slack.values() for v in pair)

        # End-to-end cutting-planes preserves clean Stage-1 incumbent when iterative polish fails
        node_cp, form_cp = self._build_large_mixed_slack_formulation(n_rooms=22)
        stage1_incumbent = SolvedClusterExtraction(sheared_coords, {}, SolverStatus.FEASIBLE)
        cp_solve_step = 0

        def mock_solve_cp(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal cp_solve_step
            cp_solve_step += 1
            if cp_solve_step == 1:
                raise LayoutInfeasibleError("Stage 0 zero-shear infeasible")
            if cp_solve_step == 2:
                self._set_stretch(form_cp, 2.0)
                return stage1_incumbent
            # Inside iterative polish Phase 1
            assert hasattr(form_cp.model, "_stretch_polish_obj")
            assert not form_cp.model.transverse_slack_ub.active
            return ref_ext

        cp_det_step = 0

        def mock_detect_cp(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal cp_det_step
            cp_det_step += 1
            if cp_det_step == 1:
                return []
            return [phys_viol]

        with (
            patch("time.monotonic", side_effect=[0.0, 1.0, 2.0, 2.0, 3.0]),
            patch.object(form_cp.clearance_builder, "inject_clearance_cuts", return_value=0),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_cp),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect_cp),
        ):
            res_cp = solve_cluster_with_cutting_planes(
                formulation=form_cp,
                node=node_cp,
                options=LayoutOptions(timeout_seconds=15),
                total_cluster_budget=60.0,
            )

        assert res_cp is stage1_incumbent
        assert cp_solve_step == 3
        assert form_cp.model.obj.active
        assert not hasattr(form_cp.model, "_stretch_polish_obj")
        assert not hasattr(form_cp.model, "transverse_slack_ub")
        assert not hasattr(form_cp.model, "transverse_slack_lb")
        assert not any(v.fixed for pair in form_cp._edge_transverse_slack.values() for v in pair)

    def test_iterative_polish_edge_branches_and_phase2_cut_retry(self) -> None:
        """Covers inactive polish fallback, Phase 1/2 budget bounds, infeasible break, and Phase 2 cut retry."""
        from contextlib import nullcontext

        from romutil.layout.milp.cluster import (
            SolvedClusterExtraction,
            _extract_objective_value,
            _run_convergence_solve,
        )

        sheared_coords = {1: (0, 0, 0), 2: (1, 0, 1), **{r: (r - 1, 0, 1) for r in range(3, 23)}}
        ref_ext = SolvedClusterExtraction(sheared_coords, {}, SolverStatus.FEASIBLE)
        phase1_clean = SolvedClusterExtraction(sheared_coords, {}, SolverStatus.FEASIBLE)
        phase2_coll = SolvedClusterExtraction(sheared_coords, {}, SolverStatus.FEASIBLE)
        phase2_clean = SolvedClusterExtraction(sheared_coords, {}, SolverStatus.OPTIMAL)
        phys_viol = ClearanceViolation(category="parent_room", item_a=1, item_b=3)

        # 1. Inactive polish context executes standard single-pass solve_and_extract
        _node_inact, form_inact = self._build_large_mixed_slack_formulation(n_rooms=22)
        form_inact.unlock_vertical_transverse_slack()
        with (
            patch.object(form_inact, "fixed_transverse_slack_stretch_polish", return_value=nullcontext(False)),
            patch("romutil.layout.milp.cluster.solve_and_extract", return_value=ref_ext) as mock_inact,
        ):
            res_inact = _run_convergence_solve(
                formulation=form_inact,
                options=LayoutOptions(timeout_seconds=20),
                solver_name="cbc",
                ratio_gap=0.05,
                remaining_budget=20.0,
                reference_extraction=ref_ext,
            )
        assert res_inact is ref_ext
        assert mock_inact.call_count == 1

        # 2. Phase 1 breaks when remaining_budget < 2.0
        _node_low, form_low = self._build_large_mixed_slack_formulation(n_rooms=22)
        form_low.unlock_vertical_transverse_slack()
        with (
            patch("time.monotonic", side_effect=[0.0, 0.0]),
            pytest.raises(LayoutSolverError, match="did not find a clean candidate"),
        ):
            _run_convergence_solve(
                formulation=form_low,
                options=LayoutOptions(timeout_seconds=1),
                solver_name="cbc",
                ratio_gap=0.05,
                remaining_budget=1.5,
                reference_extraction=ref_ext,
            )

        # 3. Phase 1 breaks immediately on LayoutInfeasibleError and when pass_to >= rem on LayoutSolverError
        _node_inf, form_inf = self._build_large_mixed_slack_formulation(n_rooms=22)
        form_inf.unlock_vertical_transverse_slack()
        with (
            patch("time.monotonic", side_effect=[0.0, 0.0]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=LayoutInfeasibleError("Fixed infeasible")),
            pytest.raises(LayoutSolverError, match="did not find a clean candidate"),
        ):
            _run_convergence_solve(
                formulation=form_inf,
                options=LayoutOptions(timeout_seconds=20),
                solver_name="cbc",
                ratio_gap=0.05,
                remaining_budget=20.0,
                reference_extraction=ref_ext,
            )

        with (
            patch("time.monotonic", side_effect=[0.0, 0.0, 1.0]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=LayoutSolverError("Full-rem timeout")),
            pytest.raises(LayoutSolverError, match="did not find a clean candidate"),
        ):
            _run_convergence_solve(
                formulation=form_inf,
                options=LayoutOptions(timeout_seconds=10),
                solver_name="cbc",
                ratio_gap=0.05,
                remaining_budget=10.0,
                reference_extraction=ref_ext,
            )

        # 4. Phase 2 skips when rem < 2.0 after Phase 1
        _node_p2b, form_p2b = self._build_large_mixed_slack_formulation(n_rooms=22)
        form_p2b.unlock_vertical_transverse_slack()

        def mock_solve_p2b(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            self._set_stretch(form_p2b, 1.5)
            return phase1_clean

        with (
            patch("time.monotonic", side_effect=[0.0, 0.0, 3.5]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_p2b),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", return_value=[]),
        ):
            res_p2b = _run_convergence_solve(
                formulation=form_p2b,
                options=LayoutOptions(timeout_seconds=5),
                solver_name="cbc",
                ratio_gap=0.05,
                remaining_budget=5.0,
                reference_extraction=ref_ext,
            )
        assert res_p2b is phase1_clean

        # 5. Phase 2 collision with cuts > 0 continues and succeeds on retry
        _node_retry, form_retry = self._build_large_mixed_slack_formulation(n_rooms=22)
        form_retry.unlock_vertical_transverse_slack()
        retry_step = 0

        def mock_solve_retry(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal retry_step
            retry_step += 1
            if retry_step == 1:
                self._set_stretch(form_retry, 2.0)
                return phase1_clean
            if retry_step == 2:
                self._set_stretch(form_retry, 1.0)
                return phase2_coll
            self._set_stretch(form_retry, 0.5)
            return phase2_clean

        retry_det = 0

        def mock_detect_retry(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal retry_det
            retry_det += 1
            if retry_det == 2:
                return [phys_viol]
            return []

        with (
            patch("time.monotonic", side_effect=[0.0, 0.0, 1.0, 2.0]),
            patch.object(form_retry.clearance_builder, "inject_clearance_cuts", return_value=1) as mock_p2_inject,
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_retry),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect_retry),
        ):
            res_retry = _run_convergence_solve(
                formulation=form_retry,
                options=LayoutOptions(timeout_seconds=60),
                solver_name="cbc",
                ratio_gap=0.05,
                remaining_budget=60.0,
                reference_extraction=ref_ext,
            )
        assert res_retry is phase2_clean
        assert retry_step == 3
        mock_p2_inject.assert_called_once_with([phys_viol], extraction=phase2_coll)
        assert _extract_objective_value(form_retry) == pytest.approx(5.0 + 1_000_000.0)


class TestConditionedShearSearchAndRetryFallback:
    """Verify conditioned Stage-1/2 search objective and single-threaded >=30s CBC retry fallback."""

    @staticmethod
    def _build_horizontal_only_slack_formulation(
        *,
        n_rooms: int = 22,
        w_transverse: float = 1_000_000.0,
    ) -> tuple[SolveTreeNode, ClusterFormulation]:
        rooms = tuple(range(1, n_rooms + 1))
        node = SolveTreeNode(
            node_id=f"large_horiz_only_{n_rooms}",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset(rooms),
        )
        ae_horiz = ActiveEdge(
            edge_id="e_horiz",
            src=1,
            dst=2,
            direction=(1, 0, 0),
            min_length=1,
            associated_rooms=frozenset({1, 2}),
            associated_children=frozenset(),
            allow_transverse_slack=True,
        )
        chain_edges = tuple(
            ActiveEdge(
                edge_id=f"e_{i}_{i + 1}",
                src=i,
                dst=i + 1,
                direction=(1, 0, 0),
                min_length=1,
                associated_rooms=frozenset({i, i + 1}),
                associated_children=frozenset(),
                allow_transverse_slack=False,
            )
            for i in range(2, n_rooms)
        )
        inv = ClusterInventory(
            node=node,
            rooms=rooms,
            children=(),
            child_solutions={},
            boundary_ports=frozenset(),
            active_edges=(ae_horiz, *chain_edges),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
        )
        return node, ClusterFormulation(inventory=inv, w_transverse=w_transverse)

    def test_conditioned_shear_objective_activation_polish_ranking_and_cleanup(self) -> None:
        """Large (>20) clusters activate _conditioned_shear_obj out of Stage 0, keep it across polish, rank via model.obj, and restore model.obj."""
        from contextlib import contextmanager

        import pyomo.environ as pyo

        from romutil.layout.milp.cluster import (
            SolvedClusterExtraction,
            _extract_objective_value,
            solve_cluster_with_cutting_planes,
        )

        # Case 1: Large cluster (>20) escalating Stage 0 -> Stage 1 keeps _conditioned_shear_obj
        # across fixed_transverse_slack_stretch_polish, ranks incumbents via canonical model.obj,
        # and restores model.obj in finally.
        node, form = TestLargeClusterBoundedStage1AndIterativePolish._build_large_mixed_slack_formulation(
            n_rooms=22,
            w_transverse=1_000_000.0,
        )
        sheared_coords = {1: (0, 0, 0), 2: (1, 0, 1), **{r: (r - 1, 0, 1) for r in range(3, 23)}}
        stage1_ext = SolvedClusterExtraction(sheared_coords, {}, SolverStatus.FEASIBLE)
        polish_p1_ext = SolvedClusterExtraction(sheared_coords, {}, SolverStatus.FEASIBLE)
        polish_p2_ext = SolvedClusterExtraction(sheared_coords, {}, SolverStatus.OPTIMAL)

        orig_polish = form.fixed_transverse_slack_stretch_polish
        polish_exit_states: list[tuple[bool, bool, bool]] = []

        @contextmanager
        def spy_polish(extraction: SolvedClusterExtraction | None = None):
            with orig_polish(extraction) as active:
                yield active
            polish_exit_states.append(
                (
                    hasattr(form.model, "_conditioned_shear_obj")
                    and bool(form.model._conditioned_shear_obj.active),
                    bool(form.model.obj.active),
                    hasattr(form.model, "_stretch_polish_obj"),
                )
            )

        observed_objectives: list[tuple[list[str], float | None, float | None]] = []
        step = 0

        def mock_solve(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal step
            step += 1
            active_names = [
                o.name for o in form.model.component_objects(pyo.Objective, active=True)
            ]
            if step == 1:
                assert active_names == ["obj"]
                assert not hasattr(form.model, "_conditioned_shear_obj")
                raise LayoutInfeasibleError("Stage 0 infeasible")
            if step == 2:
                assert active_names == ["_conditioned_shear_obj"]
                assert not form.model.obj.active
                TestLargeClusterBoundedStage1AndIterativePolish._set_stretch(form, 2.0)
                sp_vx, sm_vx = form._edge_transverse_slack[("e_vert", "x")]
                sp_vx.set_value(1.0)
                sm_vx.set_value(0.0)
                observed_objectives.append(
                    (
                        active_names,
                        float(pyo.value(form.model._conditioned_shear_obj)),
                        _extract_objective_value(form),
                    )
                )
                return stage1_ext
            if step == 3:
                assert active_names == ["_stretch_polish_obj"]
                assert not form.model._conditioned_shear_obj.active
                assert not form.model.obj.active
                TestLargeClusterBoundedStage1AndIterativePolish._set_stretch(form, 1.0)
                observed_objectives.append((active_names, None, _extract_objective_value(form)))
                return polish_p1_ext
            assert active_names == ["_stretch_polish_obj"]
            assert not form.model._conditioned_shear_obj.active
            assert not form.model.obj.active
            TestLargeClusterBoundedStage1AndIterativePolish._set_stretch(form, 0.5)
            observed_objectives.append((active_names, None, _extract_objective_value(form)))
            return polish_p2_ext

        with (
            patch("time.monotonic", side_effect=[float(i) for i in range(20)]),
            patch.object(form, "fixed_transverse_slack_stretch_polish", side_effect=spy_polish),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", return_value=[]),
        ):
            res = solve_cluster_with_cutting_planes(
                formulation=form,
                node=node,
                options=LayoutOptions(timeout_seconds=15),
                total_cluster_budget=60.0,
            )

        assert res is polish_p2_ext
        assert observed_objectives == [
            (["_conditioned_shear_obj"], 20.0 + 2000.0, 20.0 + 1_000_000.0),
            (["_stretch_polish_obj"], None, 10.0 + 1_000_000.0),
            (["_stretch_polish_obj"], None, 5.0 + 1_000_000.0),
        ]
        assert polish_exit_states == [(True, False, False)]
        assert not hasattr(form.model, "_conditioned_shear_obj")
        assert not hasattr(form.model, "_stretch_polish_obj")
        assert form.model.obj.active
        assert _extract_objective_value(form) == pytest.approx(5.0 + 1_000_000.0)

        # Case 2: Large cluster (>20) with no vertical slack escalates directly Stage 0 -> Stage 2
        # and still activates _conditioned_shear_obj, ranks via model.obj, and restores model.obj.
        node_h, form_h = self._build_horizontal_only_slack_formulation(
            n_rooms=22,
            w_transverse=1_000_000.0,
        )
        horiz_coords = {1: (0, 0, 0), 2: (1, 1, 0), **{r: (r - 1, 1, 0) for r in range(3, 23)}}
        stage2_ext = SolvedClusterExtraction(horiz_coords, {}, SolverStatus.FEASIBLE)
        polish_h_ext = SolvedClusterExtraction(horiz_coords, {}, SolverStatus.OPTIMAL)
        h_step = 0
        h_active_objs: list[list[str]] = []

        def mock_solve_h(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal h_step
            h_step += 1
            active_names = [
                o.name for o in form_h.model.component_objects(pyo.Objective, active=True)
            ]
            h_active_objs.append(active_names)
            if h_step == 1:
                raise LayoutInfeasibleError("Stage 0 horizontal-only infeasible")
            if h_step == 2:
                assert not hasattr(form_h.model, "transverse_slack_ub")
                sp_hy, sm_hy = form_h._edge_transverse_slack[("e_horiz", "y")]
                assert not sp_hy.fixed and not sm_hy.fixed
                sp_hy.set_value(1.0)
                sm_hy.set_value(0.0)
                TestLargeClusterBoundedStage1AndIterativePolish._set_stretch(form_h, 2.0)
                assert pyo.value(form_h.model._conditioned_shear_obj) == pytest.approx(
                    20.0 + 2000.0
                )
                assert _extract_objective_value(form_h) == pytest.approx(20.0 + 1_000_000.0)
                return stage2_ext
            TestLargeClusterBoundedStage1AndIterativePolish._set_stretch(form_h, 0.5)
            return polish_h_ext

        with (
            patch("time.monotonic", side_effect=[float(i) for i in range(20)]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_h),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", return_value=[]),
        ):
            res_h = solve_cluster_with_cutting_planes(
                formulation=form_h,
                node=node_h,
                options=LayoutOptions(timeout_seconds=15),
                total_cluster_budget=60.0,
            )

        assert res_h is polish_h_ext
        assert h_active_objs == [
            ["obj"],
            ["_conditioned_shear_obj"],
            ["_stretch_polish_obj"],
            ["_stretch_polish_obj"],
        ]
        assert not hasattr(form_h.model, "_conditioned_shear_obj")
        assert form_h.model.obj.active

        # Case 3: Cluster with <= 20 entities keeps model.obj active without creating _conditioned_shear_obj.
        small_node, small_form = TestLargeClusterBoundedStage1AndIterativePolish._build_large_mixed_slack_formulation(
            n_rooms=20,
            w_transverse=1_000_000.0,
        )
        small_coords = {1: (0, 0, 0), 2: (1, 0, 1), **{r: (r - 1, 0, 1) for r in range(3, 21)}}
        small_ext = SolvedClusterExtraction(small_coords, {}, SolverStatus.OPTIMAL)
        small_step = 0
        small_seen_cond: list[bool] = []

        def mock_solve_small(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal small_step
            small_step += 1
            small_seen_cond.append(hasattr(small_form.model, "_conditioned_shear_obj"))
            if small_step == 1:
                raise LayoutInfeasibleError("Small Stage 0 infeasible")
            if small_step == 2:
                assert small_form.model.obj.active
                sp_vx, sm_vx = small_form._edge_transverse_slack[("e_vert", "x")]
                sp_vx.set_value(1.0)
                sm_vx.set_value(0.0)
                return small_ext
            return small_ext

        with (
            patch("time.monotonic", side_effect=[float(i) for i in range(10)]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_small),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", return_value=[]),
        ):
            res_small = solve_cluster_with_cutting_planes(
                formulation=small_form,
                node=small_node,
                options=LayoutOptions(timeout_seconds=15),
                total_cluster_budget=60.0,
            )

        assert res_small is small_ext
        assert small_seen_cond == [False, False, False]
        assert not hasattr(small_form.model, "_conditioned_shear_obj")
        assert small_form.model.obj.active

        # Case 4: Canonical model.obj rejects a lower conditioned-weight sheared candidate in favor
        # of a lower canonical-objective zero-shear incumbent.
        node_rank, form_rank = TestLargeClusterBoundedStage1AndIterativePolish._build_large_mixed_slack_formulation(
            n_rooms=22,
            w_transverse=1_000_000.0,
        )
        zero_coords = {1: (0, 0, 0), 2: (0, 0, 1), **{r: (r - 2, 0, 1) for r in range(3, 23)}}
        zero_clean = SolvedClusterExtraction(zero_coords, {}, SolverStatus.TIMEOUT)
        sheared_conv = SolvedClusterExtraction(sheared_coords, {}, SolverStatus.OPTIMAL)
        rank_step = 0

        def mock_solve_rank(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal rank_step
            rank_step += 1
            if rank_step == 1:
                raise LayoutSolverError("Stage 0 timeout")
            if rank_step == 2:
                assert form_rank.model._conditioned_shear_obj.active
                assert not form_rank.model.obj.active
                TestLargeClusterBoundedStage1AndIterativePolish._set_stretch(form_rank, 0.0)
                form_rank.model.s_stretch_3[0].set_value(50.0)
                sp_vx, sm_vx = form_rank._edge_transverse_slack[("e_vert", "x")]
                sp_vx.set_value(0.0)
                sm_vx.set_value(0.0)
                assert pyo.value(form_rank.model._conditioned_shear_obj) == pytest.approx(5000.0)
                assert _extract_objective_value(form_rank) == pytest.approx(5000.0)
                return zero_clean
            assert form_rank.model._conditioned_shear_obj.active
            assert not form_rank.model.obj.active
            TestLargeClusterBoundedStage1AndIterativePolish._set_stretch(form_rank, 0.0)
            form_rank.model.s_stretch_3[0].set_value(0.0)
            sp_vx, sm_vx = form_rank._edge_transverse_slack[("e_vert", "x")]
            sp_vx.set_value(1.0)
            sm_vx.set_value(0.0)
            assert pyo.value(form_rank.model._conditioned_shear_obj) == pytest.approx(2000.0)
            assert _extract_objective_value(form_rank) == pytest.approx(1_000_000.0)
            return sheared_conv

        with (
            patch("time.monotonic", side_effect=[float(i) for i in range(10)]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_rank),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", return_value=[]),
        ):
            res_rank = solve_cluster_with_cutting_planes(
                formulation=form_rank,
                node=node_rank,
                options=LayoutOptions(timeout_seconds=15),
                total_cluster_budget=60.0,
            )

        assert res_rank is zero_clean
        assert rank_step == 3
        assert not hasattr(form_rank.model, "_conditioned_shear_obj")
        assert form_rank.model.obj.active

    def test_large_multithreaded_cluster_drops_threads_on_escalated_cbc_retry(self) -> None:
        """Large (>50-entity) CBC passes keep threads=4 initially and drop to threads=1 on >=30s escalated retry."""
        from romutil.layout.milp.cluster import SolvedClusterExtraction, solve_cluster_with_cutting_planes

        large_node = SolveTreeNode(
            node_id="large_mt_retry",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset(range(1, 53)),
        )
        mock_formulation = MagicMock()
        mock_formulation.clearance_builder.inject_clearance_cuts.return_value = 1

        # Case 1: next_timeout >= 30 drops retry threads from 4 to 1 while keeping initial pass at 4.
        recorded_calls: list[tuple[int, int]] = []
        solve_idx = 0

        def mock_solve_retry(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal solve_idx
            solve_idx += 1
            recorded_calls.append(
                (kwargs["options"].timeout_seconds, kwargs["solver_options"]["threads"])
            )
            if solve_idx == 2:
                raise LayoutSolverError("intermediateNonInteger stall at threads=4")
            return SolvedClusterExtraction(
                raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 0)},
                raw_child_offsets={},
                solver_status=SolverStatus.OPTIMAL,
            )

        det_idx = 0

        def mock_detect(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal det_idx
            det_idx += 1
            if det_idx == 1:
                return [ClearanceViolation(category="parent_room", item_a=1, item_b=2)]
            return []

        with (
            patch("romutil.layout.milp.cluster.os.cpu_count", return_value=8),
            patch("time.monotonic", side_effect=[float(i) for i in range(10)]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_retry),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
        ):
            ext = solve_cluster_with_cutting_planes(
                formulation=mock_formulation,
                node=large_node,
                options=LayoutOptions(),
                total_cluster_budget=200.0,
            )

        assert ext.solver_status == SolverStatus.OPTIMAL
        assert recorded_calls == [
            (199, 4),
            (8, 4),
            (30, 1),
            (196, 4),
        ]

        # Case 2: Escalated retry bounded below 30s (next_timeout=25) retains threads=4.
        recorded_sub30: list[tuple[int, int]] = []
        solve_idx_sub30 = 0

        def mock_solve_sub30(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal solve_idx_sub30
            solve_idx_sub30 += 1
            recorded_sub30.append(
                (kwargs["options"].timeout_seconds, kwargs["solver_options"]["threads"])
            )
            if solve_idx_sub30 == 2:
                raise LayoutSolverError("short pass failure")
            return SolvedClusterExtraction(
                raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 0)},
                raw_child_offsets={},
                solver_status=SolverStatus.OPTIMAL,
            )

        det_idx_sub30 = 0

        def mock_detect_sub30(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal det_idx_sub30
            det_idx_sub30 += 1
            if det_idx_sub30 == 1:
                return [ClearanceViolation(category="parent_room", item_a=1, item_b=2)]
            return []

        with (
            patch("romutil.layout.milp.cluster.os.cpu_count", return_value=8),
            patch("time.monotonic", side_effect=[0.0, 0.0, 1.0, 15.0, 20.0]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_sub30),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect_sub30),
        ):
            ext_sub30 = solve_cluster_with_cutting_planes(
                formulation=mock_formulation,
                node=large_node,
                options=LayoutOptions(),
                total_cluster_budget=40.0,
            )

        assert ext_sub30.solver_status == SolverStatus.OPTIMAL
        assert recorded_sub30 == [
            (40, 4),
            (8, 4),
            (25, 4),
            (20, 4),
        ]


class TestAdaptivePhase1PolishAndConvergenceBudget:
    """Verify adaptive Phase-1 polish timeout/gap and 2x convergence budget on >50-entity sheared clusters."""

    def test_large_52_entity_iterative_polish_adapts_phase1_timeout_and_gap_and_caps_phase2(self) -> None:
        """On >50-entity sheared clusters, Phase 1 starts at 8s/0.20, escalates to 16s, relaxes gap to 0.40 on TIMEOUT, allows 20 passes, and caps Phase 2 at base_timeout."""
        from romutil.layout.milp.cluster import SolvedClusterExtraction, _run_convergence_solve

        _node, form = TestLargeClusterBoundedStage1AndIterativePolish._build_large_mixed_slack_formulation(
            n_rooms=52
        )
        form.unlock_vertical_transverse_slack()
        sheared_coords = {1: (0, 0, 0), 2: (1, 0, 1), **{r: (r - 1, 0, 1) for r in range(3, 53)}}
        ref_ext = SolvedClusterExtraction(sheared_coords, {}, SolverStatus.FEASIBLE)
        coll_timeout_ext = SolvedClusterExtraction(sheared_coords, {}, SolverStatus.TIMEOUT)
        phase1_clean = SolvedClusterExtraction(sheared_coords, {}, SolverStatus.FEASIBLE)
        phase2_clean = SolvedClusterExtraction(sheared_coords, {}, SolverStatus.OPTIMAL)
        phys_viol = ClearanceViolation(category="parent_room", item_a=1, item_b=3)

        calls: list[tuple[int, float, int]] = []
        solve_step = 0

        def mock_solve(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal solve_step
            solve_step += 1
            sopts = kwargs["solver_options"]
            calls.append((kwargs["options"].timeout_seconds, sopts["ratioGap"], sopts["threads"]))
            if solve_step == 1:
                raise LayoutSolverError("Phase 1 8s timeout")
            if solve_step == 2:
                TestLargeClusterBoundedStage1AndIterativePolish._set_stretch(form, 3.0)
                return coll_timeout_ext
            if solve_step == 3:
                TestLargeClusterBoundedStage1AndIterativePolish._set_stretch(form, 2.0)
                return phase1_clean
            TestLargeClusterBoundedStage1AndIterativePolish._set_stretch(form, 0.5)
            return phase2_clean

        det_step = 0

        def mock_detect(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal det_step
            det_step += 1
            return [phys_viol] if det_step == 1 else []

        with (
            patch("romutil.layout.milp.cluster.os.cpu_count", return_value=8),
            patch("time.monotonic", side_effect=[0.0, 0.0, 8.0, 8.0, 24.0, 25.0]),
            patch.object(form.clearance_builder, "inject_clearance_cuts", return_value=1),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
        ):
            res = _run_convergence_solve(
                formulation=form,
                options=LayoutOptions(timeout_seconds=60),
                solver_name="cbc",
                ratio_gap=0.05,
                remaining_budget=120.0,
                reference_extraction=ref_ext,
            )

        assert res is phase2_clean
        assert calls == [
            (8, 0.20, 4),
            (16, 0.20, 4),
            (16, 0.40, 4),
            (60, 0.05, 4),
        ]

        # Phase 2 cap enforces at least 30s when options.timeout_seconds < 30 and remaining_budget > 30
        _node_floor, form_floor = TestLargeClusterBoundedStage1AndIterativePolish._build_large_mixed_slack_formulation(
            n_rooms=52
        )
        form_floor.unlock_vertical_transverse_slack()
        floor_calls: list[int] = []
        floor_step = 0

        def mock_solve_floor(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal floor_step
            floor_step += 1
            floor_calls.append(kwargs["options"].timeout_seconds)
            if floor_step == 1:
                TestLargeClusterBoundedStage1AndIterativePolish._set_stretch(form_floor, 1.5)
                return phase1_clean
            TestLargeClusterBoundedStage1AndIterativePolish._set_stretch(form_floor, 0.5)
            return phase2_clean

        with (
            patch("romutil.layout.milp.cluster.os.cpu_count", return_value=8),
            patch("time.monotonic", side_effect=[0.0, 0.0, 1.0]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_floor),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", return_value=[]),
        ):
            res_floor = _run_convergence_solve(
                formulation=form_floor,
                options=LayoutOptions(timeout_seconds=20),
                solver_name="cbc",
                ratio_gap=0.05,
                remaining_budget=50.0,
                reference_extraction=ref_ext,
            )

        assert res_floor is phase2_clean
        assert floor_calls == [8, 30]

        # Phase 1 on >50-entity clusters allows up to 20 passes (succeeding on pass 17 after 16 collisions)
        _node_20, form_20 = TestLargeClusterBoundedStage1AndIterativePolish._build_large_mixed_slack_formulation(
            n_rooms=52
        )
        form_20.unlock_vertical_transverse_slack()
        iter_step = 0

        def mock_solve_20(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal iter_step
            iter_step += 1
            if iter_step <= 17:
                TestLargeClusterBoundedStage1AndIterativePolish._set_stretch(form_20, 2.0)
                return phase1_clean
            TestLargeClusterBoundedStage1AndIterativePolish._set_stretch(form_20, 0.5)
            return phase2_clean

        det_20_step = 0

        def mock_detect_20(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal det_20_step
            det_20_step += 1
            return [phys_viol] if det_20_step <= 16 else []

        with (
            patch("romutil.layout.milp.cluster.os.cpu_count", return_value=8),
            patch("time.monotonic", side_effect=[float(i) * 0.5 for i in range(19)]),
            patch.object(form_20.clearance_builder, "inject_clearance_cuts", return_value=1),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_20),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect_20),
        ):
            res_20 = _run_convergence_solve(
                formulation=form_20,
                options=LayoutOptions(timeout_seconds=60),
                solver_name="cbc",
                ratio_gap=0.05,
                remaining_budget=120.0,
                reference_extraction=ref_ext,
            )

        assert res_20 is phase2_clean
        assert iter_step == 18

    def test_cutting_planes_scales_convergence_budget_for_large_sheared_clusters(self) -> None:
        """solve_cluster_with_cutting_planes grants 2*base_timeout convergence budget only to >50-entity nonzero-shear clusters."""
        from romutil.layout.milp.cluster import SolvedClusterExtraction, solve_cluster_with_cutting_planes

        def _capture_final_convergence_budget(
            *,
            n_rooms: int,
            sheared: bool,
        ) -> float:
            node, form = TestLargeClusterBoundedStage1AndIterativePolish._build_large_mixed_slack_formulation(
                n_rooms=n_rooms
            )
            coords = (
                {1: (0, 0, 0), 2: (1, 0, 1), **{r: (r - 1, 0, 1) for r in range(3, n_rooms + 1)}}
                if sheared
                else {1: (0, 0, 0), 2: (0, 0, 1), **{r: (r - 2, 0, 1) for r in range(3, n_rooms + 1)}}
            )
            # Use SolverStatus.FEASIBLE so zero-shear Stage 1 enters final CONVERGENCE without iter-0 fast exit.
            stage1_ext = SolvedClusterExtraction(coords, {}, SolverStatus.FEASIBLE)
            final_ext = SolvedClusterExtraction(coords, {}, SolverStatus.OPTIMAL)
            stage_step = 0

            def mock_solve(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
                nonlocal stage_step
                stage_step += 1
                if stage_step == 1:
                    raise LayoutInfeasibleError("Stage 0 infeasible")
                return stage1_ext

            captured_budgets: list[float] = []

            def mock_conv_solve(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
                captured_budgets.append(float(kwargs["remaining_budget"]))
                return final_ext

            with (
                patch("time.monotonic", side_effect=[0.0, 1.0, 10.0, 12.0]),
                patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
                patch("romutil.layout.milp.cluster.detect_cluster_collisions", return_value=[]),
                patch("romutil.layout.milp.cluster._run_convergence_solve", side_effect=mock_conv_solve),
            ):
                ext = solve_cluster_with_cutting_planes(
                    formulation=form,
                    node=node,
                    options=LayoutOptions(timeout_seconds=60),
                    total_cluster_budget=210.0,
                )

            assert ext is final_ext
            assert len(captured_budgets) == 1
            return captured_budgets[0]

        # Final CONVERGENCE: >50 nonzero-shear -> 120.0; >50 zero-shear -> 60.0; <=50 nonzero-shear -> 60.0
        assert _capture_final_convergence_budget(n_rooms=52, sheared=True) == pytest.approx(120.0)
        assert _capture_final_convergence_budget(n_rooms=52, sheared=False) == pytest.approx(60.0)
        assert _capture_final_convergence_budget(n_rooms=50, sheared=True) == pytest.approx(60.0)

        # Pre-unit-crossing CONVERGENCE inside CROSSING_CLEARANCE follows the identical budget rule
        def _capture_pre_unit_convergence_budget(*, n_rooms: int) -> float:
            node, form = TestLargeClusterBoundedStage1AndIterativePolish._build_large_mixed_slack_formulation(
                n_rooms=n_rooms
            )
            sheared_coords = {1: (0, 0, 0), 2: (1, 0, 1), **{r: (r - 1, 0, 1) for r in range(3, n_rooms + 1)}}
            stage1_cross_ext = SolvedClusterExtraction(sheared_coords, {}, SolverStatus.TIMEOUT)
            conv_clean_ext = SolvedClusterExtraction(sheared_coords, {}, SolverStatus.OPTIMAL)
            unit_viol = ClearanceViolation(category="corridor_crossing", item_a=0, item_b=1)
            stage_step = 0

            def mock_solve(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
                nonlocal stage_step
                stage_step += 1
                if stage_step == 1:
                    raise LayoutInfeasibleError("Stage 0 infeasible")
                return stage1_cross_ext

            det_step = 0

            def mock_detect(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
                nonlocal det_step
                det_step += 1
                return [unit_viol] if det_step == 1 else []

            captured_budgets: list[float] = []

            def mock_conv_solve(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
                captured_budgets.append(float(kwargs["remaining_budget"]))
                return conv_clean_ext

            with (
                patch("time.monotonic", side_effect=[0.0, 1.0, 10.0]),
                patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
                patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
                patch("romutil.layout.milp.cluster._run_convergence_solve", side_effect=mock_conv_solve),
            ):
                ext = solve_cluster_with_cutting_planes(
                    formulation=form,
                    node=node,
                    options=LayoutOptions(timeout_seconds=60),
                    total_cluster_budget=210.0,
                )

            assert ext is conv_clean_ext
            assert len(captured_budgets) == 1
            return captured_budgets[0]

        assert _capture_pre_unit_convergence_budget(n_rooms=52) == pytest.approx(120.0)
        assert _capture_pre_unit_convergence_budget(n_rooms=50) == pytest.approx(60.0)

    def test_stage1_shear_cap_released_early_on_30s_retry_solver_error_staying_in_stage1(
        self,
    ) -> None:
        """Intermediate >=30s LayoutSolverError releases transverse_slack_ub early while keeping horizontal slack locked in Stage 1."""
        from romutil.layout.milp.cluster import SolvedClusterExtraction, solve_cluster_with_cutting_planes

        node, form = TestLargeClusterBoundedStage1AndIterativePolish._build_large_mixed_slack_formulation(
            n_rooms=22,
            w_transverse=1_000_000.0,
        )
        coords = {1: (0, 0, 0), 2: (1, 0, 1), **{r: (r - 1, 0, 1) for r in range(3, 23)}}
        coll_ext = SolvedClusterExtraction(coords, {}, SolverStatus.FEASIBLE)
        clean_ext = SolvedClusterExtraction(coords, {}, SolverStatus.OPTIMAL)
        phys_viol = ClearanceViolation(category="parent_room", item_a=1, item_b=3)

        sp_hx, sm_hx = form._edge_transverse_slack[("e_horiz", "y")]
        sp_vx, sm_vx = form._edge_transverse_slack[("e_vert", "x")]

        observations: list[tuple[int, bool, bool, bool]] = []
        solve_step = 0

        def mock_solve(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            nonlocal solve_step
            solve_step += 1
            t_out = int(kwargs["options"].timeout_seconds)
            has_ub = hasattr(form.model, "transverse_slack_ub")
            horiz_locked = bool(sp_hx.fixed and sm_hx.fixed)
            vert_unlocked = bool((not sp_vx.fixed) and (not sm_vx.fixed))
            observations.append((t_out, has_ub, horiz_locked, vert_unlocked))

            if solve_step == 1:
                # Stage 0 infeasible -> escalates to Stage 1 with temporary shear cap
                raise LayoutInfeasibleError("Stage 0 infeasible")
            if solve_step == 2:
                # Stage 1 capped pass returns colliding extraction
                return coll_ext
            if solve_step == 3:
                # Iteration 1 at pass_timeout=8 -> doubles to 30s (cap still active)
                raise LayoutSolverError("8s intermediate stall")
            if solve_step == 4:
                # Iteration 1 retry at pass_timeout=30 -> releases shear cap early, stays in Stage 1
                raise LayoutSolverError("30s capped retry timeout")
            if solve_step == 5:
                # Stage 1 retry at 30s with cap cleared and horizontal slack STILL locked
                sp_vx.set_value(1.0)
                sm_vx.set_value(0.0)
                return clean_ext
            return clean_ext

        det_step = 0

        def mock_detect(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            nonlocal det_step
            det_step += 1
            return [phys_viol] if det_step == 1 else []

        with (
            patch("time.monotonic", side_effect=[float(i) * 5.0 for i in range(15)]),
            patch.object(form.clearance_builder, "inject_clearance_cuts", return_value=1),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
        ):
            ext = solve_cluster_with_cutting_planes(
                formulation=form,
                node=node,
                options=LayoutOptions(timeout_seconds=15),
                total_cluster_budget=180.0,
            )

        assert ext is clean_ext
        # Step 1: Stage 0 (175s, no ub, horiz locked, vert locked)
        # Step 2: Stage 1 (175s, ub active, horiz locked, vert unlocked)
        # Step 3: Iter 1 (8s, ub active, horiz locked, vert unlocked)
        # Step 4: Iter 1 retry (30s, ub active, horiz locked, vert unlocked) -> triggers early ub release
        # Step 5: Iter 1 retry (30s, ub CLEARED, horiz STILL locked, vert unlocked)
        # Step 6: Convergence polish (horiz STILL locked)
        assert observations[:5] == [
            (175, False, True, False),
            (175, True, True, True),
            (8, True, True, True),
            (30, True, True, True),
            (30, False, True, True),
        ]
        assert not hasattr(form.model, "transverse_slack_ub")
        assert not hasattr(form.model, "horizontal_transverse_slack_lb")


class TestUnsatisfiablePhysicalCollisionEarlyExit:
    """Tests for immediate termination on physical UNSATISFIABLE_COLLISION deadlocks."""

    @staticmethod
    def _build_three_room_formulation() -> tuple[SolveTreeNode, ClusterFormulation]:
        rooms = {v: _make_room(v) for v in (1, 2, 3)}
        edges = (
            LayoutEdge(src=1, dst=2, direction=Direction.east, weight=1),
            LayoutEdge(src=2, dst=1, direction=Direction.west, weight=1),
            LayoutEdge(src=2, dst=3, direction=Direction.east, weight=1),
            LayoutEdge(src=3, dst=2, direction=Direction.west, weight=1),
        )
        graph = LayoutGraph(rooms=rooms, edges=edges)
        node = SolveTreeNode(
            node_id="unsat_phys_node",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2, 3}),
        )
        inv = inventory_cluster(node=node, child_solutions={}, graph=graph)
        return node, formulate_cluster_model(inv)

    def test_physical_unsatisfiable_collision_raises_immediately_despite_new_cuts(self) -> None:
        """Physical unsatisfiable_collisions raises UnresolvableCollisionError without extra passes even when new_cuts > 0."""
        from romutil.layout.milp.cluster import (
            SolvedClusterExtraction,
            UnresolvableCollisionError,
            solve_cluster_with_cutting_planes,
        )

        node, form = self._build_three_room_formulation()
        coll_ext = SolvedClusterExtraction(
            {1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 0, 0)},
            {},
            SolverStatus.OPTIMAL,
        )
        unsat_viol = ClearanceViolation(
            category="parent_room",
            item_a=1,
            item_b=2,
        )
        other_viol = ClearanceViolation(
            category="parent_room",
            item_a=2,
            item_b=3,
        )

        def mock_inject(
            violations: Sequence[ClearanceViolation],
            extraction: Any = None,
            **kwargs: Any,
        ) -> int:
            form.clearance_builder.unsatisfiable_collisions.append(unsat_viol)
            return 1  # Positive cuts injected for another pair

        solve_mock = MagicMock(return_value=coll_ext)
        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", solve_mock),
            patch(
                "romutil.layout.milp.cluster.detect_cluster_collisions",
                return_value=[unsat_viol, other_viol],
            ),
            patch.object(
                form.clearance_builder,
                "inject_clearance_cuts",
                side_effect=mock_inject,
            ),
        ):
            with pytest.raises(UnresolvableCollisionError) as exc_info:
                solve_cluster_with_cutting_planes(
                    formulation=form,
                    node=node,
                    options=LayoutOptions(timeout_seconds=10),
                )

        assert solve_mock.call_count == 1
        assert unsat_viol in exc_info.value.collisions

    def test_crossing_only_unsatisfiable_collision_does_not_abort_physical_loop(self) -> None:
        """A corridor_crossing entry in unsatisfiable_collisions does not abort physical cut resolution."""
        from romutil.layout.milp.cluster import (
            SolvedClusterExtraction,
            solve_cluster_with_cutting_planes,
        )

        node, form = self._build_three_room_formulation()
        coll_ext = SolvedClusterExtraction(
            {1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 0, 0)},
            {},
            SolverStatus.FEASIBLE,
        )
        clean_ext = SolvedClusterExtraction(
            {1: (0, 0, 0), 2: (1, 0, 0), 3: (2, 0, 0)},
            {},
            SolverStatus.OPTIMAL,
        )
        phys_viol = ClearanceViolation(
            category="parent_room",
            item_a=2,
            item_b=3,
        )
        crossing_unsat = ClearanceViolation(
            category="corridor_crossing",
            item_a=0,
            item_b=1,
        )
        form.clearance_builder.unsatisfiable_collisions.append(crossing_unsat)

        solve_mock = MagicMock(side_effect=[coll_ext, clean_ext, clean_ext])
        detect_mock = MagicMock(side_effect=[[phys_viol], [], []])
        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", solve_mock),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", detect_mock),
            patch.object(form.clearance_builder, "inject_clearance_cuts", return_value=1),
        ):
            ext = solve_cluster_with_cutting_planes(
                formulation=form,
                node=node,
                options=LayoutOptions(timeout_seconds=10),
            )

        assert ext is clean_ext
        assert solve_mock.call_count >= 2

    def test_physical_unsatisfiable_collision_uses_verified_incumbent_after_unit_crossing_cuts(
        self,
    ) -> None:
        """When unit_crossing_cuts_injected is True, physical unsatisfiable_collisions restores verified incumbent."""
        from romutil.layout.milp.cluster import (
            SolvedClusterExtraction,
            solve_cluster_with_cutting_planes,
        )

        node, form = self._build_three_room_formulation()
        clean_ext = SolvedClusterExtraction(
            {1: (0, 0, 0), 2: (1, 0, 0), 3: (2, 0, 0)},
            {},
            SolverStatus.OPTIMAL,
        )
        post_unit_coll_ext = SolvedClusterExtraction(
            {1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 0, 0)},
            {},
            SolverStatus.FEASIBLE,
        )
        crossing_viol = ClearanceViolation(
            category="corridor_crossing",
            item_a=0,
            item_b=1,
        )
        phys_unsat = ClearanceViolation(
            category="parent_room",
            item_a=1,
            item_b=2,
        )

        def mock_inject(
            violations: Sequence[ClearanceViolation],
            extraction: Any = None,
            **kwargs: Any,
        ) -> int:
            if any(v.category == "parent_room" for v in violations):
                form.clearance_builder.unsatisfiable_collisions.append(phys_unsat)
                return 1
            return 1  # unit-crossing cut injected

        solve_mock = MagicMock(side_effect=[clean_ext, post_unit_coll_ext])
        detect_mock = MagicMock(side_effect=[[crossing_viol], [phys_unsat]])
        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", solve_mock),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", detect_mock),
            patch.object(
                form.clearance_builder,
                "inject_clearance_cuts",
                side_effect=mock_inject,
            ),
        ):
            ext = solve_cluster_with_cutting_planes(
                formulation=form,
                node=node,
                options=LayoutOptions(timeout_seconds=30),
            )

        assert ext is clean_ext
        assert solve_mock.call_count == 2


class TestUniform3DStage3ClusterEscalation:
    """Tests for Stage-3 Z-slack escalation, Z-probe recovery, and rigid deadlock fast-fail."""

    def test_stage3_z_slack_resolves_horizontal_z_tension_in_solve_cluster(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes
        from romutil.layout.milp.formulation import ClusterFormulation

        root = SolveTreeNode(
            node_id="root",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2, 4, 10, 11}),
        )
        inv = ClusterInventory(
            node=root,
            rooms=(1, 2, 4, 10, 11),
            children=(),
            child_solutions={},
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge(
                    edge_id="e12",
                    src=1,
                    dst=2,
                    direction=(1, 0, 0),
                    min_length=1,
                    associated_rooms=frozenset({1, 2}),
                    associated_children=frozenset(),
                    allow_transverse_slack=False,
                ),
                ActiveEdge(
                    edge_id="e24",
                    src=2,
                    dst=4,
                    direction=(1, 0, 0),
                    min_length=1,
                    associated_rooms=frozenset({2, 4}),
                    associated_children=frozenset(),
                    allow_transverse_slack=False,
                ),
                ActiveEdge(
                    edge_id="e1_10",
                    src=1,
                    dst=10,
                    direction=(0, 1, 0),
                    min_length=1,
                    associated_rooms=frozenset({1, 10}),
                    associated_children=frozenset(),
                    allow_transverse_slack=False,
                ),
                ActiveEdge(
                    edge_id="e10_11",
                    src=10,
                    dst=11,
                    direction=(0, 0, 1),
                    min_length=1,
                    associated_rooms=frozenset({10, 11}),
                    associated_children=frozenset(),
                    allow_transverse_slack=False,
                ),
                ActiveEdge(
                    edge_id="e11_4",
                    src=11,
                    dst=4,
                    direction=(1, 0, 0),
                    min_length=1,
                    associated_rooms=frozenset({11, 4}),
                    associated_children=frozenset(),
                    allow_transverse_slack=True,
                ),
            ),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
        )

        stages: list[tuple[str, bool]] = []
        orig_h = ClusterFormulation.unlock_horizontal_transverse_slack
        orig_z = ClusterFormulation.unlock_z_transverse_slack

        def _spy_h(self: ClusterFormulation) -> bool:
            res = orig_h(self)
            stages.append(("h", res))
            return res

        def _spy_z(self: ClusterFormulation) -> bool:
            res = orig_z(self)
            stages.append(("z", res))
            return res

        monkeypatch.setattr(
            ClusterFormulation, "unlock_horizontal_transverse_slack", _spy_h
        )
        monkeypatch.setattr(
            ClusterFormulation, "unlock_z_transverse_slack", _spy_z
        )

        form = formulate_cluster_model(inv)
        ext = solve_cluster_with_cutting_planes(
            form, root, options=LayoutOptions(timeout_seconds=10.0)
        )
        assert stages == [("h", True), ("z", True)]
        coords = ext.raw_parent_coords
        assert coords[4][2] == coords[1][2]
        assert coords[11][2] >= coords[1][2] + 1

    def test_unsatisfiable_collision_z_probe_recovers_while_rigid_deadlock_fast_fails(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from romutil.layout.milp.clearance import ClearanceConstraintBuilder
        from romutil.layout.milp.cluster import (
            UnresolvableCollisionError,
            solve_cluster_with_cutting_planes,
        )

        child = SolveTreeNode(
            node_id="child",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({10, 11, 12, 13, 14}),
        )
        child_sol = NodeSolution(
            node_id="child",
            local_coordinates={
                10: Coord3D(0, 1, 0),
                11: Coord3D(2, 1, 0),
                12: Coord3D(1, 0, 0),
                13: Coord3D(1, 2, 0),
                14: Coord3D(1, 1, 0),
            },
            sub_boxes=(BoundingBox3D(0, 2, 0, 2, 0, 0),),
            port_coordinates={
                10: Coord3D(0, 1, 0),
                11: Coord3D(2, 1, 0),
                12: Coord3D(1, 0, 0),
                13: Coord3D(1, 2, 0),
            },
        )
        root = SolveTreeNode(
            node_id="root",
            node_type=TreeNodeType.SPLIT_PAIR_CONTAINER,
            rooms=frozenset({1}),
            children=(child,),
        )

        def _make_inv(allow_slack: bool) -> ClusterInventory:
            return ClusterInventory(
                node=root,
                rooms=(1,),
                children=(child,),
                child_solutions={"child": child_sol},
                boundary_ports=frozenset(),
                active_edges=(
                    ActiveEdge(
                        edge_id="ew_in",
                        src=("child", 10),
                        dst=1,
                        direction=(1, 0, 0),
                        min_length=1,
                        associated_rooms=frozenset({1, 10}),
                        associated_children=frozenset({"child"}),
                        allow_transverse_slack=allow_slack,
                    ),
                    ActiveEdge(
                        edge_id="ew_out",
                        src=1,
                        dst=("child", 11),
                        direction=(1, 0, 0),
                        min_length=1,
                        associated_rooms=frozenset({1, 11}),
                        associated_children=frozenset({"child"}),
                        allow_transverse_slack=allow_slack,
                    ),
                    ActiveEdge(
                        edge_id="ns_in",
                        src=("child", 12),
                        dst=1,
                        direction=(0, 1, 0),
                        min_length=1,
                        associated_rooms=frozenset({1, 12}),
                        associated_children=frozenset({"child"}),
                        allow_transverse_slack=allow_slack,
                    ),
                    ActiveEdge(
                        edge_id="ns_out",
                        src=1,
                        dst=("child", 13),
                        direction=(0, 1, 0),
                        min_length=1,
                        associated_rooms=frozenset({1, 13}),
                        associated_children=frozenset({"child"}),
                        allow_transverse_slack=allow_slack,
                    ),
                ),
                child_alignments=(),
                gateway_anchors={},
                aligned_children=frozenset(),
                equated_children=frozenset(),
                child_sub_boxes={"child": (BoundingBox3D(0, 2, 0, 2, 0, 0),)},
            )

        reset_calls: list[int] = []
        orig_reset = ClearanceConstraintBuilder.reset_for_z_slack_unlock

        def _spy_reset(self: ClearanceConstraintBuilder) -> None:
            reset_calls.append(len(self.unsatisfiable_collisions))
            orig_reset(self)

        monkeypatch.setattr(
            ClearanceConstraintBuilder, "reset_for_z_slack_unlock", _spy_reset
        )

        # With allow_transverse_slack=True, 2D deadlock triggers Z-probe, resets
        # clearance cuts, and solves collision-free by shifting child vertically.
        form_slack = formulate_cluster_model(_make_inv(allow_slack=True))
        res_slack = solve_cluster_with_cutting_planes(
            form_slack, root, options=LayoutOptions(timeout_seconds=10.0)
        )
        assert len(reset_calls) == 1
        assert reset_calls[0] >= 1
        assert res_slack.raw_child_offsets["child"][2] != res_slack.raw_parent_coords[1][2]

        # With allow_transverse_slack=False, no locked Z-slack exists so rigid deadlock fast-fails.
        form_rigid = formulate_cluster_model(_make_inv(allow_slack=False))
        with pytest.raises(UnresolvableCollisionError):
            solve_cluster_with_cutting_planes(
                form_rigid, root, options=LayoutOptions(timeout_seconds=10.0)
            )


class TestSurfaceSeparationEndToEnd:
    """End-to-end MILP cluster and packing tests for dual-layer surface-vs-surface XY clearance."""

    def test_surface_rooms_at_distinct_z_separate_in_xy_without_changing_z(self) -> None:
        from romutil.layout import HierarchicalLayoutSolver
        from romutil.models import Direction, Exit, Room, TerrainType
        from romutil.types import WorldGraph

        # Path: 1 (city, z=0) -> east 2 (inside) -> east 3 (inside) -> down 4 (inside) -> west 5 (inside) -> west 6 (city, z=-1).
        # Without surface separation, 6 lands at (0, 0, -1) directly beneath 1 (0, 0, 0).
        rooms = {
            1: Room(vnum=1, name="Plaza", description="", terrain=TerrainType.CITY, exits=(Exit(int(Direction.east), 2),)),
            2: Room(vnum=2, name="HallA", description="", terrain=TerrainType.INSIDE, exits=(Exit(int(Direction.west), 1), Exit(int(Direction.east), 3))),
            3: Room(vnum=3, name="TopStair", description="", terrain=TerrainType.INSIDE, exits=(Exit(int(Direction.west), 2), Exit(int(Direction.down), 4))),
            4: Room(vnum=4, name="BotStair", description="", terrain=TerrainType.INSIDE, exits=(Exit(int(Direction.up), 3), Exit(int(Direction.west), 5))),
            5: Room(vnum=5, name="HallB", description="", terrain=TerrainType.INSIDE, exits=(Exit(int(Direction.east), 4), Exit(int(Direction.west), 6))),
            6: Room(vnum=6, name="Valley", description="", terrain=TerrainType.FIELD, exits=(Exit(int(Direction.east), 5),)),
        }
        wg = WorldGraph(rooms=rooms, exits=tuple(ex for r in rooms.values() for ex in r.exits))

        layout_on = HierarchicalLayoutSolver.production().solve(
            wg, LayoutOptions(timeout_seconds=10, surface_separation=True)
        )
        c_on = layout_on.coordinates
        assert c_on[6].z < c_on[1].z
        assert (c_on[6].x, c_on[6].y) != (c_on[1].x, c_on[1].y)

        layout_off = HierarchicalLayoutSolver.production().solve(
            wg, LayoutOptions(timeout_seconds=10, surface_separation=False)
        )
        c_off = layout_off.coordinates
        assert c_off[6].z < c_off[1].z
        assert (c_off[6].x, c_off[6].y) == (c_off[1].x, c_off[1].y)

    def test_inside_beneath_and_air_above_surface_stay_vertically_aligned(self) -> None:
        from romutil.layout import HierarchicalLayoutSolver
        from romutil.models import Direction, Exit, Room, TerrainType
        from romutil.types import WorldGraph

        # 1 (city) -> down -> 2 (underground) -> west -> 3 (inside)
        # 1 (city) -> up -> 4 (air) -> east -> 5 (air)
        # Plus a parallel arm that brings inside (3) and air (5) directly under/over surface room 6 (field)
        rooms = {
            1: Room(
                vnum=1, name="Square", description="", terrain=TerrainType.CITY,
                exits=(
                    Exit(int(Direction.east), 6),
                    Exit(int(Direction.down), 2),
                    Exit(int(Direction.up), 4),
                ),
            ),
            2: Room(vnum=2, name="Cellar", description="", terrain=TerrainType.UNDERGROUND, exits=(Exit(int(Direction.up), 1), Exit(int(Direction.east), 3))),
            3: Room(vnum=3, name="Crypt", description="", terrain=TerrainType.INSIDE, exits=(Exit(int(Direction.west), 2),)),
            4: Room(vnum=4, name="LowAir", description="", terrain=TerrainType.AIR, exits=(Exit(int(Direction.down), 1), Exit(int(Direction.east), 5))),
            5: Room(vnum=5, name="HighAir", description="", terrain=TerrainType.AIR, exits=(Exit(int(Direction.west), 4),)),
            6: Room(vnum=6, name="Meadow", description="", terrain=TerrainType.FIELD, exits=(Exit(int(Direction.west), 1),)),
        }
        wg = WorldGraph(rooms=rooms, exits=tuple(ex for r in rooms.values() for ex in r.exits))
        layout = HierarchicalLayoutSolver.production().solve(
            wg, LayoutOptions(timeout_seconds=10, surface_separation=True)
        )
        c = layout.coordinates
        assert (c[3].x, c[3].y) == (c[6].x, c[6].y) and c[3].z < c[6].z
        assert (c[5].x, c[5].y) == (c[6].x, c[6].y) and c[5].z > c[6].z
        assert (c[2].x, c[2].y) == (c[1].x, c[1].y)
        assert (c[4].x, c[4].y) == (c[1].x, c[1].y)

    def test_vertical_cliff_and_river_bridge_stay_aligned_with_zero_shear(self) -> None:
        from romutil.layout import HierarchicalLayoutSolver
        from romutil.models import Direction, Exit, Room, TerrainType
        from romutil.types import WorldGraph

        rooms = {
            1: Room(vnum=1, name="CliffTop", description="", terrain=TerrainType.FIELD, exits=(Exit(int(Direction.down), 2),)),
            2: Room(vnum=2, name="CliffBase", description="", terrain=TerrainType.FIELD, exits=(Exit(int(Direction.up), 1), Exit(int(Direction.east), 3))),
            3: Room(vnum=3, name="CliffPath", description="", terrain=TerrainType.FIELD, exits=(Exit(int(Direction.west), 2),)),
            4: Room(vnum=4, name="Bridge", description="", terrain=TerrainType.CITY, exits=(Exit(int(Direction.down), 5), Exit(int(Direction.west), 6))),
            5: Room(vnum=5, name="River", description="", terrain=TerrainType.WATER_NOSWIM, exits=(Exit(int(Direction.up), 4),)),
            6: Room(vnum=6, name="WestBank", description="", terrain=TerrainType.CITY, exits=(Exit(int(Direction.east), 4),)),
        }
        wg = WorldGraph(rooms=rooms, exits=tuple(ex for r in rooms.values() for ex in r.exits))
        layout = HierarchicalLayoutSolver.production().solve(
            wg, LayoutOptions(timeout_seconds=10, surface_separation=True)
        )
        c = layout.coordinates
        assert (c[1].x, c[1].y) == (c[2].x, c[2].y) and c[1].z > c[2].z
        assert (c[4].x, c[4].y) == (c[5].x, c[5].y) and c[4].z > c[5].z

    def test_infeasible_surface_batch_rolls_back_and_narrows_to_single_pair(self) -> None:
        import dataclasses
        from unittest.mock import patch
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes
        from romutil.layout.milp.solver import LayoutInfeasibleError, SolvedClusterExtraction
        from romutil.models import Direction, Room, TerrainType
        from romutil.types import SolverStatus

        rooms = {
            v: Room(vnum=v, name=f"S{v}", description="", terrain=TerrainType.CITY)
            for v in (1, 2, 3, 4)
        }
        graph = LayoutGraph(
            rooms=rooms,
            edges=(
                LayoutEdge(src=1, dst=2, direction=int(Direction.up), weight=1),
                LayoutEdge(src=3, dst=4, direction=int(Direction.east), weight=1),
            ),
        )
        node = SolveTreeNode(node_id="surf_rb", node_type=TreeNodeType.BLOCK, rooms=frozenset({1, 2, 3, 4}))
        inv = inventory_cluster(node, {}, graph, options=LayoutOptions(surface_separation=True))
        inv = dataclasses.replace(inv, active_edges=())
        form = formulate_cluster_model(inv)
        ext_overlap = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (0, 0, 1), 3: (2, 0, 0), 4: (2, 0, 1)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )
        ext_clean = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 1), 3: (2, 0, 0), 4: (3, 0, 1)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )
        state = {"saw_batch": False, "failed_single": False}

        def fake_solve(formulation, *args, **kwargs):
            cb = formulation.clearance_builder
            if not cb.has_active_surface_cuts():
                return ext_overlap
            batch = cb._surface_cut_batches[-1]
            if len(batch.surface_norm_keys) > 1:
                state["saw_batch"] = True
                raise LayoutInfeasibleError("synthetic surface deadlock (batch)")
            if not state["failed_single"]:
                state["failed_single"] = True
                raise LayoutInfeasibleError("synthetic surface deadlock (single)")
            return ext_clean

        with patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=fake_solve):
            res = solve_cluster_with_cutting_planes(form, node, options=LayoutOptions(timeout_seconds=10))
        assert res.solver_status == SolverStatus.OPTIMAL
        assert state["saw_batch"] is True
        assert state["failed_single"] is True
        assert len(form.clearance_builder.skipped_surface_pairs) == 1
        assert form.clearance_builder.has_active_surface_cuts() is True

    def test_pack_world_root_components_prefers_surface_disjoint_xy_and_falls_back(self) -> None:
        from romutil.layout.milp.normalization import (
            _select_anchored_offset,
            _select_axis_constrained_offset,
            pack_world_root_components,
        )
        from romutil.models import Direction, Room, TerrainType

        rooms = {
            1: Room(vnum=1, name="CityA", description="", terrain=TerrainType.CITY),
            2: Room(vnum=2, name="FieldB", description="", terrain=TerrainType.FIELD),
        }
        # Cross-component link places 2 directly beneath 1 at (0, 0, -1).
        # With surface_separation=True, packer avoids (0, 0) in XY and picks adjacent XY cell!
        graph = LayoutGraph(
            rooms=rooms,
            edges=(LayoutEdge(src=1, dst=2, direction=int(Direction.down), weight=1, cut=True),),
        )
        c1 = SolveTreeNode(node_id="comp_1", node_type=TreeNodeType.BLOCK, rooms=frozenset({1}))
        c2 = SolveTreeNode(node_id="comp_2", node_type=TreeNodeType.BLOCK, rooms=frozenset({2}))
        root = SolveTreeNode(
            node_id="world_root",
            node_type=TreeNodeType.BLOCK,
            rooms=frozenset(),
            children=(c1, c2),
            metadata={"cross_component_severed_edges": ((1, 2, int(Direction.down)),)},
        )
        sol1 = NodeSolution(node_id="comp_1", local_coordinates={1: Coord3D(0, 0, 0)})
        sol2 = NodeSolution(node_id="comp_2", local_coordinates={2: Coord3D(0, 0, 0)})

        packed_on = pack_world_root_components(
            root, {"comp_1": sol1, "comp_2": sol2}, graph=graph, options=LayoutOptions(surface_separation=True)
        )
        off_on = packed_on.metadata["child_offsets"]["comp_2"]
        assert (off_on.x, off_on.y) != (0, 0)

        packed_off = pack_world_root_components(
            root, {"comp_1": sol1, "comp_2": sol2}, graph=graph, options=LayoutOptions(surface_separation=False)
        )
        off_off = packed_off.metadata["child_offsets"]["comp_2"]
        assert (off_off.x, off_off.y) == (0, 0) and off_off.z == -1

        # Fallback: when every candidate overlaps occupied_surface_xy, return first 3D-free offset.
        huge_xy = {(x, y) for x in range(-40, 41) for y in range(-40, 41)}
        fb_anchored = _select_anchored_offset(
            active_links=[(1, Coord3D(0, 0, 0), 2, Coord3D(0, 0, 0), (0, 0, -1))],
            c_local_cells={(0, 0, 0)},
            occupied_cells={(0, 0, 0)},
            extents={},
            default_ext=(0, 0),
            step_u=1,
            c_local_surface_xy={(0, 0)},
            occupied_surface_xy=huge_xy,
        )
        assert fb_anchored is not None and fb_anchored.z == -1

        fb_axis = _select_axis_constrained_offset(
            active_axis=[(2, 0, 0)],
            c_local_cells={(0, 0, 0)},
            occupied_cells={(0, 0, 0)},
            default_ox=3,
            step_u=1,
            c_local_surface_xy={(0, 0)},
            occupied_surface_xy=huge_xy,
        )
        assert fb_axis == Coord3D(3, 0, 0)

    def test_surface_pre_unit_convergence_inject_and_continue(self) -> None:
        import dataclasses
        from unittest.mock import patch
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes
        from romutil.layout.milp.solver import SolvedClusterExtraction
        from romutil.models import Room, TerrainType
        from romutil.types import SolverStatus

        rooms = {v: Room(vnum=v, name=f"R{v}", description="", terrain=TerrainType.CITY) for v in (1, 2, 3, 4)}
        graph = LayoutGraph(rooms=rooms, edges=())
        node = SolveTreeNode(node_id="surf_pre_conv", node_type=TreeNodeType.BLOCK, rooms=frozenset({1, 2, 3, 4}))
        inv = dataclasses.replace(
            inventory_cluster(node, {}, graph, options=LayoutOptions(surface_separation=True)),
            active_edges=(),
        )
        form = formulate_cluster_model(inv)
        ext_timeout_cross = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 0), 3: (2, 0, 0), 4: (3, 0, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.TIMEOUT,
        )
        ext_conv_surf = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (0, 0, 1), 3: (2, 0, 0), 4: (3, 0, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )
        ext_clean = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 1), 3: (2, 0, 0), 4: (3, 0, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )
        crossing = ClearanceViolation(category="corridor_crossing", item_a=0, item_b=1)
        surf_v = ClearanceViolation(category="surface_room", item_a=1, item_b=2)

        # Case 1: conv_surface injects a new surface cut and re-enters SURFACE_CLEARANCE.
        seq_viols = [[crossing], [surf_v, crossing], []]
        idx = {"i": 0}

        def fake_detect(*_args, **_kwargs):
            v = seq_viols[min(idx["i"], len(seq_viols) - 1)]
            idx["i"] += 1
            return v

        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=[ext_timeout_cross, ext_clean]),
            patch("romutil.layout.milp.cluster._run_convergence_solve", return_value=ext_conv_surf),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=fake_detect),
        ):
            res = solve_cluster_with_cutting_planes(
                form, node, options=LayoutOptions(timeout_seconds=10, intermediate_ratio_gap=0.2, ratio_gap=0.05)
            )
        assert res.solver_status == SolverStatus.OPTIMAL
        assert form.clearance_builder.has_active_surface_cuts() is True

        # Case 2: conv_surface yields 0 new cuts and falls through with conv_crossings and then DONE.
        seq2 = [[crossing], [surf_v, crossing], [surf_v]]
        idx2 = {"i": 0}

        def fake_detect2(*_args, **_kwargs):
            v = seq2[min(idx2["i"], len(seq2) - 1)]
            idx2["i"] += 1
            return v

        form3 = formulate_cluster_model(inv)
        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", return_value=ext_timeout_cross),
            patch("romutil.layout.milp.cluster._run_convergence_solve", return_value=ext_conv_surf),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=fake_detect2),
            patch.object(form3.clearance_builder, "inject_clearance_cuts", return_value=0),
        ):
            res2 = solve_cluster_with_cutting_planes(
                form3, node, options=LayoutOptions(timeout_seconds=10, intermediate_ratio_gap=0.2, ratio_gap=0.05)
            )
        assert res2 == ext_timeout_cross

        # Case 3: conv_surface with no conv_crossings exits DONE immediately when inject returns 0.
        form4 = formulate_cluster_model(inv)
        seq3 = [[crossing], [surf_v]]
        idx3 = {"i": 0}

        def fake_detect3(*_args, **_kwargs):
            v = seq3[min(idx3["i"], len(seq3) - 1)]
            idx3["i"] += 1
            return v

        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", return_value=ext_timeout_cross),
            patch("romutil.layout.milp.cluster._run_convergence_solve", return_value=ext_conv_surf),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=fake_detect3),
            patch.object(form4.clearance_builder, "inject_clearance_cuts", return_value=0),
        ):
            res3 = solve_cluster_with_cutting_planes(
                form4, node, options=LayoutOptions(timeout_seconds=10, intermediate_ratio_gap=0.2, ratio_gap=0.05)
            )
        assert res3 == ext_conv_surf

    def test_surface_final_convergence_branches(self) -> None:
        import dataclasses
        from unittest.mock import patch
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes
        from romutil.layout.milp.solver import SolvedClusterExtraction
        from romutil.models import Room, TerrainType
        from romutil.types import SolverStatus

        rooms = {v: Room(vnum=v, name=f"R{v}", description="", terrain=TerrainType.CITY) for v in (1, 2, 3, 4)}
        graph = LayoutGraph(rooms=rooms, edges=())
        node = SolveTreeNode(node_id="surf_fin_conv", node_type=TreeNodeType.BLOCK, rooms=frozenset({1, 2, 3, 4}))
        inv = dataclasses.replace(
            inventory_cluster(node, {}, graph, options=LayoutOptions(surface_separation=True)),
            active_edges=(
                ActiveEdge(
                    edge_id="corr_3_4",
                    src=3,
                    dst=4,
                    direction=(1, 0, 0),
                    min_length=4,
                    associated_rooms=frozenset({3, 4}),
                    associated_children=frozenset(),
                    is_compacted=True,
                ),
            ),
        )
        ext_feas = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 1), 3: (0, 2, 0), 4: (4, 2, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.FEASIBLE,
        )
        ext_surf = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (0, 0, 1), 3: (0, 2, 0), 4: (4, 2, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )
        surf_v = ClearanceViolation(category="surface_room", item_a=1, item_b=2)
        phys_v = ClearanceViolation(category="parent_room", item_a=1, item_b=2)
        comp_cross = ClearanceViolation(category="corridor_crossing", item_a=0, item_b=0)

        # 1. final_surface injects cut -> re-enters loop -> finishes clean on next pass.
        form1 = formulate_cluster_model(inv)
        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", return_value=ext_feas),
            patch("romutil.layout.milp.cluster._run_convergence_solve", side_effect=[ext_surf, ext_feas]),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=[[], [surf_v], [], []]),
        ):
            assert solve_cluster_with_cutting_planes(form1, node, options=LayoutOptions(timeout_seconds=10)) == ext_feas
        assert form1.clearance_builder.has_active_surface_cuts() is True

        # 2. final_surface with 0 new cuts falls back to verified incumbent.
        form2 = formulate_cluster_model(inv)
        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", return_value=ext_feas),
            patch("romutil.layout.milp.cluster._run_convergence_solve", return_value=ext_surf),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=[[], [surf_v]]),
            patch.object(form2.clearance_builder, "inject_clearance_cuts", return_value=0),
        ):
            assert solve_cluster_with_cutting_planes(form2, node, options=LayoutOptions(timeout_seconds=10)) == ext_feas

        # 3. final_compacted with 0 new cuts and no incumbent returns final_extraction.
        form3 = formulate_cluster_model(inv)
        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", return_value=ext_feas),
            patch("romutil.layout.milp.cluster._run_convergence_solve", return_value=ext_surf),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=[[comp_cross], [comp_cross]]),
            patch.object(form3.clearance_builder, "inject_clearance_cuts", return_value=0),
        ):
            res3 = solve_cluster_with_cutting_planes(form3, node, options=LayoutOptions(timeout_seconds=10))
        assert res3 == ext_surf

        # 4. final_physical with 0 new cuts after surface cut attempt accepts best_surface_extraction / best_physical_extraction.
        form4 = formulate_cluster_model(inv)
        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", return_value=ext_feas),
            patch("romutil.layout.milp.cluster._run_convergence_solve", side_effect=[ext_surf, ext_surf]),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=[[], [surf_v], [], [phys_v]]),
            patch.object(form4.clearance_builder, "inject_clearance_cuts", side_effect=[1, 0]),
        ):
            form4.clearance_builder.confirm_pending_surface_batch()
            res4 = solve_cluster_with_cutting_planes(form4, node, options=LayoutOptions(timeout_seconds=10))
        assert res4 == ext_feas

    def test_surface_exhaustion_and_attempted_fallbacks(self) -> None:
        import dataclasses
        from unittest.mock import patch
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes
        from romutil.layout.milp.solver import LayoutInfeasibleError, SolvedClusterExtraction
        from romutil.models import Room, TerrainType
        from romutil.types import LayoutSolverError, SolverStatus

        rooms = {v: Room(vnum=v, name=f"R{v}", description="", terrain=TerrainType.CITY) for v in (1, 2)}
        graph = LayoutGraph(rooms=rooms, edges=())
        node = SolveTreeNode(node_id="surf_fb", node_type=TreeNodeType.BLOCK, rooms=frozenset({1, 2}))
        inv = dataclasses.replace(
            inventory_cluster(node, {}, graph, options=LayoutOptions(surface_separation=True)),
            active_edges=(),
        )
        ext_surf = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (0, 0, 1)},
            raw_child_offsets={},
            solver_status=SolverStatus.FEASIBLE,
        )
        surf_v = ClearanceViolation(category="surface_room", item_a=1, item_b=2)
        phys_v = ClearanceViolation(category="parent_room", item_a=1, item_b=2)

        # LayoutInfeasibleError after surface batch rolled back falls back to best_physical_extraction.
        form1 = formulate_cluster_model(inv)
        with (
            patch(
                "romutil.layout.milp.cluster.solve_and_extract",
                side_effect=[ext_surf, LayoutInfeasibleError("deadlock 1"), LayoutInfeasibleError("deadlock 2")],
            ),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", return_value=[surf_v]),
        ):
            res1 = solve_cluster_with_cutting_planes(form1, node, options=LayoutOptions(timeout_seconds=10))
        assert res1 == ext_surf

        # LayoutSolverError after surface cut attempted falls back to best_physical_extraction.
        form2 = formulate_cluster_model(inv)
        with (
            patch(
                "romutil.layout.milp.cluster.solve_and_extract",
                side_effect=[ext_surf, LayoutSolverError("timeout")],
            ),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", return_value=[surf_v]),
        ):
            res2 = solve_cluster_with_cutting_planes(form2, node, options=LayoutOptions(timeout_seconds=2))
        assert res2 == ext_surf

        # new_cuts == 0 in PHYSICAL_CLEARANCE after surface cut rolled back accepts best_physical_extraction.
        form3 = formulate_cluster_model(inv)
        seq3 = [[surf_v], [phys_v]]
        i3 = {"i": 0}

        def fake_detect3(*_args, **_kwargs):
            v = seq3[min(i3["i"], len(seq3) - 1)]
            i3["i"] += 1
            return v

        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=[ext_surf, ext_surf, LayoutInfeasibleError("stop")]),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=fake_detect3),
            patch.object(form3.clearance_builder, "inject_clearance_cuts", side_effect=[1, 0]),
        ):
            res3 = solve_cluster_with_cutting_planes(form3, node, options=LayoutOptions(timeout_seconds=10))
        assert res3 == ext_surf

        # phys_unsat in PHYSICAL_CLEARANCE after surface cut rolled back accepts best_physical_extraction.
        form4 = formulate_cluster_model(inv)
        i4 = {"i": 0}

        def fake_detect4(*_args, **_kwargs):
            v = seq3[min(i4["i"], len(seq3) - 1)]
            i4["i"] += 1
            return v

        def fake_inject4(viols, *args, **kwargs):
            if viols and viols[0].category == "parent_room":
                form4.clearance_builder.unsatisfiable_collisions.append(phys_v)
                return 0
            return 1

        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", return_value=ext_surf),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=fake_detect4),
            patch.object(form4.clearance_builder, "inject_clearance_cuts", side_effect=fake_inject4),
        ):
            res4 = solve_cluster_with_cutting_planes(form4, node, options=LayoutOptions(timeout_seconds=10))
        assert res4 == ext_surf


class TestSmallClusterAndSpeculativeBounds:
    """Tests for small-cluster threading, Stage-2 gap relaxation, iter-0 planar gating, and unit-crossing caps."""

    def test_small_cluster_uses_single_thread_across_all_passes(self) -> None:
        """Clusters with n_entities <= 20 request threads=1 on Pass 0, intermediate, and CONVERGENCE passes."""
        from romutil.layout.milp.cluster import SolvedClusterExtraction, solve_cluster_with_cutting_planes

        mock_formulation = MagicMock()
        mock_formulation.clearance_builder.inject_clearance_cuts.return_value = 1

        for n_rooms, expected in ((20, [1, 1, 1]), (50, [4, 1, 4]), (51, [4, 4, 4])):
            node = SolveTreeNode(
                node_id=f"small_th_{n_rooms}",
                node_type=TreeNodeType.RIGID_CLUSTER,
                rooms=frozenset(range(1, n_rooms + 1)),
            )
            solve_calls: list[dict[str, Any]] = []
            det_idx = 0

            def mock_solve(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
                solve_calls.append(kwargs)
                return SolvedClusterExtraction(
                    raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 0)},
                    raw_child_offsets={},
                    solver_status=SolverStatus.OPTIMAL,
                )

            def mock_detect(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
                nonlocal det_idx
                det_idx += 1
                if det_idx == 1:
                    return [ClearanceViolation(category="parent_room", item_a=1, item_b=2)]
                return []

            with (
                patch("romutil.layout.milp.cluster.os.cpu_count", return_value=8),
                patch("time.monotonic", side_effect=[float(i) for i in range(10)]),
                patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
                patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
            ):
                solve_cluster_with_cutting_planes(
                    formulation=mock_formulation,
                    node=node,
                    options=LayoutOptions(),
                    total_cluster_budget=100.0,
                )

            assert [c["solver_options"]["threads"] for c in solve_calls] == expected

    def test_stage2_relaxes_intermediate_ratio_gap_only_with_slack_and_unset_option(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Stage-2 relaxes intermediate ratioGap to >=0.50 when has_slack is True and intermediate_ratio_gap is None."""
        from romutil.layout.milp.cluster import SolvedClusterExtraction, solve_cluster_with_cutting_planes
        from romutil.layout.milp.formulation import ClusterFormulation

        child = SolveTreeNode(node_id="c", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({2}))
        node = SolveTreeNode(
            node_id="n_gap",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1}),
            children=(child,),
        )
        inv = ClusterInventory(
            node=node,
            rooms=(1,),
            children=(child,),
            child_solutions={
                "c": NodeSolution(
                    node_id="c",
                    local_coordinates={2: Coord3D(0, 0, 0)},
                    sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),),
                    port_coordinates={2: Coord3D(0, 0, 0)},
                )
            },
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge(
                    edge_id="e1",
                    src=1,
                    dst=("c", 2),
                    direction=(0, 1, 0),
                    min_length=1,
                    associated_rooms=frozenset({1, 2}),
                    associated_children=frozenset({"c"}),
                    allow_transverse_slack=True,
                ),
            ),
        )
        ext = SolvedClusterExtraction({1: (0, 0, 0)}, {"c": (0, 1, 0)}, SolverStatus.FEASIBLE)
        phys_v = ClearanceViolation(category="parent_room", item_a=1, item_b=2)

        def _run(options: LayoutOptions, *, escalate_to_stage2: bool) -> list[float]:
            form = formulate_cluster_model(inv)
            gaps: list[float] = []
            seq = (
                [LayoutInfeasibleError("s0"), ext, ext, ext]
                if escalate_to_stage2
                else [ext, ext, ext]
            )
            idx = {"i": 0}
            det_idx = {"i": 0}

            def mock_solve(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
                gaps.append(kwargs["solver_options"]["ratioGap"])
                val = seq[idx["i"]]
                idx["i"] += 1
                if isinstance(val, Exception):
                    raise val
                return val

            def mock_detect(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
                det_idx["i"] += 1
                return [phys_v] if det_idx["i"] == 1 else []

            monkeypatch.setattr(ClusterFormulation, "unlock_vertical_transverse_slack", lambda _self: False)
            monkeypatch.setattr(ClusterFormulation, "unlock_horizontal_transverse_slack", lambda _self: True)
            with (
                patch("time.monotonic", side_effect=[float(i) for i in range(25)]),
                patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve),
                patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect),
                patch.object(form.clearance_builder, "inject_clearance_cuts", return_value=1),
            ):
                solve_cluster_with_cutting_planes(
                    formulation=form,
                    node=node,
                    options=options,
                    total_cluster_budget=100.0,
                )
            return gaps

        # Positive: has_slack + slack_stage >= 2 + intermediate_ratio_gap=None -> >= 0.50 on intermediate pass.
        gaps_s2 = _run(LayoutOptions(ratio_gap=0.05), escalate_to_stage2=True)
        assert gaps_s2[2] == 0.50
        # Negative 1: slack_stage == 0 keeps 0.05.
        gaps_s0 = _run(LayoutOptions(ratio_gap=0.05), escalate_to_stage2=False)
        assert gaps_s0[1] == 0.05
        # Negative 2: explicit intermediate_ratio_gap is preserved even at slack_stage >= 2.
        gaps_exp = _run(LayoutOptions(ratio_gap=0.05, intermediate_ratio_gap=0.12), escalate_to_stage2=True)
        assert gaps_exp[2] == 0.12

        # Negative 3: non-slack large cluster (slack_stage defaults to 3 with has_slack=False) stays at 0.20, not 0.50.
        large_node = SolveTreeNode(
            node_id="n_noslack",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset(range(1, 25)),
        )
        mock_form = MagicMock()
        mock_form.clearance_builder.inject_clearance_cuts.return_value = 1
        noslack_gaps: list[float] = []
        d_i = {"i": 0}

        def mock_solve_ns(*args: Any, **kwargs: Any) -> SolvedClusterExtraction:
            noslack_gaps.append(kwargs["solver_options"]["ratioGap"])
            return SolvedClusterExtraction({1: (0, 0, 0)}, {}, SolverStatus.OPTIMAL)

        def mock_detect_ns(*args: Any, **kwargs: Any) -> list[ClearanceViolation]:
            d_i["i"] += 1
            return [phys_v] if d_i["i"] == 1 else []

        with (
            patch("time.monotonic", side_effect=[float(i) for i in range(10)]),
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=mock_solve_ns),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_detect_ns),
        ):
            solve_cluster_with_cutting_planes(
                formulation=mock_form,
                node=large_node,
                options=LayoutOptions(ratio_gap=0.05),
                total_cluster_budget=200.0,
            )
        assert noslack_gaps == [0.05, 0.20, 0.05]

    def test_allow_iter0_planar_escalation_blocks_stage2_at_iter0_only(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """allow_iter0_planar_escalation=False blocks Stage 2/3 at iteration 0 while allowing Stage 1 and iteration > 0."""
        from romutil.layout.milp.cluster import SolvedClusterExtraction, solve_cluster_with_cutting_planes
        from romutil.layout.milp.formulation import ClusterFormulation

        child = SolveTreeNode(node_id="c", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({2}))
        node = SolveTreeNode(
            node_id="n_iter0",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1}),
            children=(child,),
        )
        inv = ClusterInventory(
            node=node,
            rooms=(1,),
            children=(child,),
            child_solutions={
                "c": NodeSolution(
                    node_id="c",
                    local_coordinates={2: Coord3D(0, 0, 0)},
                    sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),),
                    port_coordinates={2: Coord3D(0, 0, 0)},
                )
            },
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge(
                    edge_id="e1",
                    src=1,
                    dst=("c", 2),
                    direction=(0, 1, 0),
                    min_length=1,
                    associated_rooms=frozenset({1, 2}),
                    associated_children=frozenset({"c"}),
                    allow_transverse_slack=True,
                ),
            ),
        )

        # Positive: Iteration 0 infeasible with Stage 1 available -> Stage 1 runs, Stage 2 is blocked.
        stages: list[str] = []
        monkeypatch.setattr(
            ClusterFormulation,
            "unlock_vertical_transverse_slack",
            lambda _self: stages.append("v") or True,
        )
        monkeypatch.setattr(
            ClusterFormulation,
            "unlock_horizontal_transverse_slack",
            lambda _self: stages.append("h") or True,
        )
        form1 = formulate_cluster_model(inv)
        with patch(
            "romutil.layout.milp.cluster.solve_and_extract",
            side_effect=[LayoutInfeasibleError("s0"), LayoutInfeasibleError("s1")],
        ):
            with pytest.raises(LayoutInfeasibleError):
                solve_cluster_with_cutting_planes(
                    formulation=form1,
                    node=node,
                    options=LayoutOptions(timeout_seconds=10),
                    allow_iter0_planar_escalation=False,
                )
        assert stages == ["v"]

        # Negative: Iteration > 0 still escalates to Stage 2 even when allow_iter0_planar_escalation=False.
        stages.clear()
        form2 = formulate_cluster_model(inv)
        ext_ok = SolvedClusterExtraction({1: (0, 0, 0)}, {"c": (0, 1, 0)}, SolverStatus.OPTIMAL)
        phys_v = ClearanceViolation(category="parent_room", item_a=1, item_b=2)
        det_calls = {"i": 0}

        def mock_det(*_args: Any, **_kwargs: Any) -> list[ClearanceViolation]:
            det_calls["i"] += 1
            return [phys_v] if det_calls["i"] == 1 else []

        with (
            patch(
                "romutil.layout.milp.cluster.solve_and_extract",
                side_effect=[ext_ok, LayoutInfeasibleError("s0"), LayoutInfeasibleError("s1"), ext_ok, ext_ok],
            ),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_det),
            patch.object(form2.clearance_builder, "inject_clearance_cuts", return_value=1),
        ):
            res = solve_cluster_with_cutting_planes(
                formulation=form2,
                node=node,
                options=LayoutOptions(timeout_seconds=10),
                allow_iter0_planar_escalation=False,
            )
        assert res == ext_ok
        assert stages == ["v", "h"]

    def test_speculative_stage2_churn_circuit_breaker_positive_and_negative(self) -> None:
        """Speculative Stage-2 churn aborts after 2 timeouts with no physical incumbent only when defer_sheared_polish_children is set."""
        from romutil.layout.milp.cluster import (
            SolvedClusterExtraction,
            UnresolvableCollisionError,
            solve_cluster_with_cutting_planes,
        )

        child = SolveTreeNode(node_id="c", node_type=TreeNodeType.RIGID_CLUSTER, rooms=frozenset({2}))
        node = SolveTreeNode(
            node_id="n_churn",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1}),
            children=(child,),
        )
        inv = ClusterInventory(
            node=node,
            rooms=(1,),
            children=(child,),
            child_solutions={
                "c": NodeSolution(
                    node_id="c",
                    local_coordinates={2: Coord3D(0, 0, 0)},
                    sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),),
                    port_coordinates={2: Coord3D(0, 0, 0)},
                )
            },
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge(
                    edge_id="e1",
                    src=1,
                    dst=("c", 2),
                    direction=(0, 1, 0),
                    min_length=1,
                    associated_rooms=frozenset({1, 2}),
                    associated_children=frozenset({"c"}),
                    allow_transverse_slack=True,
                ),
            ),
        )
        ext_ok = SolvedClusterExtraction({1: (0, 0, 0)}, {"c": (0, 1, 0)}, SolverStatus.OPTIMAL)
        ext_to_shear = SolvedClusterExtraction({1: (0, 0, 0)}, {"c": (1, 1, 0)}, SolverStatus.TIMEOUT)
        phys_v = ClearanceViolation(category="room_child", item_a=1, item_b=("c", 0))

        # Positive: defer_sheared_polish_children set -> aborts on 2nd Stage-2 timeout with unresolved physical collision.
        form_pos = formulate_cluster_model(inv)
        det_pos = {"i": 0}

        def mock_det_pos(*_args: Any, **_kwargs: Any) -> list[ClearanceViolation]:
            det_pos["i"] += 1
            return [phys_v]

        with (
            patch(
                "romutil.layout.milp.cluster.solve_and_extract",
                side_effect=[ext_ok, LayoutInfeasibleError("s0"), ext_to_shear, ext_to_shear],
            ),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_det_pos),
            patch.object(form_pos.clearance_builder, "inject_clearance_cuts", return_value=1),
        ):
            with pytest.raises(UnresolvableCollisionError) as exc_info:
                solve_cluster_with_cutting_planes(
                    formulation=form_pos,
                    node=node,
                    options=LayoutOptions(timeout_seconds=10),
                    defer_sheared_polish_children=frozenset({"c"}),
                )
        assert exc_info.value.speculative_stage2_abort is True
        assert exc_info.value.collisions == (phys_v,)

        # Negative: defer_sheared_polish_children=None -> does NOT abort after 2 Stage-2 timeouts; converges cleanly.
        form_neg = formulate_cluster_model(inv)
        det_neg = {"i": 0}

        def mock_det_neg(*_args: Any, **_kwargs: Any) -> list[ClearanceViolation]:
            det_neg["i"] += 1
            return [phys_v] if det_neg["i"] <= 3 else []

        with (
            patch(
                "romutil.layout.milp.cluster.solve_and_extract",
                side_effect=[ext_ok, LayoutInfeasibleError("s0"), ext_to_shear, ext_to_shear, ext_ok, ext_ok],
            ),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_det_neg),
            patch.object(form_neg.clearance_builder, "inject_clearance_cuts", return_value=1),
        ):
            res = solve_cluster_with_cutting_planes(
                formulation=form_neg,
                node=node,
                options=LayoutOptions(timeout_seconds=10),
                defer_sheared_polish_children=None,
            )
        assert res == ext_ok

    def test_unit_crossing_round_and_time_caps(self) -> None:
        """Optional unit-edge crossing refinement stops after 5 rounds or 15s cap and preserves verified incumbent."""
        from romutil.layout.milp.cluster import SolvedClusterExtraction, solve_cluster_with_cutting_planes

        node = SolveTreeNode(
            node_id="unit_cap_node",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2, 3, 4}),
        )
        ae_x = ActiveEdge("int_1_2", 1, 2, (1, 0, 0), min_length=1, associated_rooms=frozenset({1, 2}), associated_children=frozenset())
        ae_y = ActiveEdge("int_3_4", 3, 4, (0, 1, 0), min_length=1, associated_rooms=frozenset({3, 4}), associated_children=frozenset())
        unit_v = ClearanceViolation(category="corridor_crossing", item_a=0, item_b=1)
        phys_v = ClearanceViolation(category="parent_room", item_a=1, item_b=2)
        ext_ok = SolvedClusterExtraction({1: (0, 0, 0), 2: (1, 0, 0)}, {}, SolverStatus.OPTIMAL)

        # Case 1: Round cap stops injecting after exactly 5 rounds when within 15s.
        form1 = MagicMock()
        form1.inventory.active_edges = (ae_x, ae_y)
        injected1: list[int] = []
        form1.clearance_builder.inject_clearance_cuts.side_effect = lambda viols, **_kw: (
            injected1.append(len(viols)) or 1
        )
        with (
            patch("time.monotonic", side_effect=[float(i) for i in range(40)]),
            patch("romutil.layout.milp.cluster.solve_and_extract", return_value=ext_ok),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", return_value=[unit_v]),
        ):
            res1 = solve_cluster_with_cutting_planes(
                formulation=form1,
                node=node,
                options=LayoutOptions(timeout_seconds=60),
                total_cluster_budget=100.0,
            )
        assert res1 == ext_ok
        assert len(injected1) == 5

        # Case 2: Time cap stops repair on post-cap physical_collisions and returns verified incumbent.
        form2 = MagicMock()
        form2.inventory.active_edges = (ae_x, ae_y)
        injected2: list[list[ClearanceViolation]] = []
        form2.clearance_builder.inject_clearance_cuts.side_effect = lambda viols, **_kw: (
            injected2.append(list(viols)) or 1
        )
        det_seq = [[unit_v], [phys_v]]
        d_idx = {"i": 0}

        def mock_det2(*_args: Any, **_kwargs: Any) -> list[ClearanceViolation]:
            v = det_seq[min(d_idx["i"], len(det_seq) - 1)]
            d_idx["i"] += 1
            return v

        # t_start=0.0; iter 0 elapsed=1.0 -> injects unit_v (start_elapsed=1.0); iter 1 pre-solve=5.0, post-solve=20.0 (>= 1.0 + 15.0) -> stops on phys_v.
        with (
            patch("time.monotonic", side_effect=[0.0, 1.0, 5.0, 20.0]),
            patch("romutil.layout.milp.cluster.solve_and_extract", return_value=ext_ok),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=mock_det2),
        ):
            res2 = solve_cluster_with_cutting_planes(
                formulation=form2,
                node=node,
                options=LayoutOptions(timeout_seconds=60),
                total_cluster_budget=100.0,
            )
        assert res2 == ext_ok
        assert injected2 == [[unit_v]]

    def test_surface_batch_limit_recovers_after_single_skip_and_confirmed_batches(self) -> None:
        """surface_batch_limit resets to full batching on single-pair skip and doubles on confirmed pending batches."""
        from types import SimpleNamespace
        from romutil.layout.milp.cluster import SolvedClusterExtraction, solve_cluster_with_cutting_planes

        node = SolveTreeNode(
            node_id="surf_aimd_node",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2, 3, 4}),
        )
        surf_v = ClearanceViolation(category="surface_room", item_a=1, item_b=2)
        ext_ok = SolvedClusterExtraction({1: (0, 0, 0)}, {}, SolverStatus.OPTIMAL)

        def _make_form(batch_sizes_on_inject: list[int]) -> tuple[MagicMock, list[int]]:
            form = MagicMock()
            cb = form.clearance_builder
            cb._surface_cut_batches = []
            cb.unsatisfiable_collisions = []
            cb.filter_actionable_surface_violations.side_effect = lambda vs: list(vs)
            recorded_caps: list[int] = []
            inj_idx = {"i": 0}

            def _inject(viols: Any, *, max_cuts_per_pass: int = 20, **_kw: Any) -> int:
                is_surface = any(
                    str(getattr(v, "category", "")).startswith("surface_") for v in viols
                )
                if not is_surface:
                    return 1
                recorded_caps.append(max_cuts_per_pass)
                sz = (
                    batch_sizes_on_inject[inj_idx["i"]]
                    if inj_idx["i"] < len(batch_sizes_on_inject)
                    else 1
                )
                inj_idx["i"] += 1
                cb._surface_cut_batches.append(
                    SimpleNamespace(
                        surface_norm_keys=tuple((k, k + 1) for k in range(sz)),
                        confirmed=False,
                    )
                )
                return sz

            def _rollback(*, mark_skipped: bool) -> int:
                if cb._surface_cut_batches:
                    cb._surface_cut_batches.pop()
                return 1

            def _confirm() -> None:
                if cb._surface_cut_batches:
                    cb._surface_cut_batches[-1].confirmed = True

            cb.inject_clearance_cuts.side_effect = _inject
            cb.rollback_last_surface_batch.side_effect = _rollback
            cb.confirm_pending_surface_batch.side_effect = _confirm
            return form, recorded_caps

        # Case 1: multi-pair rollback narrows to 1; subsequent single-pair rollback skips & resets to full cap (12).
        form1, caps1 = _make_form([3, 1, 3])
        solve_seq1 = [ext_ok, LayoutInfeasibleError("batch"), ext_ok, LayoutInfeasibleError("single"), ext_ok, ext_ok, ext_ok]
        det_seq1 = [[surf_v], [surf_v], [surf_v], []]
        d1 = {"i": 0}

        def _det1(*_args: Any, **_kwargs: Any) -> list[ClearanceViolation]:
            v = det_seq1[min(d1["i"], len(det_seq1) - 1)]
            d1["i"] += 1
            return v

        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=solve_seq1),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=_det1),
        ):
            res1 = solve_cluster_with_cutting_planes(
                formulation=form1,
                node=node,
                options=LayoutOptions(timeout_seconds=60, max_cuts_per_pass=12),
                total_cluster_budget=100.0,
            )
        assert res1 == ext_ok
        assert caps1 == [12, 1, 12]

        # Case 2: narrowed limit doubles on each confirmed pending batch (1 -> 2 -> 4 -> 8 -> None/12).
        form2, caps2 = _make_form([3, 1, 2, 4, 8, 12])
        solve_seq2 = [ext_ok, LayoutInfeasibleError("batch"), ext_ok, ext_ok, ext_ok, ext_ok, ext_ok, ext_ok, ext_ok]
        det_seq2 = [[surf_v], [surf_v], [surf_v], [surf_v], [surf_v], [surf_v], []]
        d2 = {"i": 0}

        def _det2(*_args: Any, **_kwargs: Any) -> list[ClearanceViolation]:
            v = det_seq2[min(d2["i"], len(det_seq2) - 1)]
            d2["i"] += 1
            return v

        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=solve_seq2),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=_det2),
        ):
            res2 = solve_cluster_with_cutting_planes(
                formulation=form2,
                node=node,
                options=LayoutOptions(timeout_seconds=60, max_cuts_per_pass=12),
                total_cluster_budget=100.0,
            )
        assert res2 == ext_ok
        assert caps2 == [12, 1, 2, 4, 8, 12]

        # Negative check: no pending batch (empty _surface_cut_batches after rollback) does NOT double limit on next surface call.
        form3, caps3 = _make_form([3, 1])
        solve_seq3 = [ext_ok, LayoutInfeasibleError("batch"), ext_ok, ext_ok, ext_ok, ext_ok]
        phys_v = ClearanceViolation(category="parent_room", item_a=1, item_b=2)
        det_seq3 = [[surf_v], [phys_v], [surf_v], []]
        d3 = {"i": 0}

        def _det3(*_args: Any, **_kwargs: Any) -> list[ClearanceViolation]:
            v = det_seq3[min(d3["i"], len(det_seq3) - 1)]
            d3["i"] += 1
            return v

        with (
            patch("romutil.layout.milp.cluster.solve_and_extract", side_effect=solve_seq3),
            patch("romutil.layout.milp.cluster.detect_cluster_collisions", side_effect=_det3),
        ):
            res3 = solve_cluster_with_cutting_planes(
                formulation=form3,
                node=node,
                options=LayoutOptions(timeout_seconds=60, max_cuts_per_pass=12),
                total_cluster_budget=100.0,
            )
        assert res3 == ext_ok
        assert caps3 == [12, 1]
