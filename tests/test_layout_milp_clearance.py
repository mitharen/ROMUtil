"""Unit tests for child-child geometric clearance and separation across shared boundary ports."""

from __future__ import annotations

import dataclasses

from romutil.layout.geometry import BoundingBox3D
from romutil.layout.ir import (
    ArticulationPointCut,
    LayoutEdge,
    LayoutGraph,
    NodeSolution,
    SolveTreeNode,
    SplitPairCut,
)
from romutil.layout.milp import (
    ClusterFormulation,
    detect_cluster_collisions,
    formulate_cluster_model,
    inventory_cluster,
)
from romutil.layout.milp.clearance import (
    ClearanceConstraintBuilder,
    ClearanceViolation,
    VIOLATION_TIER_PRIORITY,
)
from romutil.layout.milp.inventory import ActiveEdge, ClusterInventory
from romutil.layout.milp.solver import SolvedClusterExtraction
from romutil.models import Direction, Room
from romutil.types import (
    Coord3D,
    LayoutOptions,
    SolverStatus,
)
from unittest.mock import MagicMock, patch

import pytest


def _make_graph(
    rooms: list[int],
    edges: list[tuple[int, int, Direction | int, int]],
    cut_edges: list[tuple[int, int, Direction | int, int]] | None = None,
) -> LayoutGraph:
    """Construct a LayoutGraph for testing."""
    room_defs = {
        v: Room(vnum=v, name=f"Room {v}", description="", exits=())
        for v in rooms
    }
    layout_edges: list[LayoutEdge] = [
        LayoutEdge(src=u, dst=v, direction=int(d), weight=w, cut=False)
        for u, v, d, w in edges
    ]
    if cut_edges:
        for u, v, d, w in cut_edges:
            layout_edges.append(
                LayoutEdge(src=u, dst=v, direction=int(d), weight=w, cut=True)
            )
    return LayoutGraph(rooms=room_defs, edges=tuple(layout_edges))


class TestChildChildClearance:
    """Tests for pairwise child-child sub-box clearance across shared boundary ports and poles."""

    def test_child_child_separation_shared_boundary_port(self) -> None:
        """Child clusters sharing a boundary port have their interior sub-boxes separated."""
        # Child 1: Split pair cluster possessing interior room 10 and boundary port 1
        c1 = SolveTreeNode(
            node_id="c_spqr",
            node_type="leaf",
            rooms=frozenset({10}),
            metadata={"cut_contract": SplitPairCut(poles=frozenset({1, 2}))},
        )
        # Child 2: Articulation cluster possessing interior room 20 and anchored at boundary port 1
        c2 = SolveTreeNode(
            node_id="c_artic",
            node_type="leaf",
            rooms=frozenset({20}),
            metadata={"cut_contract": ArticulationPointCut(anchor_vnum=1)},
        )
        parent = SolveTreeNode(
            node_id="p_root",
            node_type="container",
            rooms=frozenset({1, 2}),
            children=(c1, c2),
        )

        sol1 = NodeSolution(
            node_id="c_spqr",
            local_coordinates={10: Coord3D(0, 1, 0)},
            port_coordinates={1: Coord3D(0, 0, 0), 2: Coord3D(0, 2, 0)},
            sub_boxes=(BoundingBox3D(0, 0, 1, 1, 0, 0),),
        )
        sol2 = NodeSolution(
            node_id="c_artic",
            local_coordinates={20: Coord3D(1, 0, 0)},
            port_coordinates={1: Coord3D(0, 0, 0)},
            sub_boxes=(BoundingBox3D(1, 1, 0, 0, 0, 0),),
        )

        graph = _make_graph([1, 2, 10, 20], [])
        inv = inventory_cluster(
            node=parent,
            child_solutions={"c_spqr": sol1, "c_artic": sol2},
            graph=graph,
        )
        formulation = ClusterFormulation(inventory=inv)
        formulation.clearance_builder.add_child_child_separation()

        # Both sub-boxes must be registered for disjunctive separation
        separated = formulation.clearance_builder.separated_pairs
        assert ("child_child", ("c_artic", 0), ("c_spqr", 0)) in separated or (
            "child_child",
            ("c_spqr", 0),
            ("c_artic", 0),
        ) in separated
        assert hasattr(formulation.model, "child_child_br")

    def test_child_child_separation_shared_split_pair_poles(self) -> None:
        """Parallel split-pair child clusters sharing poles have their interior sub-boxes separated."""
        c1 = SolveTreeNode(
            node_id="c_branch_a",
            node_type="leaf",
            rooms=frozenset({10}),
            metadata={"cut_contract": SplitPairCut(poles=frozenset({1, 2}))},
        )
        c2 = SolveTreeNode(
            node_id="c_branch_b",
            node_type="leaf",
            rooms=frozenset({20}),
            metadata={"cut_contract": SplitPairCut(poles=frozenset({1, 2}))},
        )
        parent = SolveTreeNode(
            node_id="p_split",
            node_type="container",
            rooms=frozenset({1, 2}),
            children=(c1, c2),
        )

        sol1 = NodeSolution(
            node_id="c_branch_a",
            local_coordinates={10: Coord3D(0, 1, 0)},
            port_coordinates={1: Coord3D(0, 0, 0), 2: Coord3D(0, 2, 0)},
            sub_boxes=(BoundingBox3D(0, 0, 1, 1, 0, 0),),
        )
        sol2 = NodeSolution(
            node_id="c_branch_b",
            local_coordinates={20: Coord3D(1, 1, 0)},
            port_coordinates={1: Coord3D(0, 0, 0), 2: Coord3D(0, 2, 0)},
            sub_boxes=(BoundingBox3D(1, 1, 1, 1, 0, 0),),
        )

        graph = _make_graph([1, 2, 10, 20], [])
        inv = inventory_cluster(
            node=parent,
            child_solutions={"c_branch_a": sol1, "c_branch_b": sol2},
            graph=graph,
        )
        formulation = ClusterFormulation(inventory=inv)
        formulation.clearance_builder.add_child_child_separation()

        separated = formulation.clearance_builder.separated_pairs
        assert ("child_child", ("c_branch_a", 0), ("c_branch_b", 0)) in separated or (
            "child_child",
            ("c_branch_b", 0),
            ("c_branch_a", 0),
        ) in separated
        assert hasattr(formulation.model, "child_child_br")

    def test_detect_cluster_collisions_shared_boundary_port_overlap(self) -> None:
        """Overlapping child sub-boxes sharing a boundary port are detected as collisions."""
        c1 = SolveTreeNode(
            node_id="c1",
            node_type="leaf",
            rooms=frozenset({10}),
            metadata={"cut_contract": SplitPairCut(poles=frozenset({1, 2}))},
        )
        c2 = SolveTreeNode(
            node_id="c2",
            node_type="leaf",
            rooms=frozenset({20}),
            metadata={"cut_contract": ArticulationPointCut(anchor_vnum=1)},
        )
        parent = SolveTreeNode(
            node_id="p_root",
            node_type="container",
            rooms=frozenset({1, 2}),
            children=(c1, c2),
        )

        sol1 = NodeSolution(
            node_id="c1",
            local_coordinates={10: Coord3D(0, 0, 0)},
            port_coordinates={1: Coord3D(0, -1, 0), 2: Coord3D(0, 1, 0)},
            sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),),
        )
        sol2 = NodeSolution(
            node_id="c2",
            local_coordinates={20: Coord3D(0, 0, 0)},
            port_coordinates={1: Coord3D(0, -1, 0)},
            sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),),
        )

        graph = _make_graph([1, 2, 10, 20], [])
        inv = inventory_cluster(
            node=parent,
            child_solutions={"c1": sol1, "c2": sol2},
            graph=graph,
        )
        formulation = formulate_cluster_model(inventory=inv)

        # Offsets place both child sub-boxes at identical world coordinates
        extraction = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (0, 2, 0)},
            raw_child_offsets={"c1": (2, 2, 0), "c2": (2, 2, 0)},
            solver_status=SolverStatus.OPTIMAL,
        )

        violations = detect_cluster_collisions(formulation, extraction)
        child_child_viols = [v for v in violations if v.category == "child_child"]
        assert len(child_child_viols) == 1
        assert child_child_viols[0].item_a == ("c1", 0)
        assert child_child_viols[0].item_b == ("c2", 0)

    def test_detect_cluster_collisions_shared_boundary_port_disjoint(self) -> None:
        """Non-overlapping child sub-boxes sharing a boundary port produce zero child-child violations."""
        c1 = SolveTreeNode(
            node_id="c1",
            node_type="leaf",
            rooms=frozenset({10}),
            metadata={"cut_contract": SplitPairCut(poles=frozenset({1, 2}))},
        )
        c2 = SolveTreeNode(
            node_id="c2",
            node_type="leaf",
            rooms=frozenset({20}),
            metadata={"cut_contract": ArticulationPointCut(anchor_vnum=1)},
        )
        parent = SolveTreeNode(
            node_id="p_root",
            node_type="container",
            rooms=frozenset({1, 2}),
            children=(c1, c2),
        )

        sol1 = NodeSolution(
            node_id="c1",
            local_coordinates={10: Coord3D(0, 0, 0)},
            port_coordinates={1: Coord3D(0, -1, 0), 2: Coord3D(0, 1, 0)},
            sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),),
        )
        sol2 = NodeSolution(
            node_id="c2",
            local_coordinates={20: Coord3D(0, 0, 0)},
            port_coordinates={1: Coord3D(0, -1, 0)},
            sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),),
        )

        graph = _make_graph([1, 2, 10, 20], [])
        inv = inventory_cluster(
            node=parent,
            child_solutions={"c1": sol1, "c2": sol2},
            graph=graph,
        )
        formulation = formulate_cluster_model(inventory=inv)

        # Offsets place child sub-boxes disjointly
        extraction = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (0, 2, 0)},
            raw_child_offsets={"c1": (2, 2, 0), "c2": (10, 10, 0)},
            solver_status=SolverStatus.OPTIMAL,
        )

        violations = detect_cluster_collisions(formulation, extraction)
        child_child_viols = [v for v in violations if v.category == "child_child"]
        assert len(child_child_viols) == 0

    def test_child_child_separation_empty_sub_boxes_ignored(self) -> None:
        """Child clusters without sub-boxes do not generate separation constraints."""
        c1 = SolveTreeNode(node_id="c1", node_type="leaf", rooms=frozenset())
        c2 = SolveTreeNode(node_id="c2", node_type="leaf", rooms=frozenset())
        parent = SolveTreeNode(
            node_id="p_empty",
            node_type="container",
            rooms=frozenset(),
            children=(c1, c2),
        )

        sol1 = NodeSolution("c1", {}, sub_boxes=())
        sol2 = NodeSolution("c2", {}, sub_boxes=())

        graph = _make_graph([], [])
        inv = inventory_cluster(
            node=parent,
            child_solutions={"c1": sol1, "c2": sol2},
            graph=graph,
        )
        formulation = ClusterFormulation(inventory=inv)
        formulation.clearance_builder.add_child_child_separation()

        assert len(formulation.clearance_builder.separated_pairs) == 0
        assert not hasattr(formulation.model, "child_child_br")

class TestChildSubBoxCorridorClearance:
    """Unit tests for child keep-out sub-box corridor clearance and collision isolation."""

    def test_corridor_child_universal_obstacle_in_formulation(self) -> None:
        """Every child sub-box is formulated as an active obstacle against corridor interiors."""
        child = SolveTreeNode(node_id="c_branch", node_type="leaf", rooms=frozenset({200}))
        parent = SolveTreeNode(node_id="p_adapter", node_type="container", rooms=frozenset({100}), children=(child,))
        sol = NodeSolution(
            node_id="c_branch",
            local_coordinates={200: Coord3D(0, 5, 0)},
            port_coordinates={100: Coord3D(0, 0, 0)},
            sub_boxes=(
                BoundingBox3D(0, 1, 4, 6, 0, 0),  # Sub-box 0: Enclosing interior room 200
            ),
        )

        graph = _make_graph([50, 100, 200], [(50, 100, Direction.north, 1)])
        inv = inventory_cluster(node=parent, child_solutions={"c_branch": sol}, graph=graph)
        inv = dataclasses.replace(inv, boundary_ports=frozenset({50}))
        ae = ActiveEdge(
            edge_id="int_50_100",
            src=50,
            dst=100,
            direction=(0, 1, 0),
            min_length=1,
            associated_rooms=frozenset({50, 100}),
            associated_children=frozenset(),
        )
        inv = dataclasses.replace(inv, active_edges=(ae,))
        formulation = ClusterFormulation(inventory=inv)
        formulation.clearance_builder.add_corridor_child_separation()

        # Every child sub-box is an active obstacle in the formulation with zero exceptions
        separated = formulation.clearance_builder.separated_pairs
        assert ("corridor_child", 0, ("c_branch", 0)) in separated

    def test_unrelated_corridor_traversing_child_interior_detected_and_separated(self) -> None:
        """Unrelated corridor traversing across a child cluster's interior is detected and separated."""
        child = SolveTreeNode(node_id="c_house", node_type="leaf", rooms=frozenset({200}))
        parent = SolveTreeNode(node_id="p_root", node_type="container", rooms=frozenset({10, 20}), children=(child,))
        sol = NodeSolution(
            node_id="c_house",
            local_coordinates={200: Coord3D(5, 0, 0)},
            sub_boxes=(
                BoundingBox3D(4, 6, -1, 1, 0, 0),  # Sub-box 0: Encloses room 200
            ),
        )

        graph = _make_graph([10, 20, 200], [(10, 20, Direction.east, 10)])
        inv = inventory_cluster(node=parent, child_solutions={"c_house": sol}, graph=graph)
        ae = ActiveEdge(
            edge_id="ae_street",
            src=10,
            dst=20,
            direction=(1, 0, 0),
            min_length=10,
            associated_rooms=frozenset({10, 20}),
            associated_children=frozenset(),
        )
        inv = dataclasses.replace(inv, active_edges=(ae,))
        formulation = ClusterFormulation(inventory=inv)

        # Extraction where corridor runs from (0, 0, 0) to (10, 0, 0), plowing through [4, 6]
        extraction = SolvedClusterExtraction(
            raw_parent_coords={10: (0, 0, 0), 20: (10, 0, 0)},
            raw_child_offsets={"c_house": (0, 0, 0)},
            solver_status=SolverStatus.OPTIMAL,
        )
        violations = detect_cluster_collisions(formulation, extraction)
        cchild_violations = [v for v in violations if v.category == "corridor_child"]
        assert len(cchild_violations) == 1
        assert cchild_violations[0].item_b == ("c_house", 0)

        # Cut injection injects corridor_child separation cut
        cuts = formulation.clearance_builder.inject_clearance_cuts(violations)
        assert cuts == 1
        assert hasattr(formulation.model, "corridor_child_br")
        assert ("corridor_child", 0, ("c_house", 0)) in formulation.clearance_builder.separated_pairs


class TestClearanceCutPriorityAndLimits:
    """Unit tests for ClearanceConstraintBuilder cut limits and category priority tiering."""

    def test_violation_tier_priority_mapping(self) -> None:
        """Category tier priority reflects structural hierarchy from macroscopic to corridor crossings."""
        assert VIOLATION_TIER_PRIORITY["child_child"] == 0
        assert VIOLATION_TIER_PRIORITY["room_child"] == 1
        assert VIOLATION_TIER_PRIORITY["parent_room"] == 2
        assert VIOLATION_TIER_PRIORITY["corridor_child"] == 3
        assert VIOLATION_TIER_PRIORITY["corridor_room"] == 4
        assert VIOLATION_TIER_PRIORITY["corridor_crossing"] == 5

    def test_priority_tiering_injects_highest_priority_violations_first(self) -> None:
        """inject_clearance_cuts prioritizes higher tiers (0-1) over lower tiers (2-3) within budget."""
        formulation = MagicMock()
        formulation.options = LayoutOptions(max_cuts_per_pass=3)
        builder = ClearanceConstraintBuilder(formulation)

        violations = [
            ClearanceViolation(category="corridor_crossing", item_a=1, item_b=2),
            ClearanceViolation(category="corridor_room", item_a=0, item_b=10),
            ClearanceViolation(category="child_child", item_a=("c1", 0), item_b=("c2", 0)),
            ClearanceViolation(category="room_child", item_a=30, item_b=("c1", 0)),
            ClearanceViolation(category="parent_room", item_a=100, item_b=101),
        ]

        with patch("romutil.layout.milp.clearance.add_disjunctive_box_separation") as mock_sep:
            injected_count = builder.inject_clearance_cuts(violations)
            assert injected_count == 3
            # Tier 0 (child_child), Tier 1 (room_child), Tier 2 (parent_room) should be injected
            assert ("child_child", ("c1", 0), ("c2", 0)) in builder.separated_pairs
            assert ("room_child", 30, ("c1", 0)) in builder.separated_pairs
            assert ("parent_room", 100, 101) in builder.separated_pairs
            # Lower tier violations (corridor_room, corridor_crossing) should NOT be injected in this pass
            assert ("corridor_room", 0, 10) not in builder.separated_pairs
            assert ("corridor_crossing", 1, 2) not in builder.separated_pairs
            assert mock_sep.call_count == 3

    def test_max_cuts_per_pass_budget_limit_and_sequential_batches(self) -> None:
        """max_cuts_per_pass truncates lower priority violations and permits subsequent batch injection."""
        formulation = MagicMock()
        formulation.options = LayoutOptions(max_cuts_per_pass=2)
        builder = ClearanceConstraintBuilder(formulation)

        violations = [
            ClearanceViolation(category="parent_room", item_a=1, item_b=2),
            ClearanceViolation(category="parent_room", item_a=3, item_b=4),
            ClearanceViolation(category="parent_room", item_a=5, item_b=6),
        ]

        with patch("romutil.layout.milp.clearance.add_disjunctive_box_separation"):
            # Pass 1: budget of 2 cuts from formulation options
            cuts1 = builder.inject_clearance_cuts(violations)
            assert cuts1 == 2
            assert len(builder.separated_pairs) == 2
            assert ("parent_room", 1, 2) in builder.separated_pairs
            assert ("parent_room", 3, 4) in builder.separated_pairs

            # Pass 2: remaining unseparated violation injected with explicit override limit
            cuts2 = builder.inject_clearance_cuts(violations, max_cuts_per_pass=1)
            assert cuts2 == 1
            assert len(builder.separated_pairs) == 3
            assert ("parent_room", 5, 6) in builder.separated_pairs

            # Pass 3: all candidate violations are already separated
            cuts3 = builder.inject_clearance_cuts(violations)
            assert cuts3 == 0

    def test_inject_clearance_cuts_empty_and_zero_budget(self) -> None:
        """inject_clearance_cuts returns zero when violations is empty or budget <= 0."""
        formulation = MagicMock()
        builder = ClearanceConstraintBuilder(formulation)
        assert builder.inject_clearance_cuts([]) == 0

        v = [ClearanceViolation(category="parent_room", item_a=1, item_b=2)]
        assert builder.inject_clearance_cuts(v, max_cuts_per_pass=0) == 0
        assert builder.inject_clearance_cuts(v, max_cuts_per_pass=-1) == 0
        assert len(builder.separated_pairs) == 0

    def test_inject_clearance_cuts_deduplicates_in_same_batch(self) -> None:
        """Duplicate violations in the same input batch count once against budget."""
        formulation = MagicMock()
        builder = ClearanceConstraintBuilder(formulation)
        violations = [
            ClearanceViolation(category="parent_room", item_a=1, item_b=2),
            ClearanceViolation(category="parent_room", item_a=2, item_b=1),
            ClearanceViolation(category="child_child", item_a=("c1", 0), item_b=("c2", 0)),
            ClearanceViolation(category="child_child", item_a=("c2", 0), item_b=("c1", 0)),
        ]
        with patch("romutil.layout.milp.clearance.add_disjunctive_box_separation"):
            cuts = builder.inject_clearance_cuts(violations, max_cuts_per_pass=10)
            assert cuts == 2
            assert len(builder.separated_pairs) == 2

    def test_get_corridor_boxes_typed_entities(self) -> None:
        """get_corridor_interior_box and get_corridor_full_box resolve CorridorClearanceBox."""
        from romutil.layout.milp.clearance import CorridorClearanceBox

        formulation = MagicMock()
        formulation.inventory.active_edges = ["edge0", "edge1"]
        formulation.get_corridor_interior_box.return_value = (0, 0, 0, 1, 1, 1)
        formulation.get_corridor_full_box.return_value = (0, 0, 0, 2, 2, 2)

        builder = ClearanceConstraintBuilder(formulation)

        c_box = CorridorClearanceBox(edge_index=1, edge_id="e1")

        assert builder.get_corridor_interior_box(c_box) == (0, 0, 0, 1, 1, 1)
        formulation.get_corridor_interior_box.assert_called_with("edge1")

        assert builder.get_corridor_full_box(c_box) == (0, 0, 0, 2, 2, 2)
        formulation.get_corridor_full_box.assert_called_with("edge1")

    def test_inject_clearance_cuts_typed_entities(self) -> None:
        """inject_clearance_cuts sorts and injects violations using typed clearance box objects."""
        from romutil.layout.milp.clearance import (
            ChildSubClearanceBox,
            CorridorClearanceBox,
            RoomClearanceBox,
        )

        formulation = MagicMock()
        builder = ClearanceConstraintBuilder(formulation)
        violations = [
            ClearanceViolation(
                category="room_child",
                item_a=RoomClearanceBox(10),
                item_b=ChildSubClearanceBox("child_1", 0),
            ),
            ClearanceViolation(
                category="corridor_room",
                item_a=CorridorClearanceBox(0, "e0"),
                item_b=RoomClearanceBox(20),
            ),
            ClearanceViolation(
                category="corridor_crossing",
                item_a=CorridorClearanceBox(0, "e0"),
                item_b=CorridorClearanceBox(1, "e1"),
            ),
        ]
        with patch("romutil.layout.milp.clearance.add_disjunctive_box_separation") as mock_sep:
            cuts = builder.inject_clearance_cuts(violations, max_cuts_per_pass=10)
            assert cuts == 3
            assert len(builder.separated_pairs) == 3
            assert mock_sep.call_count == 3

    def test_per_pass_macro_corridor_budget_split_and_rollover(self) -> None:
        """Per-pass budgeting reserves a corridor slice while rolling unused quota in both directions."""
        # Case 1: Both plentiful (6 macro, 6 corridor) with budget=6 -> 4 macro, 2 corridor
        b1 = ClearanceConstraintBuilder(MagicMock())
        viols_both = [
            ClearanceViolation(category="parent_room", item_a=100 + i, item_b=200 + i)
            for i in range(6)
        ] + [
            ClearanceViolation(category="corridor_crossing", item_a=i, item_b=50 + i)
            for i in range(6)
        ]
        with patch("romutil.layout.milp.clearance.add_disjunctive_box_separation"):
            assert b1.inject_clearance_cuts(viols_both, max_cuts_per_pass=6) == 6
            macro_cnt = sum(1 for p in b1.separated_pairs if p[0] == "parent_room")
            corr_cnt = sum(1 for p in b1.separated_pairs if p[0] == "corridor_crossing")
            assert macro_cnt == 4
            assert corr_cnt == 2

        # Case 2: Few macro (1), many corridors (6) -> unused macro quota rolls to corridor (1 + 5)
        b2 = ClearanceConstraintBuilder(MagicMock())
        viols_corr_heavy = [
            ClearanceViolation(category="parent_room", item_a=100, item_b=200),
        ] + [
            ClearanceViolation(category="corridor_crossing", item_a=i, item_b=50 + i)
            for i in range(6)
        ]
        with patch("romutil.layout.milp.clearance.add_disjunctive_box_separation"):
            assert b2.inject_clearance_cuts(viols_corr_heavy, max_cuts_per_pass=6) == 6
            assert sum(1 for p in b2.separated_pairs if p[0] == "parent_room") == 1
            assert sum(1 for p in b2.separated_pairs if p[0] == "corridor_crossing") == 5

        # Case 3: Many macro (6), few corridors (1) -> unused corridor quota rolls back to macro (5 + 1)
        b3 = ClearanceConstraintBuilder(MagicMock())
        viols_macro_heavy = [
            ClearanceViolation(category="parent_room", item_a=100 + i, item_b=200 + i)
            for i in range(6)
        ] + [
            ClearanceViolation(category="corridor_crossing", item_a=0, item_b=50),
        ]
        with patch("romutil.layout.milp.clearance.add_disjunctive_box_separation"):
            assert b3.inject_clearance_cuts(viols_macro_heavy, max_cuts_per_pass=6) == 6
            assert sum(1 for p in b3.separated_pairs if p[0] == "parent_room") == 5
            assert sum(1 for p in b3.separated_pairs if p[0] == "corridor_crossing") == 1

    def test_macro_entity_deduplication_selects_max_overlap_volume(self) -> None:
        """Within a macro-entity pair, the sub-box pair with largest overlap_volume is selected."""
        builder = ClearanceConstraintBuilder(MagicMock())
        violations = [
            ClearanceViolation(
                category="child_child",
                item_a=("c1", 0),
                item_b=("c2", 0),
                overlap_volume=2,
            ),
            ClearanceViolation(
                category="child_child",
                item_a=("c1", 1),
                item_b=("c2", 2),
                overlap_volume=12,
            ),
            ClearanceViolation(
                category="child_child",
                item_a=("c1", 3),
                item_b=("c2", 1),
                overlap_volume=5,
            ),
        ]
        with patch("romutil.layout.milp.clearance.add_disjunctive_box_separation"):
            assert builder.inject_clearance_cuts(violations, max_cuts_per_pass=10) == 1
            assert builder.separated_pairs == {("child_child", ("c1", 1), ("c2", 2))}

    def test_corridor_child_detect_computes_overlap_volume(self) -> None:
        """detect_cluster_collisions records exact overlap_volume for active edge corridor_child hits."""
        c_sib = SolveTreeNode(node_id="c_sib", node_type="leaf", rooms=frozenset({200}))
        parent = SolveTreeNode(
            node_id="p_root",
            node_type="container",
            rooms=frozenset({10, 20, 30}),
            children=(c_sib,),
        )
        sol = NodeSolution(
            node_id="c_sib",
            local_coordinates={200: Coord3D(3, 0, 0)},
            sub_boxes=(BoundingBox3D(2, 4, 0, 0, 0, 0),),
        )
        graph = _make_graph([10, 20, 30, 200], [(10, 20, Direction.east, 6)])
        inv = inventory_cluster(node=parent, child_solutions={"c_sib": sol}, graph=graph)
        formulation = ClusterFormulation(inventory=inv)

        extraction = SolvedClusterExtraction(
            raw_parent_coords={10: (0, 0, 0), 20: (6, 0, 0), 30: (1, 0, 0)},
            raw_child_offsets={"c_sib": (0, 0, 0)},
            solver_status=SolverStatus.OPTIMAL,
        )
        viols = [
            v for v in detect_cluster_collisions(formulation, extraction) if v.category == "corridor_child"
        ]
        edge_viol = next(v for v in viols if v.item_a == 0)
        # Edge interior is x in [1, 5] vs box x in [2, 4] -> overlap length 3
        assert edge_viol.overlap_volume == 3

    def test_sheared_compacted_corridor_clearance_and_envelope_delegation(self) -> None:
        """Sheared compacted corridors detect child/room collisions across transverse span and delegate to envelope."""
        from romutil.layout.milp.clearance_boxes import ExactCollisionCutGrower

        c_sib = SolveTreeNode(node_id="c_sib", node_type="leaf", rooms=frozenset({200}))
        parent = SolveTreeNode(
            node_id="p_sheared_corr",
            node_type="container",
            rooms=frozenset({1, 2, 30}),
            children=(c_sib,),
        )
        sol = NodeSolution(
            node_id="c_sib",
            local_coordinates={200: Coord3D(0, 0, 0)},
            sub_boxes=(BoundingBox3D(4, 4, 4, 4, 0, 0),),
        )
        graph = _make_graph([1, 2, 30, 200], [])
        base_inv = inventory_cluster(node=parent, child_solutions={"c_sib": sol}, graph=graph)
        ae_comp = ActiveEdge(
            edge_id="corr_sheared",
            src=1,
            dst=2,
            direction=(1, 0, 0),
            min_length=6,
            associated_rooms=frozenset({1, 2}),
            associated_children=frozenset(),
            allow_transverse_slack=True,
            is_compacted=True,
            src_extent=(1, 0),
            dst_extent=(1, 0),
            transverse_extent=(1, 0),
        )
        ae_non_comp = ActiveEdge(
            edge_id="bridge_slack",
            src=1,
            dst=2,
            direction=(0, 1, 0),
            min_length=2,
            associated_rooms=frozenset({1, 2}),
            associated_children=frozenset(),
            allow_transverse_slack=True,
            is_compacted=False,
        )
        inv = dataclasses.replace(base_inv, active_edges=(ae_comp, ae_non_comp))
        formulation = ClusterFormulation(inventory=inv)

        # Builder delegates compacted slack edge to get_corridor_envelope_box,
        # while keeping non-compacted slack edge on get_corridor_interior_box.
        comp_box = formulation.clearance_builder.get_corridor_interior_box(0)
        assert str(comp_box[2]) == str(formulation.get_corridor_envelope_box(ae_comp, interior=True)[2])
        assert str(comp_box[3]) == str(formulation.get_corridor_envelope_box(ae_comp, interior=True)[3])
        non_comp_box = formulation.clearance_builder.get_corridor_interior_box(1)
        assert str(non_comp_box[0]) == str(formulation.get_corridor_interior_box(ae_non_comp)[0])
        assert str(non_comp_box[1]) == str(formulation.get_corridor_interior_box(ae_non_comp)[1])

        # Room 1 at (0, 0, 0), room 2 at (10, 4, 0): sheared compacted interior covers x in [1, 8], y in [-1, 4].
        # Child sub-box at (4, 4, 0) overlaps the dst-side transverse span (y=4);
        # third-party parent room 30 at (5, 3, 0) lies inside the sheared transverse envelope off-line.
        extraction = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (10, 4, 0), 30: (5, 3, 0)},
            raw_child_offsets={"c_sib": (0, 0, 0)},
            solver_status=SolverStatus.OPTIMAL,
        )
        viols = detect_cluster_collisions(formulation, extraction)
        assert any(
            v.category == "corridor_child" and v.item_a == 0 and v.item_b == ("c_sib", 0)
            for v in viols
        )
        assert any(
            v.category == "corridor_room" and v.item_a == 0 and v.item_b == 30
            for v in viols
        )

        grower = ExactCollisionCutGrower(inv, formulation.clearance_builder.spatial_dag)
        assert grower.try_grow_cut("corridor_child", 0, ("c_sib", 0), extraction) is None


class TestCorridorBoundaryPortClearance:
    """Tests for Category-4 corridor_room separation against external boundary ports."""

    def test_boundary_port_overlapping_compacted_corridor_detected_and_separated(
        self,
    ) -> None:
        """External boundary ports overlapping third-party compacted corridors are detected and separated."""
        from romutil.models import TERRAIN_SCALES_1_1_2, TerrainType

        rooms = {
            10: Room(vnum=10, name="R10", description="", terrain=TerrainType.INSIDE),
            20: Room(vnum=20, name="R20", description="", terrain=TerrainType.INSIDE),
            1561: Room(vnum=1561, name="Port1561", description="", terrain=TerrainType.CITY),
        }
        edges = (
            LayoutEdge(src=10, dst=20, direction=int(Direction.east), weight=6),
        )
        graph = LayoutGraph(rooms=rooms, edges=edges, coord_unit=2)
        node = SolveTreeNode(
            node_id="p_port_corr",
            node_type="leaf",
            rooms=frozenset({10, 20}),
            metadata={"cut_contract": ArticulationPointCut(anchor_vnum=1561)},
        )
        opts = LayoutOptions(terrain_scales=TERRAIN_SCALES_1_1_2)
        inv = inventory_cluster(node=node, child_solutions={}, graph=graph, options=opts)
        ae_comp = ActiveEdge(
            edge_id="corr_10_20",
            src=10,
            dst=20,
            direction=(1, 0, 0),
            min_length=6,
            associated_rooms=frozenset({10, 20}),
            associated_children=frozenset(),
            is_compacted=True,
            src_extent=(0, 0),
            dst_extent=(0, 0),
            transverse_extent=(0, 0),
        )
        inv = dataclasses.replace(inv, active_edges=(ae_comp,))
        formulation = ClusterFormulation(inventory=inv, options=opts)

        # Verify add_corridor_room_separation registers the external boundary port 1561
        formulation.clearance_builder.add_corridor_room_separation()
        assert ("corridor_room", 0, 1561) in formulation.clearance_builder.separated_pairs
        assert hasattr(formulation.model, "corridor_room_br")

        # Verify detect_cluster_collisions flags scale-2 port 1561 overlapping interior of corr_10_20
        # 10 at (0, 0, 0), 20 at (8, 0, 0): interior covers x in [1, 7], y=0, z=0.
        # Port 1561 has terrain CITY (scale=2, extent=(1, 0)), so placing port 1561 at (4, 1, 0)
        # covers x in [3, 4], y in [0, 1], colliding at y=0.
        extraction = SolvedClusterExtraction(
            raw_parent_coords={10: (0, 0, 0), 20: (8, 0, 0)},
            raw_port_coords={1561: (4, 1, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )
        form_cuts = ClusterFormulation(inventory=inv, options=opts)
        viols = detect_cluster_collisions(form_cuts, extraction)
        port_viols = [
            v for v in viols if v.category == "corridor_room" and v.item_a == 0 and v.item_b == 1561
        ]
        assert len(port_viols) == 1

        cuts = form_cuts.clearance_builder.inject_clearance_cuts(viols)
        assert cuts == 1
        assert ("corridor_room", 0, 1561) in form_cuts.clearance_builder.separated_pairs


class TestSurfaceClearanceAndRollback:
    """Unit tests for Layer-2 surface detection, zero-shear skipping, and transactional rollback."""

    def test_detects_all_five_surface_categories_across_distinct_z(self) -> None:
        from romutil.layout.milp.clearance import (
            BUILDING_OVERHANG_CATEGORIES,
            SURFACE_VIOLATION_CATEGORIES,
        )

        assert SURFACE_VIOLATION_CATEGORIES == (
            frozenset(
                {
                    "surface_child_child",
                    "surface_room_child",
                    "surface_room",
                    "surface_corridor_child",
                    "surface_corridor_room",
                    "surface_corridor_crossing",
                }
            )
            | BUILDING_OVERHANG_CATEGORIES
        )
        assert VIOLATION_TIER_PRIORITY["surface_corridor_crossing"] == 11
        assert VIOLATION_TIER_PRIORITY["building_child_surface_child"] == 12
        assert VIOLATION_TIER_PRIORITY["building_room_surface_child"] == 13
        assert VIOLATION_TIER_PRIORITY["building_child_surface_room"] == 14
        assert VIOLATION_TIER_PRIORITY["building_room_surface_room"] == 15
        assert VIOLATION_TIER_PRIORITY["building_child_surface_corridor"] == 16
        assert VIOLATION_TIER_PRIORITY["building_room_surface_corridor"] == 17
        c1 = SolveTreeNode(node_id="c1", node_type="leaf", rooms=frozenset({10}))
        c2 = SolveTreeNode(node_id="c2", node_type="leaf", rooms=frozenset({20}))
        parent = SolveTreeNode(
            node_id="root", node_type="container", rooms=frozenset({1, 2, 3, 4}), children=(c1, c2)
        )
        sol1 = NodeSolution(node_id="c1", local_coordinates={10: Coord3D(0, 0, 0)})
        sol2 = NodeSolution(node_id="c2", local_coordinates={20: Coord3D(0, 0, 0)})
        graph = _make_graph([1, 2, 3, 4, 10, 20], [])
        inv = inventory_cluster(
            node=parent,
            child_solutions={"c1": sol1, "c2": sol2},
            graph=graph,
            options=LayoutOptions(surface_separation=False),
        )
        ae_corr = ActiveEdge(
            edge_id="corr_3_4",
            src=3,
            dst=4,
            direction=(1, 0, 0),
            min_length=4,
            associated_rooms=frozenset({3, 4}),
            associated_children=frozenset(),
            is_compacted=True,
            is_surface_corridor=True,
        )
        inv = dataclasses.replace(
            inv,
            active_edges=(ae_corr,),
            surface_rooms=frozenset({1, 2, 3, 4, 10, 20}),
            child_surface_boxes={
                "c1": (BoundingBox3D(0, 0, 0, 0, 0, 0),),
                "c2": (BoundingBox3D(0, 0, 0, 0, 0, 0),),
            },
        )
        form = ClusterFormulation(inventory=inv)
        # Room 1 at (0,0,0), Room 2 at (0,0,1) -> surface_room (diff Z) + both overlap c1/c2 at (0,0).
        # Corridor 3( -2, 2, 0 ) -> 4( 2, 2, 0 ) overlaps nothing unless we shift y=0!
        # Put corridor at y=0, z=2 from x=-2 to x=2 so interior covers (0,0) in XY at diff Z.
        extraction = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (0, 0, 1), 3: (-2, 0, 2), 4: (2, 0, 2)},
            raw_child_offsets={"c1": (0, 0, -1), "c2": (0, 0, -2)},
            solver_status=SolverStatus.OPTIMAL,
        )
        viols = detect_cluster_collisions(form, extraction)
        cats = {v.category for v in viols}
        assert {
            "surface_room",
            "surface_room_child",
            "surface_child_child",
            "surface_corridor_room",
            "surface_corridor_child",
        }.issubset(cats)
        # Verify same-Z surface rooms are NOT duplicated as surface_room (handled by parent_room)
        ext_same_z = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (0, 0, 0), 3: (-2, 0, 0), 4: (2, 0, 0)},
            raw_child_offsets={"c1": (0, 0, -1), "c2": (0, 0, -2)},
            solver_status=SolverStatus.OPTIMAL,
        )
        viols_same_z = detect_cluster_collisions(form, ext_same_z)
        assert not [v for v in viols_same_z if v.category in ("surface_room", "surface_corridor_room")]
        assert [v for v in viols_same_z if v.category == "parent_room"]

    def test_zero_shear_filter_skips_vertical_bridge_without_unsatisfiable(self) -> None:
        parent = SolveTreeNode(node_id="root", node_type="container", rooms=frozenset({1, 2}))
        inv = inventory_cluster(
            node=parent,
            child_solutions={},
            graph=_make_graph([1, 2], []),
            options=LayoutOptions(surface_separation=False),
        )
        inv = dataclasses.replace(
            inv,
            active_edges=(
                ActiveEdge(
                    edge_id="cliff_drop",
                    src=1,
                    dst=2,
                    direction=(0, 0, -1),
                    min_length=1,
                    associated_rooms=frozenset({1, 2}),
                    associated_children=frozenset(),
                    allow_transverse_slack=True,
                ),
            ),
            surface_rooms=frozenset({1, 2}),
        )
        form = ClusterFormulation(inventory=inv)
        cb = form.clearance_builder
        viol = ClearanceViolation(category="surface_room", item_a=1, item_b=2)

        assert cb.filter_actionable_surface_violations([viol]) == []
        assert cb.inject_clearance_cuts([viol]) == 0
        assert cb.unsatisfiable_collisions == []
        assert ("surface_room", 1, 2) in cb.skipped_surface_pairs

    def test_transactional_rollback_removes_secondary_cuts_and_macro_skips(self) -> None:
        from romutil.layout.milp.clearance import _surface_skip_key

        c1 = SolveTreeNode(node_id="c1", node_type="leaf", rooms=frozenset({10}))
        c2 = SolveTreeNode(node_id="c2", node_type="leaf", rooms=frozenset({20}))
        parent = SolveTreeNode(
            node_id="root", node_type="container", rooms=frozenset({1, 2}), children=(c1, c2)
        )
        sol1 = NodeSolution(node_id="c1", local_coordinates={10: Coord3D(0, 0, 0)})
        sol2 = NodeSolution(node_id="c2", local_coordinates={20: Coord3D(0, 0, 0)})
        inv = inventory_cluster(
            node=parent,
            child_solutions={"c1": sol1, "c2": sol2},
            graph=_make_graph([1, 2, 10, 20], []),
            options=LayoutOptions(surface_separation=False),
        )
        inv = dataclasses.replace(
            inv,
            surface_rooms=frozenset({1, 2, 10, 20}),
            child_surface_boxes={
                "c1": (BoundingBox3D(0, 0, 0, 0, 0, 0),),
                "c2": (BoundingBox3D(0, 0, 0, 0, 0, 0),),
            },
        )
        form = ClusterFormulation(inventory=inv)
        cb = form.clearance_builder
        ext = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (0, 0, 0)},
            raw_child_offsets={"c1": (0, 0, -1), "c2": (0, 0, -2)},
            solver_status=SolverStatus.OPTIMAL,
        )

        # Inject surface cut batch (uses grown cut mink_surface_child_child)
        surf_v = ClearanceViolation(
            category="surface_child_child", item_a=("c1", 0), item_b=("c2", 0)
        )
        assert cb.inject_clearance_cuts([surf_v], extraction=ext) == 1
        assert cb.has_active_surface_cuts() is True
        comps_before_sec = set(form.model.component_map().keys())

        # Inject a secondary physical cut while the surface batch is still unconfirmed
        phys_v = ClearanceViolation(category="parent_room", item_a=1, item_b=2)
        assert cb.inject_clearance_cuts([phys_v], extraction=ext) == 1
        assert ("parent_room", 1, 2) in cb.separated_pairs
        assert set(form.model.component_map().keys()) != comps_before_sec

        # Simulate an unsat entry appended during the unconfirmed batch
        cb.unsatisfiable_collisions.append(phys_v)
        cb.unsatisfiable_collision_reasons.append({"r": "test"})

        # Rollback with mark_skipped=True removes both surface + secondary cuts and unsat watermark
        removed = cb.rollback_last_surface_batch(mark_skipped=True)
        assert removed == 1
        assert ("parent_room", 1, 2) not in cb.separated_pairs
        assert cb.unsatisfiable_collisions == []
        assert cb.unsatisfiable_collision_reasons == []
        assert _surface_skip_key("surface_child_child", ("c1", 0), ("c2", 0)) in cb.skipped_surface_pairs
        assert not [k for k in form.model.component_map().keys() if "surface" in k or k.startswith("parent_room_")]

        # Re-injecting the same surface pair (even without extraction / fallback sub-box) is blocked by macro skip key
        assert cb.inject_clearance_cuts([surf_v], extraction=ext) == 0
        assert cb.inject_clearance_cuts([surf_v], extraction=None) == 0
        assert cb.filter_actionable_surface_violations([surf_v]) == []

        # Confirming a batch prevents subsequent secondary physical cuts from attaching to it
        cb.skipped_surface_pairs.clear()
        assert cb.inject_clearance_cuts([surf_v], extraction=ext) == 1
        cb.confirm_pending_surface_batch()
        assert cb.inject_clearance_cuts([phys_v], extraction=ext) == 1
        cb.rollback_last_surface_batch(mark_skipped=False)
        assert ("parent_room", 1, 2) in cb.separated_pairs


class TestBuildingOverhangClearance:
    """Verify ground-level INSIDE classification and asymmetric building-over-surface Layer-2 clearance."""

    def test_collect_ground_inside_rooms_and_3d_child_boxes(self) -> None:
        from romutil.layout.ir import CorridorSegment, LayoutEdge, LayoutGraph
        from romutil.layout.milp.inventory import (
            _collect_ground_inside_rooms,
            _collect_surface_rooms,
            derive_child_building_boxes,
            derive_child_surface_3d_boxes,
        )
        from romutil.models import Direction, Room, TerrainType

        def _r(v: int, t: TerrainType) -> Room:
            return Room(vnum=v, name=f"R{v}", description="", sector=0, terrain=t, exits=())

        rooms = {
            1: _r(1, TerrainType.FIELD),      # surface seed
            2: _r(2, TerrainType.INSIDE),     # horizontal from 1 -> ground_inside
            3: _r(3, TerrainType.INSIDE),     # horizontal from 2 via corridor -> ground_inside
            4: _r(4, TerrainType.INSIDE),     # intermediate INSIDE in corridor 2->3 -> ground_inside
            5: _r(5, TerrainType.INSIDE),     # reached only via UP from 2 -> excluded
            6: _r(6, TerrainType.INSIDE),     # reached only via DOWN from 1 -> excluded
            7: _r(7, TerrainType.FIELD),      # surface
            8: _r(8, TerrainType.INSIDE),     # intermediate INSIDE in mixed surface corridor 1->7 -> ground_inside
        }
        corr_23 = CorridorSegment(
            start_vnum=2,
            end_vnum=3,
            direction=int(Direction.east),
            intermediate_vnums=(4,),
            step_lengths=(1, 1),
            intermediate_surface=(),
        )
        corr_17 = CorridorSegment(
            start_vnum=1,
            end_vnum=7,
            direction=int(Direction.north),
            intermediate_vnums=(8,),
            step_lengths=(1, 1),
            intermediate_surface=(False,),
        )
        graph = LayoutGraph(
            rooms=rooms,
            edges=(
                LayoutEdge(src=1, dst=2, direction=int(Direction.east)),
                LayoutEdge(src=2, dst=3, direction=int(Direction.east), metadata={"corridor": corr_23}),
                LayoutEdge(src=2, dst=5, direction=int(Direction.up)),
                LayoutEdge(src=1, dst=6, direction=int(Direction.down)),
                LayoutEdge(src=1, dst=7, direction=int(Direction.north), metadata={"corridor": corr_17}),
            ),
        )
        surf = _collect_surface_rooms(graph)
        assert surf == frozenset({1, 7})
        gi = _collect_ground_inside_rooms(graph, surf)
        assert gi == frozenset({2, 3, 4, 8})
        assert 5 not in gi and 6 not in gi
        assert _collect_ground_inside_rooms(graph, frozenset()) == frozenset()

        child = SolveTreeNode(node_id="c1", node_type="leaf", rooms=frozenset({2, 3, 7}))
        sol = NodeSolution(
            node_id="c1",
            local_coordinates={2: Coord3D(0, 0, 2), 3: Coord3D(1, 0, 2), 7: Coord3D(0, 0, 1)},
        )
        # Boundary port 7 excluded by room ID, keeping building box at true z=2
        b_boxes = derive_child_building_boxes(
            child, sol, ground_inside_rooms=gi, boundary_ports=frozenset({7})
        )
        assert b_boxes == (BoundingBox3D(0, 1, 0, 0, 2, 2),)
        assert derive_child_surface_3d_boxes(
            child, sol, surface_rooms=surf, boundary_ports=frozenset({2})
        ) == (BoundingBox3D(0, 0, 0, 0, 1, 1),)
        assert derive_child_building_boxes(child, sol, ground_inside_rooms=frozenset()) == ()

    def test_detect_all_six_building_overhang_categories_strictly_above_only(self) -> None:
        from romutil.layout.milp.clearance import (
            BUILDING_OVERHANG_CATEGORIES,
            _surface_skip_key,
            detect_cluster_collisions,
        )

        # Asymmetric skip keys preserve (building, surface) order
        assert _surface_skip_key("building_child_surface_child", ("b", 0), ("a", 0)) == (
            "building_child_surface_child", "b", "a"
        )
        assert _surface_skip_key("building_room_surface_child", 5, ("c", 1)) == (
            "building_room_surface_child", 5, "c"
        )
        assert _surface_skip_key("building_child_surface_room", ("c", 1), 5) == (
            "building_child_surface_room", "c", 5
        )
        assert _surface_skip_key("building_room_surface_room", 9, 2) == (
            "building_room_surface_room", 9, 2
        )
        assert _surface_skip_key("building_child_surface_corridor", ("c", 0), 3) == (
            "building_child_surface_corridor", "c", 3
        )
        assert _surface_skip_key("building_room_surface_corridor", 7, 3) == (
            "building_room_surface_corridor", 7, 3
        )

        c_bldg = SolveTreeNode(node_id="c_bldg", node_type="leaf", rooms=frozenset({10}))
        c_surf = SolveTreeNode(node_id="c_surf", node_type="leaf", rooms=frozenset({20}))
        parent = SolveTreeNode(
            node_id="root", node_type="container", rooms=frozenset({1, 2, 3, 4}), children=(c_bldg, c_surf)
        )
        sol_b = NodeSolution(node_id="c_bldg", local_coordinates={10: Coord3D(0, 0, 0)})
        sol_s = NodeSolution(node_id="c_surf", local_coordinates={20: Coord3D(0, 0, 0)})
        inv = ClusterInventory(
            node=parent,
            rooms=(1, 2, 3, 4),
            children=(c_bldg, c_surf),
            child_solutions={"c_bldg": sol_b, "c_surf": sol_s},
            child_sub_boxes={},
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge(
                    edge_id="surf_corr",
                    src=3,
                    dst=4,
                    direction=(1, 0, 0),
                    min_length=2,
                    associated_rooms=frozenset({3, 4}),
                    associated_children=frozenset(),
                    is_surface_corridor=True,
                ),
            ),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            surface_rooms=frozenset({2, 3, 4, 20}),
            ground_inside_rooms=frozenset({1, 10}),
            child_building_boxes={"c_bldg": (BoundingBox3D(0, 0, 0, 0, 0, 0),)},
            child_surface_3d_boxes={"c_surf": (BoundingBox3D(0, 0, 0, 0, 0, 0),)},
        )

        form = ClusterFormulation(inventory=inv)

        # Elevated building (z=2) above surface room/child/corridor (z=0) triggers all 6 categories
        ext_above = SolvedClusterExtraction(
            raw_parent_coords={1: (1, 0, 2), 2: (1, 0, 0), 3: (0, 0, 0), 4: (2, 0, 0)},
            raw_child_offsets={"c_bldg": (1, 0, 2), "c_surf": (1, 0, 0)},
            solver_status=SolverStatus.OPTIMAL,
        )
        viols_above = detect_cluster_collisions(form, ext_above)
        cats_above = {v.category for v in viols_above if v.category in BUILDING_OVERHANG_CATEGORIES}
        assert cats_above == BUILDING_OVERHANG_CATEGORIES

        # Underground building (z=-2) BELOW surface (z=0) triggers ZERO overhang violations
        ext_below = SolvedClusterExtraction(
            raw_parent_coords={1: (1, 0, -2), 2: (1, 0, 0), 3: (0, 0, 0), 4: (2, 0, 0)},
            raw_child_offsets={"c_bldg": (1, 0, -2), "c_surf": (1, 0, 0)},
            solver_status=SolverStatus.OPTIMAL,
        )
        viols_below = detect_cluster_collisions(form, ext_below)
        assert not [v for v in viols_below if v.category in BUILDING_OVERHANG_CATEGORIES]

        # Same Z (z=0) triggers no Layer-2 overhang violations (handled by Layer 1)
        ext_same = SolvedClusterExtraction(
            raw_parent_coords={1: (1, 0, 0), 2: (1, 0, 0), 3: (0, 0, 0), 4: (2, 0, 0)},
            raw_child_offsets={"c_bldg": (1, 0, 0), "c_surf": (1, 0, 0)},
            solver_status=SolverStatus.OPTIMAL,
        )
        viols_same = detect_cluster_collisions(form, ext_same)
        assert not [v for v in viols_same if v.category in BUILDING_OVERHANG_CATEGORIES]

    def test_end_to_end_elevated_building_pushed_while_underground_stays_under(self) -> None:
        from romutil.layout.ir import LayoutEdge, LayoutGraph
        from romutil.layout.milp.cluster import solve_cluster
        from romutil.models import Direction, Room, TerrainType

        def _r(v: int, t: TerrainType) -> Room:
            return Room(vnum=v, name=f"R{v}", description="", sector=0, terrain=t, exits=())

        # Case A: elevated building child (z=+2) overhangs surface child (z=0) -> pushed clear in XY
        c_bldg = SolveTreeNode(
            node_id="c_bldg", node_type="leaf", rooms=frozenset({10, 11})
        )
        c_surf = SolveTreeNode(
            node_id="c_surf", node_type="leaf", rooms=frozenset({20})
        )
        parent = SolveTreeNode(
            node_id="p", node_type="container", rooms=frozenset({1}), children=(c_bldg, c_surf)
        )
        graph_a = LayoutGraph(
            rooms={
                1: _r(1, TerrainType.FIELD),
                10: _r(10, TerrainType.INSIDE),
                11: _r(11, TerrainType.INSIDE),
                20: _r(20, TerrainType.FOREST),
            },
            edges=(
                LayoutEdge(src=1, dst=10, direction=int(Direction.up)),
                LayoutEdge(src=10, dst=11, direction=int(Direction.north)),
                LayoutEdge(src=1, dst=20, direction=int(Direction.north)),
            ),
        )
        inv_a = inventory_cluster(
            node=parent,
            child_solutions={
                "c_bldg": NodeSolution(
                    node_id="c_bldg",
                    local_coordinates={10: Coord3D(0, 0, 0), 11: Coord3D(0, 1, 0)},
                ),
                "c_surf": NodeSolution(node_id="c_surf", local_coordinates={20: Coord3D(0, 0, 0)}),
            },
            graph=graph_a,
            options=LayoutOptions(surface_separation=True),
        )
        # Re-mark 11 as ground_inside so c_bldg has a building overhang above 20
        inv_a = dataclasses.replace(
            inv_a,
            ground_inside_rooms=frozenset({10, 11}),
            child_building_boxes={
                "c_bldg": (BoundingBox3D(0, 0, 0, 1, 0, 0),),
                "c_surf": (),
            },
        )
        form_a = ClusterFormulation(inventory=inv_a)
        cb_a = form_a.clearance_builder
        viol_a = ClearanceViolation(
            category="building_child_surface_child",
            item_a=("c_bldg", 0),
            item_b=("c_surf", 0),
        )
        # 1->10 is UP and 1->20 is NORTH, so 20 can be pushed further north to clear 11.
        assert cb_a.inject_clearance_cuts([viol_a]) == 1

        # Case B: underground building (z=-1) directly below surface stays unseparated
        graph_b = LayoutGraph(
            rooms={
                1: _r(1, TerrainType.FIELD),
                2: _r(2, TerrainType.INSIDE),
            },
            edges=(LayoutEdge(src=1, dst=2, direction=int(Direction.down)),),
        )
        p_b = SolveTreeNode(node_id="pb", node_type="container", rooms=frozenset({1, 2}))
        sol_b = solve_cluster(
            node=p_b,
            child_solutions={},
            graph=graph_b,
            options=LayoutOptions(timeout_seconds=10, surface_separation=True),
        )
        assert sol_b.local_coordinates[2].x == sol_b.local_coordinates[1].x
        assert sol_b.local_coordinates[2].y == sol_b.local_coordinates[1].y
        assert sol_b.local_coordinates[2].z < sol_b.local_coordinates[1].z

        # Case C: vertically locked building (1->10 UP) above surface skips cleanly via zero_shear_dag
        inv_c = ClusterInventory(
            node=SolveTreeNode(node_id="pc", node_type="container", rooms=frozenset({1, 10})),
            rooms=(1, 10),
            children=(),
            child_solutions={},
            child_sub_boxes={},
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge(
                    edge_id="vlock",
                    src=1,
                    dst=10,
                    direction=(0, 0, 1),
                    min_length=1,
                    associated_rooms=frozenset({1, 10}),
                    associated_children=frozenset(),
                    allow_transverse_slack=True,
                ),
            ),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            ground_inside_rooms=frozenset({10}),
            surface_rooms=frozenset({1}),
        )
        form_c = ClusterFormulation(inventory=inv_c)
        cb_c = form_c.clearance_builder
        viol_c = ClearanceViolation(category="building_room_surface_room", item_a=10, item_b=1)
        assert cb_c.filter_actionable_surface_violations([viol_c]) == []
        assert cb_c.inject_clearance_cuts([viol_c]) == 0
        assert cb_c.unsatisfiable_collisions == []

        # Case D: horizontally-locked building with only 'd' valid is kept by filter_actionable_surface_violations
        from romutil.layout.milp.spatial_dag import PLANAR_AND_DOWN_DIRECTIONS

        inv_d = ClusterInventory(
            node=SolveTreeNode(node_id="pd", node_type="container", rooms=frozenset({1, 10})),
            rooms=(1, 10),
            children=(),
            child_solutions={},
            child_sub_boxes={},
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge(
                    edge_id="hlock",
                    src=1,
                    dst=10,
                    direction=(0, 0, -1),
                    min_length=1,
                    associated_rooms=frozenset({1, 10}),
                    associated_children=frozenset(),
                    allow_transverse_slack=False,
                ),
            ),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            ground_inside_rooms=frozenset({10}),
            surface_rooms=frozenset({1}),
        )
        form_d = ClusterFormulation(inventory=inv_d)
        cb_d = form_d.clearance_builder
        viol_d = ClearanceViolation(category="building_room_surface_room", item_a=10, item_b=1)
        valid_d, _ = cb_d.zero_shear_dag.filter_candidate_directions(
            10, 1, "building_room_surface_room", inv_d, candidate_dirs=PLANAR_AND_DOWN_DIRECTIONS
        )
        assert valid_d == ["d"]
        assert cb_d.filter_actionable_surface_violations([viol_d]) == [viol_d]

    def test_surface_corridor_crossing_detection_and_cut_injection(self) -> None:
        from romutil.layout.milp.clearance import (
            _normalize_violation_pair,
            _surface_skip_key,
        )
        from romutil.layout.milp.solver import solve_and_extract

        assert _surface_skip_key("surface_corridor_crossing", 5, 2) == (
            "surface_corridor_crossing",
            2,
            5,
        )
        v_rev = ClearanceViolation(category="surface_corridor_crossing", item_a=5, item_b=2)
        assert _normalize_violation_pair(v_rev) == (
            "surface_corridor_crossing",
            ("surface_corridor_crossing", 2, 5),
            (2, 5),
        )

        # Edges: 0=(1->2 east, surf), 1=(3->4 north, surf), 2=(5->6 east, surf),
        # 3=(1->7 north, surf incident to 0), 4=(8->9 north, non-surf), 5=(sp_10_11 north, surf)
        edges = (
            ActiveEdge(
                edge_id="e_ew_surf",
                src=1,
                dst=2,
                direction=(1, 0, 0),
                min_length=4,
                associated_rooms=frozenset({1, 2}),
                associated_children=frozenset(),
                is_surface_corridor=True,
            ),
            ActiveEdge(
                edge_id="e_ns_surf",
                src=3,
                dst=4,
                direction=(0, 1, 0),
                min_length=4,
                associated_rooms=frozenset({3, 4}),
                associated_children=frozenset(),
                is_surface_corridor=True,
            ),
            ActiveEdge(
                edge_id="e_ew_collinear",
                src=5,
                dst=6,
                direction=(1, 0, 0),
                min_length=4,
                associated_rooms=frozenset({5, 6}),
                associated_children=frozenset(),
                is_surface_corridor=True,
            ),
            ActiveEdge(
                edge_id="e_inc",
                src=1,
                dst=7,
                direction=(0, 1, 0),
                min_length=2,
                associated_rooms=frozenset({1, 7}),
                associated_children=frozenset(),
                is_surface_corridor=True,
            ),
            ActiveEdge(
                edge_id="e_nonsurf",
                src=8,
                dst=9,
                direction=(0, 1, 0),
                min_length=4,
                associated_rooms=frozenset({8, 9}),
                associated_children=frozenset(),
                is_surface_corridor=False,
            ),
            ActiveEdge(
                edge_id="sp_10_11",
                src=10,
                dst=11,
                direction=(0, 1, 0),
                min_length=4,
                associated_rooms=frozenset({10, 11}),
                associated_children=frozenset(),
                is_surface_corridor=True,
            ),
            ActiveEdge(
                edge_id="e_short_unit",
                src=12,
                dst=13,
                direction=(0, 1, 0),
                min_length=1,
                associated_rooms=frozenset({12, 13}),
                associated_children=frozenset(),
                is_surface_corridor=True,
            ),
            ActiveEdge(
                edge_id="e_vert_surf",
                src=14,
                dst=15,
                direction=(0, 0, 1),
                min_length=1,
                associated_rooms=frozenset({14, 15}),
                associated_children=frozenset(),
                is_surface_corridor=True,
            ),
        )
        inv = ClusterInventory(
            node=SolveTreeNode(
                node_id="root", node_type="container", rooms=frozenset(range(1, 16))
            ),
            rooms=tuple(range(1, 16)),
            children=(),
            child_solutions={},
            child_sub_boxes={},
            boundary_ports=frozenset(),
            active_edges=edges,
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            surface_rooms=frozenset({1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15}),
        )
        form = ClusterFormulation(inventory=inv)
        # 0: (-2,0,0)->(2,0,0) interior x in [-1,1], y=0, z=0
        # 1: (0,-2,1)->(0,2,1) interior x=0, y in [-1,1], z=1 -> crosses 0 at (0,0)
        # 2: (-1,0,2)->(3,0,2) interior x in [0,2], y=0, z=2 -> collinear overlap with 0 at x=[0,1] and crosses 1 at (0,0)
        # 3: (1,0,0)->(1,2,0) incident to 0
        # 4: (0,-2,1)->(0,2,1) non-surface
        # 5: (0,-2,1)->(0,2,1) sp_ prefixed
        # 6: (0,0,1)->(0,1,1) empty interior (length 1)
        # 7: (0,0,0)->(0,0,2) vertical
        ext = SolvedClusterExtraction(
            raw_parent_coords={
                1: (-2, 0, 0),
                2: (2, 0, 0),
                3: (0, -2, 1),
                4: (0, 2, 1),
                5: (-1, 0, 2),
                6: (3, 0, 2),
                7: (1, 2, 0),
                8: (0, -2, 1),
                9: (0, 2, 1),
                10: (0, -2, 1),
                11: (0, 2, 1),
                12: (0, 0, 1),
                13: (0, 1, 1),
                14: (0, 0, 0),
                15: (0, 0, 2),
            },
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )
        viols = [
            v for v in detect_cluster_collisions(form, ext) if v.category == "surface_corridor_crossing"
        ]
        pairs = {(min(v.item_a, v.item_b), max(v.item_a, v.item_b)) for v in viols}
        assert pairs == {(0, 1), (0, 2), (1, 2)}

        # Endpoint-only overlap (bridge-adjacent edges) and same-Z crossing are NOT reported
        ext_bridge_adj = SolvedClusterExtraction(
            raw_parent_coords={
                **ext.raw_parent_coords,
                3: (2, -2, 1),  # crosses endpoint x=2 of edge 0, not interior [-1, 1]
                4: (2, 2, 1),
                5: (10, 10, 2),
                6: (14, 10, 2),
            },
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )
        assert not [
            v
            for v in detect_cluster_collisions(form, ext_bridge_adj)
            if v.category == "surface_corridor_crossing"
        ]

        ext_same_z = SolvedClusterExtraction(
            raw_parent_coords={
                **ext.raw_parent_coords,
                3: (0, -2, 0),
                4: (0, 2, 0),
                5: (10, 10, 2),
                6: (14, 10, 2),
            },
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )
        assert not [
            v
            for v in detect_cluster_collisions(form, ext_same_z)
            if v.category == "surface_corridor_crossing"
        ]

        # MILP cut injection resolves an actual distinct-Z crossing between two unit surface corridors
        inv_solve = ClusterInventory(
            node=SolveTreeNode(node_id="ps", node_type="container", rooms=frozenset({1, 2, 3, 4})),
            rooms=(1, 2, 3, 4),
            children=(),
            child_solutions={},
            child_sub_boxes={},
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge(
                    edge_id="ew",
                    src=1,
                    dst=2,
                    direction=(1, 0, 0),
                    min_length=2,
                    associated_rooms=frozenset({1, 2}),
                    associated_children=frozenset(),
                    is_surface_corridor=True,
                ),
                ActiveEdge(
                    edge_id="ns",
                    src=3,
                    dst=4,
                    direction=(0, 1, 0),
                    min_length=2,
                    associated_rooms=frozenset({3, 4}),
                    associated_children=frozenset(),
                    is_surface_corridor=True,
                ),
            ),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            surface_rooms=frozenset({1, 2, 3, 4}),
        )
        form_s = ClusterFormulation(inventory=inv_solve)
        ext_s = SolvedClusterExtraction(
            raw_parent_coords={1: (-1, 0, 0), 2: (1, 0, 0), 3: (0, -1, 1), 4: (0, 1, 1)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )
        viols_s = [
            v for v in detect_cluster_collisions(form_s, ext_s) if v.category == "surface_corridor_crossing"
        ]
        assert len(viols_s) == 1
        assert form_s.clearance_builder.inject_clearance_cuts(viols_s, extraction=ext_s) == 1
        ext_after = solve_and_extract(form_s, solver_name="cbc", options=LayoutOptions(timeout_seconds=10))
        assert not [
            v
            for v in detect_cluster_collisions(form_s, ext_after)
            if v.category == "surface_corridor_crossing"
        ]

    @pytest.mark.parametrize("surface_separation", [True, False])
    def test_uncompacted_unit_surface_corridor_barrier_toggle(
        self, surface_separation: bool
    ) -> None:
        """An uncompacted horizontal surface road blocks elevated surface crossings only when enabled."""
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes

        node = SolveTreeNode(
            node_id="unit_road_barrier",
            node_type="container",
            rooms=frozenset({1, 2, 3, 4, 5, 6}),
        )
        inv = ClusterInventory(
            node=node,
            rooms=(1, 2, 3, 4, 5, 6),
            children=(),
            child_solutions={},
            child_sub_boxes={},
            boundary_ports=frozenset(),
            active_edges=(
                # Ground-level uncompacted road stretched over (0, 0, 0) -> (4, 0, 0)
                ActiveEdge(
                    edge_id="road_ew",
                    src=1,
                    dst=2,
                    direction=(1, 0, 0),
                    min_length=4,
                    associated_rooms=frozenset({1, 2}),
                    associated_children=frozenset(),
                    is_compacted=False,
                    is_surface_corridor=True,
                ),
                # Non-surface vertical/planar anchor positioning elevated corridor at x=2, y=[-1..1], z=1
                ActiveEdge(
                    edge_id="r1_up",
                    src=1,
                    dst=5,
                    direction=(0, 0, 1),
                    min_length=1,
                    associated_rooms=frozenset({1, 5}),
                    associated_children=frozenset(),
                ),
                ActiveEdge(
                    edge_id="r5_south",
                    src=5,
                    dst=6,
                    direction=(0, -1, 0),
                    min_length=1,
                    associated_rooms=frozenset({5, 6}),
                    associated_children=frozenset(),
                ),
                ActiveEdge(
                    edge_id="r6_east",
                    src=6,
                    dst=3,
                    direction=(1, 0, 0),
                    min_length=2,
                    associated_rooms=frozenset({6, 3}),
                    associated_children=frozenset(),
                ),
                # Elevated uncompacted horizontal surface wing crossing road_ew when unconstrained
                ActiveEdge(
                    edge_id="wing_ns",
                    src=3,
                    dst=4,
                    direction=(0, 1, 0),
                    min_length=2,
                    associated_rooms=frozenset({3, 4}),
                    associated_children=frozenset(),
                    is_compacted=False,
                    is_surface_corridor=True,
                ),
            ),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            surface_rooms=frozenset({1, 2, 3, 4}) if surface_separation else frozenset(),
        )
        form = ClusterFormulation(inventory=inv)
        opts = LayoutOptions(timeout_seconds=10, surface_separation=surface_separation)
        ext = solve_cluster_with_cutting_planes(formulation=form, node=node, options=opts)
        p1, p2, p3, p4 = (ext.raw_parent_coords[k] for k in (1, 2, 3, 4))
        assert p1[1] == p2[1] and p1[2] != p3[2]
        assert p3[0] == p4[0]
        crosses_interior = p1[0] < p3[0] < p2[0] and p3[1] < p1[1] < p4[1]
        if surface_separation:
            assert not crosses_interior
        else:
            assert crosses_interior


class TestPlanarDiagonalCorridorClearance:
    """Verify exact SAT clearance, crossing detection, margins, and rasterization for 45-degree diagonals."""

    @pytest.mark.parametrize(
        ("direction", "p1", "p2", "hit_pt", "clear_aabb_pt"),
        [
            ((1, 1, 0), (0, 0, 0), (4, 4, 0), (2, 2, 0), (2, 1, 0)),
            ((-1, 1, 0), (4, 0, 0), (0, 4, 0), (2, 2, 0), (3, 2, 0)),
            ((1, -1, 0), (0, 4, 0), (4, 0, 0), (2, 2, 0), (1, 2, 0)),
            ((-1, -1, 0), (4, 4, 0), (0, 0, 0), (2, 2, 0), (2, 3, 0)),
        ],
    )
    def test_diagonal_corridor_room_detection_all_quadrants(
        self,
        direction: tuple[int, int, int],
        p1: tuple[int, int, int],
        p2: tuple[int, int, int],
        hit_pt: tuple[int, int, int],
        clear_aabb_pt: tuple[int, int, int],
    ) -> None:
        node = SolveTreeNode(node_id="diag_rr", node_type="leaf", rooms=frozenset({1, 2, 3}))
        inv = ClusterInventory(
            node=node,
            rooms=(1, 2, 3),
            children=(),
            child_solutions={},
            child_sub_boxes={},
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge(
                    edge_id="d_12",
                    src=1,
                    dst=2,
                    direction=direction,
                    min_length=4,
                    associated_rooms=frozenset({1, 2}),
                    associated_children=frozenset(),
                ),
            ),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
        )
        form = ClusterFormulation(inventory=inv)

        ext_hit = SolvedClusterExtraction(
            raw_parent_coords={1: p1, 2: p2, 3: hit_pt},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )
        viols_hit = detect_cluster_collisions(form, ext_hit)
        assert [(v.category, v.item_a, v.item_b) for v in viols_hit] == [("corridor_room", 0, 3)]

        ext_clear = SolvedClusterExtraction(
            raw_parent_coords={1: p1, 2: p2, 3: clear_aabb_pt},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )
        assert detect_cluster_collisions(form, ext_clear) == []

    def test_diagonal_corridor_room_milp_separation_keeps_adjacent_room_allowed(self) -> None:
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes

        # Triangle-like layout where room 3 sits strictly inside the AABB of 1--NE-->2
        # at (2, 1, 0), attached via 1--E-->3 (length 2) and 3--N-->? (actually fixed at (2, 1, 0)).
        # Confirm MILP permits room 3 at (2, 1, 0) AND pushes room 4 off the diagonal line.
        node = SolveTreeNode(node_id="diag_solve", node_type="leaf", rooms=frozenset({1, 2, 3, 4}))
        inv = ClusterInventory(
            node=node,
            rooms=(1, 2, 3, 4),
            children=(),
            child_solutions={},
            child_sub_boxes={},
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge("d_ne", 1, 2, (1, 1, 0), 4, frozenset({1, 2}), frozenset()),
                ActiveEdge("e_13", 1, 3, (1, 0, 0), 2, frozenset({1, 3}), frozenset()),
                ActiveEdge("e_35", 3, 4, (0, 1, 0), 2, frozenset({3, 4}), frozenset()),
            ),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
        )
        form = ClusterFormulation(inventory=inv)
        # Keep room 3 within x1 + 3 and y3 == y1 so Pass 0 places 4 at (2, 2) piercing d_ne,
        # while SAT allows stretching e_13 to place both 3=(3, 0) and 4=(3, 2) inside the NE AABB.
        form.model.edge_x.add(form.model.x[3] - form.model.x[1] <= 3)
        form.model.edge_y.add(form.model.y[3] - form.model.y[1] == 0)
        ext = solve_cluster_with_cutting_planes(
            formulation=form,
            node=node,
            options=LayoutOptions(timeout_seconds=10),
        )
        p1, p2, p3, p4 = (ext.raw_parent_coords[k] for k in (1, 2, 3, 4))
        assert p2[0] - p1[0] == p2[1] - p1[1] >= 4
        assert p2[2] == p1[2] == p3[2] == p4[2]
        assert detect_cluster_collisions(form, ext) == []
        # Diagonal SAT allows rooms 3 and 4 to sit off the diagonal inside the NE AABB
        assert p1[0] < p3[0] < p2[0]
        assert p1[0] < p4[0] < p2[0] and p1[1] < p4[1] < p2[1]
        assert (p4[0] - p4[1]) != (p1[0] - p1[1])

    def test_diagonal_corridor_child_detection_and_separation(self) -> None:
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes

        child = SolveTreeNode(node_id="c1", node_type="leaf", rooms=frozenset({10}))
        parent = SolveTreeNode(
            node_id="p_dc", node_type="container", rooms=frozenset({1, 2}), children=(child,)
        )
        c_sol = NodeSolution(node_id="c1", local_coordinates={10: Coord3D(0, 0, 0)})
        inv = ClusterInventory(
            node=parent,
            rooms=(1, 2),
            children=(child,),
            child_solutions={"c1": c_sol},
            child_sub_boxes={"c1": (BoundingBox3D(0, 1, 0, 1, 0, 0),)},
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge("d_ne", 1, 2, (1, 1, 0), 4, frozenset({1, 2}), frozenset()),
                ActiveEdge("e_c", 1, ("c1", 10), (1, 0, 0), 2, frozenset({1}), frozenset({"c1"})),
            ),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
        )
        form = ClusterFormulation(inventory=inv)

        # Child box (2..3, 0..1) sits inside NE AABB (0..4, 0..4) strictly below the diagonal y=x -> NO hit
        ext_clear = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (4, 4, 0)},
            raw_child_offsets={"c1": (2, 0, 0)},
            solver_status=SolverStatus.OPTIMAL,
        )
        assert detect_cluster_collisions(form, ext_clear) == []

        # Child box (1..2, 1..2) intersects diagonal y=x at (1,1) and (2,2) -> hit with volume 2
        ext_hit = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (4, 4, 0)},
            raw_child_offsets={"c1": (1, 1, 0)},
            solver_status=SolverStatus.OPTIMAL,
        )
        viols = detect_cluster_collisions(form, ext_hit)
        assert len(viols) == 1
        assert viols[0].category == "corridor_child"
        assert viols[0].item_b == ("c1", 0)
        assert viols[0].overlap_volume == 2

        ext_solved = solve_cluster_with_cutting_planes(
            formulation=form,
            node=parent,
            options=LayoutOptions(timeout_seconds=10),
        )
        assert detect_cluster_collisions(form, ext_solved) == []

    def test_diagonal_corridor_crossing_cardinal_perp_and_parallel(self) -> None:
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes

        node = SolveTreeNode(node_id="diag_x", node_type="leaf", rooms=frozenset({1, 2, 3, 4}))

        def _make_inv(edges: tuple[ActiveEdge, ...]) -> ClusterInventory:
            return ClusterInventory(
                node=node,
                rooms=(1, 2, 3, 4),
                children=(),
                child_solutions={},
                child_sub_boxes={},
                boundary_ports=frozenset(),
                active_edges=edges,
                child_alignments=(),
                gateway_anchors={},
                aligned_children=frozenset(),
                equated_children=frozenset(),
            )

        # 1. Diagonal vs cardinal crossing
        inv_dc = _make_inv(
            (
                ActiveEdge("d_ne", 1, 2, (1, 1, 0), 2, frozenset({1, 2}), frozenset()),
                ActiveEdge("c_n", 3, 4, (0, 1, 0), 2, frozenset({3, 4}), frozenset()),
            )
        )
        form_dc = ClusterFormulation(inventory=inv_dc)
        ext_dc = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (2, 2, 0), 3: (1, 0, 0), 4: (1, 2, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )
        assert [v.category for v in detect_cluster_collisions(form_dc, ext_dc)] == [
            "corridor_crossing"
        ]

        # 2. Perpendicular diagonals half-integer crossing: (0,0)-(1,1) X (1,0)-(0,1)
        inv_perp = _make_inv(
            (
                ActiveEdge("d_ne", 1, 2, (1, 1, 0), 1, frozenset({1, 2}), frozenset()),
                ActiveEdge("d_nw", 3, 4, (-1, 1, 0), 1, frozenset({3, 4}), frozenset()),
            )
        )
        form_perp = ClusterFormulation(inventory=inv_perp)
        ext_perp = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (1, 1, 0), 3: (1, 0, 0), 4: (0, 1, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )
        viols_perp = detect_cluster_collisions(form_perp, ext_perp)
        assert [(v.category, v.item_a, v.item_b) for v in viols_perp] == [
            ("corridor_crossing", 0, 1)
        ]

        # Verify cutting-plane MILP separates perpendicular diagonals using 10-way SAT
        cuts = form_perp.clearance_builder.inject_clearance_cuts(viols_perp)
        assert cuts == 1
        assert hasattr(form_perp.model, "corridor_crossing_bdp")
        assert hasattr(form_perp.model, "corridor_crossing_bsp")
        # Force same AABB overlap unless diagonal SAT separates them (cardinal directions blocked)
        ext_solved = solve_cluster_with_cutting_planes(
            formulation=form_perp,
            node=node,
            options=LayoutOptions(timeout_seconds=10),
        )
        assert not [
            v
            for v in detect_cluster_collisions(form_perp, ext_solved)
            if v.category == "corridor_crossing"
        ]

        # 3. Parallel collinear overlapping vs parallel non-collinear diagonals
        inv_par = _make_inv(
            (
                ActiveEdge("d1", 1, 2, (1, 1, 0), 2, frozenset({1, 2}), frozenset()),
                ActiveEdge("d2", 3, 4, (1, 1, 0), 2, frozenset({3, 4}), frozenset()),
            )
        )
        form_par = ClusterFormulation(inventory=inv_par)
        ext_collinear = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (2, 2, 0), 3: (1, 1, 0), 4: (3, 3, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )
        assert "corridor_crossing" in {
            v.category for v in detect_cluster_collisions(form_par, ext_collinear)
        }
        ext_parallel_clear = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (2, 2, 0), 3: (1, 0, 0), 4: (3, 2, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )
        assert detect_cluster_collisions(form_par, ext_parallel_clear) == []

    def test_diagonal_corridor_crossing_wide_compacted_cardinal(self) -> None:
        node = SolveTreeNode(node_id="wide_dc", node_type="leaf", rooms=frozenset({1, 2, 3, 4}))
        inv = ClusterInventory(
            node=node,
            rooms=(1, 2, 3, 4),
            children=(),
            child_solutions={},
            child_sub_boxes={},
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge(
                    "d_ne", 1, 2, (1, 1, 0), 4, frozenset({1, 2}), frozenset(), is_compacted=False
                ),
                ActiveEdge(
                    "c_wide",
                    3,
                    4,
                    (1, 0, 0),
                    4,
                    frozenset({3, 4}),
                    frozenset(),
                    is_compacted=True,
                    transverse_extent=(1, 1),
                ),
            ),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
        )
        form = ClusterFormulation(inventory=inv)
        # c_wide center line y=5 misses d_ne endpoints? No, y=3 with transverse y in [2..4] hits d_ne at (2,2)-(4,4)
        ext_hit = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (4, 4, 0), 3: (2, 3, 0), 4: (6, 3, 0)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )
        assert any(v.category == "corridor_crossing" for v in detect_cluster_collisions(form, ext_hit))

    def test_eager_corridor_builders_attach_diag_vars_only_when_needed(self) -> None:
        c1 = SolveTreeNode(node_id="c1", node_type="leaf", rooms=frozenset({10}))
        parent = SolveTreeNode(
            node_id="p_eager", node_type="container", rooms=frozenset({1, 2, 3, 4, 5}), children=(c1,)
        )
        sol1 = NodeSolution(node_id="c1", local_coordinates={10: Coord3D(0, 0, 0)})

        # Cardinal-only: NO diagonal variables created
        inv_card = ClusterInventory(
            node=parent,
            rooms=(1, 2, 3, 4, 5),
            children=(c1,),
            child_solutions={"c1": sol1},
            child_sub_boxes={"c1": (BoundingBox3D(0, 0, 0, 0, 0, 0),)},
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge("e1", 1, 2, (1, 0, 0), 2, frozenset({1, 2}), frozenset()),
                ActiveEdge("e2", 3, 4, (0, 1, 0), 2, frozenset({3, 4}), frozenset()),
            ),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
        )
        form_card = ClusterFormulation(inventory=inv_card)
        form_card.clearance_builder.add_corridor_room_separation()
        form_card.clearance_builder.add_corridor_child_separation()
        form_card.clearance_builder.add_corridor_crossing_separation()
        assert hasattr(form_card.model, "corridor_room_br")
        assert not hasattr(form_card.model, "corridor_room_bdp")
        assert not hasattr(form_card.model, "corridor_child_bdp")
        assert not hasattr(form_card.model, "corridor_crossing_bdp")

        # Diagonal NE + NW: attaches dp/dm for NE, dp/dm/sp/sm for perpendicular crossing
        inv_diag = dataclasses.replace(
            inv_card,
            active_edges=(
                ActiveEdge("d_ne", 1, 2, (1, 1, 0), 2, frozenset({1, 2}), frozenset()),
                ActiveEdge("d_nw", 3, 4, (-1, 1, 0), 2, frozenset({3, 4}), frozenset()),
            ),
        )
        form_diag = ClusterFormulation(inventory=inv_diag)
        form_diag.clearance_builder.add_corridor_room_separation()
        form_diag.clearance_builder.add_corridor_child_separation()
        form_diag.clearance_builder.add_corridor_crossing_separation()
        assert hasattr(form_diag.model, "corridor_room_bdp")
        assert hasattr(form_diag.model, "corridor_room_bsp")
        assert hasattr(form_diag.model, "corridor_child_bdp")
        assert hasattr(form_diag.model, "corridor_crossing_bdp")
        assert hasattr(form_diag.model, "corridor_crossing_bsp")

    def test_diagonal_endpoint_margins_scaled_rooms(self) -> None:
        from romutil.layout.milp.inventory import corridor_endpoint_margins

        base = dict(
            edge_id="e",
            src=1,
            dst=2,
            min_length=5,
            associated_rooms=frozenset({1, 2}),
            associated_children=frozenset(),
            src_extent=(1, 2),
            dst_extent=(2, 1),
        )
        assert corridor_endpoint_margins(ActiveEdge(direction=(1, 1, 0), **base)) == (2, 2)
        assert corridor_endpoint_margins(ActiveEdge(direction=(-1, 1, 0), **base)) == (1, 1)
        assert corridor_endpoint_margins(ActiveEdge(direction=(1, -1, 0), **base)) == (1, 1)
        assert corridor_endpoint_margins(ActiveEdge(direction=(-1, -1, 0), **base)) == (1, 1)
        assert corridor_endpoint_margins(ActiveEdge(direction=(0, 0, 1), **base)) == (0, 0)

    def test_diagonal_corridor_surface_and_building_overhang_and_sloped_exclusion(self) -> None:
        from romutil.layout.milp.clearance import _pair_extra_diag_dirs
        from romutil.layout.milp.inventory import is_planar_diagonal_edge
        from romutil.models import TerrainType

        def _r(v: int, t: TerrainType) -> Room:
            return Room(vnum=v, name=f"R{v}", description="", sector=0, terrain=t, exits=())

        c_surf = SolveTreeNode(node_id="c_surf", node_type="leaf", rooms=frozenset({20}))
        c_bldg = SolveTreeNode(node_id="c_bldg", node_type="leaf", rooms=frozenset({30}))
        parent = SolveTreeNode(
            node_id="p_surf_d",
            node_type="container",
            rooms=frozenset({1, 2, 3, 4, 5, 6, 7, 8}),
            children=(c_surf, c_bldg),
        )
        # Verify _finalize_active_edges flags planar diagonal between surface rooms, NOT independent_axes 3D slope
        graph = LayoutGraph(
            rooms={
                1: _r(1, TerrainType.FIELD),
                2: _r(2, TerrainType.FIELD),
                3: _r(3, TerrainType.FIELD),
                4: _r(4, TerrainType.FIELD),
                5: _r(5, TerrainType.INSIDE),
                6: _r(6, TerrainType.FIELD),
                7: _r(7, TerrainType.FIELD),
                8: _r(8, TerrainType.FIELD),
                20: _r(20, TerrainType.FIELD),
                30: _r(30, TerrainType.INSIDE),
            },
            edges=(
                LayoutEdge(src=1, dst=2, direction=int(Direction.northeast)),
                LayoutEdge(src=3, dst=4, direction=int(Direction.east)),
                LayoutEdge(
                    src=7,
                    dst=8,
                    direction=int(Direction.east),
                    displacement=(1, 0, -1),
                ),
            ),
        )
        inv = inventory_cluster(
            node=parent,
            child_solutions={
                "c_surf": NodeSolution(node_id="c_surf", local_coordinates={20: Coord3D(0, 0, 0)}),
                "c_bldg": NodeSolution(node_id="c_bldg", local_coordinates={30: Coord3D(0, 0, 0)}),
            },
            graph=graph,
            options=LayoutOptions(surface_separation=True),
        )
        by_pair = {frozenset({ae.src, ae.dst}): ae for ae in inv.active_edges}
        assert by_pair[frozenset({1, 2})].is_surface_corridor is True
        assert is_planar_diagonal_edge(by_pair[frozenset({1, 2})]) is True
        sloped = by_pair[frozenset({7, 8})]
        assert sloped.independent_axes is True
        assert is_planar_diagonal_edge(sloped) is False
        assert sloped.is_surface_corridor is False

        # Manual inventory testing all 5 Layer-2 diagonal surface/building categories
        inv_s = ClusterInventory(
            node=parent,
            rooms=(1, 2, 3, 4, 5, 6),
            children=(c_surf, c_bldg),
            child_solutions={
                "c_surf": NodeSolution(node_id="c_surf", local_coordinates={20: Coord3D(0, 0, 0)}),
                "c_bldg": NodeSolution(node_id="c_bldg", local_coordinates={30: Coord3D(0, 0, 0)}),
            },
            child_sub_boxes={},
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge(
                    "d_surf",
                    1,
                    2,
                    (1, 1, 0),
                    4,
                    frozenset({1, 2}),
                    frozenset(),
                    is_surface_corridor=True,
                ),
                ActiveEdge(
                    "c_surf",
                    3,
                    4,
                    (0, 1, 0),
                    4,
                    frozenset({3, 4}),
                    frozenset(),
                    is_surface_corridor=True,
                ),
            ),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            surface_rooms=frozenset({1, 2, 3, 4, 6, 20}),
            ground_inside_rooms=frozenset({5, 30}),
            child_surface_boxes={"c_surf": (BoundingBox3D(0, 0, 0, 0, 0, 0),)},
            child_building_boxes={"c_bldg": (BoundingBox3D(0, 0, 0, 0, 0, 0),)},
        )
        form_s = ClusterFormulation(inventory=inv_s)
        ext_hit = SolvedClusterExtraction(
            raw_parent_coords={
                1: (0, 0, 0),
                2: (4, 4, 0),
                3: (2, 0, 1),
                4: (2, 4, 1),
                5: (2, 2, 2),
                6: (2, 2, 1),
            },
            raw_child_offsets={"c_surf": (2, 2, 1), "c_bldg": (2, 2, 2)},
            solver_status=SolverStatus.OPTIMAL,
        )
        cats = {v.category for v in detect_cluster_collisions(form_s, ext_hit)}
        assert {
            "surface_corridor_room",
            "surface_corridor_child",
            "surface_corridor_crossing",
            "building_room_surface_corridor",
            "building_child_surface_corridor",
        }.issubset(cats)

        # Off-diagonal AABB corner (2, 1) produces NO diagonal surface/building violations
        ext_clear = SolvedClusterExtraction(
            raw_parent_coords={
                1: (0, 0, 0),
                2: (4, 4, 0),
                3: (3, 0, 1),
                4: (3, 1, 1),
                5: (2, 1, 2),
                6: (2, 1, 1),
            },
            raw_child_offsets={"c_surf": (2, 1, 1), "c_bldg": (2, 1, 2)},
            solver_status=SolverStatus.OPTIMAL,
        )
        assert not [
            v
            for v in detect_cluster_collisions(form_s, ext_clear)
            if "corridor" in v.category
        ]

        # Ensure _pair_extra_diag_dirs finds diagonal item_b on building_*_surface_corridor
        assert _pair_extra_diag_dirs("building_room_surface_corridor", 5, 0, inv_s) == ("dp", "dm")
        # Ensure filter_actionable_surface_violations retains diagonal surface cut even if cardinal DAG is blocked
        with patch.object(
            form_s.clearance_builder.zero_shear_dag,
            "filter_candidate_directions",
            return_value=([], {"r": "blocked", "l": "blocked", "a": "blocked", "b": "blocked"}),
        ):
            viol = ClearanceViolation(category="surface_corridor_room", item_a=0, item_b=6)
            assert form_s.clearance_builder.filter_actionable_surface_violations([viol]) == [viol]

    def test_diagonal_corridor_normalization_rasterization(self) -> None:
        from romutil.layout.milp.normalization import normalize_cluster_solution

        node = SolveTreeNode(node_id="norm_d", node_type="leaf", rooms=frozenset({1, 2, 3, 4}))
        ext = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (3, 3, 0), 3: (10, 0, 0), 4: (13, 3, 2)},
            raw_child_offsets={},
            solver_status=SolverStatus.OPTIMAL,
        )
        sol = normalize_cluster_solution(
            extraction=ext,
            node=node,
            children=(),
            child_solutions={},
            active_edges=(
                ActiveEdge(
                    "d_surf",
                    1,
                    2,
                    (1, 1, 0),
                    3,
                    frozenset({1, 2}),
                    frozenset(),
                    is_surface_corridor=True,
                ),
                ActiveEdge(
                    "sloped",
                    3,
                    4,
                    (1, 1, 1),
                    3,
                    frozenset({3, 4}),
                    frozenset(),
                    independent_axes=True,
                ),
            ),
        )
        all_coords = sol.metadata["all_room_coordinates"]
        surf_coords = sol.metadata["surface_corridor_coordinates"]
        assert all_coords["corridor_1_2_1"] == Coord3D(1, 1, 0)
        assert all_coords["corridor_1_2_2"] == Coord3D(2, 2, 0)
        assert surf_coords["surface_corridor_1_2_1"] == Coord3D(1, 1, 0)
        assert surf_coords["surface_corridor_1_2_2"] == Coord3D(2, 2, 0)
        assert not any(isinstance(k, str) and k.startswith("corridor_3_4_") for k in all_coords)

    def test_diagonal_dag_pruning_and_stage0_zero_shear_lifecycle(self) -> None:
        from romutil.layout.milp.spatial_dag import ClusterPositionalDAG
        from romutil.layout.positional_dag import AXIS_X, AXIS_Y

        node = SolveTreeNode(node_id="dag_d", node_type="leaf", rooms=frozenset({1, 2, 3, 4}))
        inv = ClusterInventory(
            node=node,
            rooms=(1, 2, 3, 4),
            children=(),
            child_solutions={},
            child_sub_boxes={},
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge("d_ne", 1, 2, (1, 1, 0), 4, frozenset({1, 2}), frozenset()),
                ActiveEdge("d_nw", 3, 4, (-1, 1, 0), 4, frozenset({3, 4}), frozenset()),
            ),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
        )
        form = ClusterFormulation(inventory=inv)
        dag = ClusterPositionalDAG.from_formulation(form)
        # Lock room 3 at (x1 + 2, y1 + 0): u_1 = x1 - y1, u_3 = x1 - y1 + 2
        # For NE corridor (edge 0, u = u_1) vs room 3 (u_3 = u_1 + 2):
        #   'dp' requires u_1 - u_3 >= 1 (contradicted: -2 <= 0)
        #   'dm' requires u_3 - u_1 >= 1 (feasible: +2 >= 1)
        dag.add_equality(AXIS_X, 1, 3, 2)
        dag.add_equality(AXIS_Y, 1, 3, 0)
        valid_u, pruned_u = dag.filter_extra_diagonal_directions(
            ("dp", "dm"), 0, 3, "corridor_room", inv
        )
        assert valid_u == ["dm"]
        assert "dp" in pruned_u

        # Lock room 4 relative to NW corridor (edge 1): v_4 = v_3 - 2 so 'sp' is feasible and 'sm' pruned
        dag2 = ClusterPositionalDAG.from_formulation(form)
        dag2.add_equality(AXIS_X, 3, 2, -2)
        dag2.add_equality(AXIS_Y, 3, 2, 0)
        valid_v, pruned_v = dag2.filter_extra_diagonal_directions(
            ("sp", "sm"), 1, 2, "corridor_room", inv
        )
        assert valid_v == ["sp"]
        assert "sm" in pruned_v

        # Unknown code and unresolvable item stay feasible defensively
        assert dag.check_candidate_diagonal_direction("xx", 0, 3, "corridor_room", inv)[0]
        assert dag.check_candidate_diagonal_direction("dp", 99, 3, "corridor_room", inv)[0]

        # Test Stage-0 zero-shear DAG activation and reset_cuts_and_rebuild_dag
        cb = form.clearance_builder
        orig_dag = cb.spatial_dag
        cb.activate_zero_shear_spatial_dag()
        assert cb.spatial_dag is cb.zero_shear_dag
        cb.inject_clearance_cuts([ClearanceViolation("corridor_room", 0, 3)])
        assert ("corridor_room", 0, 3) in cb.separated_pairs
        cb.reset_cuts_and_rebuild_dag(allow_z_slack=False)
        assert cb.separated_pairs == set()
        assert cb.spatial_dag is not orig_dag
        assert cb.spatial_dag is not cb.zero_shear_dag

    def test_darkhaven_newdark_baseline_zero_diagonal_penetrations(self) -> None:
        from pathlib import Path
        from romutil.fuss_parser import parse_fussarea
        from romutil.layout import HierarchicalLayoutSolver
        from romutil.layout.geometry import Segment3D, segments_intersect_3d
        from romutil.layout.ir import direction_to_displacement
        from romutil.types import WorldGraph
        from tests.regressions.invariants import (
            assert_corridor_non_penetration,
            assert_zero_coordinate_collisions,
        )

        area_path = Path(__file__).parent / "fixtures" / "smaug" / "newdark.are"
        area = parse_fussarea(area_path.read_text(encoding="latin-1"))
        wg = WorldGraph.from_area_data(area)
        layout = HierarchicalLayoutSolver().solve(wg, options=LayoutOptions(timeout_seconds=60))
        assert_zero_coordinate_collisions(layout)
        assert_corridor_non_penetration(layout, wg)

        coords = layout.coordinates
        z5 = coords[21000].z
        edges: list[tuple[int, int, Segment3D]] = []
        seen: set[tuple[int, int]] = set()
        for u, room in wg.rooms.items():
            if u not in coords:
                continue
            for ex in room.exits:
                v = ex.dst_vnum
                if v not in coords or v == u:
                    continue
                key = (min(u, v), max(u, v))
                if key in seen:
                    continue
                seen.add(key)
                try:
                    direction_to_displacement(Direction(ex.direction))
                except ValueError:
                    continue
                if coords[u].z == z5 and coords[v].z == z5:
                    edges.append((u, v, Segment3D(coords[u], coords[v])))
        for i in range(len(edges)):
            u1, v1, s1 = edges[i]
            for j in range(i + 1, len(edges)):
                u2, v2, s2 = edges[j]
                if {u1, v1} & {u2, v2}:
                    continue
                assert not segments_intersect_3d(s1, s2), (
                    f"Ground-plane crossing: ({u1}, {v1}) x ({u2}, {v2})"
                )

    def test_add_disjunctive_box_separation_empty_prefix_diagonal_vars(self) -> None:
        """add_disjunctive_box_separation with prefix='' creates unprefixed diagonal SAT components."""
        import pyomo.environ as pyo
        from romutil.layout.milp.constraints import add_disjunctive_box_separation

        m = pyo.ConcreteModel()
        m.x = pyo.Var([1, 2], domain=pyo.Integers, bounds=(-10, 10))
        m.y = pyo.Var([1, 2], domain=pyo.Integers, bounds=(-10, 10))
        m.z = pyo.Var([1, 2], domain=pyo.Integers, bounds=(-10, 10))
        add_disjunctive_box_separation(
            model=m,
            pairs=[(1, 2)],
            get_box_a=lambda i: (m.x[i], m.x[i], m.y[i], m.y[i], m.z[i], m.z[i]),
            get_box_b=lambda i: (m.x[i], m.x[i], m.y[i], m.y[i], m.z[i], m.z[i]),
            prefix="",
            m_big=20,
            allowed_directions={(1, 2): ("r", "dp", "dm", "sp", "sm")},
        )
        for attr in ("b_dp", "b_dm", "b_sp", "b_sm", "sep_dp", "sep_dm", "sep_sp", "sep_sm"):
            assert hasattr(m, attr)
        assert len(m.sep_dp) == 1
        assert len(m.sep_dm) == 1
        assert len(m.sep_sp) == 1
        assert len(m.sep_sm) == 1
