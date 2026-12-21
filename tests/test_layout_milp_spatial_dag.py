"""Tests for the 1D positional constraint DAG and pre-injection clearance cut filtering."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch
import pyomo.environ as pyo
import pytest

from romutil.layout.geometry import BoundingBox3D
from romutil.layout.ir import NodeSolution, SolveTreeNode
from romutil.layout.milp.clearance import ClearanceConstraintBuilder, ClearanceViolation
from romutil.layout.milp.constraints import add_disjunctive_box_separation
from romutil.layout.milp.formulation import ClusterFormulation
from romutil.layout.milp.inventory import (
    ActiveEdge,
    ChildChildAlignment,
    ClusterInventory,
)
from romutil.layout.milp.spatial_dag import (
    ALL_DIRECTIONS,
    DIR_AHEAD,
    DIR_BEHIND,
    DIR_DOWN,
    DIR_LEFT,
    DIR_RIGHT,
    DIR_UP,
    ClusterPositionalDAG,
    SpatialBoundExpr,
    get_entity_spatial_bounds,
    resolve_endpoint_node_offset,
)
from romutil.layout.positional_dag import AXIS_X, AXIS_Y, AXIS_Z, PositionalConstraintDAG
from romutil.types import Coord3D, LayoutOptions


class TestPositionalConstraintDAG:
    """Unit tests for the 1D positional difference constraint DAG core logic."""

    def test_init_and_lower_bounds(self) -> None:
        """Initial DAG has 0 distance to self and None for disconnected pairs."""
        dag = PositionalConstraintDAG()
        assert dag.get_lower_bound(AXIS_X, 1, 1) == 0
        assert dag.get_lower_bound(AXIS_X, 1, 2) is None

        dag.add_edge(AXIS_X, 1, 2, 5)
        assert dag.get_lower_bound(AXIS_X, 1, 2) == 5
        assert dag.get_lower_bound(AXIS_X, 2, 1) is None
        # Other axes remain untouched
        assert dag.get_lower_bound(AXIS_Y, 1, 2) is None
        assert dag.get_lower_bound(AXIS_Z, 1, 2) is None

    def test_longest_path_propagation(self) -> None:
        """Adding edges propagates transitive lower bounds along directed paths."""
        dag = PositionalConstraintDAG()
        assert dag.add_edge(AXIS_X, "A", "B", 4)
        assert dag.add_edge(AXIS_X, "B", "C", 6)
        assert dag.get_lower_bound(AXIS_X, "A", "C") == 10

        assert dag.add_edge(AXIS_X, "C", "D", 2)
        assert dag.get_lower_bound(AXIS_X, "A", "D") == 12

        # A tighter direct edge improves the lower bound
        assert dag.add_edge(AXIS_X, "A", "D", 15)
        assert dag.get_lower_bound(AXIS_X, "A", "D") == 15

    def test_cycle_and_contradiction_detection(self) -> None:
        """Edges that would introduce a positive cycle are rejected."""
        dag = PositionalConstraintDAG()
        # A -(5)-> B enforces coord(B) - coord(A) >= 5
        assert dag.add_edge(AXIS_X, "A", "B", 5)

        # Candidate edge B -(-5)-> A means coord(A) - coord(B) >= -5 (cycle weight 5 + (-5) = 0 <= 0: allowed)
        assert dag.can_add_edge(AXIS_X, "B", "A", -5)
        # Candidate edge B -(-4)-> A means coord(A) - coord(B) >= -4 (cycle weight 5 - 4 = 1 > 0: positive cycle!)
        assert not dag.can_add_edge(AXIS_X, "B", "A", -4)
        assert not dag.add_edge(AXIS_X, "B", "A", -4)

        # Enforcing coord(A) - coord(B) >= 1 is strictly contradicted
        assert not dag.can_add_edge(AXIS_X, "B", "A", 1)
        assert not dag.add_edge(AXIS_X, "B", "A", 1)

    def test_self_loops(self) -> None:
        """Self-loops with positive weight are contradicted; non-positive are trivial."""
        dag = PositionalConstraintDAG()
        assert not dag.can_add_edge(AXIS_X, 10, 10, 1)
        assert not dag.add_edge(AXIS_X, 10, 10, 1)

        assert dag.can_add_edge(AXIS_X, 10, 10, 0)
        assert dag.add_edge(AXIS_X, 10, 10, 0)

        assert dag.can_add_edge(AXIS_X, 10, 10, -5)
        assert dag.add_edge(AXIS_X, 10, 10, -5)

    def test_equality_constraints(self) -> None:
        """Bidirectional equality edges enforce exact coordinate displacement."""
        dag = PositionalConstraintDAG()
        # coord(B) - coord(A) == 3
        assert dag.add_equality(AXIS_Y, "A", "B", 3)
        assert dag.get_lower_bound(AXIS_Y, "A", "B") == 3
        assert dag.get_lower_bound(AXIS_Y, "B", "A") == -3

        # Requiring coord(B) - coord(A) >= 4 contradicts coord(B) - coord(A) <= 3
        assert not dag.can_add_edge(AXIS_Y, "A", "B", 4)
        # Requiring coord(A) - coord(B) >= -2 contradicts coord(A) - coord(B) <= -3
        assert not dag.can_add_edge(AXIS_Y, "B", "A", -2)


class TestSpatialBoundResolution:
    """Tests for mapping layout entities into affine spatial bound expressions."""

    def test_resolve_endpoint_node_offset(self) -> None:
        """Room integers resolve with zero offset; child ports resolve with local offset."""
        # Parent room integer
        node, off = resolve_endpoint_node_offset(101, None)
        assert node == 101
        assert off == (0, 0, 0)

        # Child port reference (cid, room_id)
        mock_sol = NodeSolution(
            node_id="child_1",
            local_coordinates={201: Coord3D(3, -4, 1)},
            port_coordinates={},
            sub_boxes=(),
        )
        mock_inv = MagicMock()
        mock_inv.child_solutions = {"child_1": mock_sol}

        node_c, off_c = resolve_endpoint_node_offset(("child_1", 201), mock_inv)
        assert node_c == "child_1"
        assert off_c == (3, -4, 1)

    def test_get_entity_spatial_bounds_parent_room(self) -> None:
        """Parent room entities resolve to zero-span point expressions."""
        bounds = get_entity_spatial_bounds(105, "parent_room", None)
        assert bounds is not None
        for b in bounds:
            assert b.min_node == 105
            assert b.max_node == 105
            assert b.min_const == 0
            assert b.max_const == 0

    def test_get_entity_spatial_bounds_child_sub_box(self) -> None:
        """Child sub-boxes resolve to child origin variable with constant local bounding box offsets."""
        mock_inv = MagicMock()
        mock_inv.child_sub_boxes = {
            "c_spqr": [BoundingBox3D(1, 4, -2, 5, 0, 0)]
        }
        bounds = get_entity_spatial_bounds(("c_spqr", 0), "child_child", mock_inv)
        assert bounds is not None
        assert bounds[0] == SpatialBoundExpr("c_spqr", 1, "c_spqr", 4)
        assert bounds[1] == SpatialBoundExpr("c_spqr", -2, "c_spqr", 5)
        assert bounds[2] == SpatialBoundExpr("c_spqr", 0, "c_spqr", 0)

    def test_get_entity_spatial_bounds_corridor_interior_and_full(self) -> None:
        """Corridor interior bounds exclude endpoints; full bounds include endpoints."""
        ae = ActiveEdge(
            edge_id="e1",
            src=10,
            dst=20,
            direction=(1, 0, 0),
            min_length=5,
            associated_rooms=frozenset({10, 20}),
            associated_children=frozenset(),
        )
        mock_inv = MagicMock()
        mock_inv.active_edges = [ae]

        # Interior bounds (corridor_room): min_x = src + 1, max_x = dst - 1
        int_bounds = get_entity_spatial_bounds(0, "corridor_room", mock_inv, is_item_a=True)
        assert int_bounds is not None
        assert int_bounds[0] == SpatialBoundExpr(10, 1, 20, -1)
        assert int_bounds[1] == SpatialBoundExpr(10, 0, 10, 0)

        # Full bounds (corridor_crossing): min_x = src, max_x = dst
        full_bounds = get_entity_spatial_bounds(0, "corridor_crossing", mock_inv, is_item_a=True)
        assert full_bounds is not None
        assert full_bounds[0] == SpatialBoundExpr(10, 0, 20, 0)
        assert full_bounds[1] == SpatialBoundExpr(10, 0, 10, 0)

    def test_get_entity_spatial_bounds_typed_entities(self) -> None:
        """Typed clearance entity dataclasses resolve identically to raw index keys."""
        from romutil.layout.milp.clearance import (
            ChildSubClearanceBox,
            CorridorClearanceBox,
            RoomClearanceBox,
        )

        ae = ActiveEdge(
            edge_id="e1",
            src=10,
            dst=20,
            direction=(1, 0, 0),
            min_length=5,
            associated_rooms=frozenset({10, 20}),
            associated_children=frozenset(),
        )
        mock_inv = MagicMock()
        mock_inv.active_edges = [ae]
        mock_inv.child_sub_boxes = {
            "c_spqr": [BoundingBox3D(1, 4, -2, 5, 0, 0)]
        }

        # RoomClearanceBox
        r_box = RoomClearanceBox(vnum=105)
        bounds_r = get_entity_spatial_bounds(r_box, "parent_room", None)
        assert bounds_r is not None
        assert bounds_r[0] == SpatialBoundExpr(105, 0, 105, 0)

        # ChildSubClearanceBox
        cs_box = ChildSubClearanceBox(child_id="c_spqr", box_index=0)
        bounds_cs = get_entity_spatial_bounds(cs_box, "child_child", mock_inv)
        assert bounds_cs is not None
        assert bounds_cs[0] == SpatialBoundExpr("c_spqr", 1, "c_spqr", 4)

        # CorridorClearanceBox
        cor_box = CorridorClearanceBox(edge_index=0, edge_id="e1")
        bounds_cor = get_entity_spatial_bounds(cor_box, "corridor_room", mock_inv, is_item_a=True)
        assert bounds_cor is not None
        assert bounds_cor[0] == SpatialBoundExpr(10, 1, 20, -1)


class TestCandidateDirectionFiltering:
    """Tests for pre-injection filtering of candidate separation directions against the DAG."""

    def test_active_edge_seeds_dag_and_prunes_contradicted_directions(self) -> None:
        """Active edge from 10 to 20 along +X allows only left separation (20 to right of 10)."""
        ae = ActiveEdge(
            edge_id="e_x",
            src=10,
            dst=20,
            direction=(1, 0, 0),
            min_length=2,
            associated_rooms=frozenset({10, 20}),
            associated_children=frozenset(),
            allow_transverse_slack=False,
        )
        mock_inv = MagicMock()
        mock_inv.active_edges = [ae]
        mock_inv.child_alignments = ()

        mock_form = MagicMock()
        mock_form.inventory = mock_inv

        dag = ClusterPositionalDAG.from_formulation(mock_form)
        valid_dirs, pruned = dag.filter_candidate_directions(10, 20, "parent_room", mock_inv)

        # Direction 'r': 10 > 20 along X requires x(10) - x(20) >= 1 (contradicts x(20) - x(10) >= 2)
        assert DIR_RIGHT not in valid_dirs
        assert DIR_RIGHT in pruned

        # Direction 'l': 20 > 10 along X requires x(20) - x(10) >= 1 (consistent with min_length 2)
        assert DIR_LEFT in valid_dirs

        # Without transverse slack, rigid zero-axis equalities on Y and Z eliminate transverse/elevation separation
        assert valid_dirs == [DIR_LEFT]
        for eliminated in (DIR_RIGHT, DIR_AHEAD, DIR_BEHIND, DIR_UP, DIR_DOWN):
            assert eliminated in pruned

    def test_active_edge_with_transverse_slack_allows_transverse_separation(self) -> None:
        """Rigid edges with allow_transverse_slack=True permit planar transverse separation while still pruning Z."""
        ae_x = ActiveEdge(
            edge_id="e_x_slack",
            src=10,
            dst=20,
            direction=(1, 0, 0),
            min_length=2,
            associated_rooms=frozenset({10, 20}),
            associated_children=frozenset(),
            allow_transverse_slack=True,
        )
        ae_y = ActiveEdge(
            edge_id="e_y_slack",
            src=30,
            dst=40,
            direction=(0, 1, 0),
            min_length=2,
            associated_rooms=frozenset({30, 40}),
            associated_children=frozenset(),
            allow_transverse_slack=True,
        )
        mock_inv = MagicMock()
        mock_inv.active_edges = [ae_x, ae_y]
        mock_inv.child_alignments = ()

        mock_form = MagicMock()
        mock_form.inventory = mock_inv

        dag = ClusterPositionalDAG.from_formulation(mock_form)

        valid_x, pruned_x = dag.filter_candidate_directions(10, 20, "parent_room", mock_inv)
        assert valid_x == [DIR_LEFT, DIR_AHEAD, DIR_BEHIND]
        for eliminated in (DIR_RIGHT, DIR_UP, DIR_DOWN):
            assert eliminated in pruned_x

        valid_y, pruned_y = dag.filter_candidate_directions(30, 40, "parent_room", mock_inv)
        assert valid_y == [DIR_RIGHT, DIR_LEFT, DIR_BEHIND]
        for eliminated in (DIR_AHEAD, DIR_UP, DIR_DOWN):
            assert eliminated in pruned_y

    def test_vertical_active_edge_with_transverse_slack_omits_xy_equalities(self) -> None:
        """Vertical active edges with allow_transverse_slack=True omit rigid X and Y equalities."""
        ae_vert_slack = ActiveEdge(
            edge_id="e_z_slack",
            src=10,
            dst=20,
            direction=(0, 0, 1),
            min_length=1,
            associated_rooms=frozenset({10, 20}),
            associated_children=frozenset(),
            allow_transverse_slack=True,
        )
        ae_vert_rigid = ActiveEdge(
            edge_id="e_z_rigid",
            src=30,
            dst=40,
            direction=(0, 0, -1),
            min_length=1,
            associated_rooms=frozenset({30, 40}),
            associated_children=frozenset(),
            allow_transverse_slack=False,
        )
        mock_inv = MagicMock()
        mock_inv.active_edges = [ae_vert_slack, ae_vert_rigid]
        mock_inv.child_alignments = ()

        mock_form = MagicMock()
        mock_form.inventory = mock_inv

        dag = ClusterPositionalDAG.from_formulation(mock_form)

        assert dag.get_lower_bound(AXIS_X, 10, 20) is None
        assert dag.get_lower_bound(AXIS_X, 20, 10) is None
        assert dag.get_lower_bound(AXIS_Y, 10, 20) is None
        assert dag.get_lower_bound(AXIS_Y, 20, 10) is None
        assert dag.get_lower_bound(AXIS_Z, 10, 20) == 1

        valid_z_slack, pruned_z_slack = dag.filter_candidate_directions(
            10, 20, "parent_room", mock_inv
        )
        assert valid_z_slack == [DIR_RIGHT, DIR_LEFT, DIR_AHEAD, DIR_BEHIND, DIR_DOWN]
        assert list(pruned_z_slack.keys()) == [DIR_UP]

        assert dag.get_lower_bound(AXIS_X, 30, 40) == 0
        assert dag.get_lower_bound(AXIS_Y, 30, 40) == 0
        valid_z_rigid, _ = dag.filter_candidate_directions(30, 40, "parent_room", mock_inv)
        assert valid_z_rigid == [DIR_UP]

    def test_unsatisfiable_collision_detection(self) -> None:
        """When two items are rigidly constrained to exact coordinate equality, all directions are pruned."""
        # Rooms 10 and 20 constrained to exact coordinate equality on all 3 axes
        dag = ClusterPositionalDAG()
        dag.add_equality(AXIS_X, 10, 20, 0)
        dag.add_equality(AXIS_Y, 10, 20, 0)
        dag.add_equality(AXIS_Z, 10, 20, 0)

        valid_dirs, pruned = dag.filter_candidate_directions(10, 20, "parent_room", None)
        assert valid_dirs == []
        assert len(pruned) == 6


class TestClearanceConstraintBuilderDAGIntegration:
    """Integration tests verifying ClearanceConstraintBuilder behavior with the positional DAG."""

    def test_inject_clearance_cuts_filters_contradicted_directions(self) -> None:
        """inject_clearance_cuts filters contradicted directions and passes allowed_directions to builder."""
        ae = ActiveEdge(
            edge_id="e_x",
            src=1,
            dst=2,
            direction=(1, 0, 0),
            min_length=2,
            associated_rooms=frozenset({1, 2}),
            associated_children=frozenset(),
            allow_transverse_slack=False,
        )
        mock_inv = MagicMock()
        mock_inv.active_edges = [ae]
        mock_inv.child_alignments = ()

        formulation = MagicMock()
        formulation.inventory = mock_inv
        formulation.options = LayoutOptions(max_cuts_per_pass=5)
        formulation.m_big = 100

        builder = ClearanceConstraintBuilder(formulation)
        violations = [ClearanceViolation(category="parent_room", item_a=1, item_b=2)]

        with patch("romutil.layout.milp.clearance.add_disjunctive_box_separation") as mock_sep:
            cuts_injected = builder.inject_clearance_cuts(violations)
            assert cuts_injected == 1
            assert ("parent_room", 1, 2) in builder.separated_pairs
            assert mock_sep.call_count == 1
            # Check allowed_directions prunes DIR_RIGHT
            args, kwargs = mock_sep.call_args
            allowed_dirs = kwargs.get("allowed_directions")
            assert allowed_dirs is not None
            assert DIR_RIGHT not in allowed_dirs[(1, 2)]
            assert DIR_LEFT in allowed_dirs[(1, 2)]

        assert len(builder.unsatisfiable_collisions) == 0

    def test_inject_clearance_cuts_prunes_unsatisfiable_collision(self) -> None:
        """inject_clearance_cuts classifies topologically deadlocked collisions as UNSATISFIABLE_COLLISION."""
        mock_inv = MagicMock()
        mock_inv.active_edges = ()
        mock_inv.child_alignments = ()

        formulation = MagicMock()
        formulation.inventory = mock_inv
        formulation.options = LayoutOptions(max_cuts_per_pass=5)
        formulation.m_big = 100

        builder = ClearanceConstraintBuilder(formulation)
        # Artificially enforce equality on all 3 axes between 1 and 2
        builder.spatial_dag.add_equality(AXIS_X, 1, 2, 0)
        builder.spatial_dag.add_equality(AXIS_Y, 1, 2, 0)
        builder.spatial_dag.add_equality(AXIS_Z, 1, 2, 0)

        viol = ClearanceViolation(category="parent_room", item_a=1, item_b=2)
        with patch("romutil.layout.milp.clearance.add_disjunctive_box_separation") as mock_sep:
            cuts_injected = builder.inject_clearance_cuts([viol])
            assert cuts_injected == 0
            assert mock_sep.call_count == 0

        assert len(builder.unsatisfiable_collisions) == 1
        assert builder.unsatisfiable_collisions[0] == viol
        assert ("parent_room", 1, 2) in builder.separated_pairs

    def test_inject_clearance_cuts_mixed_resolvable_and_unresolvable(self) -> None:
        """Resolvable violations are injected even if an unresolvable collision is present."""
        mock_inv = MagicMock()
        mock_inv.active_edges = ()
        mock_inv.child_alignments = ()

        formulation = MagicMock()
        formulation.inventory = mock_inv
        formulation.options = LayoutOptions(max_cuts_per_pass=5)
        formulation.m_big = 100

        builder = ClearanceConstraintBuilder(formulation)
        # Deadlock pair (1, 2)
        builder.spatial_dag.add_equality(AXIS_X, 1, 2, 0)
        builder.spatial_dag.add_equality(AXIS_Y, 1, 2, 0)
        builder.spatial_dag.add_equality(AXIS_Z, 1, 2, 0)

        # Resolvable pair (3, 4) has no constraints
        viol_deadlock = ClearanceViolation(category="parent_room", item_a=1, item_b=2)
        viol_resolvable = ClearanceViolation(category="parent_room", item_a=3, item_b=4)

        with patch("romutil.layout.milp.clearance.add_disjunctive_box_separation") as mock_sep:
            cuts_injected = builder.inject_clearance_cuts([viol_deadlock, viol_resolvable])
            assert cuts_injected == 1
            assert mock_sep.call_count == 1
            args, kwargs = mock_sep.call_args
            allowed_dirs = kwargs.get("allowed_directions")
            assert (3, 4) in allowed_dirs

        assert len(builder.unsatisfiable_collisions) == 1
        assert builder.unsatisfiable_collisions[0] == viol_deadlock
        assert ("parent_room", 3, 4) in builder.separated_pairs

    def test_add_disjunctive_box_separation_with_allowed_directions_pyomo(self) -> None:
        """add_disjunctive_box_separation fixes inactive directions to 0 on a real Pyomo model."""
        model = pyo.ConcreteModel()
        model.x = pyo.Var([1, 2], bounds=(-100, 100))
        model.y = pyo.Var([1, 2], bounds=(-100, 100))
        model.z = pyo.Var([1, 2], bounds=(-100, 100))

        def get_box(u: int) -> tuple[Any, Any, Any, Any, Any, Any]:
            return (model.x[u], model.x[u], model.y[u], model.y[u], model.z[u], model.z[u])

        pair = (1, 2)
        allowed = {pair: ["l", "u"]}

        add_disjunctive_box_separation(
            model=model,
            pairs=[pair],
            get_box_a=get_box,
            get_box_b=get_box,
            prefix="test_sep",
            m_big=200,
            allowed_directions=allowed,
        )

        # Variables r, a, b, d should be fixed to 0
        assert model.test_sep_br[0].fixed
        assert model.test_sep_br[0].value == 0
        assert model.test_sep_ba[0].fixed
        assert model.test_sep_ba[0].value == 0
        assert model.test_sep_bb[0].fixed
        assert model.test_sep_bb[0].value == 0
        assert model.test_sep_bd[0].fixed
        assert model.test_sep_bd[0].value == 0

        # Variables l and u should NOT be fixed to 0
        assert not model.test_sep_bl[0].fixed
        assert not model.test_sep_bu[0].fixed

        # Only sep_l and sep_u constraints were added
        assert len(model.test_sep_l) == 1
        assert len(model.test_sep_u) == 1
        assert len(model.test_sep_r) == 0
        assert len(model.test_sep_a) == 0
        assert len(model.test_sep_b) == 0
        assert len(model.test_sep_d) == 0
        assert len(model.test_sep_sum) == 1

    def test_ushape_concave_corridor_deadlock_pruned(self) -> None:
        """A piercing corridor with min_length preventing separation from a concave wing is detected as deadlock."""
        import dataclasses
        from romutil.types import Coord3D, SolverStatus
        from romutil.layout.milp.clearance import detect_cluster_collisions
        from romutil.layout.milp.formulation import formulate_cluster_model
        from romutil.layout.milp.inventory import inventory_cluster
        from romutil.layout.milp.solver import SolvedClusterExtraction
        from tests.test_layout_milp_clearance import _make_graph

        child = SolveTreeNode(node_id="c_ushape", node_type="leaf", rooms=frozenset({10, 20}))
        parent = SolveTreeNode(node_id="p_root", node_type="container", rooms=frozenset({1, 2}), children=(child,))
        sol = NodeSolution(
            node_id="c_ushape",
            local_coordinates={
                10: Coord3D(1, 1, 0),
                20: Coord3D(5, 1, 0),
            },
            sub_boxes=(
                BoundingBox3D(0, 1, 0, 2, 0, 0),
                BoundingBox3D(4, 6, 0, 2, 0, 0),
            ),
        )
        graph = _make_graph([1, 2, 10, 20], [])
        inv = inventory_cluster(node=parent, child_solutions={"c_ushape": sol}, graph=graph)
        inv = dataclasses.replace(
            inv,
            active_edges=(
                ActiveEdge(
                    edge_id="ae_piercing",
                    src=("c_ushape", 10),
                    dst=2,
                    direction=(1, 0, 0),
                    min_length=7,
                    associated_rooms=frozenset({10, 2}),
                    associated_children=frozenset({"c_ushape"}),
                ),
            ),
        )
        formulation = formulate_cluster_model(inventory=inv)
        extraction = SolvedClusterExtraction(
            raw_parent_coords={2: (8, 1, 0)},
            raw_child_offsets={"c_ushape": (0, 0, 0)},
            solver_status=SolverStatus.OPTIMAL,
        )
        violations = detect_cluster_collisions(formulation, extraction)
        assert len(violations) == 1

        cuts_injected = formulation.clearance_builder.inject_clearance_cuts(violations)
        assert cuts_injected == 0
        assert len(formulation.clearance_builder.unsatisfiable_collisions) == 1
        assert formulation.clearance_builder.unsatisfiable_collisions[0] == violations[0]


class TestSurfaceBoxesAndZeroShearDAG:
    """Tests for 2D surface box derivation, surface room collection, and zero-shear DAG pruning."""

    def test_derive_child_surface_boxes_and_collect_surface_rooms(self) -> None:
        from romutil.layout.ir import CorridorSegment, LayoutEdge, LayoutGraph
        from romutil.layout.milp.inventory import _collect_surface_rooms, derive_child_surface_boxes
        from romutil.models import Direction, Room, TerrainType

        rooms = {
            1: Room(vnum=1, name="CityPort", description="", terrain=TerrainType.CITY),
            2: Room(vnum=2, name="StackedField", description="", terrain=TerrainType.FIELD),
            3: Room(vnum=3, name="Cellar", description="", terrain=TerrainType.INSIDE),
            4: Room(vnum=4, name="Sky", description="", terrain=TerrainType.AIR),
            5: Room(vnum=5, name="CorrEnd", description="", terrain=TerrainType.FOREST),
            99: Room(vnum=99, name="Virt", description="", terrain=TerrainType.CITY),
        }
        corr_edge = LayoutEdge(
            src=1,
            dst=5,
            direction=int(Direction.east),
            weight=3,
            metadata={
                "is_compacted": True,
                "corridor": CorridorSegment(
                    start_vnum=1,
                    end_vnum=5,
                    direction=int(Direction.east),
                    intermediate_vnums=(20, 21),
                    intermediate_surface=(True, False),
                ),
            },
        )
        # Fallback corridor without intermediate_surface flags: both endpoints surface -> all intermediates included
        corr_fallback = LayoutEdge(
            src=2,
            dst=5,
            direction=int(Direction.north),
            weight=2,
            metadata={
                "is_compacted": True,
                "corridor": CorridorSegment(
                    start_vnum=2,
                    end_vnum=5,
                    direction=int(Direction.north),
                    intermediate_vnums=(30,),
                ),
            },
        )
        graph = LayoutGraph(rooms=rooms, edges=(corr_edge, corr_fallback), virtual_rooms=frozenset({99}))
        surf_rooms = _collect_surface_rooms(graph)
        assert surf_rooms == frozenset({1, 2, 5, 20, 30})
        assert 3 not in surf_rooms and 4 not in surf_rooms and 21 not in surf_rooms and 99 not in surf_rooms

        # Boundary port 1 shares (0, 0) XY with interior surface room 2 at z=1.
        # Excluding ports strictly by ID keeps (0, 0) in child_surface_boxes!
        child = SolveTreeNode(node_id="c_stack", node_type="leaf", rooms=frozenset({1, 2, 3, 4}))
        sol = NodeSolution(
            node_id="c_stack",
            local_coordinates={
                1: Coord3D(0, 0, 0),
                2: Coord3D(0, 0, 1),
                3: Coord3D(5, 5, -1),
                4: Coord3D(6, 6, 2),
            },
        )
        boxes = derive_child_surface_boxes(
            child, sol, surface_rooms=surf_rooms, boundary_ports=frozenset({1})
        )
        assert boxes == (BoundingBox3D(0, 0, 0, 0, 0, 0),)

        # Empty when no surface rooms
        assert derive_child_surface_boxes(child, sol, surface_rooms=frozenset()) == ()
        assert derive_child_surface_boxes(child, sol, surface_rooms=frozenset({999})) == ()

    def test_zero_shear_dag_retains_equalities_on_elastic_edges_and_filters_planar(self) -> None:
        from romutil.layout.milp.spatial_dag import PLANAR_DIRECTIONS

        inv = ClusterInventory(
            node=SolveTreeNode(node_id="root", node_type="container", rooms=frozenset({1, 2})),
            rooms=(1, 2),
            children=(),
            child_solutions={},
            child_sub_boxes={},
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge(
                    edge_id="bridge_z",
                    src=1,
                    dst=2,
                    direction=(0, 0, -1),
                    min_length=1,
                    associated_rooms=frozenset({1, 2}),
                    associated_children=frozenset(),
                    allow_transverse_slack=True,
                ),
            ),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            surface_rooms=frozenset({1, 2}),
        )
        form = ClusterFormulation(inventory=inv)
        # Normal DAG allows transverse X/Y slack so planar directions stay open
        normal_dag = ClusterPositionalDAG.from_formulation(form, ignore_transverse_slack=False)
        normal_dirs, _ = normal_dag.filter_candidate_directions(
            1, 2, "surface_room", inv, candidate_dirs=PLANAR_DIRECTIONS
        )
        assert normal_dirs == list(PLANAR_DIRECTIONS)

        # Zero-shear DAG retains x1==x2 and y1==y2, pruning all 4 planar directions!
        zero_dag = ClusterPositionalDAG.from_formulation(form, ignore_transverse_slack=True)
        zero_dirs, reasons = zero_dag.filter_candidate_directions(
            1, 2, "surface_room", inv, candidate_dirs=PLANAR_DIRECTIONS
        )
        assert zero_dirs == []
        assert set(reasons.keys()) == set(PLANAR_DIRECTIONS)

        # Bounds check for surface categories including legacy 2-point tuple boxes
        inv_box = ClusterInventory(
            node=SolveTreeNode(node_id="root", node_type="container", rooms=frozenset({1})),
            rooms=(1,),
            children=(),
            child_solutions={},
            child_sub_boxes={},
            boundary_ports=frozenset(),
            active_edges=(),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            surface_rooms=frozenset({1}),
            child_surface_boxes={"c1": ((Coord3D(0, 0, 0), Coord3D(2, 1, 0)),)},  # type: ignore[dict-item]
        )
        b = get_entity_spatial_bounds(("c1", 0), "surface_child_child", inv_box, is_item_a=True)
        assert b is not None
        assert b[0].max_const == 2 and b[1].max_const == 1 and b[2].min_const == 0
        assert get_entity_spatial_bounds(("c1", 5), "surface_child_child", inv_box, is_item_a=True) is None

    def test_building_overhang_spatial_bounds_and_planar_and_down_filtering(self) -> None:
        from romutil.layout.milp.spatial_dag import PLANAR_AND_DOWN_DIRECTIONS

        c1_node = SolveTreeNode(node_id="c1", node_type="leaf", rooms=frozenset({10}))
        c2_node = SolveTreeNode(node_id="c2", node_type="leaf", rooms=frozenset({20}))
        inv = ClusterInventory(
            node=SolveTreeNode(
                node_id="root", node_type="container", rooms=frozenset({1, 2, 3}), children=(c1_node, c2_node)
            ),
            rooms=(1, 2, 3),
            children=(c1_node, c2_node),
            child_solutions={},
            child_sub_boxes={},
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge(
                    edge_id="corr_surf",
                    src=2,
                    dst=3,
                    direction=(1, 0, 0),
                    min_length=2,
                    associated_rooms=frozenset({2, 3}),
                    associated_children=frozenset(),
                    is_surface_corridor=True,
                ),
                ActiveEdge(
                    edge_id="locked_z",
                    src=2,
                    dst=1,
                    direction=(0, 0, 1),
                    min_length=1,
                    associated_rooms=frozenset({1, 2}),
                    associated_children=frozenset(),
                    allow_transverse_slack=False,
                ),
            ),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            surface_rooms=frozenset({2, 3, 20}),
            ground_inside_rooms=frozenset({1, 10}),
            child_building_boxes={"c1": (BoundingBox3D(0, 1, 0, 0, 2, 2),)},
            child_surface_3d_boxes={"c2": (BoundingBox3D(0, 0, 0, 1, 0, 0),)},
        )

        # Verify all 6 categories resolve exact asymmetric bounds
        b_cc_a = get_entity_spatial_bounds(("c1", 0), "building_child_surface_child", inv, is_item_a=True)
        b_cc_b = get_entity_spatial_bounds(("c2", 0), "building_child_surface_child", inv, is_item_a=False)
        assert b_cc_a is not None and b_cc_a[2].min_const == 2
        assert b_cc_b is not None and b_cc_b[2].max_const == 0

        b_rc_a = get_entity_spatial_bounds(1, "building_room_surface_child", inv, is_item_a=True)
        b_rc_b = get_entity_spatial_bounds(("c2", 0), "building_room_surface_child", inv, is_item_a=False)
        assert b_rc_a is not None and b_rc_a[0].min_node == 1
        assert b_rc_b is not None and b_rc_b[1].max_const == 1

        b_cr_a = get_entity_spatial_bounds(("c1", 0), "building_child_surface_room", inv, is_item_a=True)
        b_cr_b = get_entity_spatial_bounds(2, "building_child_surface_room", inv, is_item_a=False)
        assert b_cr_a is not None and b_cr_a[0].max_const == 1
        assert b_cr_b is not None and b_cr_b[0].min_node == 2

        b_rr_a = get_entity_spatial_bounds(1, "building_room_surface_room", inv, is_item_a=True)
        b_rr_b = get_entity_spatial_bounds(2, "building_room_surface_room", inv, is_item_a=False)
        assert b_rr_a is not None and b_rr_b is not None

        b_ccorr_a = get_entity_spatial_bounds(("c1", 0), "building_child_surface_corridor", inv, is_item_a=True)
        b_ccorr_b = get_entity_spatial_bounds(0, "building_child_surface_corridor", inv, is_item_a=False)
        assert b_ccorr_a is not None and b_ccorr_b is not None and b_ccorr_b[0].min_const == 1

        b_rcorr_a = get_entity_spatial_bounds(1, "building_room_surface_corridor", inv, is_item_a=True)
        b_rcorr_b = get_entity_spatial_bounds(0, "building_room_surface_corridor", inv, is_item_a=False)
        assert b_rcorr_a is not None and b_rcorr_b is not None

        # Negative / invalid guards
        assert get_entity_spatial_bounds("bad", "building_room_surface_room", inv, is_item_a=True) is None
        assert get_entity_spatial_bounds("bad", "building_room_surface_child", inv, is_item_a=True) is None
        assert get_entity_spatial_bounds("bad", "building_child_surface_room", inv, is_item_a=False) is None
        assert get_entity_spatial_bounds("bad", "building_room_surface_corridor", inv, is_item_a=True) is None
        assert get_entity_spatial_bounds("bad", "building_child_surface_corridor", inv, is_item_a=False) is None
        assert get_entity_spatial_bounds(9, "building_room_surface_corridor", inv, is_item_a=False) is None
        assert get_entity_spatial_bounds(0, "building_room_surface_corridor", None, is_item_a=False) is None
        assert get_entity_spatial_bounds("bad", "building_child_surface_child", inv, is_item_a=True) is None
        assert get_entity_spatial_bounds(("c1", 5), "building_child_surface_child", inv, is_item_a=True) is None

        # Filtering: Z-locked edge 2->1 (z1 >= z2 + 1) prunes 'd' while keeping planar dirs open
        form = ClusterFormulation(inventory=inv)
        zero_dag = ClusterPositionalDAG.from_formulation(form, ignore_transverse_slack=True)
        dirs_locked, reasons = zero_dag.filter_candidate_directions(
            1, 2, "building_room_surface_room", inv, candidate_dirs=PLANAR_AND_DOWN_DIRECTIONS
        )
        assert "d" not in dirs_locked and "d" in reasons
        # Unconstrained child building vs child surface keeps 'd' available
        dirs_free, _ = zero_dag.filter_candidate_directions(
            ("c1", 0), ("c2", 0), "building_child_surface_child", inv, candidate_dirs=PLANAR_AND_DOWN_DIRECTIONS
        )
        assert dirs_free == list(PLANAR_AND_DOWN_DIRECTIONS)

    def test_surface_corridor_crossing_uses_strict_interior_bounds(self) -> None:
        """Verify surface_corridor_crossing resolves strict interior (full=False) bounds."""
        from romutil.layout.milp.clearance import CorridorClearanceBox
        from romutil.layout.milp.spatial_dag import get_entity_spatial_bounds

        inv = ClusterInventory(
            node=SolveTreeNode(node_id="p", node_type="container", rooms=frozenset({1, 2})),
            rooms=(1, 2),
            children=(),
            child_solutions={},
            child_sub_boxes={},
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge(
                    edge_id="surf_ew",
                    src=1,
                    dst=2,
                    direction=(1, 0, 0),
                    min_length=2,
                    associated_rooms=frozenset({1, 2}),
                    associated_children=frozenset(),
                    is_surface_corridor=True,
                ),
            ),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            surface_rooms=frozenset({1, 2}),
        )

        # Strict interior offsets X by +1 / -1, unlike full=True corridor_crossing (0 / 0)
        b_int = get_entity_spatial_bounds(0, "surface_corridor_crossing", inv, is_item_a=True)
        b_box = get_entity_spatial_bounds(
            CorridorClearanceBox(edge_index=0, edge_id="surf_ew"),
            "surface_corridor_crossing",
            inv,
            is_item_a=False,
        )
        b_full = get_entity_spatial_bounds(0, "corridor_crossing", inv, is_item_a=True)
        assert b_int is not None and b_int == b_box
        assert b_int[0].min_const == 1 and b_int[0].max_const == -1
        assert b_full is not None and b_full[0].min_const == 0 and b_full[0].max_const == 0

        # Invalid/missing guards
        assert get_entity_spatial_bounds(0, "surface_corridor_crossing", None) is None
        assert get_entity_spatial_bounds(-1, "surface_corridor_crossing", inv) is None
        assert get_entity_spatial_bounds(5, "surface_corridor_crossing", inv) is None
        assert get_entity_spatial_bounds("bad", "surface_corridor_crossing", inv) is None
