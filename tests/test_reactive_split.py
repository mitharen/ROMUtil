"""Unit and integration tests for reactive directional cut-set splitting."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from romutil.layout import LayoutGraph
from romutil.layout.assembly import HierarchicalLayoutAssembler
from romutil.layout.hierarchy.pipeline import PipelineTreeBuilder
from romutil.layout.ir import (
    ArticulationPointCut,
    BoundingBox3D,
    BridgeCut,
    CutType,
    LayoutEdge,
    NodeSolution,
    SimplifiedGraph,
    SolveTree,
    SolveTreeNode,
    SplitPairCut,
    TreeNodeType,
)
from romutil.layout.milp.clearance import ClearanceConstraintBuilder, ClearanceViolation
from romutil.layout.milp.cluster import (
    UnresolvableCollisionError,
    _extract_colliding_entities,
    _raise_collision_error,
    solve_cluster_with_cutting_planes,
)
from romutil.layout.milp.formulation import formulate_cluster_model
from romutil.layout.milp.inventory import (
    ActiveEdge,
    ChildChildAlignment,
    ClusterInventory,
    GatewayCutHandler,
    InterChildBridgeHandler,
    get_child_contract_interface_rooms,
    inventory_cluster,
)
from romutil.layout.milp.reactive_split import (
    _as_coord3d,
    _child_covered_exit_axes,
    _safe_displacement,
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
from romutil.layout.milp.solver import LayoutInfeasibleError
from romutil.layout.milp.tree import HierarchicalTreeSolver
from romutil.layout.simplification.warps import direction_to_displacement
from romutil.models import Direction
from romutil.types import Coord3D, LayoutOptions, LayoutSolverError, Room, SolverStatus
from tests.regressions.invariants import assert_zero_coordinate_collisions


def _room(vnum: int) -> Room:
    return Room(vnum=vnum, name=f"Room {vnum}", description="Test room.")


def _edge(src: int, dst: int, direction: Direction, weight: int = 1, cut: bool = False) -> LayoutEdge:
    return LayoutEdge(
        src=src,
        dst=dst,
        direction=direction,
        weight=weight,
        cut=cut,
        metadata={},
    )


def _bidir_edges(pairs: list[tuple[int, int, Direction, int]]) -> tuple[LayoutEdge, ...]:
    edges: list[LayoutEdge] = []
    for u, v, d, w in pairs:
        edges.append(_edge(u, v, d, weight=w))
        edges.append(_edge(v, u, d.invert(), weight=w))
    return tuple(edges)


def _node_sol(
    node_id: str,
    local_coords: dict[int, Coord3D],
    port_coords: dict[int, Coord3D] | None = None,
    all_coords: dict[int, Coord3D] | None = None,
    sub_boxes: tuple[BoundingBox3D, ...] = (),
) -> NodeSolution:
    all_map = dict(local_coords)
    if all_coords:
        all_map.update(all_coords)
    ports = dict(port_coords or {})
    return NodeSolution(
        node_id=node_id,
        local_coordinates=local_coords,
        sub_boxes=sub_boxes,
        metadata={
            "all_room_coordinates": all_map,
            "port_coordinates": ports,
            "child_offsets": {},
            "child_sub_boxes": {},
            "status": SolverStatus.OPTIMAL,
        },
        port_coordinates=ports,
    )


def _split_pair_meta(p0: int, p1: int, extra: dict | None = None) -> dict:
    meta = {
        "cut_type": CutType.SPLIT_PAIR,
        "poles": (p0, p1),
        "cut_contract": SplitPairCut(poles=(p0, p1)),
    }
    if extra:
        meta.update(extra)
    return meta


def _bridge_meta(u: int, v: int, direction: Direction, weight: int = 1) -> dict:
    return {
        "cut_type": CutType.BRIDGE,
        "anchor_vnum": u,
        "bridge_edge": (u, v),
        "direction": int(direction),
        "weight": weight,
        "cut_contract": BridgeCut(
            bridge_edge=(u, v),
            direction=int(direction),
            weight=weight,
            anchor_vnum=u,
        ),
    }


def _ap_meta(anchor: int, extra: dict | None = None) -> dict:
    meta = {
        "cut_type": CutType.ARTICULATION_POINT,
        "anchor_vnum": anchor,
        "cut_contract": ArticulationPointCut(anchor_vnum=anchor),
    }
    if extra:
        meta.update(extra)
    return meta


class TestSplittableAndInterfaces:
    """Tests for splittable child classification and interface room discovery."""

    def test_is_splittable_child_classification(self) -> None:
        graph = LayoutGraph(
            rooms={v: _room(v) for v in (1, 2, 10, 11, 12, 20)},
            edges=_bidir_edges(
                [
                    (1, 10, Direction.east, 1),
                    (10, 11, Direction.east, 1),
                    (11, 2, Direction.east, 1),
                    (1, 20, Direction.north, 1),
                    (2, 12, Direction.south, 1),
                ]
            ),
        )
        split_child = SolveTreeNode(
            node_id="c_split",
            node_type=TreeNodeType.SERIES_LOOP,
            rooms=frozenset({10, 11}),
            children=(),
            metadata=_split_pair_meta(1, 2),
        )
        single_room_split = SolveTreeNode(
            node_id="c_single",
            node_type=TreeNodeType.SERIES_LOOP,
            rooms=frozenset({12}),
            children=(),
            metadata=_split_pair_meta(1, 2),
        )
        one_cut_child = SolveTreeNode(
            node_id="c_bridge",
            node_type=TreeNodeType.BLOCK,
            rooms=frozenset({20, 21}),
            children=(),
            metadata=_bridge_meta(1, 20, Direction.north),
        )
        nested_shell = SolveTreeNode(
            node_id="c_shell",
            node_type=TreeNodeType.SPLIT_PAIR_CONTAINER,
            rooms=frozenset(),
            children=(split_child,),
            metadata=_split_pair_meta(1, 2),
        )
        reactive_piece = SolveTreeNode(
            node_id="c_piece",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({10, 11}),
            children=(),
            metadata={
                **_ap_meta(1),
                "reactive_split_origin": "c_split",
                "boundary_ports": (1, 2),
            },
        )

        sols = {
            "c_split": _node_sol("c_split", {10: Coord3D(0, 0, 0), 11: Coord3D(1, 0, 0)}, {1: Coord3D(-1, 0, 0), 2: Coord3D(2, 0, 0)}),
            "c_single": _node_sol("c_single", {12: Coord3D(0, 0, 0)}, {1: Coord3D(-1, 0, 0), 2: Coord3D(1, 0, 0)}),
            "c_bridge": _node_sol("c_bridge", {20: Coord3D(0, 0, 0), 21: Coord3D(0, 1, 0)}, {1: Coord3D(0, -1, 0)}),
            "c_shell": _node_sol("c_shell", {}, {1: Coord3D(-1, 0, 0), 2: Coord3D(2, 0, 0)}, {10: Coord3D(0, 0, 0), 11: Coord3D(1, 0, 0)}),
            "c_piece": _node_sol("c_piece", {10: Coord3D(0, 0, 0), 11: Coord3D(1, 0, 0)}, {1: Coord3D(-1, 0, 0), 2: Coord3D(2, 0, 0)}),
        }

        parent = SolveTreeNode(
            node_id="parent",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2}),
            children=(split_child, single_room_split, one_cut_child, nested_shell, reactive_piece),
            metadata={},
        )
        inv = ClusterInventory(
            node=parent,
            rooms=(1, 2),
            children=tuple(parent.children),
            child_solutions=sols,
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge("e1", 1, ("c_split", 10), (1, 0, 0), 1, frozenset({1}), frozenset({"c_split"})),
                ActiveEdge("e2", ("c_split", 11), 2, (1, 0, 0), 1, frozenset({2}), frozenset({"c_split"})),
                ActiveEdge("e3", 1, ("c_shell", 10), (1, 0, 0), 1, frozenset({1}), frozenset({"c_shell"})),
                ActiveEdge("e4", ("c_shell", 11), 2, (1, 0, 0), 1, frozenset({2}), frozenset({"c_shell"})),
                ActiveEdge("e5", 1, ("c_piece", 10), (1, 0, 0), 1, frozenset({1}), frozenset({"c_piece"})),
                ActiveEdge("e6", ("c_piece", 11), 2, (1, 0, 0), 1, frozenset({2}), frozenset({"c_piece"})),
                ActiveEdge("e7", 1, ("c_single", 12), (0, -1, 0), 1, frozenset({1}), frozenset({"c_single"})),
                ActiveEdge("e8", ("c_single", 12), 2, (0, 1, 0), 1, frozenset({2}), frozenset({"c_single"})),
                ActiveEdge("e9", 1, ("c_bridge", 20), (0, 1, 0), 1, frozenset({1}), frozenset({"c_bridge"})),
            ),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            graph=graph,
        )
        assert is_splittable_child(split_child, inv, sols) is True
        assert is_splittable_child(single_room_split, inv, sols) is False
        assert is_splittable_child(one_cut_child, inv, sols) is False
        assert is_splittable_child(nested_shell, inv, sols) is True
        assert is_splittable_child(reactive_piece, inv, sols) is True
        iface, coords = get_child_interface_rooms(split_child, inv, sols)
        assert set(iface) == {10, 11}
        assert set(coords) == {10, 11}

    def test_owning_poles_two_cut_shell_unpack_and_severed_propagation(self) -> None:
        """Proactively split owning_poles sub-children unpack as 2-cut shells and propagate severed edges."""
        from romutil.layout.milp.reactive_split import (
            _build_piece_node,
            _is_two_cut_shell,
            _unpack_child_shells,
        )

        rooms = {v: _room(v) for v in (1, 2, 10, 11, 12, 20, 21)}
        graph = LayoutGraph(
            rooms=rooms,
            edges=_bidir_edges(
                [
                    (1, 10, Direction.east, 1),
                    (10, 11, Direction.east, 1),
                    (11, 2, Direction.east, 1),
                    (1, 12, Direction.north, 1),
                    (12, 2, Direction.south, 1),
                    (10, 20, Direction.south, 1),
                    (20, 21, Direction.south, 1),
                ]
            ),
        )
        # Sub-child has BridgeCut contract but carries 2-tuple owning_poles -> treated as 2-cut shell
        owning_sub = SolveTreeNode(
            node_id="spqr_5_a",
            node_type=TreeNodeType.BLOCK,
            rooms=frozenset({10, 11}),
            children=(),
            metadata={
                **_bridge_meta(1, 10, Direction.east),
                "owning_poles": (1, 2),
                "severed_bridge_edges": ((10, 12),),
            },
        )
        plain_one_cut = SolveTreeNode(
            node_id="plain_bridge",
            node_type=TreeNodeType.BLOCK,
            rooms=frozenset({20, 21}),
            children=(),
            metadata=_bridge_meta(10, 20, Direction.south),
        )
        parent_shell = SolveTreeNode(
            node_id="outer_shell",
            node_type=TreeNodeType.SPLIT_PAIR_CONTAINER,
            rooms=frozenset({12}),
            children=(owning_sub, plain_one_cut),
            metadata=_split_pair_meta(1, 2),
        )

        assert _is_two_cut_shell(owning_sub) is True
        assert _is_two_cut_shell(plain_one_cut) is False

        core_rooms, kept_subs, unpacked = _unpack_child_shells(
            parent_shell, s_rooms={10}, t_rooms={11}, graph=graph
        )
        assert {10, 11, 12}.issubset(core_rooms)
        assert [u.node_id for u in unpacked] == ["spqr_5_a"]
        assert [k.node_id for k in kept_subs] == ["plain_bridge"]

        piece = _build_piece_node(
            node_id="piece_s",
            orig_child=parent_shell,
            rooms=frozenset({10, 12}),
            sub_children=kept_subs,
            parent_attach_rooms={1, 2},
            sibling_rooms={11},
            severed_edges={(10, 11)},
            graph=graph,
            orig_root_id="outer_shell",
            extra_source_nodes=unpacked,
        )
        assert set(piece.metadata["severed_bridge_edges"]) == {(10, 11), (10, 12)}



class TestDirectionalSplitter:
    """Tests for Pass 1 1-edge cut, sc_group atomicity, and Pass 2 Edmonds-Karp directed min-cut."""

    def test_invalid_inputs_return_none(self) -> None:
        graph = LayoutGraph(rooms={1: _room(1), 2: _room(2)}, edges=())
        child = SolveTreeNode("c", TreeNodeType.SERIES_LOOP, frozenset({1, 2}), (), _split_pair_meta(10, 20))
        assert split_child_along_direction(child, {1}, {2}, (1, 1, 0), {10, 20}, graph, "r0") is None
        assert split_child_along_direction(child, set(), {2}, (1, 0, 0), {10, 20}, graph, "r0") is None
        assert split_child_along_direction(child, {1}, {1, 2}, (1, 0, 0), {10, 20}, graph, "r0") is None

        single = SolveTreeNode("s", TreeNodeType.SERIES_LOOP, frozenset({1}), (), _split_pair_meta(10, 20))
        assert split_child_along_direction(single, {1}, {2}, (1, 0, 0), {10, 20}, graph, "r0") is None

    def test_pass1_balanced_bridge_cut_respects_atomic_sc_groups(self) -> None:
        rooms = {v: _room(v) for v in (1, 2, 10, 11, 12, 13, 30, 31)}
        graph = LayoutGraph(
            rooms=rooms,
            edges=_bidir_edges(
                [
                    (1, 10, Direction.east, 1),
                    (10, 11, Direction.east, 1),
                    (11, 12, Direction.east, 1),
                    (12, 13, Direction.east, 1),
                    (13, 2, Direction.east, 1),
                    (11, 30, Direction.south, 1),
                    (30, 31, Direction.east, 1),
                    (31, 12, Direction.north, 1),
                ]
            ),
        )
        sc = SolveTreeNode(
            node_id="sc_wing",
            node_type=TreeNodeType.BLOCK,
            rooms=frozenset({30, 31}),
            children=(),
            metadata=_ap_meta(11),
        )
        child = SolveTreeNode(
            node_id="c_chain",
            node_type=TreeNodeType.SERIES_LOOP,
            rooms=frozenset({10, 11, 12, 13}),
            children=(sc,),
            metadata=_split_pair_meta(1, 2),
        )
        res = split_child_along_direction(child, {10}, {13}, (1, 0, 0), {1, 2}, graph, "rs0")
        assert res is not None
        (piece_s, piece_t), unpacked = res
        assert unpacked == []
        assert 10 in piece_s.rooms and 13 in piece_t.rooms
        s_subs = {c.node_id for c in piece_s.children}
        t_subs = {c.node_id for c in piece_t.children}
        assert len(s_subs ^ t_subs) == 1 and "sc_wing" in (s_subs | t_subs)
        assert piece_s.metadata.get("severed_bridge_edges") == piece_t.metadata.get("severed_bridge_edges")

    def test_pass2_parallel_p_node_directed_min_cut_unpacks_nested_shells(self) -> None:
        rooms = {v: _room(v) for v in (1, 2, 10, 11, 20, 21, 22, 30)}
        graph = LayoutGraph(
            rooms=rooms,
            edges=_bidir_edges(
                [
                    (1, 10, Direction.east, 1),
                    (10, 11, Direction.east, 1),
                    (11, 2, Direction.east, 1),
                    (1, 20, Direction.north, 1),
                    (20, 21, Direction.east, 1),
                    (21, 22, Direction.east, 1),
                    (22, 2, Direction.south, 1),
                    (21, 30, Direction.north, 1),
                ]
            ),
        )
        sub_leaf = SolveTreeNode("leaf", TreeNodeType.BLOCK, frozenset({30}), (), _bridge_meta(21, 30, Direction.north))
        branch_a = SolveTreeNode("branch_a", TreeNodeType.SERIES_LOOP, frozenset({10, 11}), (), _split_pair_meta(1, 2))
        branch_b = SolveTreeNode("branch_b", TreeNodeType.SERIES_LOOP, frozenset({20, 21, 22}), (sub_leaf,), _split_pair_meta(1, 2))
        p_node = SolveTreeNode(
            node_id="p_cont",
            node_type=TreeNodeType.SPLIT_PAIR_CONTAINER,
            rooms=frozenset(),
            children=(branch_a, branch_b),
            metadata=_split_pair_meta(1, 2),
        )
        res = split_child_along_direction(p_node, {10, 20}, {11, 22}, (1, 0, 0), {1, 2}, graph, "rs0")
        assert res is not None
        (piece_s, piece_t), unpacked = res
        assert {u.node_id for u in unpacked} == {"branch_a", "branch_b"}
        assert {10, 20}.issubset(piece_s.rooms)
        assert {11, 22}.issubset(piece_t.rooms)
        severed = set(piece_s.metadata["severed_bridge_edges"])
        assert (10, 11) in severed
        assert any(e in severed for e in ((20, 21), (21, 22)))


class TestDiagnosticsAndHybridTriggers:
    """Tests for collision/shear diagnostics, inventory port hooks, and hybrid tree triggers."""

    def test_3d_diagnostic_detects_vertical_split_axis(self) -> None:
        graph = LayoutGraph(
            rooms={v: _room(v) for v in (1, 2, 3, 10, 11, 12)},
            edges=_bidir_edges(
                [
                    (1, 3, Direction.north, 3),
                    (3, 2, Direction.east, 3),
                    (1, 10, Direction.east, 1),
                    (10, 12, Direction.east, 1),
                    (12, 11, Direction.north, 1),
                    (11, 2, Direction.east, 1),
                ]
            ),
        )
        child = SolveTreeNode(
            node_id="c_rigid",
            node_type=TreeNodeType.SERIES_LOOP,
            rooms=frozenset({10, 12, 11}),
            children=(),
            metadata=_split_pair_meta(1, 2),
        )
        c_sol = _node_sol(
            "c_rigid",
            {10: Coord3D(0, 0, 0), 12: Coord3D(1, 0, 0), 11: Coord3D(1, 1, 0)},
            {1: Coord3D(-1, 0, 0), 2: Coord3D(2, 1, 0)},
        )
        parent = SolveTreeNode(
            node_id="p_root",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2, 3}),
            children=(child,),
            metadata={},
        )
        inv = inventory_cluster(node=parent, child_solutions={"c_rigid": c_sol}, graph=graph, options=LayoutOptions())
        requests = solve_3d_deformation_diagnostic(inv, [child])
        assert len(requests) == 1
        cid, s_r, t_r, u_dir = requests[0]
        assert cid == "c_rigid"
        assert s_r == {10} and t_r == {11}
        assert u_dir == (0, 1, 0)

    def test_3d_diagnostic_allows_vertical_slack_for_non_splittable_bridges(self) -> None:
        # 1-cut vertical bridge (11 -> 20 UP) with dx=3 would make a strict LP infeasible
        # unless vertical transverse slack is allowed so the LP stays feasible for splittable c_sp.
        graph = LayoutGraph(
            rooms={v: _room(v) for v in (1, 2, 10, 11, 20, 30, 31)},
            edges=_bidir_edges(
                [
                    (1, 10, Direction.west, 3),
                    (10, 11, Direction.north, 3),
                    (11, 20, Direction.up, 1),
                    (20, 2, Direction.down, 1),
                    (1, 30, Direction.east, 1),
                    (30, 31, Direction.north, 1),
                    (31, 2, Direction.east, 1),
                ]
            ),
        )
        b_west = SolveTreeNode("b_west", TreeNodeType.BLOCK, frozenset({10, 11}), (), _bridge_meta(1, 10, Direction.west, 3))
        b_up = SolveTreeNode("b_up", TreeNodeType.BLOCK, frozenset({20}), (), _bridge_meta(2, 20, Direction.up, 1))
        c_sp = SolveTreeNode("c_sp", TreeNodeType.SERIES_LOOP, frozenset({30, 31}), (), _split_pair_meta(1, 2))
        sols = {
            "b_west": _node_sol("b_west", {10: Coord3D(0, 0, 0), 11: Coord3D(0, 3, 0)}, {1: Coord3D(3, 0, 0)}),
            "b_up": _node_sol("b_up", {20: Coord3D(0, 0, 0)}, {2: Coord3D(0, 0, -1)}),
            "c_sp": _node_sol("c_sp", {30: Coord3D(0, 0, 0), 31: Coord3D(0, 1, 0)}, {1: Coord3D(-1, 0, 0), 2: Coord3D(1, 1, 0)}),
        }
        parent = SolveTreeNode("p", TreeNodeType.RIGID_CLUSTER, frozenset({1, 2}), (b_west, b_up, c_sp), {})
        inv = inventory_cluster(node=parent, child_solutions=sols, graph=graph, options=LayoutOptions())
        reqs = solve_3d_deformation_diagnostic(inv, [c_sp], graph=graph)
        assert reqs and reqs[0][0] == "c_sp" and reqs[0][3] == (0, 1, 0)

    def test_collision_diagnosis_ranks_pole_unclamping_and_cycle_weights(self) -> None:
        graph = LayoutGraph(
            rooms={v: _room(v) for v in (1, 2, 10, 11, 12, 13)},
            edges=_bidir_edges(
                [
                    (10, 1, Direction.east, 1),
                    (1, 11, Direction.east, 1),
                    (11, 12, Direction.east, 1),
                    (12, 2, Direction.east, 1),
                    (2, 13, Direction.north, 1),
                ]
            ),
        )
        big = SolveTreeNode("big", TreeNodeType.SERIES_LOOP, frozenset({10, 11, 12, 13}), (), _split_pair_meta(1, 2))
        parent = SolveTreeNode("p", TreeNodeType.RIGID_CLUSTER, frozenset({1, 2}), (big,), {})
        big_sol = _node_sol(
            "big",
            {10: Coord3D(0, 0, 0), 11: Coord3D(2, 0, 0), 12: Coord3D(3, 0, 0), 13: Coord3D(5, 1, 0)},
            {1: Coord3D(1, 0, 0), 2: Coord3D(5, 0, 0)},
        )
        inv = ClusterInventory(
            node=parent,
            rooms=(1, 2),
            children=(big,),
            child_solutions={"big": big_sol},
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge("ae1", ("big", 10), 1, (1, 0, 0), 1, frozenset({1}), frozenset({"big"})),
                ActiveEdge("ae2", 1, ("big", 11), (1, 0, 0), 1, frozenset({1}), frozenset({"big"})),
                ActiveEdge("ae3", ("big", 12), 2, (1, 0, 0), 1, frozenset({2}), frozenset({"big"})),
                ActiveEdge("ae4", ("big", 13), 2, (0, -1, 0), 1, frozenset({2}), frozenset({"big"})),
            ),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            graph=graph,
        )
        exc = UnresolvableCollisionError(
            "blocked",
            node_id="p",
            collisions=(ClearanceViolation("child_child", ("big", 0), ("other", 0), "overlap", 1),),
            colliding_entities=(),
            pruned_reasons=(
                {"u": "Contradicted along axis 'z': requires a - b >= 1 (cycle weight 5 > 0)."},
                {"a": "Contradicted along axis 'y': requires a - b >= 1 (cycle weight 2 > 0)."},
            ),
            inventory=inv,
        )
        cands = diagnose_unresolvable_collision(exc, (big,), inv, {"big": big_sol}, graph)
        assert cands
        x_cands = [c for c in cands if c[3] in ((1, 0, 0), (-1, 0, 0))]
        assert x_cands[0][1] == {10} and x_cands[0][2] == {11, 12, 13}

    def test_shear_detection_edge_length_and_split_sibling_checks(self) -> None:
        graph = LayoutGraph(
            rooms={v: _room(v) for v in (1, 2, 10, 11)},
            edges=_bidir_edges([(1, 10, Direction.east, 1), (10, 11, Direction.north, 1), (11, 2, Direction.east, 1)]),
        )
        child = SolveTreeNode("c", TreeNodeType.SERIES_LOOP, frozenset({10, 11}), (), _split_pair_meta(1, 2))
        c_sol = _node_sol("c", {10: Coord3D(0, 0, 0), 11: Coord3D(0, 1, 0)}, {1: Coord3D(-1, 0, 0), 2: Coord3D(1, 1, 0)})
        parent = SolveTreeNode("p", TreeNodeType.RIGID_CLUSTER, frozenset({1, 2}), (child,), {})
        inv = ClusterInventory(
            node=parent,
            rooms=(1, 2),
            children=(child,),
            child_solutions={"c": c_sol},
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge("sp_1_2", 1, 2, (1, 0, 0), 1, frozenset({1, 2}), frozenset({"c"})),
                ActiveEdge("e_shear", 1, ("c", 10), (1, 0, 0), 1, frozenset({1}), frozenset({"c"}), allow_transverse_slack=True),
                ActiveEdge("e_ok", ("c", 11), 2, (1, 0, 0), 1, frozenset({2}), frozenset({"c"})),
            ),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            graph=graph,
        )
        p_sol = NodeSolution(
            node_id="p",
            local_coordinates={1: Coord3D(0, 0, 0), 2: Coord3D(3, 2, 0)},
            metadata={"child_offsets": {"c": Coord3D(2, 1, 0)}, "all_room_coordinates": {}, "port_coordinates": {}},
            port_coordinates={},
        )
        sheared = detect_planar_transverse_shear(p_sol, inv, (child,), {"c": c_sol})
        assert len(sheared) == 1
        assert sheared[0][0].edge_id == "e_shear"
        assert sheared[0][1:] == (1, 1)
        assert compute_total_edge_length(p_sol, inv, {"c": c_sol}) == 4
        diag = diagnose_transverse_shear(p_sol, inv, (child,), {"c": c_sol})
        assert any(req[0] == "c" for req in diag)

        # Verify split-sibling edge detection even when one sibling has 1 room
        s_one = SolveTreeNode("c__s", TreeNodeType.RIGID_CLUSTER, frozenset({10}), (), {"reactive_split_origin": "c"})
        s_two = SolveTreeNode("c__t", TreeNodeType.RIGID_CLUSTER, frozenset({11, 12}), (), {"reactive_split_origin": "c", "boundary_ports": (1, 2)})
        sol_one = _node_sol("c__s", {10: Coord3D(0, 0, 0)})
        sol_two = _node_sol("c__t", {11: Coord3D(0, 0, 0), 12: Coord3D(1, 0, 0)})
        inv_sib = ClusterInventory(
            node=parent,
            rooms=(1, 2),
            children=(s_one, s_two),
            child_solutions={"c__s": sol_one, "c__t": sol_two},
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge("ccb_1", ("c__s", 10), ("c__t", 11), (1, 0, 0), 1, frozenset(), frozenset({"c__s", "c__t"}), allow_transverse_slack=True),
                ActiveEdge("e_p1", 1, ("c__t", 11), (1, 0, 0), 1, frozenset({1}), frozenset({"c__t"})),
                ActiveEdge("e_p2", ("c__t", 12), 2, (1, 0, 0), 1, frozenset({2}), frozenset({"c__t"})),
            ),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            graph=graph,
        )
        p_sib = NodeSolution(
            node_id="p",
            local_coordinates={1: Coord3D(0, 0, 0), 2: Coord3D(3, 2, 1)},
            metadata={"child_offsets": {"c__s": Coord3D(0, 0, 0), "c__t": Coord3D(1, 2, 1)}, "all_room_coordinates": {}, "port_coordinates": {}},
            port_coordinates={},
        )
        sib_shear = detect_planar_transverse_shear(p_sib, inv_sib, (s_one, s_two), {"c__s": sol_one, "c__t": sol_two})
        assert {(ae.edge_id, ax, v) for ae, ax, v in sib_shear if ae.edge_id == "ccb_1"} == {
            ("ccb_1", 1, 2),
            ("ccb_1", 2, 1),
        }

    def test_empty_split_pair_container_gateway_preservation_and_severed_edges(self) -> None:
        graph = LayoutGraph(
            rooms={v: _room(v) for v in (1, 2, 10, 11)},
            edges=_bidir_edges([(1, 10, Direction.east, 1), (10, 11, Direction.east, 1), (11, 2, Direction.east, 1)]),
        )
        piece_s = SolveTreeNode(
            "c__rs0_S",
            TreeNodeType.RIGID_CLUSTER,
            frozenset({10}),
            (),
            {**_bridge_meta(1, 10, Direction.east), "severed_bridge_edges": ((10, 11),), "reactive_split_origin": "c"},
        )
        piece_t = SolveTreeNode(
            "c__rs0_T",
            TreeNodeType.RIGID_CLUSTER,
            frozenset({11}),
            (),
            {**_bridge_meta(2, 11, Direction.west), "severed_bridge_edges": ((10, 11),), "reactive_split_origin": "c"},
        )
        container = SolveTreeNode(
            node_id="cont",
            node_type=TreeNodeType.SPLIT_PAIR_CONTAINER,
            rooms=frozenset(),
            children=(piece_s, piece_t),
            metadata=_split_pair_meta(1, 2),
        )
        sols = {
            "c__rs0_S": _node_sol("c__rs0_S", {10: Coord3D(0, 0, 0)}, {1: Coord3D(-1, 0, 0)}),
            "c__rs0_T": _node_sol("c__rs0_T", {11: Coord3D(0, 0, 0)}, {2: Coord3D(1, 0, 0)}),
        }
        inv = inventory_cluster(node=container, child_solutions=sols, graph=graph, options=LayoutOptions())
        e_ids = {ae.edge_id for ae in inv.active_edges}
        assert "gw_c__rs0_S_1_10" in e_ids
        assert "gw_c__rs0_T_2_11" in e_ids
        assert "ccb_c__rs0_S_c__rs0_T_10_11" in e_ids

        # Also exercise boundary_ports on contract & metadata + severed gateway edges in both directions
        port_contract = SimpleNamespace(poles=(1,), boundary_ports=(99,))
        port_node = SimpleNamespace(
            node_id="pn",
            cut_contract=port_contract,
            metadata={"boundary_ports": (98,)},
        )
        assert {98, 99}.issubset(get_child_contract_interface_rooms(port_node))  # type: ignore[arg-type]

        parent_sev = SolveTreeNode(
            "p_sev",
            TreeNodeType.RIGID_CLUSTER,
            frozenset({1, 2}),
            (
                SolveTreeNode("ps", TreeNodeType.RIGID_CLUSTER, frozenset({10}), (), {"severed_bridge_edges": ((1, 10), (11, 2))}),
                SolveTreeNode("pt", TreeNodeType.RIGID_CLUSTER, frozenset({11}), (), {"severed_bridge_edges": ((1, 10), (11, 2))}),
            ),
            {},
        )
        gw = GatewayCutHandler(
            node=parent_sev,
            child_solutions={"ps": _node_sol("ps", {10: Coord3D(0, 0, 0)}), "pt": _node_sol("pt", {11: Coord3D(0, 0, 0)})},
            graph=graph,
            all_local_rooms=frozenset({1, 2}),
        )
        sev_edges, sev_anchors, sev_aligned = gw._process_severed_gateway_edges()
        assert len(sev_edges) == 2
        assert sev_anchors["ps"] == {1} and sev_anchors["pt"] == {2}
        assert sev_aligned == {"ps", "pt"}

    def test_end_to_end_reactive_split_and_resynthesis_across_nested_p_node(self) -> None:
        graph = LayoutGraph(
            rooms={v: _room(v) for v in (1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 20, 21, 22)},
            edges=_bidir_edges(
                [
                    (1, 3, Direction.west, 1),
                    (3, 4, Direction.north, 4),
                    (4, 8, Direction.east, 5),
                    (8, 2, Direction.south, 2),
                    (1, 5, Direction.south, 1),
                    (5, 6, Direction.east, 5),
                    (6, 7, Direction.north, 3),
                    (7, 2, Direction.west, 1),
                    (1, 10, Direction.north, 1),
                    (10, 11, Direction.east, 1),
                    (11, 2, Direction.east, 1),
                    (1, 20, Direction.east, 1),
                    (20, 21, Direction.east, 1),
                    (21, 22, Direction.north, 1),
                    (22, 2, Direction.north, 1),
                ]
            ),
        )
        branch_a = SolveTreeNode("br_a", TreeNodeType.SERIES_LOOP, frozenset({10, 11}), (), _split_pair_meta(1, 2))
        branch_b = SolveTreeNode("br_b", TreeNodeType.SERIES_LOOP, frozenset({20, 21, 22}), (), _split_pair_meta(1, 2))
        nested_p = SolveTreeNode(
            node_id="nested_p",
            node_type=TreeNodeType.SPLIT_PAIR_CONTAINER,
            rooms=frozenset(),
            children=(branch_a, branch_b),
            metadata=_split_pair_meta(1, 2),
        )
        root = SolveTreeNode(
            node_id="root",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2, 3, 4, 5, 6, 7, 8}),
            children=(nested_p,),
            metadata={},
        )
        tree = SolveTree(root=root, components=(root,), graph=graph)
        opts = LayoutOptions(timeout_seconds=15)
        tree_sol = HierarchicalTreeSolver().solve_tree(tree, opts)
        assert set(tree_sol.node_solutions) == {"root", "nested_p", "br_a", "br_b"}
        simplified = SimplifiedGraph(graph=graph, corridors=(), severed_chords=())
        assembled = HierarchicalLayoutAssembler().assemble(tree, tree_sol, simplified, opts)
        assert set(assembled.coordinates) == set(graph.rooms)
        assert len(set(assembled.coordinates.values())) == len(graph.rooms)

    def test_multi_round_split_produces_interior_middle_piece(self) -> None:
        graph = LayoutGraph(
            rooms={v: _room(v) for v in (1, 2, 10, 11, 12, 13, 14, 15)},
            edges=_bidir_edges(
                [
                    (1, 10, Direction.east, 1),
                    (10, 11, Direction.east, 1),
                    (11, 12, Direction.east, 1),
                    (12, 13, Direction.east, 1),
                    (13, 14, Direction.east, 1),
                    (14, 15, Direction.east, 1),
                    (15, 2, Direction.east, 1),
                ]
            ),
        )
        child = SolveTreeNode(
            "chain", TreeNodeType.SERIES_LOOP, frozenset({10, 11, 12, 13, 14, 15}), (), _split_pair_meta(1, 2)
        )
        r1 = split_child_along_direction(child, {10}, {15}, (1, 0, 0), {1, 2}, graph, "r0")
        assert r1 is not None
        (piece_s, _piece_t), _ = r1
        assert set(piece_s.rooms) == {10, 11, 12}
        r2 = split_child_along_direction(piece_s, {10}, {12}, (1, 0, 0), {1, 2}, graph, "r1")
        assert r2 is not None
        (left_p, mid_p), _ = r2
        assert isinstance(mid_p.cut_contract, BridgeCut)
        assert mid_p.cut_contract.anchor_vnum in left_p.rooms or mid_p.cut_contract.anchor_vnum == 13
        assert len(mid_p.metadata.get("severed_bridge_edges", ())) >= 2

    def test_empty_container_secondary_alignment_relaxed_in_diagnostic(self) -> None:
        graph = LayoutGraph(
            rooms={v: _room(v) for v in (1, 2, 10, 11, 20, 21)},
            edges=_bidir_edges(
                [
                    (1, 10, Direction.east, 1),
                    (10, 11, Direction.north, 1),
                    (11, 2, Direction.east, 1),
                    (1, 20, Direction.north, 1),
                    (20, 21, Direction.east, 2),
                    (21, 2, Direction.east, 1),
                ]
            ),
        )
        c1 = SolveTreeNode("c1", TreeNodeType.SERIES_LOOP, frozenset({10, 11}), (), _split_pair_meta(1, 2))
        c2 = SolveTreeNode("c2", TreeNodeType.SERIES_LOOP, frozenset({20, 21}), (), _split_pair_meta(1, 2))
        cont = SolveTreeNode("cont", TreeNodeType.SPLIT_PAIR_CONTAINER, frozenset(), (c1, c2), {})
        s1 = _node_sol("c1", {10: Coord3D(0, 0, 0), 11: Coord3D(0, 1, 0)}, {1: Coord3D(-1, 0, 0), 2: Coord3D(1, 1, 0)})
        s2 = _node_sol("c2", {20: Coord3D(0, 0, 0), 21: Coord3D(2, 0, 0)}, {1: Coord3D(-2, 0, 0), 2: Coord3D(1, 0, 0)})
        inv = ClusterInventory(
            node=cont,
            rooms=(),
            children=(c1, c2),
            child_solutions={"c1": s1, "c2": s2},
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge("e1", ("c1", 10), ("c2", 20), (1, 0, 0), 1, frozenset(), frozenset({"c1", "c2"})),
                ActiveEdge("e2", ("c1", 11), ("c2", 21), (1, 0, 0), 1, frozenset(), frozenset({"c1", "c2"})),
            ),
            child_alignments=(
                ChildChildAlignment("c1", "c2", Coord3D(-1, 0, 0), Coord3D(-2, 0, 0)),
                ChildChildAlignment("c1", "c2", Coord3D(1, 1, 0), Coord3D(1, 0, 0)),
            ),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            graph=graph,
        )
        reqs = solve_3d_deformation_diagnostic(inv, [c1, c2])
        assert any(r[0] in ("c1", "c2") for r in reqs)

    def test_trigger_b_preserves_valid_sheared_layout_when_no_split_possible(self) -> None:
        graph = LayoutGraph(
            rooms={v: _room(v) for v in (1, 2, 3, 4, 10)},
            edges=_bidir_edges(
                [
                    (1, 3, Direction.north, 1),
                    (3, 2, Direction.east, 2),
                    (1, 4, Direction.east, 2),
                    (4, 2, Direction.north, 1),
                    (1, 10, Direction.east, 1),
                    (10, 2, Direction.east, 1),
                ]
            ),
        )
        s_single = SolveTreeNode("s_single", TreeNodeType.SERIES_LOOP, frozenset({10}), (), _split_pair_meta(1, 2))
        root = SolveTreeNode("root", TreeNodeType.RIGID_CLUSTER, frozenset({1, 2, 3, 4}), (s_single,), {})
        tree = SolveTree(root=root, components=(root,), graph=graph)
        sol = HierarchicalTreeSolver().solve_tree(tree, LayoutOptions(timeout_seconds=10))
        assert "root" in sol.node_solutions and "s_single" in sol.node_solutions

    def test_diagnose_transverse_shear_direct_inference_on_vertical_and_dy_edges(self, monkeypatch: pytest.MonkeyPatch) -> None:
        graph = LayoutGraph(
            rooms={v: _room(v) for v in (1, 2, 10, 11)},
            edges=_bidir_edges([(1, 10, Direction.north, 1), (10, 11, Direction.east, 1), (11, 2, Direction.north, 1)]),
        )
        c = SolveTreeNode("c", TreeNodeType.SERIES_LOOP, frozenset({10, 11}), (), _split_pair_meta(1, 2))
        c_sol = _node_sol("c", {10: Coord3D(0, 0, 0), 11: Coord3D(1, 0, 0)}, {1: Coord3D(0, -1, 0), 2: Coord3D(1, 1, 0)})
        parent = SolveTreeNode("p", TreeNodeType.RIGID_CLUSTER, frozenset({1, 2}), (c,), {})
        inv = ClusterInventory(
            node=parent,
            rooms=(1, 2),
            children=(c,),
            child_solutions={"c": c_sol},
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge("e_n1", 1, ("c", 10), (0, 1, 0), 1, frozenset({1}), frozenset({"c"}), allow_transverse_slack=True),
                ActiveEdge("e_n2", ("c", 11), 2, (0, 1, 0), 1, frozenset({2}), frozenset({"c"}), allow_transverse_slack=True),
            ),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            graph=graph,
        )
        p_sol = NodeSolution(
            node_id="p",
            local_coordinates={1: Coord3D(0, 0, 0), 2: Coord3D(2, 2, 1)},
            metadata={"child_offsets": {"c": Coord3D(0, 1, 0)}, "all_room_coordinates": {}, "port_coordinates": {}},
            port_coordinates={},
        )
        sheared = detect_planar_transverse_shear(p_sol, inv, (c,), {"c": c_sol})
        assert {(ae.edge_id, ax) for ae, ax, _ in sheared} == {("e_n2", 0), ("e_n2", 2)}
        monkeypatch.setattr("romutil.layout.milp.reactive_split.solve_3d_deformation_diagnostic", lambda **_kw: [])
        cands = diagnose_transverse_shear(p_sol, inv, (c,), {"c": c_sol})
        assert any(cid == "c" and s == {10} and t == {11} for cid, s, t, _ in cands)

    def test_helper_edge_cases_and_z_axis_diagnostic(self) -> None:
        assert _safe_displacement(999) is None
        assert _as_coord3d((1, 2, 3)) == Coord3D(1, 2, 3)

        graph = LayoutGraph(
            rooms={v: _room(v) for v in (1, 2, 3, 4, 10, 11, 12)},
            edges=_bidir_edges(
                [
                    (1, 3, Direction.east, 3),
                    (3, 2, Direction.north, 2),
                    (3, 4, Direction.up, 1),
                    (1, 10, Direction.east, 1),
                    (10, 11, Direction.east, 1),
                    (11, 12, Direction.up, 1),
                    (12, 2, Direction.east, 1),
                ]
            ),
        )
        child = SolveTreeNode("cz", TreeNodeType.SERIES_LOOP, frozenset({10, 11, 12}), (), _split_pair_meta(1, 2))
        c_sol = _node_sol(
            "cz",
            {10: Coord3D(0, 0, 0), 11: Coord3D(1, 0, 0), 12: Coord3D(1, 0, 1)},
            {1: Coord3D(-1, 0, 0), 2: Coord3D(2, 0, 1)},
        )
        parent = SolveTreeNode("pz", TreeNodeType.RIGID_CLUSTER, frozenset({1, 2, 3, 4}), (child,), {})
        inv = ClusterInventory(
            node=parent,
            rooms=(1, 2, 3, 4),
            children=(child,),
            child_solutions={"cz": c_sol},
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge("sp_port_1", 1, 3, (1, 0, 0), 3, frozenset({1, 3}), frozenset()),
                ActiveEdge("sp_span_cz", 1, 2, (1, 0, 0), 1, frozenset({1, 2}), frozenset({"cz"}), allow_transverse_slack=True),
                ActiveEdge("int_1_3", 1, 3, (1, 0, 0), 3, frozenset({1, 3}), frozenset()),
                ActiveEdge("int_3_2", 3, 2, (0, 1, 0), 2, frozenset({2, 3}), frozenset()),
                ActiveEdge("int_3_4", 3, 4, (0, 0, 1), 1, frozenset({3, 4}), frozenset()),
                ActiveEdge("gw_1_10", 1, ("cz", 10), (1, 0, 0), 1, frozenset({1}), frozenset({"cz"})),
                ActiveEdge("gw_12_2", ("cz", 12), 2, (1, 0, 0), 1, frozenset({2}), frozenset({"cz"})),
            ),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            graph=graph,
        )
        assert solve_3d_deformation_diagnostic(inv, []) == []
        reqs = solve_3d_deformation_diagnostic(inv, [child])
        assert reqs and reqs[0][0] == "cz" and reqs[0][3] in ((0, 1, 0), (0, 0, 1))

        any_ax, both_ax = _child_covered_exit_axes(child, None, graph)
        assert any_ax == {0} and both_ax == {0}
        assert get_child_interface_rooms(child, inv, {}) == ([], {})
        assert diagnose_unresolvable_collision(UnresolvableCollisionError("x", node_id="pz"), (child,), None, {"cz": c_sol}, graph) == []
        assert compute_split_lp_signature([], {10}, {11}, (1, 0, 0)) is None
        assert generate_coordinate_threshold_partitions(None, {10}, {11}, (1, 0, 0)) == []

    def test_cluster_unresolvable_collision_error_and_clearance_reasons(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 1. ClearanceConstraintBuilder records unsatisfiable_collision_reasons read-only
        graph = LayoutGraph(
            rooms={v: _room(v) for v in (1, 2)},
            edges=_bidir_edges([(1, 2, Direction.east, 1)]),
        )
        root = SolveTreeNode("r", TreeNodeType.RIGID_CLUSTER, frozenset({1, 2}), (), {})
        inv = inventory_cluster(root, {}, graph, LayoutOptions())
        form = formulate_cluster_model(inv, LayoutOptions())
        cb = ClearanceConstraintBuilder(form)
        cb.spatial_dag.filter_candidate_directions = lambda *_a, **_kw: ([], {"r": "blocked (cycle weight 2 > 0)"})  # type: ignore[method-assign]
        cuts = cb.inject_clearance_cuts([ClearanceViolation("parent_room", 1, 2, "overlap", 1)])
        assert cuts == 0
        assert len(cb.unsatisfiable_collisions) == 1
        assert cb.unsatisfiable_collision_reasons == [{"r": "blocked (cycle weight 2 > 0)"}]

        # 2. _extract_colliding_entities extracts rooms, children, and corridor children
        active = (
            ActiveEdge("e0", 1, ("c1", 10), (1, 0, 0), 1, frozenset({1}), frozenset({"c1"})),
        )
        collisions = (
            ClearanceViolation("corridor_room", 0, SimpleNamespace(vnum=2), "cross", 1),
            ClearanceViolation("child_child", SimpleNamespace(child_id="c2"), ("c3", 30), "overlap", 1),
            ClearanceViolation("corridor_crossing", SimpleNamespace(edge_index=0), ("edge", 0), "cross", 1),
        )
        ents = _extract_colliding_entities(collisions, active)
        assert ("corridor", 0) in ents
        assert ("child", "c1") in ents
        assert ("room", 2) in ents
        assert ("child", "c2") in ents
        assert ("child", "c3") in ents

        # 3. _raise_collision_error raises UnresolvableCollisionError when unsatisfiable_collisions exist
        mock_form = SimpleNamespace(clearance_builder=cb, inventory=inv)
        with pytest.raises(UnresolvableCollisionError) as exc_info:
            _raise_collision_error(mock_form, "r", "deadlock")  # type: ignore[arg-type]
        assert exc_info.value.node_id == "r"
        assert exc_info.value.pruned_reasons == ({"r": "blocked (cycle weight 2 > 0)"},)

        # 4. solve_cluster_with_cutting_planes raises UnresolvableCollisionError on LayoutInfeasibleError with unsat
        monkeypatch.setattr(
            "romutil.layout.milp.cluster.solve_and_extract",
            lambda **_kw: (_ for _ in ()).throw(LayoutInfeasibleError("infeasible")),
        )
        form.clearance_builder.unsatisfiable_collisions.append(ClearanceViolation("parent_room", 1, 2, "overlap", 1))
        form.clearance_builder.unsatisfiable_collision_reasons.append({"r": "blocked"})
        with pytest.raises(UnresolvableCollisionError):
            solve_cluster_with_cutting_planes(formulation=form, node=root)

    def test_trigger_a_unresolvable_collision_reactive_split_and_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        graph = LayoutGraph(
            rooms={v: _room(v) for v in (1, 2, 10, 11, 12)},
            edges=_bidir_edges(
                [
                    (1, 2, Direction.east, 4),
                    (1, 10, Direction.north, 1),
                    (10, 11, Direction.east, 2),
                    (11, 12, Direction.east, 2),
                    (12, 2, Direction.south, 1),
                ]
            ),
        )
        c = SolveTreeNode("c", TreeNodeType.SERIES_LOOP, frozenset({10, 11, 12}), (), _split_pair_meta(1, 2))
        root = SolveTreeNode("root", TreeNodeType.RIGID_CLUSTER, frozenset({1, 2}), (c,), {})
        tree = SolveTree(root=root, components=(root,), graph=graph)

        import romutil.layout.milp.tree as tree_mod

        orig_solve_cluster = tree_mod.solve_cluster
        calls: list[tuple[str, ...]] = []

        def _wrapped_solve(*args: object, **kwargs: object) -> NodeSolution:
            node = kwargs.get("node") or args[0]
            if isinstance(node, SolveTreeNode) and node.node_id == "root":
                cids = tuple(ch.node_id for ch in node.children)
                calls.append(cids)
                if cids == ("c",):
                    inv = inventory_cluster(node, kwargs.get("child_solutions", {}), graph, LayoutOptions())  # type: ignore[arg-type]
                    raise UnresolvableCollisionError(
                        "deadlock",
                        node_id="root",
                        collisions=(ClearanceViolation("child_room", ("c", 0), 1, "overlap", 1),),
                        colliding_entities=(("child", "c"), ("room", 1)),
                        pruned_reasons=({"r": "Contradicted along axis 'x': requires a - b >= 1 (cycle weight 1 > 0)."},),
                        inventory=inv,
                    )
            return orig_solve_cluster(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(tree_mod, "solve_cluster", _wrapped_solve)
        sol = HierarchicalTreeSolver().solve_tree(tree, LayoutOptions(timeout_seconds=10))
        assert set(sol.node_solutions) == {"root", "c"}
        assert calls[0] == ("c",) and len(calls) >= 2 and any("__rs" in cid for cid in calls[1])

        # When UnresolvableCollisionError has no splittable candidate and no best_valid_state, re-raise
        def _always_fail(*args: object, **kwargs: object) -> NodeSolution:
            node = kwargs.get("node") or args[0]
            if isinstance(node, SolveTreeNode) and node.node_id == "root":
                raise UnresolvableCollisionError("unrecoverable", node_id="root", colliding_entities=())
            return orig_solve_cluster(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(tree_mod, "solve_cluster", _always_fail)
        with pytest.raises(UnresolvableCollisionError):
            HierarchicalTreeSolver().solve_tree(tree, LayoutOptions(timeout_seconds=10))

    def test_diagnostic_gates_impossible_directions_and_routes_to_cuttable_sibling(self) -> None:
        graph = LayoutGraph(
            rooms={v: _room(v) for v in (1, 2, 3, 4, 10, 11, 12, 20, 21)},
            edges=_bidir_edges(
                [
                    (1, 3, Direction.north, 3),
                    (3, 2, Direction.east, 4),
                    (1, 10, Direction.east, 1),
                    (10, 12, Direction.south, 1),
                    (12, 11, Direction.south, 1),
                    (11, 4, Direction.east, 1),
                    (4, 20, Direction.east, 1),
                    (20, 21, Direction.north, 1),
                    (21, 2, Direction.east, 1),
                ]
            ),
        )
        c_locked = SolveTreeNode(
            "c_locked", TreeNodeType.SERIES_LOOP, frozenset({10, 11, 12}), (), _split_pair_meta(1, 4)
        )
        c_cuttable = SolveTreeNode(
            "c_cuttable", TreeNodeType.SERIES_LOOP, frozenset({20, 21}), (), _split_pair_meta(4, 2)
        )
        sol_locked = _node_sol(
            "c_locked",
            {10: Coord3D(0, 2, 0), 12: Coord3D(0, 1, 0), 11: Coord3D(0, 0, 0)},
            {1: Coord3D(-1, 2, 0), 4: Coord3D(1, 0, 0)},
        )
        sol_cut = _node_sol(
            "c_cuttable",
            {20: Coord3D(0, 0, 0), 21: Coord3D(0, 1, 0)},
            {4: Coord3D(-1, 0, 0), 2: Coord3D(1, 1, 0)},
        )
        parent = SolveTreeNode(
            "parent", TreeNodeType.RIGID_CLUSTER, frozenset({1, 2, 3, 4}), (c_locked, c_cuttable), {}
        )
        inv = inventory_cluster(
            node=parent,
            child_solutions={"c_locked": sol_locked, "c_cuttable": sol_cut},
            graph=graph,
            options=LayoutOptions(),
        )
        reqs = solve_3d_deformation_diagnostic(inv, [c_locked, c_cuttable], graph=graph)
        assert reqs
        assert not any(cid == "c_locked" and u_dir != (0, 1, 0) for cid, _s, _t, u_dir in reqs)
        assert not any(cid == "c_locked" and 10 in s and 11 in t for cid, s, t, _u in reqs)
        assert any(
            cid == "c_cuttable" and s == {20} and t == {21} and u_dir == (0, 1, 0)
            for cid, s, t, u_dir in reqs
        )

    def test_failed_splits_retry_routes_diagnostic_to_alternative_sibling(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        graph = LayoutGraph(
            rooms={v: _room(v) for v in (1, 2, 3, 4, 10, 11, 12, 20, 21)},
            edges=_bidir_edges(
                [
                    (1, 3, Direction.north, 3),
                    (3, 2, Direction.east, 5),
                    (1, 10, Direction.east, 1),
                    (10, 12, Direction.north, 1),
                    (12, 11, Direction.east, 1),
                    (11, 4, Direction.east, 1),
                    (4, 20, Direction.east, 1),
                    (20, 21, Direction.north, 1),
                    (21, 2, Direction.east, 1),
                ]
            ),
        )
        c_first = SolveTreeNode(
            "c_first", TreeNodeType.SERIES_LOOP, frozenset({10, 11, 12}), (), _split_pair_meta(1, 4)
        )
        c_second = SolveTreeNode(
            "c_second", TreeNodeType.SERIES_LOOP, frozenset({20, 21}), (), _split_pair_meta(4, 2)
        )
        root = SolveTreeNode(
            "root", TreeNodeType.RIGID_CLUSTER, frozenset({1, 2, 3, 4}), (c_first, c_second), {}
        )
        tree = SolveTree(root=root, components=(root,), graph=graph)

        import romutil.layout.milp.reactive_split as rs_mod
        import romutil.layout.milp.tree as tree_mod

        orig_split = tree_mod.split_child_along_direction
        orig_diag = rs_mod.solve_3d_deformation_diagnostic
        seen_failed_snapshots: list[set[tuple[str, int, int]]] = []
        split_targets: list[str] = []

        def _wrapped_diag(*args: object, **kwargs: object) -> list:
            fs = kwargs.get("failed_splits")
            seen_failed_snapshots.append(set(fs) if isinstance(fs, set) else set())
            return orig_diag(*args, **kwargs)  # type: ignore[arg-type]

        def _wrapped_split(child: SolveTreeNode, *args: object, **kwargs: object):
            split_targets.append(child.node_id)
            if child.node_id == "c_first":
                return None
            return orig_split(child, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(rs_mod, "solve_3d_deformation_diagnostic", _wrapped_diag)
        monkeypatch.setattr(tree_mod, "split_child_along_direction", _wrapped_split)
        sol = HierarchicalTreeSolver().solve_tree(tree, LayoutOptions(timeout_seconds=15))
        assert set(sol.node_solutions) == {"root", "c_first", "c_second"}
        assert any(("c_first", 1, 1) in snap for snap in seen_failed_snapshots)
        assert "c_second" in split_targets

    def test_trigger_b_fallback_restores_best_valid_state_on_post_split_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        graph = LayoutGraph(
            rooms={v: _room(v) for v in (1, 2, 3, 10, 11, 12)},
            edges=_bidir_edges(
                [
                    (1, 3, Direction.north, 3),
                    (3, 2, Direction.east, 4),
                    (1, 10, Direction.east, 1),
                    (10, 11, Direction.north, 1),
                    (11, 12, Direction.east, 1),
                    (12, 2, Direction.east, 1),
                ]
            ),
        )
        c = SolveTreeNode("c", TreeNodeType.SERIES_LOOP, frozenset({10, 11, 12}), (), _split_pair_meta(1, 2))
        root = SolveTreeNode("root", TreeNodeType.RIGID_CLUSTER, frozenset({1, 2, 3}), (c,), {})
        tree = SolveTree(root=root, components=(root,), graph=graph)

        import romutil.layout.milp.tree as tree_mod

        orig_solve_cluster = tree_mod.solve_cluster
        observed_children: list[tuple[str, ...]] = []

        def _wrapped_solve(*args: object, **kwargs: object) -> NodeSolution:
            node = kwargs.get("node") or args[0]
            if isinstance(node, SolveTreeNode) and node.node_id == "root":
                child_ids = tuple(ch.node_id for ch in node.children)
                observed_children.append(child_ids)
                if any("__rs" in cid for cid in child_ids):
                    raise LayoutSolverError("forced post-split failure")
            return orig_solve_cluster(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(tree_mod, "solve_cluster", _wrapped_solve)
        sol = HierarchicalTreeSolver().solve_tree(tree, LayoutOptions(timeout_seconds=15))
        assert set(sol.node_solutions) == {"root", "c"}
        assert observed_children == [("c",), ("c__rs0_S", "c__rs0_T")]

    @pytest.mark.regression
    def test_catacombs_2057_nested_p_node_stretch_hybrid_reactive_split(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify Stage 3 keeps nested P-node intact and Stage 4 Trigger B resolves stretch cleanly."""
        vnums = [
            2001, 2002, 2003, 2029, 2030, 2031, 2033, 2034, 2036, 2039, 2040,
            2042, 2045, 2047, 2048, 2050, 2056, 2057, 2059, 2060, 2061, 2062,
        ]
        rooms = {v: _room(v) for v in vnums}
        pairs = [
            (2030, 2001, Direction.up, 1),
            (2001, 2002, Direction.south, 6),
            (2002, 2003, Direction.east, 5),
            (2003, 2062, Direction.down, 1),
            (2030, 2031, Direction.east, 1),
            (2031, 2034, Direction.south, 1),
            (2034, 2050, Direction.south, 2),
            (2034, 2036, Direction.east, 2),
            (2036, 2045, Direction.south, 3),
            (2045, 2059, Direction.south, 1),
            (2050, 2059, Direction.east, 2),
            (2036, 2039, Direction.east, 2),
            (2039, 2047, Direction.south, 1),
            (2047, 2062, Direction.south, 3),
            (2059, 2060, Direction.east, 1),
            (2060, 2061, Direction.south, 1),
            (2061, 2062, Direction.east, 1),
            # Nested spqr_2 (poles 2030, 2050) -> spqr_3 (poles 2048, 2050) -> spqr_4 [2056, 2057]
            (2030, 2029, Direction.west, 1),
            (2029, 2033, Direction.west, 1),
            (2033, 2042, Direction.south, 1),
            (2040, 2042, Direction.east, 2),
            (2040, 2048, Direction.south, 1),
            (2048, 2050, Direction.east, 2),
            (2048, 2056, Direction.south, 1),
            (2056, 2057, Direction.east, 1),
            (2057, 2050, Direction.north, 1),
        ]
        graph = LayoutGraph(rooms=rooms, edges=_bidir_edges(pairs))
        simplified = SimplifiedGraph(graph=graph, corridors=(), severed_chords=())
        tree = PipelineTreeBuilder().build_tree(simplified)

        def _find_node(node: SolveTreeNode, target_rooms: set[int]) -> SolveTreeNode | None:
            if set(node.rooms) == target_rooms:
                return node
            for ch in node.children:
                found = _find_node(ch, target_rooms)
                if found is not None:
                    return found
            return None

        spqr_2 = _find_node(tree.root, {2029, 2033, 2040, 2042, 2048})
        spqr_4 = _find_node(tree.root, {2056, 2057})
        assert spqr_2 is not None and spqr_4 is not None
        assert isinstance(spqr_2.cut_contract, SplitPairCut)
        assert isinstance(spqr_4.cut_contract, SplitPairCut)

        import romutil.layout.milp.tree as tree_mod

        orig_split = tree_mod.split_child_along_direction
        recorded_splits: list[tuple[str, tuple[int, int, int], tuple[str, ...]]] = []

        def _spy_split(*args: object, **kwargs: object):
            res = orig_split(*args, **kwargs)  # type: ignore[arg-type]
            child = kwargs.get("child") or args[0]
            direction = kwargs.get("direction") or args[3]
            if res is not None and isinstance(child, SolveTreeNode):
                recorded_splits.append(
                    (child.node_id, direction, tuple(u.node_id for u in res[1]))  # type: ignore[arg-type]
                )
            return res

        monkeypatch.setattr(tree_mod, "split_child_along_direction", _spy_split)

        opts = LayoutOptions(timeout_seconds=15)
        tree_sol = HierarchicalTreeSolver().solve_tree(tree, opts)
        assembled = HierarchicalLayoutAssembler().assemble(tree, tree_sol, simplified, opts)

        assert assembled.diagnostics.status == SolverStatus.OPTIMAL
        assert len(set(assembled.coordinates.values())) == len(rooms)
        assert any(spqr_4.node_id in unpacked for _cid, _d, unpacked in recorded_splits)

        for u, v, d, w in pairs:
            cu, cv = assembled.coordinates[u], assembled.coordinates[v]
            dx, dy, dz = direction_to_displacement(d)
            vx, vy, vz = cv.x - cu.x, cv.y - cu.y, cv.z - cu.z
            dist = vx * dx + vy * dy + vz * dz
            assert dist >= w
            assert (vx, vy, vz) == (dist * dx, dist * dy, dist * dz)

        c2057, c2050 = assembled.coordinates[2057], assembled.coordinates[2050]
        c2029, c2030 = assembled.coordinates[2029], assembled.coordinates[2030]
        c2048 = assembled.coordinates[2048]
        assert (c2050.x - c2057.x, c2050.y - c2057.y, c2050.z - c2057.z) == (0, 1, 0)
        assert (c2030.x - c2029.x, c2030.y - c2029.y, c2030.z - c2029.z) == (1, 0, 0)
        assert (c2050.x - c2048.x, c2050.y - c2048.y, c2050.z - c2048.z) == (5, 0, 0)

    def test_owning_poles_bridge_child_eligible_and_reactive_shear_eliminated(self) -> None:
        """BridgeCut children with metadata['owning_poles'] are recognized and reactively split to zero shear."""
        graph = LayoutGraph(
            rooms={v: _room(v) for v in (1, 2, 3, 10, 11, 12)},
            edges=_bidir_edges(
                [
                    (1, 3, Direction.north, 3),
                    (3, 2, Direction.east, 4),
                    (1, 10, Direction.east, 1),
                    (10, 11, Direction.north, 1),
                    (11, 12, Direction.east, 1),
                    (12, 2, Direction.north, 1),
                ]
            ),
        )
        c_own = SolveTreeNode(
            node_id="c_own",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({10, 11, 12}),
            metadata={
                "cut_type": CutType.BRIDGE,
                "bridge_edge": (1, 10),
                "direction": int(Direction.east),
                "weight": 1,
                "cut_contract": BridgeCut((1, 10), int(Direction.east), 1),
                "owning_poles": (1, 2),
                "severed_bridge_edges": ((2, 12),),
            },
        )
        root = SolveTreeNode(
            node_id="root_own",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2, 3}),
            children=(c_own,),
            metadata={"severed_bridge_edges": ((2, 12),)},
        )
        c_own_sol = _node_sol(
            "c_own",
            {10: Coord3D(0, 0, 0), 11: Coord3D(0, 1, 0), 12: Coord3D(1, 1, 0)},
        )
        inv = inventory_cluster(root, {"c_own": c_own_sol}, graph)

        assert is_split_pair_origin(c_own) is True
        assert is_splittable_child(c_own, inv, {"c_own": c_own_sol}) is True

        tree = SolveTree(root=root, components=(root,), graph=graph)
        opts = LayoutOptions(timeout_seconds=15)
        tree_sol = HierarchicalTreeSolver().solve_tree(tree, opts)
        assert set(tree_sol.node_solutions.keys()) == {"root_own", "c_own"}

        assembled = HierarchicalLayoutAssembler().assemble(
            tree=tree,
            solution=tree_sol,
            simplified=SimplifiedGraph(graph=graph),
            options=opts,
        )
        assert assembled.diagnostics.status == SolverStatus.OPTIMAL
        assert_zero_coordinate_collisions(assembled)

        c = assembled.coordinates
        # Both gateway connections to parent poles must have zero transverse shear
        assert c[10].y == c[1].y and c[10].z == c[1].z and c[10].x > c[1].x
        assert c[2].x == c[12].x and c[2].z == c[12].z and c[2].y > c[12].y

    def test_sibling_reactive_split_bridge_external_port_not_hijacked(self) -> None:
        """Sibling reactive-split BridgeCut pieces must not hijack gateway or inter-child edges via external port_coordinates."""
        graph = LayoutGraph(
            rooms={v: _room(v) for v in (9510, 9535, 9586)},
            edges=_bidir_edges(
                [
                    (9510, 9535, Direction.south, 1),
                    (9535, 9586, Direction.south, 1),
                ]
            ),
        )
        # List rs_S (external anchor 9535) before rs_T (owns 9535, external anchor 9510)
        rs_s = SolveTreeNode(
            node_id="rs_S",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({9586}),
            children=(),
            metadata={
                **_bridge_meta(9535, 9586, Direction.south),
                "reactive_split_origin": "orig",
            },
        )
        rs_t = SolveTreeNode(
            node_id="rs_T",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({9535}),
            children=(),
            metadata={
                **_bridge_meta(9510, 9535, Direction.south),
                "reactive_split_origin": "orig",
            },
        )
        parent = SolveTreeNode(
            node_id="parent",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({9510}),
            children=(rs_s, rs_t),
            metadata={},
        )
        sols = {
            "rs_S": _node_sol("rs_S", {9586: Coord3D(0, 0, 0)}, {9535: Coord3D(0, 1, 0)}),
            "rs_T": _node_sol("rs_T", {9535: Coord3D(0, 0, 0)}, {9510: Coord3D(0, 1, 0)}),
        }

        inv = inventory_cluster(node=parent, child_solutions=sols, graph=graph, options=LayoutOptions())
        edge_ids = {ae.edge_id for ae in inv.active_edges}
        assert "gw_rs_T_9510_9535" in edge_ids
        assert "gw_rs_S_9510_9535" not in edge_ids

        ccb_edges = [ae for ae in inv.active_edges if ae.edge_id == "ccb_rs_T_rs_S_9535_9586"]
        assert len(ccb_edges) == 1
        assert ccb_edges[0].allow_transverse_slack is False

    def test_external_ports_excluded_while_descendant_rooms_owned_and_corridors_ignored(self) -> None:
        """External boundary_ports/port_coordinates are excluded across handlers while composite descendants stay owned."""
        graph = LayoutGraph(
            rooms={v: _room(v) for v in (1, 10, 11, 20, 30)},
            edges=_bidir_edges(
                [
                    (1, 11, Direction.east, 1),
                    (1, 20, Direction.north, 1),
                    (11, 20, Direction.east, 1),
                    (20, 30, Direction.east, 1),
                ]
            ),
        )

        # 1. GatewayCutHandler.process_articulation_points
        desc_ap = SolveTreeNode(
            node_id="desc_ap",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({11}),
        )
        comp_ap = SolveTreeNode(
            node_id="comp_ap",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({10}),
            children=(desc_ap,),
            metadata={**_ap_meta(1), "boundary_ports": (11, 20)},
        )
        sol_comp_ap = NodeSolution(
            node_id="comp_ap",
            local_coordinates={10: Coord3D(0, 0, 0)},
            port_coordinates={1: Coord3D(-1, 0, 0), 20: Coord3D(0, 1, 0)},
            metadata={
                "all_room_coordinates": {
                    10: Coord3D(0, 0, 0),
                    11: Coord3D(1, 0, 0),
                    "corridor_10_11_1": Coord3D(0, 0, 0),  # type: ignore[dict-item]
                },
                "port_coordinates": {1: Coord3D(-1, 0, 0), 20: Coord3D(0, 1, 0)},
            },
        )
        parent_ap = SolveTreeNode(
            node_id="parent_ap",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1}),
            children=(comp_ap,),
        )
        gw_ap = GatewayCutHandler(
            node=parent_ap,
            child_solutions={"comp_ap": sol_comp_ap},
            graph=graph,
            all_local_rooms=frozenset({1}),
        )
        art_edges, _, _, _ = gw_ap.process_articulation_points(aligned_children=set())
        art_ids = {ae.edge_id for ae in art_edges}
        assert "gw_comp_ap_1_11" in art_ids
        assert "gw_comp_ap_1_20" not in art_ids

        # 2. GatewayCutHandler._process_severed_gateway_edges
        comp_sev = SolveTreeNode(
            node_id="comp_sev",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({10}),
            children=(desc_ap,),
            metadata={
                "boundary_ports": (11, 20),
                "severed_bridge_edges": ((1, 11), (1, 20)),
            },
        )
        parent_sev = SolveTreeNode(
            node_id="parent_sev",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1}),
            children=(comp_sev,),
            metadata={"severed_bridge_edges": ((1, 11), (1, 20))},
        )
        gw_sev = GatewayCutHandler(
            node=parent_sev,
            child_solutions={"comp_sev": sol_comp_ap},
            graph=graph,
            all_local_rooms=frozenset({1}),
        )
        sev_edges, _, _ = gw_sev._process_severed_gateway_edges()
        sev_ids = {ae.edge_id for ae in sev_edges}
        assert "gw_comp_sev_1_11" in sev_ids
        assert "gw_comp_sev_1_20" not in sev_ids

        # 3. InterChildBridgeHandler.process (comp_ap listed first with external port 20)
        child_20 = SolveTreeNode(
            node_id="c20",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({20}),
            metadata={"boundary_ports": (11,)},
        )
        sol_20 = _node_sol(
            "c20",
            {20: Coord3D(0, 0, 0)},
            {11: Coord3D(-1, 0, 0)},
            all_coords={20: Coord3D(0, 0, 0), "corridor_20_30_1": Coord3D(1, 0, 0)},  # type: ignore[dict-item]
        )
        child_30 = SolveTreeNode(
            node_id="c30",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({30}),
        )
        sol_30 = _node_sol("c30", {30: Coord3D(0, 0, 0)})
        parent_icb = SolveTreeNode(
            node_id="parent_icb",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1}),
            children=(comp_ap, child_20, child_30),
        )
        icb = InterChildBridgeHandler(
            node=parent_icb,
            child_solutions={"comp_ap": sol_comp_ap, "c20": sol_20, "c30": sol_30},
            graph=graph,
            all_local_rooms=frozenset({1}),
        )
        icb_res = icb.process(aligned_children={"comp_ap"}, equated_children=set())
        icb_ids = {ae.edge_id for ae in icb_res.active_edges}
        assert "ccb_comp_ap_c20_11_20" in icb_ids
        assert "ccb_c20_c30_20_30" in icb_ids
        assert "ccb_comp_ap_c30_20_30" not in icb_ids

        # 4. Legacy MagicMock child with cut_contract=None and metadata poles/anchor_vnum
        mock_poles = MagicMock(spec=SolveTreeNode)
        mock_poles.node_id = "mock_poles"
        mock_poles.cut_contract = None
        mock_poles.cut_type = CutType.SPLIT_PAIR
        mock_poles.metadata = {"poles": ("11", "99")}
        mock_poles.rooms = frozenset({10})
        mock_poles.children = ()
        sol_mock_poles = _node_sol("mock_poles", {10: Coord3D(0, 0, 0), 11: Coord3D(1, 0, 0)})
        parent_mock_poles = SolveTreeNode(
            node_id="parent_mock_poles",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1}),
            children=(mock_poles, child_20),
        )
        icb_poles_res = InterChildBridgeHandler(
            node=parent_mock_poles,
            child_solutions={"mock_poles": sol_mock_poles, "c20": sol_20},
            graph=graph,
            all_local_rooms=frozenset({1}),
        ).process(aligned_children={"mock_poles"}, equated_children=set())
        assert icb_poles_res.active_edges == ()

        mock_anc = MagicMock(spec=SolveTreeNode)
        mock_anc.node_id = "mock_anc"
        mock_anc.cut_contract = None
        mock_anc.cut_type = CutType.ARTICULATION_POINT
        mock_anc.metadata = {"anchor_vnum": "20"}
        mock_anc.rooms = frozenset({10})
        mock_anc.children = ()
        sol_mock_anc = _node_sol("mock_anc", {10: Coord3D(0, 0, 0)}, {20: Coord3D(1, 0, 0)})
        parent_mock_anc = SolveTreeNode(
            node_id="parent_mock_anc",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1}),
            children=(mock_anc, child_30),
        )
        icb_anc_res = InterChildBridgeHandler(
            node=parent_mock_anc,
            child_solutions={"mock_anc": sol_mock_anc, "c30": sol_30},
            graph=graph,
            all_local_rooms=frozenset({1}),
        ).process(aligned_children={"mock_anc"}, equated_children=set())
        assert icb_anc_res.active_edges == ()

    def test_diagnose_unresolvable_collision_supporting_sibling_priority(self) -> None:
        """Non-colliding supporting siblings are suggested (adjacent first) when colliding children cannot split."""
        rooms = {v: _room(v) for v in (1, 2, 10, 20, 21, 30, 31, 40, 41)}
        graph = LayoutGraph(
            rooms=rooms,
            edges=_bidir_edges(
                [
                    (1, 10, Direction.east, 1),
                    (1, 20, Direction.north, 1),
                    (20, 21, Direction.east, 1),
                    (21, 2, Direction.south, 1),
                    (1, 30, Direction.south, 1),
                    (30, 31, Direction.east, 1),
                    (31, 2, Direction.north, 1),
                    (2, 40, Direction.east, 1),
                    (40, 41, Direction.east, 1),
                ]
            ),
        )
        # Colliding child is atomic (1-cut), adjacent sibling is splittable (2-cut), far sibling is splittable (2-cut)
        colliding_atomic = SolveTreeNode(
            "col_atom", TreeNodeType.BLOCK, frozenset({10}), (), _bridge_meta(1, 10, Direction.east)
        )
        adj_support = SolveTreeNode(
            "adj_sup", TreeNodeType.SERIES_LOOP, frozenset({20, 21}), (), _split_pair_meta(1, 2)
        )
        far_support = SolveTreeNode(
            "far_sup", TreeNodeType.SERIES_LOOP, frozenset({30, 31}), (), _split_pair_meta(1, 2)
        )
        col_split = SolveTreeNode(
            "col_split", TreeNodeType.SERIES_LOOP, frozenset({40, 41}), (), _split_pair_meta(1, 2)
        )
        sols = {
            "col_atom": _node_sol("col_atom", {10: Coord3D(0, 0, 0)}, {1: Coord3D(-1, 0, 0)}),
            "adj_sup": _node_sol("adj_sup", {20: Coord3D(0, 0, 0), 21: Coord3D(1, 0, 0)}, {1: Coord3D(0, -1, 0), 2: Coord3D(1, -1, 0)}),
            "far_sup": _node_sol("far_sup", {30: Coord3D(0, 0, 0), 31: Coord3D(1, 0, 0)}, {1: Coord3D(0, 1, 0), 2: Coord3D(1, 1, 0)}),
            "col_split": _node_sol("col_split", {40: Coord3D(0, 0, 0), 41: Coord3D(1, 0, 0)}, {1: Coord3D(-1, 0, 0), 2: Coord3D(2, 0, 0)}),
        }
        parent = SolveTreeNode(
            "parent",
            TreeNodeType.RIGID_CLUSTER,
            frozenset({1, 2}),
            (colliding_atomic, adj_support, far_support),
        )
        inv = ClusterInventory(
            node=parent,
            rooms=(1, 2),
            children=parent.children,
            child_solutions=sols,
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge("e_atom", 1, ("col_atom", 10), (1, 0, 0), 1, frozenset({1}), frozenset({"col_atom"})),
                ActiveEdge("e_adj", ("col_atom", 10), ("adj_sup", 20), (0, 1, 0), 1, frozenset(), frozenset({"col_atom", "adj_sup"})),
                ActiveEdge("e_adj2", ("adj_sup", 21), 2, (0, -1, 0), 1, frozenset({2}), frozenset({"adj_sup"})),
                ActiveEdge("e_far1", 1, ("far_sup", 30), (0, -1, 0), 1, frozenset({1}), frozenset({"far_sup"})),
                ActiveEdge("e_far2", ("far_sup", 31), 2, (0, 1, 0), 1, frozenset({2}), frozenset({"far_sup"})),
            ),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            graph=graph,
        )
        exc = UnresolvableCollisionError(
            "deadlock",
            node_id="parent",
            collisions=(),
            colliding_entities=(("child", "col_atom"),),
        )
        cands = diagnose_unresolvable_collision(exc, parent.children, inv, sols, graph)
        assert cands
        # Adjacent supporting sibling ranks ahead of non-adjacent supporting sibling
        cand_ids = [cid for cid, *_ in cands]
        assert cand_ids.index("adj_sup") < cand_ids.index("far_sup")

        # When a colliding child IS splittable, it still ranks before supporting siblings
        parent_with_col = SolveTreeNode(
            "parent2",
            TreeNodeType.RIGID_CLUSTER,
            frozenset({1, 2}),
            (colliding_atomic, adj_support, far_support, col_split),
        )
        inv2 = replace(
            inv,
            node=parent_with_col,
            children=parent_with_col.children,
            active_edges=inv.active_edges + (
                ActiveEdge("e_cs1", 1, ("col_split", 40), (1, 0, 0), 1, frozenset({1}), frozenset({"col_split"})),
                ActiveEdge("e_cs2", ("col_split", 41), 2, (1, 0, 0), 1, frozenset({2}), frozenset({"col_split"})),
            ),
        )
        exc2 = UnresolvableCollisionError(
            "deadlock2",
            node_id="parent2",
            collisions=(),
            colliding_entities=(("child", "col_split"),),
        )
        cands2 = diagnose_unresolvable_collision(exc2, parent_with_col.children, inv2, sols, graph)
        assert cands2[0][0] == "col_split"



class TestGeneralizedWarpRamps:
    """Verify LCA propagation, inventory classification, 3-axis MILP slack, and ray unblocking."""

    def test_pipeline_lca_warp_ramp_chords_and_inventory_dag_downgrade(self) -> None:
        """Pipeline attaches deduplicated WarpRampChords at LCAs; inventory enforces Stage-0 compatibility."""
        from romutil.layout.ir import SimplifiedGraph, WarpRampChord
        from romutil.layout.simplification.warps import WarpSeverer
        from romutil.models import Exit

        # Block A (1-2-3-4), bridge (4-5), Block B (5-6-7-8), plus warp chords (1, 6) spanning LCA=root
        # and (5, 7) internal to Block B so its LCA is the child component node.
        rooms = {v: _room(v) for v in range(1, 9)}
        edges = _bidir_edges([
            (1, 2, Direction.east, 1),
            (2, 3, Direction.north, 1),
            (3, 4, Direction.west, 1),
            (4, 1, Direction.south, 1),
            (4, 5, Direction.east, 1),
            (5, 6, Direction.east, 1),
            (6, 7, Direction.north, 1),
            (7, 8, Direction.west, 1),
            (8, 5, Direction.south, 1),
        ]) + (
            LayoutEdge(src=1, dst=6, direction=int(Direction.south), weight=1, cut=True, metadata={"warp_ramp_axes": (2,)}),
            LayoutEdge(src=6, dst=1, direction=int(Direction.north), weight=1, cut=True, metadata={"warp_ramp_axes": (2,)}),
            LayoutEdge(src=5, dst=7, direction=int(Direction.east), weight=1, cut=True, metadata={"warp_ramp_axes": (1,)}),
            LayoutEdge(src=7, dst=5, direction=int(Direction.west), weight=1, cut=True, metadata={"warp_ramp_axes": (1,)}),
        )
        graph = LayoutGraph(rooms=rooms, edges=edges)
        chords = tuple(e for e in edges if e.cut)
        simplified = SimplifiedGraph(graph=graph, severed_chords=chords)
        tree = PipelineTreeBuilder().build_tree(simplified)

        all_nodes: list[SolveTreeNode] = []

        def _walk(n: SolveTreeNode) -> None:
            all_nodes.append(n)
            for ch in n.children:
                _walk(ch)

        _walk(tree.root)
        chord_holders = {n.node_id: n.warp_ramp_chords for n in all_nodes if n.warp_ramp_chords}
        # Undirected pair (1, 6) must deduplicate onto tree.root (its LCA) and (5, 7) onto Block B's node.
        assert tree.root.node_id in chord_holders
        assert len(tree.root.warp_ramp_chords) == 1
        assert tree.root.warp_ramp_chords[0] == WarpRampChord(
            src=1, dst=6, direction=int(Direction.south), warp_ramp_axes=(2,), weight=1
        )
        internal_holders = [cs for nid, cs in chord_holders.items() if nid != tree.root.node_id]
        assert len(internal_holders) == 1
        assert internal_holders[0][0].warp_ramp_axes == (1,)
        assert {internal_holders[0][0].src, internal_holders[0][0].dst} == {5, 7}

        # Stage-0 primary compatible chord -> ActiveEdge(warp_ramp_axes=(2,)); conflicting -> SoftAttractionEdge.
        g_rooms = {
            1: Room(vnum=1, name="1", description="", area_name="t", exits=()),
            2: Room(vnum=2, name="2", description="", area_name="t", exits=(Exit(direction=Direction.down, dst_vnum=3),)),
            3: _room(3),
            4: _room(4),
        }
        g_edges = (
            LayoutEdge(src=1, dst=2, direction=int(Direction.north), weight=1),
            LayoutEdge(src=2, dst=1, direction=int(Direction.south), weight=1),
            LayoutEdge(src=2, dst=3, direction=int(Direction.down), weight=1),
            LayoutEdge(src=3, dst=2, direction=int(Direction.up), weight=1),
            LayoutEdge(src=3, dst=4, direction=int(Direction.east), weight=1),
            LayoutEdge(src=4, dst=3, direction=int(Direction.west), weight=1),
            # Cut warp chord (1 -> 3 south, Y conflicts because y(3) == y(2) > y(1))
            LayoutEdge(src=1, dst=3, direction=int(Direction.south), weight=1, cut=True),
            # Cut warp chord (1 -> 4 east, X compatible because 3 -> 4 east pushes x(4) > x(1))
            LayoutEdge(src=1, dst=4, direction=int(Direction.east), weight=1, cut=True),
        )
        inv_node = SolveTreeNode(
            node_id="inv_n",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2, 3, 4}),
            metadata={
                "warp_ramp_chords": (
                    WarpRampChord(src=1, dst=3, direction=int(Direction.south), warp_ramp_axes=(2,), weight=1),
                    WarpRampChord(src=1, dst=4, direction=int(Direction.east), warp_ramp_axes=(2,), weight=1),
                )
            },
        )
        inv = inventory_cluster(inv_node, {}, LayoutGraph(rooms=g_rooms, edges=g_edges), LayoutOptions())
        warp_aes = [ae for ae in inv.active_edges if ae.warp_ramp_axes]
        assert len(warp_aes) == 1
        assert warp_aes[0].src == 1 and warp_aes[0].dst == 4 and warp_aes[0].warp_ramp_axes == (2,)
        assert len(inv.soft_attraction_edges) == 1
        assert inv.soft_attraction_edges[0].src == 1 and inv.soft_attraction_edges[0].dst == 3

        # Ensure WarpSeverer tag consistency feeds cleanly when zero contradictions remain.
        assert WarpSeverer().simplify(LayoutGraph(rooms=g_rooms, edges=g_edges)).severed_chords == ()

    def test_planar_same_ray_warp_ramp_downgraded_to_soft_attraction(self) -> None:
        """Planar same-Z WarpRampChords colliding with an existing ray downgrade to SoftAttractionEdge."""
        from romutil.layout.ir import WarpRampChord

        rooms = {v: _room(v) for v in (1, 2, 3, 4, 5, 6)}
        edges = (
            # Active edge 1 -> South -> 2 occupies (1, South)
            LayoutEdge(src=1, dst=2, direction=int(Direction.south), weight=1),
            LayoutEdge(src=2, dst=1, direction=int(Direction.north), weight=1),
            LayoutEdge(src=2, dst=3, direction=int(Direction.east), weight=1),
            LayoutEdge(src=3, dst=2, direction=int(Direction.west), weight=1),
            LayoutEdge(src=3, dst=4, direction=int(Direction.north), weight=1),
            LayoutEdge(src=4, dst=3, direction=int(Direction.south), weight=1),
            LayoutEdge(src=4, dst=5, direction=int(Direction.up), weight=1),
            LayoutEdge(src=5, dst=4, direction=int(Direction.down), weight=1),
            LayoutEdge(src=3, dst=6, direction=int(Direction.south), weight=1),
            LayoutEdge(src=6, dst=3, direction=int(Direction.north), weight=1),
            # Cut chords:
            # 1) Planar same-Z chord 1 -> South -> 4 conflicts with active 1 -> South -> 2
            LayoutEdge(src=1, dst=4, direction=int(Direction.south), weight=1, cut=True),
            # 2) Z-ramp chord 1 -> South -> 5 shares (1, South) but has warp_ramp_axes=(2,) so kept
            LayoutEdge(src=1, dst=5, direction=int(Direction.south), weight=1, cut=True),
            # 3) Unblocked planar chord 1 -> East -> 6 has free (1, East) and (6, West) so kept
            LayoutEdge(src=1, dst=6, direction=int(Direction.east), weight=1, cut=True),
        )
        inv_node = SolveTreeNode(
            node_id="warp_ray_n",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2, 3, 4, 5, 6}),
            metadata={
                "warp_ramp_chords": (
                    WarpRampChord(src=1, dst=4, direction=int(Direction.south), warp_ramp_axes=(0,), weight=1),
                    WarpRampChord(src=1, dst=5, direction=int(Direction.south), warp_ramp_axes=(2,), weight=1),
                    WarpRampChord(src=1, dst=6, direction=int(Direction.east), warp_ramp_axes=(1,), weight=1),
                )
            },
        )
        inv = inventory_cluster(inv_node, {}, LayoutGraph(rooms=rooms, edges=edges), LayoutOptions())
        active_warps = {(ae.src, ae.dst): ae.warp_ramp_axes for ae in inv.active_edges if ae.warp_ramp_axes}
        soft_pairs = {(se.src, se.dst) for se in inv.soft_attraction_edges}
        assert (1, 4) not in active_warps
        assert (1, 4) in soft_pairs
        assert active_warps.get((1, 5)) == (2,)
        assert active_warps.get((1, 6)) == (1,)


    def test_formulation_three_axis_warp_slack_objective_and_stage0_invariance(self) -> None:
        """All three warp-ramp axes create slack, update _get_corridor_box, and stay invariant in Stage 0."""
        from romutil.layout.ir import WarpRampChord
        from romutil.layout.milp.cluster import solve_cluster_with_cutting_planes
        from romutil.layout.milp.inventory import ClusterInventory, SoftAttractionEdge

        # Check all 3 axes for slack tracking, Z-shear indexing, and Stage-0 invariance.
        for warp_ax, direction in ((0, (0, 1, 0)), (1, (0, 0, -1)), (2, (1, 0, 0))):
            graph = LayoutGraph(
                rooms={1: _room(1), 2: _room(2)},
                edges=_bidir_edges([(1, 2, Direction.north if warp_ax == 0 else (Direction.down if warp_ax == 1 else Direction.east), 1)]),
            )
            r_node = SolveTreeNode("r", TreeNodeType.RIGID_CLUSTER, frozenset({1, 2}), (), {})
            inv = ClusterInventory(
                node=r_node,
                rooms=(1, 2),
                children=(),
                boundary_ports=frozenset(),
                child_solutions={},
                child_sub_boxes={},
                active_edges=(
                    ActiveEdge(
                        "wr",
                        1,
                        2,
                        direction,
                        1,
                        frozenset({1, 2}),
                        frozenset(),
                        allow_transverse_slack=False,
                        warp_ramp_axes=(warp_ax,),
                    ),
                ),
                soft_attraction_edges=(
                    SoftAttractionEdge("sa", 1, 2, frozenset({1, 2})),
                ),
                child_alignments=(),
                gateway_anchors={},
                aligned_children=frozenset(),
                equated_children=frozenset(),
                graph=graph,
            )
            form = formulate_cluster_model(inv, LayoutOptions())
            expected_ax = ("x", "y", "z")[warp_ax]
            assert ("wr", expected_ax) in form._warp_ramp_slack_keys
            assert ("wr", expected_ax) in form._edge_transverse_slack
            if warp_ax == 2:
                from romutil.layout.milp.solver import SolvedClusterExtraction

                env_box = form.get_corridor_envelope_box(inv.active_edges[0], interior=False)
                assert env_box[5] is not env_box[4]  # Z bounds include z-axis warp slack
                canon_ext = SolvedClusterExtraction(
                    raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 3)},
                    raw_child_offsets={},
                    solver_status=SolverStatus.OPTIMAL,
                )
                assert form._compute_canonical_transverse_shear(canon_ext)[("wr", "z")] == (3, 0)
                assert not form.has_nonzero_transverse_shear(canon_ext)

            # Warp-ramp slack must remain excluded from Stage-1/2 shear locking & escalation guards.
            form.lock_transverse_slack()
            assert not form.has_transverse_slack()
            form.unlock_transverse_slack()
            assert not form.unlock_vertical_transverse_slack()
            assert not form.enforce_min_transverse_slack(1)
            assert not form.enforce_max_transverse_slack(4)
            assert not form.activate_conditioned_shear_objective()

        # Solve a full 3-room Z-warp-ramp cluster in Stage 0 without needing Stage-1 shear escalation.
        z_graph = LayoutGraph(
            rooms={1: _room(1), 2: _room(2), 3: _room(3)},
            edges=(
                LayoutEdge(src=1, dst=2, direction=int(Direction.down), weight=1),
                LayoutEdge(src=2, dst=1, direction=int(Direction.up), weight=1),
                LayoutEdge(src=2, dst=3, direction=int(Direction.east), weight=1),
                LayoutEdge(src=3, dst=2, direction=int(Direction.west), weight=1),
                LayoutEdge(src=3, dst=1, direction=int(Direction.west), weight=1, cut=True),
            ),
        )
        z_node = SolveTreeNode(
            node_id="z_cluster",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2, 3}),
            metadata={
                "warp_ramp_chords": (
                    WarpRampChord(src=3, dst=1, direction=int(Direction.west), warp_ramp_axes=(2,), weight=1),
                )
            },
        )
        z_inv = inventory_cluster(z_node, {}, z_graph, LayoutOptions())
        z_form = formulate_cluster_model(z_inv, LayoutOptions())
        ext = solve_cluster_with_cutting_planes(formulation=z_form, node=z_node)
        assert ext.solver_status == SolverStatus.OPTIMAL
        p1 = ext.raw_parent_coords[1]
        p2 = ext.raw_parent_coords[2]
        p3 = ext.raw_parent_coords[3]
        assert p2[0] == p1[0] and p2[1] == p1[1] and p2[2] < p1[2]
        assert p3[0] > p2[0] and p3[1] == p2[1] and p3[2] == p2[2]
        assert p1[0] < p3[0] and p1[1] == p3[1] and p1[2] > p3[2]

    def test_spatial_dag_uniformly_skips_warp_ramp_axes_equality(self) -> None:
        """ClusterPositionalDAG skips equality constraints specifically on each edge's warp_ramp_axes."""
        from romutil.layout.milp.inventory import ClusterInventory
        from romutil.layout.milp.spatial_dag import ClusterPositionalDAG
        from romutil.layout.positional_dag import AXIS_X, AXIS_Y, AXIS_Z

        graph = LayoutGraph(rooms={v: _room(v) for v in (1, 2, 3, 4)}, edges=())
        dag_node = SolveTreeNode("dag_test", TreeNodeType.RIGID_CLUSTER, frozenset({1, 2, 3, 4}), (), {})
        inv = ClusterInventory(
            node=dag_node,
            rooms=(1, 2, 3, 4),
            children=(),
            boundary_ports=frozenset(),
            child_solutions={},
            child_sub_boxes={},
            active_edges=(
                ActiveEdge("wx", 1, 2, (0, 1, 0), 1, frozenset({1, 2}), frozenset(), warp_ramp_axes=(0,)),
                ActiveEdge("wy", 2, 3, (0, 0, -1), 1, frozenset({2, 3}), frozenset(), warp_ramp_axes=(1,)),
                ActiveEdge("wz", 3, 4, (1, 0, 0), 1, frozenset({3, 4}), frozenset(), warp_ramp_axes=(2,)),
            ),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            graph=graph,
        )
        form = formulate_cluster_model(inv, LayoutOptions())
        dag = ClusterPositionalDAG.from_formulation(form)

        # Equalities on warp_ramp_axes (X for 1->2, Y for 2->3, Z for 3->4) must be omitted.
        assert dag.can_add_edge(AXIS_X, 1, 2, 1) and dag.can_add_edge(AXIS_X, 2, 1, 1)
        assert dag.can_add_edge(AXIS_Y, 2, 3, 1) and dag.can_add_edge(AXIS_Y, 3, 2, 1)
        assert dag.can_add_edge(AXIS_Z, 3, 4, 1) and dag.can_add_edge(AXIS_Z, 4, 3, 1)
        # Rigid non-warp transverse axes stay locked to equality (contradicted by strict offset > 0).
        assert not dag.can_add_edge(AXIS_Z, 1, 2, 1)
        assert not dag.can_add_edge(AXIS_X, 2, 3, 1)
        assert not dag.can_add_edge(AXIS_Y, 3, 4, 1)

    def test_reactive_split_warp_ramp_helpers_and_subchild_seed_resolution(self) -> None:
        """Covers warp-ramp exemptions in shear/diagnostic helpers and kept_sub_child seed resolution."""
        from romutil.layout.milp.inventory import ClusterInventory
        from romutil.layout.milp.reactive_split import _find_directional_cut

        sp_child = SolveTreeNode(
            "sp",
            TreeNodeType.SERIES_LOOP,
            frozenset({10, 11}),
            (),
            _split_pair_meta(10, 11),
        )
        parent = SolveTreeNode("p", TreeNodeType.RIGID_CLUSTER, frozenset({1, 2}), (sp_child,), {})
        sp_sol = _node_sol("sp", {10: Coord3D(0, 0, 0), 11: Coord3D(0, 0, 2)})
        graph = LayoutGraph(
            rooms={v: _room(v) for v in (1, 2, 10, 11, 20)},
            edges=_bidir_edges([(1, 10, Direction.east, 1), (10, 11, Direction.up, 1), (2, 11, Direction.east, 1)]),
        )
        inv = ClusterInventory(
            node=parent,
            rooms=(1, 2),
            children=(sp_child,),
            boundary_ports=frozenset(),
            child_solutions={"sp": sp_sol},
            child_sub_boxes={},
            active_edges=(
                ActiveEdge(
                    "wr_z",
                    2,
                    ("sp", 11),
                    (1, 0, 0),
                    1,
                    frozenset({2}),
                    frozenset({"sp"}),
                    allow_transverse_slack=True,
                    warp_ramp_axes=(2,),
                ),
                ActiveEdge("gw_1", 1, ("sp", 10), (1, 0, 0), 1, frozenset({1}), frozenset({"sp"})),
                ActiveEdge("bridge", 1, 2, (0, 1, 0), 1, frozenset({1, 2}), frozenset()),
            ),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            graph=graph,
        )

        # Zero planar shear when only Z varies on a warp_ramp_axes=(2,) East edge.
        sol_z_only = NodeSolution("p", {1: Coord3D(0, 0, 0), 2: Coord3D(0, 0, 0)}, metadata={"child_offsets": {"sp": Coord3D(1, 0, 0)}})
        assert detect_planar_transverse_shear(sol_z_only, inv, (sp_child,), {"sp": sp_sol}) == []
        # Non-warp axis Y shear still gets flagged.
        sol_y_shear = NodeSolution("p", {1: Coord3D(0, 0, 0), 2: Coord3D(0, 2, 0)}, metadata={"child_offsets": {"sp": Coord3D(1, 0, 0)}})
        sheared = detect_planar_transverse_shear(sol_y_shear, inv, (sp_child,), {"sp": sp_sol})
        assert len(sheared) == 1 and sheared[0][1] == 1 and sheared[0][2] == -2

        # Diagnostic LP absorbs Z on warp_ramp_axes=(2,) without reporting Z deformation.
        inv_z_free = ClusterInventory(
            node=parent,
            rooms=(1, 2),
            children=(sp_child,),
            boundary_ports=frozenset(),
            child_solutions={"sp": sp_sol},
            child_sub_boxes={},
            active_edges=(
                ActiveEdge("gw_1", 1, ("sp", 10), (1, 0, 0), 1, frozenset({1}), frozenset({"sp"})),
                ActiveEdge(
                    "wr_z",
                    2,
                    ("sp", 11),
                    (1, 0, 0),
                    1,
                    frozenset({2}),
                    frozenset({"sp"}),
                    allow_transverse_slack=True,
                    warp_ramp_axes=(2,),
                ),
                ActiveEdge("eq_y", 1, 2, (0, 0, 1), 1, frozenset({1, 2}), frozenset()),
            ),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            graph=graph,
        )
        assert solve_3d_deformation_diagnostic(inv_z_free, [sp_child]) == []

        # _find_directional_cut resolves interface room inside kept_sub_child back to sc_attach.
        sub_child = SolveTreeNode("kept_sc", TreeNodeType.BLOCK, frozenset({20}), (), _bridge_meta(11, 20, Direction.north, 1))
        shell_child = SolveTreeNode("shell", TreeNodeType.SERIES_LOOP, frozenset({10, 11, 12}), (sub_child,), _split_pair_meta(10, 12))
        cut_graph = LayoutGraph(
            rooms={v: _room(v) for v in (1, 2, 10, 11, 12, 20)},
            edges=_bidir_edges([
                (1, 10, Direction.east, 1),
                (10, 11, Direction.east, 1),
                (11, 12, Direction.east, 1),
                (12, 2, Direction.east, 1),
                (11, 20, Direction.north, 1),
            ]),
        )
        cut_res = _find_directional_cut(
            child=shell_child,
            s_rooms={20},
            t_rooms={12},
            direction=(1, 0, 0),
            parent_attach_rooms={1, 2},
            graph=cut_graph,
        )
        assert cut_res is not None
        side_s, side_t, *_rest = cut_res
        assert 11 in side_s and 12 in side_t
        # Overlapping resolved seeds cleanly return None.
        assert (
            _find_directional_cut(
                child=shell_child,
                s_rooms={20},
                t_rooms={11},
                direction=(1, 0, 0),
                parent_attach_rooms={1, 2},
                graph=cut_graph,
            )
            is None
        )

    def test_anchored_bridge_cut_subbox_outward_ray_unblocking(self) -> None:
        """Anchored BridgeCut resolves outward ray trapped inside an interior child sub-box."""
        from romutil.layout.geometry import BoundingBox3D
        from romutil.layout.ir import BridgeCut
        from romutil.layout.milp.tree import _try_resolve_severed_bridge_ray_blockage

        # External parent anchor 100 bridges East to 1; 100 also has an uncut outward South neighbor 200.
        # Child sub-box sits East of 1 and south enough to block 100's South ray unless shifted East.
        graph = LayoutGraph(
            rooms={v: _room(v) for v in (1, 10, 100, 200)},
            edges=_bidir_edges([
                (100, 1, Direction.east, 1),
                (100, 200, Direction.south, 1),
                (1, 10, Direction.east, 1),
            ]),
        )
        sub_child = SolveTreeNode(
            "sc_east",
            TreeNodeType.BLOCK,
            frozenset({10}),
            (),
            _bridge_meta(1, 10, Direction.east, 1),
        )
        sub_sol = NodeSolution(
            "sc_east",
            {10: Coord3D(0, 0, 0)},
            port_coordinates={1: Coord3D(1, 1, 0)},
            sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),),
        )
        anchored_bridge = SolveTreeNode(
            "br_anc",
            TreeNodeType.BLOCK,
            frozenset({1}),
            (sub_child,),
            {
                "cut_type": CutType.BRIDGE,
                "bridge_edge": (100, 1),
                "direction": int(Direction.east),
                "weight": 1,
                "anchor_vnum": 100,
                "cut_contract": BridgeCut((100, 1), int(Direction.east), 1, anchor_vnum=100),
            },
        )
        blocked_sol = NodeSolution(
            "br_anc",
            {1: Coord3D(1, 1, 0)},
            port_coordinates={100: Coord3D(0, 1, 0)},
            metadata={
                "child_offsets": {"sc_east": Coord3D(0, 0, 0)},
                "child_sub_boxes": {"sc_east": (BoundingBox3D(0, 0, 0, 0, 0, 0),)},
                "all_room_coordinates": {1: Coord3D(1, 1, 0), 10: Coord3D(0, 0, 0), 100: Coord3D(0, 1, 0)},
            },
        )
        resolved = _try_resolve_severed_bridge_ray_blockage(
            node=anchored_bridge,
            node_sol=blocked_sol,
            child_solutions_map={"sc_east": sub_sol},
            graph=graph,
            options=LayoutOptions(timeout_seconds=10),
        )
        assert resolved is not None
        p_anc = resolved.port_coordinates[100]
        sb_off = resolved.metadata["child_offsets"]["sc_east"]
        for sb in resolved.metadata["child_sub_boxes"]["sc_east"]:
            # South ray (-Y) from 100 must no longer intersect sc_east's sub-box.
            assert not (
                sb_off.y + sb.min_y < p_anc.y
                and sb_off.x + sb.min_x <= p_anc.x <= sb_off.x + sb.max_x
            )


class TestInfeasibilityReactiveDiagnosticSplit:
    """Tests for 3D deformation diagnostic splitting triggered on LayoutInfeasibleError."""

    def test_infeasible_parent_invokes_3d_diagnostic_and_splits_rigid_multifloor_child(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """HierarchicalTreeSolver invokes solve_3d_deformation_diagnostic on LayoutInfeasibleError to split a rigid multi-floor child."""
        import romutil.layout.milp.tree as tree_mod

        rooms = {v: _room(v) for v in (1, 2, 20, 21, 3, 4, 10, 11)}
        pairs = [
            # Child 2-cut bridge: 1 -Up-> 2 -E-> 20 -D-> 21 -N-> 3 -Up-> 4
            # (vertical boundary attachments cannot Z-shear, forcing z(4) - z(1) >= +1).
            (1, 2, Direction.up, 1),
            (2, 20, Direction.east, 1),
            (20, 21, Direction.down, 1),
            (21, 3, Direction.north, 1),
            (3, 4, Direction.up, 1),
            # Rigid planar parent track forces z(4) == z(1) even at Stage 3.
            (1, 10, Direction.north, 1),
            (10, 11, Direction.east, 1),
            (11, 4, Direction.south, 1),
        ]
        graph = LayoutGraph(rooms=rooms, edges=_bidir_edges(pairs))
        simplified = SimplifiedGraph(graph=graph, corridors=(), severed_chords=())

        child_sp = SolveTreeNode(
            node_id="sp_multifloor",
            node_type=TreeNodeType.SERIES_LOOP,
            rooms=frozenset({2, 20, 21, 3}),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "cut_contract": SplitPairCut(poles=(1, 4)),
                "boundary_ports": (1, 4),
            },
        )
        root = SolveTreeNode(
            node_id="root",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 4, 10, 11}),
            children=(child_sp,),
        )
        tree = SolveTree(root=root, components=(root,), graph=graph)

        orig_diag = tree_mod.solve_3d_deformation_diagnostic
        diag_calls: list[list[tuple[str, set[int], set[int], tuple[int, int, int]]]] = []

        def _spy_diag(*args: object, **kwargs: object):
            res = orig_diag(*args, **kwargs)  # type: ignore[arg-type]
            diag_calls.append(res)
            return res

        monkeypatch.setattr(tree_mod, "solve_3d_deformation_diagnostic", _spy_diag)

        opts = LayoutOptions(timeout_seconds=10)
        tree_sol = HierarchicalTreeSolver().solve_tree(tree, opts)
        assembled = HierarchicalLayoutAssembler().assemble(tree, tree_sol, simplified, opts)

        assert assembled.diagnostics.status == SolverStatus.OPTIMAL
        assert diag_calls, "Expected solve_3d_deformation_diagnostic to be invoked on LayoutInfeasibleError"
        assert any(
            req[0] == "sp_multifloor" and req[3] == (0, 0, 1)
            for batch in diag_calls
            for req in batch
        )
        assert_zero_coordinate_collisions(assembled)
        assert assembled.coordinates[20].z - assembled.coordinates[3].z >= 2
        assert assembled.coordinates[4].z == assembled.coordinates[1].z

    def test_infeasible_parent_reraises_when_3d_diagnostic_finds_no_split(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When solve_3d_deformation_diagnostic yields no valid splits, LayoutInfeasibleError still propagates."""
        import romutil.layout.milp.tree as tree_mod

        rooms = {v: _room(v) for v in (1, 2, 20, 21, 3, 4, 10, 11)}
        pairs = [
            (1, 2, Direction.up, 1),
            (2, 20, Direction.east, 1),
            (20, 21, Direction.down, 1),
            (21, 3, Direction.north, 1),
            (3, 4, Direction.up, 1),
            (1, 10, Direction.north, 1),
            (10, 11, Direction.east, 1),
            (11, 4, Direction.south, 1),
        ]
        graph = LayoutGraph(rooms=rooms, edges=_bidir_edges(pairs))
        child_sp = SolveTreeNode(
            node_id="sp_multifloor",
            node_type=TreeNodeType.SERIES_LOOP,
            rooms=frozenset({2, 20, 21, 3}),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "cut_contract": SplitPairCut(poles=(1, 4)),
                "boundary_ports": (1, 4),
            },
        )
        root = SolveTreeNode(
            node_id="root",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 4, 10, 11}),
            children=(child_sp,),
        )
        tree = SolveTree(root=root, components=(root,), graph=graph)

        monkeypatch.setattr(tree_mod, "solve_3d_deformation_diagnostic", lambda **_kw: [])
        with pytest.raises(LayoutInfeasibleError):
            HierarchicalTreeSolver().solve_tree(tree, LayoutOptions(timeout_seconds=10))

    def test_stage3_z_shear_recovery_triggers_transverse_shear_split(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Horizontal ext_* Z-slack solves in Stage 3 and reactive shear diagnostic splits the child to eliminate shear."""
        import romutil.layout.milp.reactive_split as rs_mod
        import romutil.layout.milp.tree as tree_mod

        rooms = {v: _room(v) for v in (1, 2, 3, 4, 10, 11, 12, 13, 14)}
        pairs = [
            (1, 2, Direction.east, 1),
            (2, 3, Direction.up, 1),
            (3, 4, Direction.east, 1),
            (1, 10, Direction.north, 1),
            (10, 11, Direction.up, 1),
            (11, 12, Direction.up, 1),
            (12, 13, Direction.east, 1),
            (13, 14, Direction.east, 1),
            (14, 4, Direction.south, 1),
        ]
        graph = LayoutGraph(rooms=rooms, edges=_bidir_edges(pairs))
        simplified = SimplifiedGraph(graph=graph, corridors=(), severed_chords=())
        child_sp = SolveTreeNode(
            node_id="sp_multifloor",
            node_type=TreeNodeType.SERIES_LOOP,
            rooms=frozenset({2, 3}),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "cut_contract": SplitPairCut(poles=(1, 4)),
                "boundary_ports": (1, 4),
            },
        )
        root = SolveTreeNode(
            node_id="root",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 4, 10, 11, 12, 13, 14}),
            children=(child_sp,),
        )
        tree = SolveTree(root=root, components=(root,), graph=graph)

        shear_batches: list[list[tuple[ActiveEdge, int, int]]] = []
        diag_calls: list[list[tuple[str, set[int], set[int], tuple[int, int, int]]]] = []
        orig_detect = tree_mod.detect_planar_transverse_shear
        orig_diag = rs_mod.solve_3d_deformation_diagnostic

        def _spy_detect(*args: object, **kwargs: object):
            res = orig_detect(*args, **kwargs)  # type: ignore[arg-type]
            shear_batches.append(res)
            return res

        def _spy_diag(*args: object, **kwargs: object):
            res = orig_diag(*args, **kwargs)  # type: ignore[arg-type]
            diag_calls.append(res)
            return res

        monkeypatch.setattr(tree_mod, "detect_planar_transverse_shear", _spy_detect)
        monkeypatch.setattr(rs_mod, "solve_3d_deformation_diagnostic", _spy_diag)

        opts = LayoutOptions(timeout_seconds=10)
        tree_sol = HierarchicalTreeSolver().solve_tree(tree, opts)
        assembled = HierarchicalLayoutAssembler().assemble(tree, tree_sol, simplified, opts)

        assert assembled.diagnostics.status == SolverStatus.OPTIMAL
        assert shear_batches and shear_batches[0]
        assert any(axis == 2 for _edge, axis, _mag in shear_batches[0])
        assert shear_batches[-1] == []
        assert diag_calls and any(
            req[0] == "sp_multifloor" and req[3] == (0, 0, 1)
            for batch in diag_calls
            for req in batch
        )
        assert_zero_coordinate_collisions(assembled)
        assert assembled.coordinates[3].z - assembled.coordinates[2].z >= 2
        assert assembled.coordinates[12].z - assembled.coordinates[1].z >= 2


class TestSpSpanZSlackInDiagnostic:
    """Tests for 3D Z transverse slack parity on sp_span edges in deformation diagnostic."""

    def test_horizontal_sp_span_z_slack_allows_3d_diagnostic_to_identify_split(
        self,
    ) -> None:
        child = SolveTreeNode(
            node_id="child_sp",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({2, 20, 3}),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "cut_contract": SplitPairCut(poles=(1, 4)),
            },
        )
        child_sol = NodeSolution(
            node_id="child_sp",
            local_coordinates={
                2: Coord3D(0, 0, 0),
                20: Coord3D(1, 0, 0),
                3: Coord3D(1, 0, 1),
            },
            sub_boxes=(BoundingBox3D(0, 1, 0, 0, 0, 1),),
            port_coordinates={
                2: Coord3D(0, 0, 0),
                3: Coord3D(1, 0, 1),
            },
        )
        root = SolveTreeNode(
            node_id="root",
            node_type=TreeNodeType.SPLIT_PAIR_CONTAINER,
            rooms=frozenset({1, 4, 10, 11, 12, 13, 14, 15}),
            children=(child,),
        )
        graph = LayoutGraph(
            rooms={v: _room(v) for v in [1, 2, 20, 3, 4, 10, 11, 12, 13, 14, 15]},
            edges=(
                LayoutEdge(src=1, dst=2, direction=int(Direction.east), weight=1),
                LayoutEdge(src=2, dst=20, direction=int(Direction.east), weight=1),
                LayoutEdge(src=20, dst=3, direction=int(Direction.up), weight=1),
                LayoutEdge(src=3, dst=4, direction=int(Direction.east), weight=1),
            ),
        )
        inv = ClusterInventory(
            node=root,
            rooms=(1, 4, 10, 11, 12, 13, 14, 15),
            children=(child,),
            child_solutions={"child_sp": child_sol},
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge(
                    edge_id="sp_span_1_4",
                    src=1,
                    dst=4,
                    direction=(1, 0, 0),
                    min_length=1,
                    associated_rooms=frozenset({1, 4}),
                    associated_children=frozenset({"child_sp"}),
                    allow_transverse_slack=True,
                ),
                ActiveEdge(
                    edge_id="ext_child_sp_1_2",
                    src=1,
                    dst=("child_sp", 2),
                    direction=(1, 0, 0),
                    min_length=1,
                    associated_rooms=frozenset({1, 2}),
                    associated_children=frozenset({"child_sp"}),
                    allow_transverse_slack=True,
                ),
                ActiveEdge(
                    edge_id="ext_child_sp_3_4",
                    src=("child_sp", 3),
                    dst=4,
                    direction=(1, 0, 0),
                    min_length=1,
                    associated_rooms=frozenset({3, 4}),
                    associated_children=frozenset({"child_sp"}),
                    allow_transverse_slack=True,
                ),
                ActiveEdge(
                    edge_id="p_1_10",
                    src=1,
                    dst=10,
                    direction=(0, 1, 0),
                    min_length=1,
                    associated_rooms=frozenset({1, 10}),
                    associated_children=frozenset(),
                    allow_transverse_slack=False,
                ),
                ActiveEdge(
                    edge_id="p_10_11",
                    src=10,
                    dst=11,
                    direction=(0, 0, 1),
                    min_length=1,
                    associated_rooms=frozenset({10, 11}),
                    associated_children=frozenset(),
                    allow_transverse_slack=False,
                ),
                ActiveEdge(
                    edge_id="p_11_12",
                    src=11,
                    dst=12,
                    direction=(0, 0, 1),
                    min_length=1,
                    associated_rooms=frozenset({11, 12}),
                    associated_children=frozenset(),
                    allow_transverse_slack=False,
                ),
                ActiveEdge(
                    edge_id="p_12_13",
                    src=12,
                    dst=13,
                    direction=(1, 0, 0),
                    min_length=1,
                    associated_rooms=frozenset({12, 13}),
                    associated_children=frozenset(),
                    allow_transverse_slack=False,
                ),
                ActiveEdge(
                    edge_id="p_13_14",
                    src=13,
                    dst=14,
                    direction=(1, 0, 0),
                    min_length=1,
                    associated_rooms=frozenset({13, 14}),
                    associated_children=frozenset(),
                    allow_transverse_slack=False,
                ),
                ActiveEdge(
                    edge_id="p_14_15",
                    src=14,
                    dst=15,
                    direction=(1, 0, 0),
                    min_length=1,
                    associated_rooms=frozenset({14, 15}),
                    associated_children=frozenset(),
                    allow_transverse_slack=False,
                ),
                ActiveEdge(
                    edge_id="p_15_4",
                    src=15,
                    dst=4,
                    direction=(0, -1, 0),
                    min_length=1,
                    associated_rooms=frozenset({15, 4}),
                    associated_children=frozenset(),
                    allow_transverse_slack=False,
                ),
            ),
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
        )
        reqs = solve_3d_deformation_diagnostic(inv, [child], graph=graph)
        assert reqs == [("child_sp", {2}, {3}, (0, 0, 1))]

        # Contrast: without allow_transverse_slack on sp_span_1_4, Z cannot deform
        # so the diagnostic LP is infeasible under rigid Z=0.
        rigid_edges = (
            ActiveEdge(
                edge_id="sp_span_1_4",
                src=1,
                dst=4,
                direction=(1, 0, 0),
                min_length=1,
                associated_rooms=frozenset({1, 4}),
                associated_children=frozenset({"child_sp"}),
                allow_transverse_slack=False,
            ),
            *inv.active_edges[1:],
        )
        inv_rigid = ClusterInventory(
            node=root,
            rooms=inv.rooms,
            children=inv.children,
            child_solutions=inv.child_solutions,
            boundary_ports=inv.boundary_ports,
            active_edges=rigid_edges,
            child_alignments=(),
            gateway_anchors={},
            aligned_children=frozenset(),
            equated_children=frozenset(),
        )
        assert solve_3d_deformation_diagnostic(inv_rigid, [child], graph=graph) == []


class TestSplitPairOpenRayRecovery:
    """Unit and tree-solver tests for reactive SplitPairCut outward-ray recovery."""

    def test_try_resolve_split_pair_ray_blockage_negative_cases(self) -> None:
        """Returns None for non-SplitPairCut nodes, empty ports, and unblocked rays."""
        from romutil.layout.milp.tree import _try_resolve_split_pair_ray_blockage

        rooms = {v: _room(v) for v in (1, 2, 3, 4, 20)}
        graph = LayoutGraph(
            rooms=rooms,
            edges=_bidir_edges(
                [
                    (1, 2, Direction.east, 1),
                    (2, 3, Direction.north, 1),
                    (3, 4, Direction.east, 1),
                    (2, 20, Direction.east, 1),
                ]
            ),
        )
        opts = LayoutOptions(timeout_seconds=10)
        sol = NodeSolution(
            node_id="child",
            local_coordinates={2: Coord3D(0, 0, 0), 3: Coord3D(0, 1, 0)},
            port_coordinates={1: Coord3D(-1, 0, 0), 4: Coord3D(1, 1, 0)},
        )

        # Non-SplitPairCut node returns None immediately.
        art_node = SolveTreeNode(
            node_id="art",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({2, 3}),
            metadata={
                "cut_type": CutType.ARTICULATION_POINT,
                "cut_contract": ArticulationPointCut(anchor_vnum=1),
            },
        )
        assert _try_resolve_split_pair_ray_blockage(art_node, sol, {}, graph, opts) is None

        # SplitPairCut with no solved room/port coordinates returns None.
        empty_sp = SolveTreeNode(
            node_id="empty_sp",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset(),
            metadata={"cut_type": CutType.SPLIT_PAIR, "cut_contract": SplitPairCut(poles=(1, 4))},
        )
        empty_sol = NodeSolution(node_id="empty_sp", local_coordinates={}, port_coordinates={})
        assert _try_resolve_split_pair_ray_blockage(empty_sp, empty_sol, {}, graph, opts) is None

        # SplitPairCut whose outward east ray from room 2 is completely unobstructed returns None.
        clear_sp = SolveTreeNode(
            node_id="clear_sp",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({2, 3}),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "cut_contract": SplitPairCut(poles=(1, 4)),
                "boundary_ports": (1, 4),
            },
        )
        assert _try_resolve_split_pair_ray_blockage(clear_sp, sol, {}, graph, opts) is None

    def test_try_resolve_split_pair_ray_blockage_unblocks_interior_and_subbox_ray(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Re-solves SplitPairCut child when an interior room or descendant sub-box blocks a port ray."""
        import romutil.layout.milp.tree as tree_mod
        from romutil.layout.milp.tree import _try_resolve_split_pair_ray_blockage

        rooms = {v: _room(v) for v in (1, 2, 3, 4, 5, 20)}
        graph = LayoutGraph(
            rooms=rooms,
            edges=_bidir_edges(
                [
                    (1, 2, Direction.east, 1),
                    (2, 3, Direction.north, 1),
                    (3, 4, Direction.east, 1),
                    (3, 5, Direction.east, 1),
                    (2, 20, Direction.east, 1),
                ]
            ),
        )
        sp_node = SolveTreeNode(
            node_id="sp_blocked",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({2, 3, 5}),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "cut_contract": SplitPairCut(poles=(1, 4)),
                "boundary_ports": (1, 4),
            },
        )
        blocked_sol = NodeSolution(
            node_id="sp_blocked",
            local_coordinates={
                2: Coord3D(0, 0, 0),
                3: Coord3D(0, 1, 0),
                5: Coord3D(2, 0, 0),
            },
            port_coordinates={1: Coord3D(-1, 0, 0), 4: Coord3D(1, 1, 0)},
        )
        captured: list[list[tuple[int, tuple[int, int, int], tuple[int, int]]]] = []
        sentinel = NodeSolution(
            node_id="sp_blocked",
            local_coordinates={
                2: Coord3D(0, 0, 0),
                3: Coord3D(0, 1, 0),
                5: Coord3D(1, 1, 0),
            },
            port_coordinates={1: Coord3D(-1, 0, 0), 4: Coord3D(1, 1, 0)},
        )

        def _fake_open_ray(
            *,
            blocked_port_rays: list[tuple[int, tuple[int, int, int], tuple[int, int]]],
            **_kw: object,
        ) -> NodeSolution:
            captured.append(list(blocked_port_rays))
            return sentinel

        monkeypatch.setattr(tree_mod, "_solve_with_open_ray_constraints", _fake_open_ray)
        opts = LayoutOptions(timeout_seconds=10)
        res = _try_resolve_split_pair_ray_blockage(sp_node, blocked_sol, {}, graph, opts)
        assert res is sentinel
        assert captured and any(port == 2 and d == (1, 0, 0) for port, d, _ext in captured[0])

        # Also exercise the derived sub_boxes ray-hit fallback when _is_ray_blocked_by_solution returns False.
        captured.clear()
        monkeypatch.setattr(tree_mod, "_is_ray_blocked_by_solution", lambda **_kw: False)
        subbox_sol = replace(
            blocked_sol,
            local_coordinates={
                2: Coord3D(0, 0, 0),
                3: Coord3D(0, 1, 0),
                5: Coord3D(1, 1, 0),
            },
            sub_boxes=(BoundingBox3D(min_x=2, max_x=3, min_y=0, max_y=0, min_z=0, max_z=0),),
        )
        res_sb = _try_resolve_split_pair_ray_blockage(sp_node, subbox_sol, {}, graph, opts)
        assert res_sb is sentinel
        assert captured and any(port == 2 and d == (1, 0, 0) for port, d, _ext in captured[0])

    @pytest.mark.parametrize("exc_kind", ["infeasible", "collision"])
    def test_solve_tree_reactive_split_loop_recovers_via_split_pair_ray_blockage(
        self, monkeypatch: pytest.MonkeyPatch, exc_kind: str
    ) -> None:
        """Reactive-split loop invokes SplitPairCut open-ray recovery and commits updated child solution."""
        import romutil.layout.milp.tree as tree_mod

        rooms = {v: _room(v) for v in (1, 2, 3, 4, 10, 11)}
        graph = LayoutGraph(
            rooms=rooms,
            edges=_bidir_edges(
                [
                    (1, 2, Direction.east, 1),
                    (2, 3, Direction.north, 1),
                    (3, 4, Direction.east, 1),
                    (1, 10, Direction.north, 1),
                    (10, 11, Direction.east, 1),
                    (11, 4, Direction.south, 1),
                ]
            ),
        )
        child_sp = SolveTreeNode(
            node_id="sp_child",
            node_type=TreeNodeType.SERIES_LOOP,
            rooms=frozenset({2, 3}),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "cut_contract": SplitPairCut(poles=(1, 4)),
                "boundary_ports": (1, 4),
            },
        )
        root = SolveTreeNode(
            node_id="root",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 4, 10, 11}),
            children=(child_sp,),
        )
        tree = SolveTree(root=root, components=(root,), graph=graph)

        real_solve_cluster = tree_mod.solve_cluster
        root_attempts = 0
        updated_child_sol = NodeSolution(
            node_id="sp_child",
            local_coordinates={2: Coord3D(0, 0, 0), 3: Coord3D(0, 2, 0)},
            port_coordinates={1: Coord3D(-1, 0, 0), 4: Coord3D(1, 2, 0)},
            metadata={"ray_fixed": True},
        )

        def _fake_solve_cluster(
            node: SolveTreeNode, *args: object, **kwargs: object
        ) -> NodeSolution:
            nonlocal root_attempts
            if node.node_id == "root":
                root_attempts += 1
                if root_attempts == 1:
                    if exc_kind == "infeasible":
                        raise LayoutInfeasibleError("blocked ray infeasible")
                    raise UnresolvableCollisionError("blocked ray collision", node_id="root")
                c_sols = kwargs.get("child_solutions")
                assert isinstance(c_sols, dict)
                assert c_sols["sp_child"] is updated_child_sol
                return NodeSolution(
                    node_id="root",
                    local_coordinates={
                        1: Coord3D(0, 0, 0),
                        4: Coord3D(2, 2, 0),
                        10: Coord3D(0, 1, 0),
                        11: Coord3D(2, 1, 0),
                    },
                    metadata={"child_offsets": {"sp_child": Coord3D(1, 0, 0)}},
                )
            return real_solve_cluster(node, *args, **kwargs)

        monkeypatch.setattr(tree_mod, "solve_cluster", _fake_solve_cluster)
        monkeypatch.setattr(tree_mod, "solve_3d_deformation_diagnostic", lambda **_kw: [])
        monkeypatch.setattr(tree_mod, "diagnose_unresolvable_collision", lambda *_a, **_kw: [])
        monkeypatch.setattr(
            tree_mod,
            "_try_resolve_split_pair_ray_blockage",
            lambda node, **_kw: updated_child_sol if node.node_id == "sp_child" else None,
        )

        tree_sol = HierarchicalTreeSolver().solve_tree(tree, LayoutOptions(timeout_seconds=10))
        assert root_attempts == 2
        assert tree_sol.node_solutions["sp_child"] is updated_child_sol

    def test_solve_tree_non_split_branch_recovers_and_propagates_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Non-split branch recovers via SplitPairCut ray re-solve and still raises if retry fails."""
        import romutil.layout.milp.tree as tree_mod

        rooms = {v: _room(v) for v in (1, 2, 4, 10)}
        graph = LayoutGraph(
            rooms=rooms,
            edges=_bidir_edges(
                [
                    (1, 2, Direction.east, 1),
                    (2, 4, Direction.east, 1),
                    (1, 10, Direction.north, 1),
                ]
            ),
        )
        child_sp = SolveTreeNode(
            node_id="sp_single",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({2}),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "cut_contract": SplitPairCut(poles=(1, 4)),
                "boundary_ports": (1, 4),
            },
        )
        root = SolveTreeNode(
            node_id="root",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 4, 10}),
            children=(child_sp,),
        )
        tree = SolveTree(root=root, components=(root,), graph=graph)

        real_solve_cluster = tree_mod.solve_cluster
        updated_child_sol = NodeSolution(
            node_id="sp_single",
            local_coordinates={2: Coord3D(0, 0, 0)},
            port_coordinates={1: Coord3D(-1, 0, 0), 4: Coord3D(1, 0, 0)},
            metadata={"ray_fixed": True},
        )
        attempts = 0
        fail_always = False

        def _fake_solve_cluster(
            node: SolveTreeNode, *args: object, **kwargs: object
        ) -> NodeSolution:
            nonlocal attempts
            if node.node_id == "root":
                attempts += 1
                if fail_always or attempts == 1:
                    raise LayoutInfeasibleError("blocked ray infeasible")
                c_sols = kwargs.get("child_solutions")
                assert isinstance(c_sols, dict)
                assert c_sols["sp_single"] is updated_child_sol
                return NodeSolution(
                    node_id="root",
                    local_coordinates={1: Coord3D(0, 0, 0), 4: Coord3D(2, 0, 0), 10: Coord3D(0, 1, 0)},
                    metadata={"child_offsets": {"sp_single": Coord3D(1, 0, 0)}},
                )
            return real_solve_cluster(node, *args, **kwargs)

        monkeypatch.setattr(tree_mod, "solve_cluster", _fake_solve_cluster)
        monkeypatch.setattr(
            tree_mod,
            "_try_resolve_split_pair_ray_blockage",
            lambda node, **_kw: updated_child_sol if node.node_id == "sp_single" else None,
        )

        # Recovery succeeds on retry and commits updated child solution.
        tree_sol = HierarchicalTreeSolver().solve_tree(tree, LayoutOptions(timeout_seconds=10))
        assert attempts == 2
        assert tree_sol.node_solutions["sp_single"] is updated_child_sol

        # If retry still raises LayoutInfeasibleError with no articulation child to unpack, propagate.
        attempts = 0
        fail_always = True
        with pytest.raises(LayoutInfeasibleError):
            HierarchicalTreeSolver().solve_tree(tree, LayoutOptions(timeout_seconds=10))
        assert attempts == 2

    def test_reactive_split_origin_allowed_and_plain_bridge_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """_try_resolve_split_pair_ray_blockage accepts is_split_pair_origin pieces and rejects plain BridgeCut nodes."""
        import romutil.layout.milp.tree as tree_mod

        rooms = {v: _room(v) for v in (1, 2, 3, 4)}
        graph = LayoutGraph(
            rooms=rooms,
            edges=_bidir_edges(
                [
                    (1, 2, Direction.east, 1),
                    (2, 3, Direction.east, 1),
                    (3, 4, Direction.east, 1),
                ]
            ),
        )
        # Reactively split piece with BridgeCut contract + reactive_split_origin
        origin_piece = SolveTreeNode(
            node_id="sp_origin_rs0",
            node_type=TreeNodeType.BLOCK,
            rooms=frozenset({2, 3}),
            metadata={
                **_bridge_meta(1, 2, Direction.east),
                "reactive_split_origin": "sp_root",
                "boundary_ports": (1, 4),
            },
        )
        # Plain BridgeCut without reactive_split_origin
        plain_bridge = SolveTreeNode(
            node_id="plain_bridge",
            node_type=TreeNodeType.BLOCK,
            rooms=frozenset({2, 3}),
            metadata=_bridge_meta(1, 2, Direction.east),
        )
        # Self-blocked ray: room 2 has outward West exit to 1, but room 3 sits West of 2 at (0, 0, 0)
        blocked_sol = NodeSolution(
            node_id="sp_origin_rs0",
            local_coordinates={2: Coord3D(1, 0, 0), 3: Coord3D(0, 0, 0)},
            port_coordinates={1: Coord3D(0, 0, 0), 4: Coord3D(2, 0, 0)},
        )
        fixed_sol = NodeSolution(
            node_id="sp_origin_rs0",
            local_coordinates={2: Coord3D(0, 0, 0), 3: Coord3D(1, 0, 0)},
            port_coordinates={1: Coord3D(-1, 0, 0), 4: Coord3D(2, 0, 0)},
        )
        captured: dict[str, object] = {}

        def _fake_open_ray(**kwargs: object) -> NodeSolution:
            captured["node_id"] = kwargs["node"].node_id  # type: ignore[attr-defined]
            return fixed_sol

        monkeypatch.setattr(tree_mod, "_solve_with_open_ray_constraints", _fake_open_ray)

        assert is_split_pair_origin(origin_piece) is True
        res = tree_mod._try_resolve_split_pair_ray_blockage(
            node=origin_piece,
            node_sol=blocked_sol,
            child_solutions_map={},
            graph=graph,
            options=LayoutOptions(timeout_seconds=10),
        )
        assert res is fixed_sol
        assert captured["node_id"] == "sp_origin_rs0"

        assert is_split_pair_origin(plain_bridge) is False
        assert (
            tree_mod._try_resolve_split_pair_ray_blockage(
                node=plain_bridge,
                node_sol=replace(blocked_sol, node_id="plain_bridge"),
                child_solutions_map={},
                graph=graph,
                options=LayoutOptions(timeout_seconds=10),
            )
            is None
        )

    def test_self_blocked_corridor_child_descends_zero_room_wrapper_before_split(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Self-intersecting corridor_child collision unblocks a 0-room SplitPairCut wrapper via its grandchild before splitting."""
        import romutil.layout.milp.tree as tree_mod

        rooms = {v: _room(v) for v in (1, 2, 3, 4, 10, 11)}
        graph = LayoutGraph(
            rooms=rooms,
            edges=_bidir_edges(
                [
                    (1, 2, Direction.east, 1),
                    (2, 3, Direction.east, 1),
                    (3, 4, Direction.east, 1),
                    (1, 10, Direction.north, 1),
                    (10, 11, Direction.east, 1),
                ]
            ),
        )
        grandchild = SolveTreeNode(
            node_id="sp_gc",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({2, 3}),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "cut_contract": SplitPairCut(poles=(1, 4)),
                "boundary_ports": (1, 4),
            },
        )
        wrapper = SolveTreeNode(
            node_id="sp_wrap",
            node_type=TreeNodeType.SPLIT_PAIR_CONTAINER,
            rooms=frozenset(),
            children=(grandchild,),
            metadata={
                "cut_type": CutType.SPLIT_PAIR,
                "cut_contract": SplitPairCut(poles=(1, 4)),
                "boundary_ports": (1, 4),
            },
        )
        root = SolveTreeNode(
            node_id="root",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 4, 10, 11}),
            children=(wrapper,),
        )
        tree = SolveTree(root=root, components=(root,), graph=graph)

        real_solve_cluster = tree_mod.solve_cluster
        diag_calls = 0
        root_attempts = 0
        fixed_gc_sol = NodeSolution(
            node_id="sp_gc",
            local_coordinates={2: Coord3D(0, 0, 0), 3: Coord3D(1, 0, 0)},
            port_coordinates={1: Coord3D(-1, 0, 0), 4: Coord3D(2, 0, 0)},
            metadata={"gc_fixed": True},
        )
        fixed_wrap_sol = NodeSolution(
            node_id="sp_wrap",
            local_coordinates={},
            port_coordinates={1: Coord3D(-1, 0, 0), 4: Coord3D(2, 0, 0)},
            metadata={
                "wrap_fixed": True,
                "all_room_coordinates": {2: Coord3D(0, 0, 0), 3: Coord3D(1, 0, 0)},
            },
        )

        def _fake_solve_cluster(
            node: SolveTreeNode, *args: object, **kwargs: object
        ) -> NodeSolution:
            nonlocal root_attempts
            if node.node_id == "sp_wrap":
                c_sols = kwargs.get("child_solutions")
                if isinstance(c_sols, dict) and c_sols.get("sp_gc") is fixed_gc_sol:
                    return fixed_wrap_sol
                return NodeSolution(
                    node_id="sp_wrap",
                    local_coordinates={},
                    port_coordinates={1: Coord3D(-1, 0, 0), 4: Coord3D(2, 0, 0)},
                    metadata={"all_room_coordinates": {2: Coord3D(0, 0, 0), 3: Coord3D(1, 0, 0)}},
                )
            if node.node_id == "root":
                root_attempts += 1
                if root_attempts == 1:
                    inv_err = ClusterInventory(
                        node=root,
                        rooms=(1, 4, 10, 11),
                        children=(wrapper,),
                        child_solutions={"sp_wrap": fixed_wrap_sol},
                        boundary_ports=frozenset(),
                        active_edges=(
                            ActiveEdge(
                                "e_self",
                                ("sp_wrap", 2),
                                1,
                                (-1, 0, 0),
                                1,
                                frozenset({1}),
                                frozenset({"sp_wrap"}),
                            ),
                        ),
                        child_alignments=(),
                        gateway_anchors={},
                        aligned_children=frozenset(),
                        equated_children=frozenset(),
                        graph=graph,
                    )
                    viol = ClearanceViolation(
                        category="corridor_child",
                        item_a=0,
                        item_b=("sp_wrap", 0),
                        description="self-blocked corridor intersects wrapper sub-box",
                        overlap_volume=1,
                    )
                    raise UnresolvableCollisionError(
                        "self-blocked",
                        node_id="root",
                        collisions=(viol,),
                        colliding_entities=(("child", "sp_wrap"),),
                        inventory=inv_err,
                    )
                c_sols = kwargs.get("child_solutions")
                assert isinstance(c_sols, dict)
                assert c_sols["sp_wrap"] is fixed_wrap_sol
                return NodeSolution(
                    node_id="root",
                    local_coordinates={
                        1: Coord3D(0, 0, 0),
                        4: Coord3D(3, 0, 0),
                        10: Coord3D(0, 1, 0),
                        11: Coord3D(1, 1, 0),
                    },
                    metadata={"child_offsets": {"sp_wrap": Coord3D(1, 0, 0)}},
                )
            return real_solve_cluster(node, *args, **kwargs)

        def _fake_diag(*_args: object, **_kwargs: object) -> list:
            nonlocal diag_calls
            diag_calls += 1
            return []

        monkeypatch.setattr(tree_mod, "solve_cluster", _fake_solve_cluster)
        monkeypatch.setattr(tree_mod, "diagnose_unresolvable_collision", _fake_diag)
        monkeypatch.setattr(
            tree_mod,
            "_try_resolve_split_pair_ray_blockage",
            lambda node, **_kw: fixed_gc_sol if node.node_id == "sp_gc" else None,
        )

        tree_sol = HierarchicalTreeSolver().solve_tree(tree, LayoutOptions(timeout_seconds=10))
        assert root_attempts == 2
        assert diag_calls == 0  # resolved self-blocked wrapper BEFORE calling reactive split diagnostic
        assert tree_sol.node_solutions["sp_wrap"] is fixed_wrap_sol
        assert tree_sol.node_solutions["sp_gc"] is fixed_gc_sol



class TestSurfaceBridgeOpenRayRecovery:
    """Verify 2D surface and elevated-building open-ray recovery on horizontal BridgeCut gateways."""

    @staticmethod
    def _troom(vnum: int, terrain: object) -> Room:
        return Room(vnum=vnum, name=f"Room {vnum}", description="Test room.", terrain=terrain)  # type: ignore[arg-type]

    def test_surface_bridge_ray_shifts_elevated_surface_off_gateway_ray(self) -> None:
        from romutil.layout.milp.tree import _try_resolve_surface_bridge_ray_blockage
        from romutil.models import TerrainType

        # BridgeCut child attached north of room 1 via 1 --north--> 2.
        # Inside child: 2 --east--> 3 --up--> 4 --south--> 5 --west--> 6 places surface room 6 at (0,0,1)
        # strictly on port 2's (0,1,0) south 2D XY ray! Re-solving stretches 2->3 east so 6 clears x=0.
        rooms = {
            1: self._troom(1, TerrainType.FOREST),
            2: self._troom(2, TerrainType.FOREST),
            3: self._troom(3, TerrainType.FOREST),
            4: self._troom(4, TerrainType.MOUNTAIN),
            5: self._troom(5, TerrainType.MOUNTAIN),
            6: self._troom(6, TerrainType.CITY),
        }
        edges = _bidir_edges(
            [
                (1, 2, Direction.north, 1),
                (2, 3, Direction.east, 1),
                (3, 4, Direction.up, 1),
                (4, 5, Direction.south, 1),
                (5, 6, Direction.west, 1),
            ]
        )
        graph = LayoutGraph(rooms=rooms, edges=edges)
        node = SolveTreeNode(
            node_id="surf_br",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({2, 3, 4, 5, 6}),
            metadata={
                "cut_type": CutType.BRIDGE,
                "cut_contract": BridgeCut(
                    bridge_edge=(1, 2), direction=int(Direction.north), anchor_vnum=1
                ),
            },
        )
        blocked_sol = NodeSolution(
            node_id="surf_br",
            local_coordinates={
                2: Coord3D(0, 1, 0),
                3: Coord3D(1, 1, 0),
                4: Coord3D(1, 1, 1),
                5: Coord3D(1, 0, 1),
                6: Coord3D(0, 0, 1),
            },
        )
        resolved = _try_resolve_surface_bridge_ray_blockage(
            node=node,
            node_sol=blocked_sol,
            child_solutions_map={},
            graph=graph,
            options=LayoutOptions(timeout_seconds=10, surface_separation=True),
        )
        assert resolved is not None
        assert resolved.local_coordinates[6].x > resolved.local_coordinates[2].x
        assert resolved.local_coordinates[3].y == resolved.local_coordinates[2].y

    def test_surface_bridge_ray_shifts_elevated_building_off_gateway_ray(self) -> None:
        from romutil.layout.milp.tree import _try_resolve_surface_bridge_ray_blockage
        from romutil.models import TerrainType

        rooms = {
            1: self._troom(1, TerrainType.FOREST),
            2: self._troom(2, TerrainType.FOREST),
            3: self._troom(3, TerrainType.FOREST),
            4: self._troom(4, TerrainType.MOUNTAIN),
            5: self._troom(5, TerrainType.MOUNTAIN),
            6: self._troom(6, TerrainType.INSIDE),  # ground_inside via horizontal edge 5->6
        }
        edges = _bidir_edges(
            [
                (1, 2, Direction.north, 1),
                (2, 3, Direction.east, 1),
                (3, 4, Direction.up, 1),
                (4, 5, Direction.south, 1),
                (5, 6, Direction.west, 1),
            ]
        )
        graph = LayoutGraph(rooms=rooms, edges=edges)
        node = SolveTreeNode(
            node_id="bldg_br",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({2, 3, 4, 5, 6}),
            metadata={
                "cut_type": CutType.BRIDGE,
                "cut_contract": BridgeCut(
                    bridge_edge=(1, 2), direction=int(Direction.north), anchor_vnum=1
                ),
            },
        )
        # Room 6 (ground_inside, z=1) sits at (0, -1, 1) directly over port 2's south 2D XY ray!
        blocked_sol = NodeSolution(
            node_id="bldg_br",
            local_coordinates={
                2: Coord3D(0, 1, 0),
                3: Coord3D(1, 1, 0),
                4: Coord3D(1, 1, 1),
                5: Coord3D(1, 0, 1),
                6: Coord3D(0, 0, 1),
            },
        )
        resolved = _try_resolve_surface_bridge_ray_blockage(
            node=node,
            node_sol=blocked_sol,
            child_solutions_map={},
            graph=graph,
            options=LayoutOptions(timeout_seconds=10, surface_separation=True),
        )
        assert resolved is not None
        assert resolved.local_coordinates[6].x > resolved.local_coordinates[2].x

    def test_surface_bridge_ray_negative_guards_return_none(self) -> None:
        from romutil.layout.milp.tree import _try_resolve_surface_bridge_ray_blockage
        from romutil.models import TerrainType

        rooms = {
            1: self._troom(1, TerrainType.FOREST),
            2: self._troom(2, TerrainType.FOREST),
            3: self._troom(3, TerrainType.FOREST),
        }
        edges = _bidir_edges([(1, 2, Direction.north, 1), (2, 3, Direction.east, 1)])
        graph = LayoutGraph(rooms=rooms, edges=edges)
        node = SolveTreeNode(
            node_id="br",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({2, 3}),
            metadata={
                "cut_type": CutType.BRIDGE,
                "cut_contract": BridgeCut(
                    bridge_edge=(1, 2), direction=int(Direction.north), anchor_vnum=1
                ),
            },
        )
        sol = NodeSolution(node_id="br", local_coordinates={2: Coord3D(0, 0, 0), 3: Coord3D(1, 0, 0)})

        # surface_separation=False -> None
        assert (
            _try_resolve_surface_bridge_ray_blockage(
                node, sol, {}, graph, LayoutOptions(surface_separation=False)
            )
            is None
        )
        # Unblocked ray -> None
        assert (
            _try_resolve_surface_bridge_ray_blockage(
                node, sol, {}, graph, LayoutOptions(surface_separation=True)
            )
            is None
        )
        # Vertical BridgeCut -> None
        v_node = SolveTreeNode(
            node_id="v_br",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({2, 3}),
            metadata={
                "cut_type": CutType.BRIDGE,
                "cut_contract": BridgeCut(
                    bridge_edge=(1, 2), direction=int(Direction.up), anchor_vnum=1
                ),
            },
        )
        assert _try_resolve_surface_bridge_ray_blockage(v_node, sol, {}, graph, None) is None
        # Non-surface bridge -> None
        ns_graph = LayoutGraph(
            rooms={v: self._troom(v, TerrainType.INSIDE) for v in (1, 2, 3)},
            edges=edges,
        )
        assert _try_resolve_surface_bridge_ray_blockage(node, sol, {}, ns_graph, None) is None
        # Zero-shear-locked ray (5 forced directly above port 2 on X/Y via UP edge) -> None
        lock_rooms = {
            1: self._troom(1, TerrainType.FOREST),
            2: self._troom(2, TerrainType.FOREST),
            5: self._troom(5, TerrainType.MOUNTAIN),
        }
        lock_graph = LayoutGraph(
            rooms=lock_rooms,
            edges=_bidir_edges([(1, 2, Direction.north, 1), (2, 5, Direction.up, 1)]),
        )
        lock_node = SolveTreeNode(
            node_id="lock_br",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({2, 5}),
            metadata={
                "cut_type": CutType.BRIDGE,
                "cut_contract": BridgeCut(
                    bridge_edge=(1, 2), direction=int(Direction.north), anchor_vnum=1
                ),
            },
        )
        lock_sol = NodeSolution(
            node_id="lock_br",
            local_coordinates={2: Coord3D(0, 0, 0), 5: Coord3D(0, 0, 1)},
        )
        assert _try_resolve_surface_bridge_ray_blockage(lock_node, lock_sol, {}, lock_graph, None) is None

    def test_is_ray_blocked_by_all_room_coordinates_corridor_cell(self) -> None:
        from romutil.layout.milp.tree import _is_ray_blocked_by_solution

        node = SolveTreeNode(node_id="art_node", node_type=TreeNodeType.SERIES_LOOP, rooms=frozenset({1}))
        graph = LayoutGraph(rooms={1: _room(1)}, edges=())
        origin = Coord3D(4, 4, 3)

        sol_blocked = NodeSolution(
            node_id="art_node",
            local_coordinates={1: origin},
            metadata={
                "all_room_coordinates": {
                    1: origin,
                    "corridor_10_20_1": Coord3D(4, 3, 3),
                }
            },
        )
        assert _is_ray_blocked_by_solution(
            node=node,
            node_sol=sol_blocked,
            anchor=1,
            origin=origin,
            ray_ext=(0, 0),
            direction=(0, -1, 0),
            graph=graph,
            room_extents={},
        )

        sol_clear = NodeSolution(
            node_id="art_node",
            local_coordinates={1: origin},
            metadata={
                "all_room_coordinates": {
                    1: origin,
                    "corridor_10_20_1": Coord3D(5, 3, 3),
                }
            },
        )
        assert not _is_ray_blocked_by_solution(
            node=node,
            node_sol=sol_clear,
            anchor=1,
            origin=origin,
            ray_ext=(0, 0),
            direction=(0, -1, 0),
            graph=graph,
            room_extents={},
        )


class TestReactiveSplitComponentAndSpeculativeGating:
    """Unit tests for connected-component splitting, corridor pruning, and speculative-round gating."""

    def test_split_side_connected_components_partitions_disconnected_and_preserves_shared_port(
        self,
    ) -> None:
        """Disconnected rooms on a cut side split into separate pieces unless linked via an un-severed parent port."""
        # Child rooms: {10, 11, 12} with 10 --N--> 11 and 10 --N--> 12; no edge between 11 and 12.
        # Splitting {10} vs {11, 12} along (0, 1, 0) severs (10,11) and (10,12), leaving 11 and 12 disconnected.
        edges_disc = _bidir_edges(
            [
                (1, 10, Direction.north, 1),
                (10, 11, Direction.north, 1),
                (10, 12, Direction.north, 1),
            ]
        )
        g_disc = LayoutGraph(rooms={v: _room(v) for v in (1, 10, 11, 12)}, edges=edges_disc)
        child = SolveTreeNode(
            node_id="c_disc",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({10, 11, 12}),
        )
        res_disc = split_child_along_direction(
            child=child,
            s_rooms={10},
            t_rooms={11, 12},
            direction=(0, 1, 0),
            parent_attach_rooms={1},
            graph=g_disc,
            split_tag="rs0",
        )
        assert res_disc is not None
        pieces_disc, unpacked_disc = res_disc
        assert unpacked_disc == []
        assert [p.node_id for p in pieces_disc] == [
            "c_disc__rs0_S",
            "c_disc__rs0_T",
            "c_disc__rs0_T_c1",
        ]
        assert pieces_disc[0].rooms == frozenset({10})
        assert pieces_disc[1].rooms == frozenset({11})
        assert pieces_disc[2].rooms == frozenset({12})
        # Each disconnected T component anchors via a BridgeCut back to room 10.
        assert isinstance(pieces_disc[1].cut_contract, BridgeCut)
        assert pieces_disc[1].cut_contract.anchor_vnum == 10
        assert isinstance(pieces_disc[2].cut_contract, BridgeCut)
        assert pieces_disc[2].cut_contract.anchor_vnum == 10

        # Negative: when 11 and 12 both connect to un-severed parent_attach_room 2, T stays one piece.
        edges_shared = _bidir_edges(
            [
                (1, 10, Direction.north, 1),
                (10, 11, Direction.north, 1),
                (10, 12, Direction.north, 1),
                (11, 2, Direction.east, 1),
                (12, 2, Direction.west, 1),
            ]
        )
        g_shared = LayoutGraph(rooms={v: _room(v) for v in (1, 2, 10, 11, 12)}, edges=edges_shared)
        res_shared = split_child_along_direction(
            child=child,
            s_rooms={10},
            t_rooms={11, 12},
            direction=(0, 1, 0),
            parent_attach_rooms={1, 2},
            graph=g_shared,
            split_tag="rs0",
        )
        assert res_shared is not None
        pieces_shared, _ = res_shared
        assert [p.node_id for p in pieces_shared] == ["c_disc__rs0_S", "c_disc__rs0_T"]
        assert pieces_shared[1].rooms == frozenset({11, 12})

    def test_resynthesize_split_child_excludes_parent_boundary_corridor_cells(self) -> None:
        """_resynthesize_split_child_solution omits synthetic corridor_ keys in parent boundary_corridor_cells while keeping real rooms and non-overlapping cells."""
        from romutil.layout.milp.tree import _resynthesize_split_child_solution

        orig_child = SolveTreeNode(
            node_id="orig_c",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({10, 11}),
        )
        piece_s = SolveTreeNode(
            node_id="orig_c__rs0_S",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({10}),
            metadata={
                "reactive_split_origin": "orig_c",
                "severed_bridge_edges": ((10, 11),),
            },
        )
        piece_t = SolveTreeNode(
            node_id="orig_c__rs0_T",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({11}),
            metadata={
                "reactive_split_origin": "orig_c",
                "severed_bridge_edges": ((10, 11),),
            },
        )
        # Inter-piece east edge 10 -> 11 spans (0,0,0) -> (4,0,0), creating corridor cells at x=1,2,3.
        # Mark (2,0,0) as a parent boundary corridor cell.
        g = LayoutGraph(
            rooms={10: _room(10), 11: _room(11)},
            edges=_bidir_edges([(10, 11, Direction.east, 1)]),
        )
        sol_s = NodeSolution(
            node_id="orig_c__rs0_S",
            local_coordinates={10: Coord3D(0, 0, 0)},
            metadata={
                "all_room_coordinates": {
                    10: Coord3D(0, 0, 0),
                    "corridor_99_98_1": Coord3D(2, 0, 0),
                    "corridor_99_98_2": Coord3D(0, 3, 0),
                }
            },
        )
        sol_t = NodeSolution(
            node_id="orig_c__rs0_T",
            local_coordinates={11: Coord3D(0, 0, 0)},
            metadata={"all_room_coordinates": {11: Coord3D(0, 0, 0)}},
        )
        parent_sol = NodeSolution(
            node_id="parent",
            local_coordinates={},
            metadata={
                "child_offsets": {
                    "orig_c__rs0_S": Coord3D(0, 0, 0),
                    "orig_c__rs0_T": Coord3D(4, 0, 0),
                },
                "boundary_corridor_cells": frozenset({Coord3D(2, 0, 0)}),
            },
        )
        res_sol, _, _ = _resynthesize_split_child_solution(
            orig_child=orig_child,
            pieces=[(piece_s, sol_s), (piece_t, sol_t)],
            parent_sol=parent_sol,
            solutions={},
            graph=g,
            unpacked_ids=set(),
        )
        all_coords = res_sol.metadata["all_room_coordinates"]
        assert all_coords[10] == Coord3D(0, 0, 0)
        assert all_coords[11] == Coord3D(4, 0, 0)
        assert "corridor_99_98_1" not in all_coords
        assert "corridor_10_11_2" not in all_coords
        assert all_coords["corridor_10_11_1"] == Coord3D(1, 0, 0)
        assert all_coords["corridor_10_11_3"] == Coord3D(3, 0, 0)
        assert all_coords["corridor_99_98_2"] == Coord3D(0, 3, 0)

        # Real int room key at the excluded coord is never dropped.
        sol_s_real = NodeSolution(
            node_id="orig_c__rs0_S",
            local_coordinates={10: Coord3D(0, 0, 0)},
            metadata={"all_room_coordinates": {10: Coord3D(2, 0, 0)}},
        )
        parent_sol_real = NodeSolution(
            node_id="parent",
            local_coordinates={},
            metadata={
                "child_offsets": {
                    "orig_c__rs0_S": Coord3D(0, 0, 0),
                    "orig_c__rs0_T": Coord3D(4, 0, 0),
                },
                "boundary_corridor_cells": frozenset({Coord3D(0, 0, 0)}),
            },
        )
        res_real, _, _ = _resynthesize_split_child_solution(
            orig_child=orig_child,
            pieces=[(piece_s, sol_s_real), (piece_t, sol_t)],
            parent_sol=parent_sol_real,
            solutions={},
            graph=g,
            unpacked_ids=set(),
        )
        assert res_real.metadata["all_room_coordinates"][10] == Coord3D(0, 0, 0)

    def test_solve_node_speculative_gating_and_stage2_abort_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Complex clusters gate iter0 planar escalation and fall back on speculative Stage-2 aborts without retrying normal deadlocks."""
        from romutil.layout.milp import tree as tree_mod
        from romutil.layout.milp.cluster import UnresolvableCollisionError
        from romutil.layout.milp.tree import HierarchicalTreeSolver

        extra_rooms = tuple(range(100, 120))
        g_big = LayoutGraph(
            rooms={v: _room(v) for v in (1, 10, 11, 2, *extra_rooms)},
            edges=_bidir_edges(
                [
                    (1, 10, Direction.north, 1),
                    (10, 11, Direction.east, 1),
                    (11, 2, Direction.south, 1),
                    (1, 2, Direction.east, 1),
                ]
            ),
        )
        child_big = SolveTreeNode(
            node_id="c_spec",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({10, 11}),
            metadata=_split_pair_meta(1, 2),
        )
        parent_big = SolveTreeNode(
            node_id="p_spec",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2, *extra_rooms}),
            children=(child_big,),
        )
        tree_big = SolveTree(root=parent_big, components=(parent_big,), graph=g_big)
        solver = HierarchicalTreeSolver()

        call_records: list[tuple[bool, frozenset[str] | None]] = []
        diag_calls = 0
        unres_calls = 0
        mode = {"exc": "infeasible"}

        orig_sc = tree_mod.solve_cluster

        def fake_sc(*args, **kwargs):
            node = kwargs.get("node") or args[0]
            if node.node_id == "p_spec":
                flag = kwargs.get("allow_iter0_planar_escalation", True)
                defer = kwargs.get("defer_sheared_polish_children")
                call_records.append((flag, defer))
                if mode["exc"] == "infeasible" and not flag:
                    raise LayoutInfeasibleError("iter0 stage0+1 infeasible")
                if mode["exc"] == "stage2_abort" and defer is not None:
                    raise UnresolvableCollisionError(
                        "stage2 churn",
                        node_id="p_spec",
                        collisions=(),
                        speculative_stage2_abort=True,
                    )
                if mode["exc"] == "normal_unres":
                    raise UnresolvableCollisionError(
                        "hard deadlock",
                        node_id="p_spec",
                        collisions=(),
                        speculative_stage2_abort=False,
                    )
                return NodeSolution(
                    node_id="p_spec",
                    local_coordinates={1: Coord3D(0, 0, 0), 2: Coord3D(1, 0, 0)},
                    metadata={"child_offsets": {"c_spec": Coord3D(0, 1, 0)}},
                )
            return orig_sc(*args, **kwargs)

        def fake_diag(**_kwargs):
            nonlocal diag_calls
            diag_calls += 1
            return []

        def fake_unres(*_args, **_kwargs):
            nonlocal unres_calls
            unres_calls += 1
            return []

        monkeypatch.setattr(tree_mod, "solve_cluster", fake_sc)
        monkeypatch.setattr(tree_mod, "solve_3d_deformation_diagnostic", fake_diag)
        monkeypatch.setattr(tree_mod, "diagnose_unresolvable_collision", fake_unres)

        # Positive 1: complex cluster passes allow_iter0_planar_escalation=False, runs 3D diag, falls back to True.
        sol = solver.solve_tree(tree_big, LayoutOptions())
        assert sol.node_solutions["p_spec"].node_id == "p_spec"
        assert diag_calls >= 1
        assert [r[0] for r in call_records] == [False, True]
        assert call_records[0][1] == frozenset({"c_spec"})

        # Positive 2: speculative_stage2_abort=True runs Trigger A1 and retries with defer=None and allow_iter0=True.
        call_records.clear()
        unres_calls = 0
        mode["exc"] = "stage2_abort"
        sol_abort = solver.solve_tree(tree_big, LayoutOptions())
        assert sol_abort.node_solutions["p_spec"].node_id == "p_spec"
        assert unres_calls >= 1
        assert call_records == [(False, frozenset({"c_spec"})), (True, None)]

        # Negative 1: normal UnresolvableCollisionError (speculative_stage2_abort=False) does NOT retry solve_cluster.
        call_records.clear()
        unres_calls = 0
        mode["exc"] = "normal_unres"
        with pytest.raises(UnresolvableCollisionError):
            solver.solve_tree(tree_big, LayoutOptions())
        assert unres_calls >= 1
        assert call_records == [(False, frozenset({"c_spec"}))]

        # Negative 2: small cluster (n_eff_round <= 20) keeps allow_iter0_planar_escalation=True and defer=None.
        g_small = LayoutGraph(
            rooms={v: _room(v) for v in (1, 10, 11, 2)},
            edges=_bidir_edges(
                [
                    (1, 10, Direction.north, 1),
                    (10, 11, Direction.east, 1),
                    (11, 2, Direction.south, 1),
                    (1, 2, Direction.east, 1),
                ]
            ),
        )
        parent_small = SolveTreeNode(
            node_id="p_spec",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2}),
            children=(child_big,),
        )
        tree_small = SolveTree(root=parent_small, components=(parent_small,), graph=g_small)
        call_records.clear()
        mode["exc"] = "ok"
        sol_small = solver.solve_tree(tree_small, LayoutOptions())
        assert sol_small.node_solutions["p_spec"].node_id == "p_spec"
        assert call_records == [(True, None)]

    def test_defer_sheared_polish_positive_and_negative_and_final_strip(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """defer_sheared_polish_children marks sheared rounds touching splittable children, skips zero/unrelated shear, and strips metadata on final polish."""
        from romutil.layout.milp import cluster as cluster_mod
        from romutil.layout.milp import tree as tree_mod
        from romutil.layout.milp.solver import SolvedClusterExtraction
        from romutil.layout.milp.tree import HierarchicalTreeSolver

        child_spl = SolveTreeNode(
            node_id="c_spl",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({10, 11}),
            metadata=_split_pair_meta(1, 2),
        )
        child_other = SolveTreeNode(
            node_id="c_other",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({20}),
        )
        parent = SolveTreeNode(
            node_id="p_def",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2}),
            children=(child_spl, child_other),
        )
        g = LayoutGraph(
            rooms={v: _room(v) for v in (1, 2, 10, 11, 20)},
            edges=_bidir_edges(
                [
                    (1, 10, Direction.north, 1),
                    (10, 11, Direction.east, 1),
                    (11, 2, Direction.south, 1),
                    (1, 2, Direction.east, 1),
                    (2, 20, Direction.east, 1),
                ]
            ),
        )
        child_sols = {
            "c_spl": NodeSolution(
                node_id="c_spl",
                local_coordinates={10: Coord3D(0, 0, 0), 11: Coord3D(1, 0, 0)},
                sub_boxes=(BoundingBox3D(0, 1, 0, 0, 0, 0),),
                port_coordinates={1: Coord3D(0, -1, 0), 2: Coord3D(1, -1, 0)},
            ),
            "c_other": NodeSolution(
                node_id="c_other",
                local_coordinates={20: Coord3D(0, 0, 0)},
                sub_boxes=(BoundingBox3D(0, 0, 0, 0, 0, 0),),
                port_coordinates={20: Coord3D(0, 0, 0)},
            ),
        }
        inv = inventory_cluster(node=parent, child_solutions=child_sols, graph=g)
        form = formulate_cluster_model(inv)
        ext = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 0)},
            raw_child_offsets={"c_spl": (0, 1, 0), "c_other": (2, 0, 0)},
            solver_status=SolverStatus.FEASIBLE,
        )

        # Negative: zero shear on all edges -> False
        assert not form.has_nonzero_planar_shear_for_children(ext, frozenset({"c_spl"}))

        # Positive: shear on north edge (1 -> c_spl.10) with x shifted by +1 -> True for c_spl, False for c_other
        ext_sheared = SolvedClusterExtraction(
            raw_parent_coords={1: (0, 0, 0), 2: (1, 0, 0)},
            raw_child_offsets={"c_spl": (1, 1, 0), "c_other": (2, 0, 0)},
            solver_status=SolverStatus.FEASIBLE,
        )
        assert form.has_nonzero_planar_shear_for_children(ext_sheared, frozenset({"c_spl"}))
        assert not form.has_nonzero_planar_shear_for_children(ext_sheared, frozenset({"c_other"}))

        # solve_cluster_with_cutting_planes sets deferred_sheared_polish only when slack_stage >= 2 and child matches.
        with monkeypatch.context() as mp:
            mp.setattr(
                cluster_mod,
                "solve_and_extract",
                MagicMock(side_effect=[LayoutInfeasibleError("s0"), ext_sheared]),
            )
            mp.setattr(cluster_mod, "detect_cluster_collisions", MagicMock(return_value=[]))
            res_pos = solve_cluster_with_cutting_planes(
                form,
                parent,
                options=LayoutOptions(timeout_seconds=10),
                defer_sheared_polish_children=frozenset({"c_spl"}),
            )
            assert res_pos.deferred_sheared_polish is True

            mp.setattr(
                cluster_mod,
                "solve_and_extract",
                MagicMock(side_effect=[LayoutInfeasibleError("s0"), ext_sheared, ext_sheared]),
            )
            res_neg = solve_cluster_with_cutting_planes(
                form,
                parent,
                options=LayoutOptions(timeout_seconds=10),
                defer_sheared_polish_children=frozenset({"c_other"}),
            )
            assert res_neg.deferred_sheared_polish is False

        # HierarchicalTreeSolver._solve_node runs one final un-deferred polish pass and strips _deferred_sheared_polish
        # on complex clusters (n_eff_round > 20).
        extra_rooms = tuple(range(100, 120))
        g_big = LayoutGraph(
            rooms={v: _room(v) for v in (1, 2, 10, 11, 20, *extra_rooms)},
            edges=_bidir_edges(
                [
                    (1, 10, Direction.north, 1),
                    (10, 11, Direction.east, 1),
                    (11, 2, Direction.south, 1),
                    (1, 2, Direction.east, 1),
                    (2, 20, Direction.east, 1),
                ]
            ),
        )
        parent_big = SolveTreeNode(
            node_id="p_def_big",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({1, 2, *extra_rooms}),
            children=(child_spl, child_other),
        )
        sc_calls: list[dict[str, object]] = []
        orig_sc = tree_mod.solve_cluster

        def fake_sc_tree(*args, **kwargs):
            node = kwargs.get("node") or args[0]
            if node.node_id == "p_def_big":
                sc_calls.append(dict(kwargs))
                if len(sc_calls) == 1:
                    return NodeSolution(
                        node_id="p_def_big",
                        local_coordinates={1: Coord3D(0, 0, 0), 2: Coord3D(1, 0, 0)},
                        metadata={
                            "child_offsets": {"c_spl": Coord3D(0, 1, 0), "c_other": Coord3D(2, 0, 0)},
                            "_deferred_sheared_polish": True,
                        },
                    )
                return NodeSolution(
                    node_id="p_def_big",
                    local_coordinates={1: Coord3D(0, 0, 0), 2: Coord3D(1, 0, 0)},
                    metadata={
                        "child_offsets": {"c_spl": Coord3D(0, 1, 0), "c_other": Coord3D(2, 0, 0)},
                    },
                )
            return orig_sc(*args, **kwargs)

        monkeypatch.setattr(tree_mod, "solve_cluster", fake_sc_tree)
        monkeypatch.setattr(tree_mod, "diagnose_transverse_shear", lambda **_kw: [])
        monkeypatch.setattr(tree_mod, "detect_planar_transverse_shear", lambda **_kw: [])
        final_sol = HierarchicalTreeSolver().solve_tree(
            SolveTree(root=parent_big, components=(parent_big,), graph=g_big), LayoutOptions()
        )
        assert len(sc_calls) == 2
        assert sc_calls[0].get("defer_sheared_polish_children") == frozenset({"c_spl"})
        assert "defer_sheared_polish_children" not in sc_calls[1]
        assert "_deferred_sheared_polish" not in final_sol.node_solutions["p_def_big"].metadata

        # Negative: small cluster (n_eff_round <= 20) does not pass defer_sheared_polish_children.
        sc_calls_small: list[dict[str, object]] = []

        def fake_sc_small(*args, **kwargs):
            node = kwargs.get("node") or args[0]
            if node.node_id == "p_def":
                sc_calls_small.append(dict(kwargs))
                return NodeSolution(
                    node_id="p_def",
                    local_coordinates={1: Coord3D(0, 0, 0), 2: Coord3D(1, 0, 0)},
                    metadata={
                        "child_offsets": {"c_spl": Coord3D(0, 1, 0), "c_other": Coord3D(2, 0, 0)},
                    },
                )
            return orig_sc(*args, **kwargs)

        monkeypatch.setattr(tree_mod, "solve_cluster", fake_sc_small)
        HierarchicalTreeSolver().solve_tree(
            SolveTree(root=parent, components=(parent,), graph=g), LayoutOptions()
        )
        assert len(sc_calls_small) == 1
        assert sc_calls_small[0].get("defer_sheared_polish_children") is None

    def test_repack_uncut_unpacked_nodes_preserves_intact_children_only(self) -> None:
        """_find_directional_cut re-packs intact unpacked 2-cut children while keeping cut or spanning children unpacked."""
        from romutil.layout.milp.reactive_split import _repack_uncut_unpacked_nodes

        # Positive: c_cut has severed edge (10, 11) inside it; c_intact ({20, 21}) lies cleanly on side T.
        g_pos = LayoutGraph(
            rooms={v: _room(v) for v in (1, 2, 10, 11, 20, 21, 30)},
            edges=_bidir_edges(
                [
                    (1, 10, Direction.north, 1),
                    (10, 11, Direction.east, 1),
                    (11, 2, Direction.south, 1),
                    (1, 20, Direction.north, 1),
                    (20, 21, Direction.east, 1),
                    (21, 30, Direction.east, 1),
                    (11, 30, Direction.north, 1),
                    (30, 2, Direction.south, 1),
                ]
            ),
        )
        c_cut = SolveTreeNode(
            node_id="c_cut",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({10, 11}),
            metadata=_split_pair_meta(1, 2),
        )
        c_intact = SolveTreeNode(
            node_id="c_intact",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({20, 21}),
            metadata=_split_pair_meta(1, 30),
        )
        # Directly test _repack_uncut_unpacked_nodes with both children unpacked and severed={(10, 11)}.
        _s_core, _t_core, _s_kids, _t_kids, rem_unpacked = _repack_uncut_unpacked_nodes(
            side_s_core={10},
            side_t_core={11, 20, 21, 30},
            children_s=[],
            children_t=[],
            subtree_s={10},
            subtree_t={11, 20, 21, 30},
            s_ext={1},
            t_ext={2},
            unpacked_nodes=[c_cut, c_intact],
            severed_edges={(10, 11)},
            graph=g_pos,
        )
        # c_intact has port 1 in s_ext (not in t_ext) -> must NOT repack when port crosses sides!
        assert [u.node_id for u in rem_unpacked] == ["c_cut", "c_intact"]

        # Positive case: c_intact ports ({11, 30}) are strictly inside side T core.
        g_clean = LayoutGraph(
            rooms={v: _room(v) for v in (1, 2, 10, 11, 20, 21, 30)},
            edges=_bidir_edges(
                [
                    (1, 10, Direction.north, 1),
                    (10, 11, Direction.east, 1),
                    (11, 20, Direction.north, 1),
                    (20, 21, Direction.east, 1),
                    (21, 30, Direction.south, 1),
                    (11, 30, Direction.east, 1),
                    (30, 2, Direction.south, 1),
                ]
            ),
        )
        c_intact_clean = SolveTreeNode(
            node_id="c_intact",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({20, 21}),
            metadata=_split_pair_meta(11, 30),
        )
        outer_clean = SolveTreeNode(
            node_id="outer_clean",
            node_type=TreeNodeType.RIGID_CLUSTER,
            rooms=frozenset({30}),
            children=(c_cut, c_intact_clean),
            metadata=_split_pair_meta(1, 2),
        )
        split_res = split_child_along_direction(
            child=outer_clean,
            s_rooms={10},
            t_rooms={30},
            direction=(1, 0, 0),
            parent_attach_rooms={1, 2},
            graph=g_clean,
            split_tag="rs0",
        )
        assert split_res is not None
        (piece_s, piece_t), unpacked = split_res
        assert [u.node_id for u in unpacked] == ["c_cut"]
        assert "c_intact" in {c.node_id for c in piece_t.children}
        assert not ({20, 21} & piece_t.rooms)
        assert {20, 21}.isdisjoint(piece_s.rooms)

        # Negative: severed edge touching a room inside c_intact keeps it unpacked.
        _sc, _tc, _sk, _tk, rem_touched = _repack_uncut_unpacked_nodes(
            side_s_core={10},
            side_t_core={11, 20, 21, 30},
            children_s=[],
            children_t=[],
            subtree_s={10},
            subtree_t={11, 20, 21, 30},
            s_ext={1},
            t_ext={2},
            unpacked_nodes=[c_cut, c_intact_clean],
            severed_edges={(10, 11), (10, 20)},
            graph=g_clean,
        )
        assert [u.node_id for u in rem_touched] == ["c_cut", "c_intact"]

        # Negative: c_intact spanning both sides stays unpacked.
        _sc2, _tc2, _sk2, _tk2, rem_span = _repack_uncut_unpacked_nodes(
            side_s_core={10, 20},
            side_t_core={11, 21, 30},
            children_s=[],
            children_t=[],
            subtree_s={10, 20},
            subtree_t={11, 21, 30},
            s_ext={1},
            t_ext={2},
            unpacked_nodes=[c_cut, c_intact_clean],
            severed_edges={(10, 11)},
            graph=g_clean,
        )
        assert [u.node_id for u in rem_span] == ["c_cut", "c_intact"]
