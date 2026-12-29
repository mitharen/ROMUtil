"""Comprehensive unit and integration tests for external room relationships."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET

import pytest

from romutil.cli import cli, main
from romutil.layout import (
    BridgeCut,
    ChainedSimplifier,
    HallwayCompactor,
    HierarchicalLayoutSolver,
    LayoutEdge,
    LayoutGraph,
    NodeSolution,
    SolveTree,
    SolveTreeNode,
    SplitPairCut,
    TreeNodeType,
    WarpSeverer,
    is_euclidean_satisfiable,
)
from romutil.layout.ir import bridge_cut_displacement
from romutil.layout.hierarchy.block_cut import BlockCutDecompositionPass
from romutil.layout.hierarchy.pipeline import (
    _attach_cross_component_severed_edges,
    _attach_warp_ramp_chords,
)
from romutil.layout.milp.inventory import (
    ActiveEdge,
    ClusterAxisConstraint,
    ClusterInventory,
    inventory_cluster,
)
from romutil.layout.milp.normalization import pack_world_root_components
from romutil.layout.milp.reactive_split import (
    _child_covered_exit_axes,
    solve_3d_deformation_diagnostic,
    split_child_along_direction,
)
from romutil.layout.milp.tree import _with_split_promoted_axis_constraints
from romutil.models import (
    TERRAIN_SCALES_1_1_2,
    AreaHeader,
    Direction,
    Exit,
    Room,
    TerrainType,
    merge_areas,
)
from romutil.parser import Parser
from romutil.relationships import (
    AxisConstraint,
    AxisRelation,
    RelationshipKind,
    RoomRelationship,
    load_relationships,
    parse_displacement,
    parse_relationships,
)
from romutil.renderers import HTMLRenderer, JSONRenderer, SVGRenderer, build_area_json
from romutil.types import Coord3D, LayoutOptions, SolverStatus, WorldGraph
from tests.regressions.invariants import assert_zero_coordinate_collisions

REPO_ROOT = Path(__file__).resolve().parent.parent
AREAS_DIR = REPO_ROOT / "tests" / "fixtures" / "areas"
EXAMPLES_REL_DIR = REPO_ROOT / "examples" / "relationships"


def _make_room(
    vnum: int,
    exits: tuple[Exit, ...] = (),
    *,
    name: str | None = None,
    sector: int = 0,
    terrain: TerrainType = TerrainType.INSIDE,
) -> Room:
    """Construct a Room fixture for unit and pipeline tests."""
    return Room(
        vnum=vnum,
        name=name or f"Room {vnum}",
        description=f"Description of {vnum}",
        sector=sector,
        terrain=terrain,
        exits=exits,
    )


def _make_world_graph(rooms: dict[int, Room], name: str = "Test Area") -> WorldGraph:
    """Construct a WorldGraph with header metadata from a room mapping."""
    exits = tuple(e for r in rooms.values() for e in r.exits)
    vnums = list(rooms.keys())
    header = AreaHeader(
        filename="test.are",
        name=name,
        builder="tester",
        vnum_min=min(vnums) if vnums else 0,
        vnum_max=max(vnums) if vnums else 0,
    )
    return WorldGraph(rooms=rooms, exits=exits, header=header)


def _load_fixture_world_graph(area_filename: str) -> WorldGraph:
    """Parse an area fixture into a unified WorldGraph via Parser and merge_areas."""
    text = (AREAS_DIR / area_filename).read_text(encoding="latin-1")
    return WorldGraph.from_area_data(merge_areas([Parser().parse(text)]))


def _make_directed_cycle(dirs: list[int]) -> WorldGraph:
    """Construct a simple bidirectional cycle graph following cardinal exit directions."""
    inv = {0: 2, 2: 0, 1: 3, 3: 1, 4: 5, 5: 4}
    n = len(dirs)
    rooms: dict[int, Room] = {}
    for i in range(n):
        prev_i = (i - 1) % n
        next_i = (i + 1) % n
        d_out = dirs[i]
        d_back = inv[dirs[prev_i]]
        rooms[i + 1] = _make_room(
            i + 1,
            exits=(Exit(d_back, prev_i + 1), Exit(d_out, next_i + 1)),
        )
    return _make_world_graph(rooms)


# ---------------------------------------------------------------------------
# 1. Schema & Loader Tests
# ---------------------------------------------------------------------------


class TestParseDisplacement:
    """Tests for parse_displacement across enums, ints, strings, vectors, and errors."""

    @pytest.mark.parametrize(
        ("direction", "expected"),
        [
            (Direction.north, (0, 1, 0)),
            (Direction.east, (1, 0, 0)),
            (Direction.south, (0, -1, 0)),
            (Direction.west, (-1, 0, 0)),
            (Direction.up, (0, 0, 1)),
            (Direction.down, (0, 0, -1)),
            (Direction.northeast, (1, 1, 0)),
            (Direction.northwest, (-1, 1, 0)),
            (Direction.southeast, (1, -1, 0)),
            (Direction.southwest, (-1, -1, 0)),
        ],
    )
    def test_direction_enum_and_int(
        self, direction: Direction, expected: tuple[int, int, int]
    ) -> None:
        assert parse_displacement(direction) == expected
        assert parse_displacement(int(direction)) == expected

    @pytest.mark.parametrize(
        ("spec", "expected"),
        [
            ("n", (0, 1, 0)),
            ("north", (0, 1, 0)),
            ("e", (1, 0, 0)),
            ("east", (1, 0, 0)),
            ("s", (0, -1, 0)),
            ("south", (0, -1, 0)),
            ("w", (-1, 0, 0)),
            ("west", (-1, 0, 0)),
            ("u", (0, 0, 1)),
            ("up", (0, 0, 1)),
            ("d", (0, 0, -1)),
            ("down", (0, 0, -1)),
            ("ne", (1, 1, 0)),
            ("northeast", (1, 1, 0)),
            ("nw", (-1, 1, 0)),
            ("northwest", (-1, 1, 0)),
            ("se", (1, -1, 0)),
            ("southeast", (1, -1, 0)),
            ("sw", (-1, -1, 0)),
            ("southwest", (-1, -1, 0)),
            ("  South+Down  ", (0, -1, -1)),
            ("ne+down", (1, 1, -1)),
            ("east + north + up", (1, 1, 1)),
            ("w+u", (-1, 0, 1)),
            ([1, 0, -1], (1, 0, -1)),
            ((0, -1, -1), (0, -1, -1)),
        ],
    )
    def test_valid_strings_and_vectors(
        self, spec: Any, expected: tuple[int, int, int]
    ) -> None:
        assert parse_displacement(spec) == expected

    @pytest.mark.parametrize(
        "bad_spec",
        [
            True,
            False,
            -1,
            10,
            99,
            "",
            "   ",
            "north+",
            "+down",
            "north++down",
            "bogus",
            "north+bogus",
            "north+south",
            "east+west",
            "up+down",
            "north+ne",
            "north+north",
            [1, 0],
            [1, 0, 0, 1],
            b"\x01\x00\x00",
            {"x": 1, "y": 0, "z": 0},
            [True, 0, 0],
            [1.0, 0, 0],
            [2, 0, 0],
            [0, -2, 0],
            [0, 0, 0],
            None,
            3.14,
            object(),
        ],
    )
    def test_invalid_displacement_raises(self, bad_spec: Any) -> None:
        with pytest.raises(ValueError):
            parse_displacement(bad_spec)


class TestAxisRelationAndConstraint:
    """Tests for AxisRelation mapping and AxisConstraint validation."""

    @pytest.mark.parametrize(
        ("relation", "expected"),
        [
            (AxisRelation.SAME_X, (0, "eq")),
            (AxisRelation.SAME_Y, (1, "eq")),
            (AxisRelation.SAME_Z, (2, "eq")),
            (AxisRelation.EAST_OF, (0, "gt")),
            (AxisRelation.WEST_OF, (0, "lt")),
            (AxisRelation.NORTH_OF, (1, "gt")),
            (AxisRelation.SOUTH_OF, (1, "lt")),
            (AxisRelation.ABOVE, (2, "gt")),
            (AxisRelation.BELOW, (2, "lt")),
        ],
    )
    def test_to_axis_operator(self, relation: AxisRelation, expected: tuple[int, str]) -> None:
        assert relation.to_axis_operator() == expected

    def test_axis_constraint_normalization(self) -> None:
        eq_c = AxisConstraint(src=10, dst=20, axis=0, operator="eq", min_distance=5, note=None)  # type: ignore[arg-type]
        assert eq_c.min_distance == 0
        assert eq_c.note == ""

        gt_c = AxisConstraint(src=10, dst=20, axis=2, operator="gt", min_distance=3, note="above")
        assert gt_c.min_distance == 3
        assert gt_c.note == "above"

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"src": 5, "dst": 5, "axis": 0, "operator": "eq"},
            {"src": -1, "dst": 5, "axis": 0, "operator": "eq"},
            {"src": 1, "dst": -2, "axis": 0, "operator": "eq"},
            {"src": True, "dst": 2, "axis": 0, "operator": "eq"},
            {"src": 1.5, "dst": 2, "axis": 0, "operator": "eq"},
            {"src": 1, "dst": False, "axis": 0, "operator": "eq"},
            {"src": 1, "dst": 2.0, "axis": 0, "operator": "eq"},
            {"src": 1, "dst": 2, "axis": -1, "operator": "eq"},
            {"src": 1, "dst": 2, "axis": 3, "operator": "eq"},
            {"src": 1, "dst": 2, "axis": True, "operator": "eq"},
            {"src": 1, "dst": 2, "axis": 0, "operator": "ge"},
            {"src": 1, "dst": 2, "axis": 0, "operator": "gt", "min_distance": 0},
            {"src": 1, "dst": 2, "axis": 0, "operator": "lt", "min_distance": 0},
            {"src": 1, "dst": 2, "axis": 0, "operator": "gt", "min_distance": -1},
            {"src": 1, "dst": 2, "axis": 0, "operator": "gt", "min_distance": True},
            {"src": 1, "dst": 2, "axis": 0, "operator": "gt", "min_distance": 1.5},
        ],
    )
    def test_axis_constraint_invalid_raises(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValueError):
            AxisConstraint(**kwargs)


class TestRoomRelationship:
    """Tests for RoomRelationship construction, conversion, and invariant validation."""

    def test_valid_kinds_and_conversion(self) -> None:
        sl = RoomRelationship(
            kind="spatial_link",  # type: ignore[arg-type]
            src=1,
            dst=2,
            displacement=(0, 0, -1),
            min_distance=2,
            bidirectional=False,
            note=None,  # type: ignore[arg-type]
        )
        assert sl.kind is RelationshipKind.SPATIAL_LINK
        assert sl.min_distance == 2
        assert sl.note == ""
        with pytest.raises(ValueError, match="Only axis_constraint"):
            sl.to_axis_constraint()

        es = RoomRelationship(
            kind=RelationshipKind.EXIT_SLOPE,
            src=1,
            dst=2,
            slope_z=-1,
        )
        with pytest.raises(ValueError, match="Only axis_constraint"):
            es.to_axis_constraint()

        ac_rel = RoomRelationship(
            kind=RelationshipKind.AXIS_CONSTRAINT,
            src=3,
            dst=4,
            relation="SAME_X",  # type: ignore[arg-type]
            min_distance=9,
            note="align",
        )
        assert ac_rel.relation is AxisRelation.SAME_X
        assert ac_rel.min_distance == 0
        ac = ac_rel.to_axis_constraint()
        assert ac == AxisConstraint(src=3, dst=4, axis=0, operator="eq", min_distance=0, note="align")

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"kind": "teleport", "src": 1, "dst": 2},
            {"kind": RelationshipKind.SPATIAL_LINK, "src": 1, "dst": 1, "displacement": (0, 0, -1)},
            {"kind": RelationshipKind.SPATIAL_LINK, "src": True, "dst": 2, "displacement": (0, 0, -1)},
            {"kind": RelationshipKind.SPATIAL_LINK, "src": 1, "dst": 2.5, "displacement": (0, 0, -1)},
            {"kind": RelationshipKind.SPATIAL_LINK, "src": -1, "dst": 2, "displacement": (0, 0, -1)},
            {
                "kind": RelationshipKind.SPATIAL_LINK,
                "src": 1,
                "dst": 2,
                "displacement": (0, 0, -1),
                "bidirectional": "yes",
            },
            {"kind": RelationshipKind.SPATIAL_LINK, "src": 1, "dst": 2},
            {
                "kind": RelationshipKind.SPATIAL_LINK,
                "src": 1,
                "dst": 2,
                "displacement": (0, 0, -1),
                "slope_z": -1,
            },
            {
                "kind": RelationshipKind.SPATIAL_LINK,
                "src": 1,
                "dst": 2,
                "displacement": (0, 0, -1),
                "relation": AxisRelation.ABOVE,
            },
            {
                "kind": RelationshipKind.SPATIAL_LINK,
                "src": 1,
                "dst": 2,
                "displacement": (0, 0, -1),
                "min_distance": 0,
            },
            {
                "kind": RelationshipKind.EXIT_SLOPE,
                "src": 1,
                "dst": 2,
                "slope_z": -1,
                "relation": AxisRelation.BELOW,
            },
            {"kind": RelationshipKind.EXIT_SLOPE, "src": 1, "dst": 2},
            {
                "kind": RelationshipKind.EXIT_SLOPE,
                "src": 1,
                "dst": 2,
                "slope_z": -1,
                "displacement": (1, 0, -1),
            },
            {"kind": RelationshipKind.EXIT_SLOPE, "src": 1, "dst": 2, "slope_z": 0},
            {"kind": RelationshipKind.EXIT_SLOPE, "src": 1, "dst": 2, "slope_z": 2},
            {
                "kind": RelationshipKind.EXIT_SLOPE,
                "src": 1,
                "dst": 2,
                "slope_z": -1,
                "min_distance": 0,
            },
            {"kind": RelationshipKind.AXIS_CONSTRAINT, "src": 1, "dst": 2},
            {
                "kind": RelationshipKind.AXIS_CONSTRAINT,
                "src": 1,
                "dst": 2,
                "relation": AxisRelation.ABOVE,
                "displacement": (0, 0, 1),
            },
            {
                "kind": RelationshipKind.AXIS_CONSTRAINT,
                "src": 1,
                "dst": 2,
                "relation": AxisRelation.ABOVE,
                "slope_z": 1,
            },
            {
                "kind": RelationshipKind.AXIS_CONSTRAINT,
                "src": 1,
                "dst": 2,
                "relation": AxisRelation.ABOVE,
                "min_distance": 0,
            },
        ],
    )
    def test_invalid_room_relationship_raises(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValueError):
            RoomRelationship(**kwargs)


class TestParseAndLoadRelationships:
    """Tests for JSON schema parsing and file loading of external relationships."""

    def test_parse_object_and_bare_list_formats(self) -> None:
        entries = [
            {
                "kind": "spatial_link",
                "src": 3051,
                "dst": 3200,
                "direction": "down",
                "min_distance": 2,
                "bidirectional": False,
                "note": None,
            },
            {
                "kind": "spatial_link",
                "src": 10,
                "dst": 20,
                "displacement": [1, 0, -1],
            },
            {
                "kind": "exit_slope",
                "src": 30,
                "dst": 31,
                "slope": "u",
            },
            {
                "kind": "exit_slope",
                "src": 32,
                "dst": 33,
                "slope": -1,
                "min_distance": 2,
                "bidirectional": False,
            },
            {
                "kind": "exit_slope",
                "src": 34,
                "dst": 35,
                "direction": "east+down",
            },
            {
                "kind": "exit_slope",
                "src": 36,
                "dst": 37,
                "displacement": [0, -1, 1],
            },
            {
                "kind": "axis_constraint",
                "src": 40,
                "dst": 41,
                "relation": "north_of",
                "min_distance": 3,
                "note": "north separation",
            },
        ]
        from_obj = parse_relationships({"relationships": entries})
        from_list = parse_relationships(entries)
        assert from_obj == from_list
        assert len(from_obj) == 7
        assert from_obj[0].displacement == (0, 0, -1)
        assert from_obj[0].min_distance == 2
        assert from_obj[0].bidirectional is False
        assert from_obj[0].note == ""
        assert from_obj[2].slope_z == 1
        assert from_obj[3].slope_z == -1
        assert from_obj[3].min_distance == 2
        assert from_obj[4].displacement == (1, 0, -1)
        assert from_obj[5].displacement == (0, -1, 1)
        assert from_obj[6].relation is AxisRelation.NORTH_OF
        assert from_obj[6].min_distance == 3

    @pytest.mark.parametrize(
        "bad_payload",
        [
            "not_json_collection",
            123,
            None,
            {},
            {"relationships": "not_a_list"},
            ["not_an_object"],
            [{"src": 1, "dst": 2}],
            [{"kind": 123, "src": 1, "dst": 2}],
            [{"kind": "portal", "src": 1, "dst": 2}],
            [{"kind": "spatial_link", "dst": 2, "direction": "down"}],
            [{"kind": "spatial_link", "src": 1, "direction": "down"}],
            [{"kind": "spatial_link", "src": True, "dst": 2, "direction": "down"}],
            [{"kind": "spatial_link", "src": 1, "dst": 2.5, "direction": "down"}],
            [{"kind": "spatial_link", "src": -1, "dst": 2, "direction": "down"}],
            [{"kind": "spatial_link", "src": 1, "dst": -2, "direction": "down"}],
            [{"kind": "spatial_link", "src": 1, "dst": 1, "direction": "down"}],
            [{"kind": "spatial_link", "src": 1, "dst": 2, "direction": "down", "note": 99}],
            [{"kind": "spatial_link", "src": 1, "dst": 2, "direction": "down", "slope": "down"}],
            [{"kind": "spatial_link", "src": 1, "dst": 2}],
            [
                {
                    "kind": "spatial_link",
                    "src": 1,
                    "dst": 2,
                    "direction": "down",
                    "displacement": [0, 0, -1],
                }
            ],
            [{"kind": "spatial_link", "src": 1, "dst": 2, "direction": "north+south"}],
            [{"kind": "spatial_link", "src": 1, "dst": 2, "direction": "unknown"}],
            [{"kind": "spatial_link", "src": 1, "dst": 2, "direction": "down", "min_distance": 0}],
            [{"kind": "spatial_link", "src": 1, "dst": 2, "direction": "down", "min_distance": True}],
            [{"kind": "spatial_link", "src": 1, "dst": 2, "direction": "down", "bidirectional": 1}],
            [{"kind": "exit_slope", "src": 1, "dst": 2, "slope": "down", "relation": "below"}],
            [{"kind": "exit_slope", "src": 1, "dst": 2, "slope": "down", "extra": 1}],
            [{"kind": "exit_slope", "src": 1, "dst": 2, "slope": "down", "min_distance": 0}],
            [{"kind": "exit_slope", "src": 1, "dst": 2, "slope": "down", "min_distance": -1}],
            [{"kind": "exit_slope", "src": 1, "dst": 2, "slope": "down", "min_distance": True}],
            [{"kind": "exit_slope", "src": 1, "dst": 2, "slope": "down", "min_distance": 1.5}],
            [{"kind": "exit_slope", "src": 1, "dst": 2}],
            [
                {
                    "kind": "exit_slope",
                    "src": 1,
                    "dst": 2,
                    "slope": "down",
                    "direction": "east+down",
                }
            ],
            [{"kind": "exit_slope", "src": 1, "dst": 2, "slope": True}],
            [{"kind": "exit_slope", "src": 1, "dst": 2, "slope": 0}],
            [{"kind": "exit_slope", "src": 1, "dst": 2, "slope": 2}],
            [{"kind": "exit_slope", "src": 1, "dst": 2, "slope": "sideways"}],
            [{"kind": "exit_slope", "src": 1, "dst": 2, "slope": 1.5}],
            [{"kind": "exit_slope", "src": 1, "dst": 2, "direction": "up+down"}],
            [
                {
                    "kind": "axis_constraint",
                    "src": 1,
                    "dst": 2,
                    "relation": "above",
                    "bidirectional": True,
                }
            ],
            [{"kind": "axis_constraint", "src": 1, "dst": 2}],
            [{"kind": "axis_constraint", "src": 1, "dst": 2, "relation": 42}],
            [{"kind": "axis_constraint", "src": 1, "dst": 2, "relation": "diagonal_of"}],
            [
                {
                    "kind": "axis_constraint",
                    "src": 1,
                    "dst": 2,
                    "relation": "above",
                    "min_distance": 0,
                }
            ],
            [
                {
                    "kind": "axis_constraint",
                    "src": 1,
                    "dst": 2,
                    "relation": "above",
                    "min_distance": -2,
                }
            ],
        ],
    )
    def test_malformed_payload_raises(self, bad_payload: Any) -> None:
        with pytest.raises(ValueError):
            parse_relationships(bad_payload)

    def test_load_relationships_single_multi_and_errors(self, tmp_path: Path) -> None:
        f1 = tmp_path / "r1.json"
        f2 = tmp_path / "r2.json"
        f1.write_text(
            json.dumps(
                {
                    "relationships": [
                        {"kind": "spatial_link", "src": 1, "dst": 2, "direction": "down"}
                    ]
                }
            ),
            encoding="utf-8",
        )
        f2.write_text(
            json.dumps(
                [
                    {"kind": "axis_constraint", "src": 2, "dst": 3, "relation": "same_x"}
                ]
            ),
            encoding="utf-8",
        )

        loaded_path = load_relationships(f1)
        loaded_str = load_relationships(str(f2))
        loaded_multi = load_relationships([f1, str(f2)])

        assert len(loaded_path) == 1
        assert loaded_path[0].kind is RelationshipKind.SPATIAL_LINK
        assert len(loaded_str) == 1
        assert loaded_str[0].kind is RelationshipKind.AXIS_CONSTRAINT
        assert loaded_multi == loaded_path + loaded_str

        bad_json = tmp_path / "bad.json"
        bad_json.write_text("{not valid json", encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid JSON"):
            load_relationships(bad_json)

        missing = tmp_path / "missing.json"
        with pytest.raises(FileNotFoundError):
            load_relationships(missing)


# ---------------------------------------------------------------------------
# 2. Stage 1-2 Tests (Ingestion, HallwayCompactor, WarpSeverer)
# ---------------------------------------------------------------------------


class TestStage1LayoutGraphIngestion:
    """Tests for LayoutGraph.from_world_graph external relationship ingestion."""

    def test_unloaded_endpoint_filtering(self) -> None:
        rooms = {
            1: _make_room(1, (Exit(int(Direction.east), 2), Exit(int(Direction.west), -1))),
            2: _make_room(2, (Exit(int(Direction.west), 1), Exit(int(Direction.east), 999))),
        }
        wg = _make_world_graph(rooms)
        rels = (
            RoomRelationship(RelationshipKind.SPATIAL_LINK, src=1, dst=999, displacement=(0, 0, -1)),
            RoomRelationship(RelationshipKind.EXIT_SLOPE, src=2, dst=999, slope_z=-1),
            RoomRelationship(RelationshipKind.AXIS_CONSTRAINT, src=998, dst=1, relation=AxisRelation.ABOVE),
            RoomRelationship(RelationshipKind.AXIS_CONSTRAINT, src=1, dst=2, relation=AxisRelation.SAME_Y),
        )
        lg = LayoutGraph.from_world_graph(wg, rels)

        # Only loaded internal exits and the valid constraint remain; unloaded relationships ignored.
        assert len(lg.edges) == 3  # 1->2, 2->1, 2->999 (unloaded exit kept as dangling edge)
        assert not any(e.metadata.get("external_relationship") for e in lg.edges)
        assert len(lg.axis_constraints) == 1
        assert lg.axis_constraints[0].src == 1 and lg.axis_constraints[0].dst == 2

    def test_exit_slope_matching_and_missing_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        rooms = {
            1: _make_room(1, (Exit(int(Direction.east), 2),)),
            2: _make_room(2, (Exit(int(Direction.west), 1), Exit(int(Direction.north), 3))),
            3: _make_room(3, (Exit(int(Direction.south), 2),)),
            4: _make_room(4, (Exit(int(Direction.east), 5),)),
            5: _make_room(5, (Exit(int(Direction.west), 4), Exit(99, 6))),
            6: _make_room(6, ()),
        }
        wg = _make_world_graph(rooms)
        rels = (
            RoomRelationship(
                RelationshipKind.EXIT_SLOPE,
                src=1,
                dst=2,
                slope_z=-1,
                min_distance=3,
                bidirectional=True,
            ),
            RoomRelationship(
                RelationshipKind.EXIT_SLOPE,
                src=2,
                dst=3,
                slope_z=1,
                bidirectional=False,
            ),
            RoomRelationship(
                RelationshipKind.EXIT_SLOPE,
                src=4,
                dst=5,
                displacement=(1, 0, -1),
                bidirectional=True,
            ),
            RoomRelationship(
                RelationshipKind.EXIT_SLOPE,
                src=1,
                dst=6,
                slope_z=-1,
            ),
            RoomRelationship(
                RelationshipKind.EXIT_SLOPE,
                src=5,
                dst=6,
                slope_z=-1,
            ),
        )
        with caplog.at_level(logging.WARNING, logger="romutil.layout.ir"):
            lg = LayoutGraph.from_world_graph(wg, rels)

        by_pair = {(e.src, e.dst): e for e in lg.edges}
        # 1 <-> 2 slope down with min_distance=3
        assert by_pair[(1, 2)].displacement == (1, 0, -1)
        assert by_pair[(1, 2)].weight == 3
        assert by_pair[(1, 2)].metadata["external_relationship"] is True
        assert by_pair[(1, 2)].metadata["exit_slope"] is True
        assert by_pair[(2, 1)].displacement == (-1, 0, 1)
        assert by_pair[(2, 1)].weight == 3

        # 2 -> 3 slope up one-way leaves 3 -> 2 untouched
        assert by_pair[(2, 3)].displacement == (0, 1, 1)
        assert by_pair[(2, 3)].metadata["exit_slope"] is True
        assert by_pair[(3, 2)].displacement is None
        assert not by_pair[(3, 2)].metadata.get("external_relationship")

        # 4 <-> 5 explicit displacement
        assert by_pair[(4, 5)].displacement == (1, 0, -1)
        assert by_pair[(5, 4)].displacement == (-1, 0, 1)

        # Missing exit & invalid-direction exit both emit warnings
        assert "1 -> 6 matched no loaded exit" in caplog.text
        assert "5 -> 6 matched no loaded exit" in caplog.text

    def test_spatial_link_bidirectional_and_one_way(self) -> None:
        rooms = {
            1: _make_room(1),
            2: _make_room(2),
            3: _make_room(3),
        }
        wg = _make_world_graph(rooms)
        rels = (
            RoomRelationship(
                RelationshipKind.SPATIAL_LINK,
                src=1,
                dst=2,
                displacement=(0, 0, -1),
                min_distance=2,
                bidirectional=True,
            ),
            RoomRelationship(
                RelationshipKind.SPATIAL_LINK,
                src=2,
                dst=3,
                displacement=(1, 0, -1),
                bidirectional=False,
            ),
        )
        lg = LayoutGraph.from_world_graph(wg, rels)

        assert len(lg.edges) == 3
        by_pair = {(e.src, e.dst): e for e in lg.edges}
        assert by_pair[(1, 2)].direction == int(Direction.down)
        assert by_pair[(1, 2)].displacement is None
        assert by_pair[(1, 2)].weight == 2
        assert by_pair[(1, 2)].metadata == {"external_relationship": True, "traversable": False}

        assert by_pair[(2, 1)].direction == int(Direction.up)
        assert by_pair[(2, 1)].displacement is None
        assert by_pair[(2, 1)].weight == 2
        assert by_pair[(2, 1)].metadata == {"external_relationship": True, "traversable": False}

        assert by_pair[(2, 3)].displacement == (1, 0, -1)
        assert by_pair[(2, 3)].metadata == {"external_relationship": True, "traversable": False}
        assert (3, 2) not in by_pair


class TestStage2Simplification:
    """Tests for HallwayCompactor and WarpSeverer with external relationships."""

    def test_hallway_compactor_skips_constrained_external_and_sloped_edges(self) -> None:
        # Chain A (constrained middle room 2): 1 <-> 2 <-> 3 North
        # Chain B (spatial_link middle room 12): 11 <-> 12 (structural N) and 12 <-> 13 (spatial_link N)
        # Chain C (sloped middle room 22): 21 <-> 22 <-> 23 North with 22->23 sloped
        rooms = {
            1: _make_room(1, (Exit(0, 2),)),
            2: _make_room(2, (Exit(2, 1), Exit(0, 3))),
            3: _make_room(3, (Exit(2, 2),)),
            11: _make_room(11, (Exit(0, 12),)),
            12: _make_room(12, (Exit(2, 11),)),
            13: _make_room(13, ()),
            21: _make_room(21, (Exit(0, 22),)),
            22: _make_room(22, (Exit(2, 21), Exit(0, 23))),
            23: _make_room(23, (Exit(2, 22),)),
            31: _make_room(31, (Exit(0, 32),)),
            32: _make_room(32, (Exit(2, 31), Exit(0, 33))),
            33: _make_room(33, (Exit(2, 32),)),
        }
        wg = _make_world_graph(rooms)
        rels = (
            RoomRelationship(RelationshipKind.AXIS_CONSTRAINT, src=2, dst=1, relation=AxisRelation.SAME_X),
            RoomRelationship(RelationshipKind.SPATIAL_LINK, src=12, dst=13, displacement=(0, 1, 0), bidirectional=True),
            RoomRelationship(RelationshipKind.EXIT_SLOPE, src=22, dst=23, slope_z=-1, bidirectional=True),
        )
        lg = LayoutGraph.from_world_graph(wg, rels)
        simplified = HallwayCompactor().simplify(lg)

        # Rooms 2, 12, 22 must NOT be compacted, whereas plain corridor room 32 IS compacted.
        assert 2 in simplified.graph.rooms
        assert 12 in simplified.graph.rooms
        assert 22 in simplified.graph.rooms
        assert 32 not in simplified.graph.rooms
        assert [c.intermediate_vnums for c in simplified.corridors] == [(32,)]

        # Also verify an unflagged edge with explicit displacement skips compaction directly.
        lg_disp_only = LayoutGraph(
            rooms={1: rooms[1], 2: rooms[2], 3: rooms[3]},
            edges=(
                LayoutEdge(1, 2, int(Direction.north)),
                LayoutEdge(2, 1, int(Direction.south)),
                LayoutEdge(2, 3, int(Direction.north), displacement=(0, 1, -1)),
                LayoutEdge(3, 2, int(Direction.south), displacement=(0, -1, 1)),
            ),
        )
        simp_disp = HallwayCompactor().simplify(lg_disp_only)
        assert 2 in simp_disp.graph.rooms
        assert simp_disp.corridors == ()

    def test_warp_severer_protects_external_edges_in_2cycle_and_parallel(self) -> None:
        # 2-cycle contradiction: 1 -> 2 external East, 2 -> 1 structural East (warp!)
        rooms_2c = {1: _make_room(1), 2: _make_room(2)}
        ext_e = LayoutEdge(1, 2, int(Direction.east), metadata={"external_relationship": True})
        bad_e = LayoutEdge(2, 1, int(Direction.east))
        simp_2c = WarpSeverer().simplify(LayoutGraph(rooms=rooms_2c, edges=(ext_e, bad_e)))
        assert len(simp_2c.severed_chords) == 1
        assert simp_2c.severed_chords[0].src == 2 and simp_2c.severed_chords[0].dst == 1
        assert simp_2c.graph.edges == (ext_e,)

        # Parallel multi-edge axis contradiction: 1->2 external East vs 1->2 structural West
        par_ext = LayoutEdge(1, 2, int(Direction.east), metadata={"external_relationship": True})
        par_bad = LayoutEdge(1, 2, int(Direction.west), weight=5)
        simp_par = WarpSeverer().simplify(LayoutGraph(rooms=rooms_2c, edges=(par_ext, par_bad)))
        assert len(simp_par.severed_chords) == 1
        assert simp_par.severed_chords[0].direction == int(Direction.west)
        assert simp_par.graph.edges == (par_ext,)

    def test_warp_severer_protects_external_edges_ahead_of_structural_cycles(self) -> None:
        # 4-room pure-North warp cycle where 1->2 is a one-way weight-1 external spatial_link
        # and all structural edges are weight-2 bidirectional pairs; external edge must survive.
        rooms = {i: _make_room(i) for i in (1, 2, 3, 4)}
        edges = (
            LayoutEdge(
                1,
                2,
                int(Direction.north),
                weight=1,
                metadata={"external_relationship": True, "traversable": False},
            ),
            LayoutEdge(2, 3, int(Direction.north), weight=2),
            LayoutEdge(3, 2, int(Direction.south), weight=2),
            LayoutEdge(3, 4, int(Direction.north), weight=2),
            LayoutEdge(4, 3, int(Direction.south), weight=2),
            LayoutEdge(4, 1, int(Direction.north), weight=2),
            LayoutEdge(1, 4, int(Direction.south), weight=2),
        )
        simp = WarpSeverer().simplify(LayoutGraph(rooms=rooms, edges=edges))
        assert len(simp.severed_chords) >= 1
        assert all(not e.metadata.get("external_relationship") for e in simp.severed_chords)
        assert any(e.src == 1 and e.dst == 2 and e.metadata.get("external_relationship") for e in simp.graph.edges)

    def test_warp_severer_independent_axis_cycle_satisfiability(self) -> None:
        # Coupled lengths would require L1 = L2 + L3 > L3 AND L3 = L1 + L4 > L1 (impossible).
        # With independent X/Z step lengths on EXIT_SLOPE edges, the cycle is satisfiable and uncut.
        coupled_vectors = [(1, 0, -1), (-1, 0, 0), (-1, 0, 1), (0, 0, -1)]
        assert is_euclidean_satisfiable(coupled_vectors) is False

        rooms = {
            1: _make_room(1, (Exit(int(Direction.east), 2), Exit(int(Direction.up), 4))),
            2: _make_room(2, (Exit(int(Direction.west), 1), Exit(int(Direction.west), 3))),
            3: _make_room(3, (Exit(int(Direction.east), 2), Exit(int(Direction.west), 4))),
            4: _make_room(4, (Exit(int(Direction.east), 3), Exit(int(Direction.down), 1))),
        }
        wg = _make_world_graph(rooms)
        rels = (
            RoomRelationship(
                RelationshipKind.EXIT_SLOPE,
                src=1,
                dst=2,
                displacement=(1, 0, -1),
                bidirectional=True,
            ),
            RoomRelationship(
                RelationshipKind.EXIT_SLOPE,
                src=3,
                dst=4,
                displacement=(-1, 0, 1),
                bidirectional=True,
            ),
        )
        lg = LayoutGraph.from_world_graph(wg, rels)
        simp = ChainedSimplifier([HallwayCompactor(), WarpSeverer()]).simplify(lg, LayoutOptions())
        assert simp.severed_chords == ()

    def test_warp_severer_protects_external_edges_in_same_ray_and_imbalanced_portal(
        self,
    ) -> None:
        # Same-ray deduplication: 1->2 structural (bidirectional) vs 1->3 external (one-way) both North.
        # External edge priority beats reciprocity, so 1<->2 is severed and 1->3 survives.
        rooms_sr = {i: _make_room(i) for i in (1, 2, 3)}
        edges_sr = (
            LayoutEdge(1, 2, int(Direction.north)),
            LayoutEdge(2, 1, int(Direction.south)),
            LayoutEdge(
                1,
                3,
                int(Direction.north),
                metadata={"external_relationship": True, "traversable": False},
            ),
        )
        simp_sr = ChainedSimplifier([WarpSeverer()]).simplify(
            LayoutGraph(rooms=rooms_sr, edges=edges_sr), LayoutOptions()
        )
        assert any(
            e.src == 1 and e.dst == 3 and e.metadata.get("external_relationship")
            for e in simp_sr.graph.edges
        )
        assert all(not e.metadata.get("external_relationship") for e in simp_sr.severed_chords)

        # Imbalanced 1-way portal loop (girth >= 10, satisfiable cycle basis, X imbalanced 5 vs 1):
        # 1->2..->6 (5 East), 6->7..->11 (5 North), 11->12 (1-way external West), 12->1 (1-way structural South).
        rooms_imb = {i: _make_room(i) for i in range(1, 13)}
        edges_imb: list[LayoutEdge] = []
        for u in range(1, 6):
            edges_imb.append(LayoutEdge(u, u + 1, int(Direction.east)))
            edges_imb.append(LayoutEdge(u + 1, u, int(Direction.west)))
        for u in range(6, 11):
            edges_imb.append(LayoutEdge(u, u + 1, int(Direction.north)))
            edges_imb.append(LayoutEdge(u + 1, u, int(Direction.south)))
        edges_imb.append(
            LayoutEdge(
                11,
                12,
                int(Direction.west),
                metadata={"external_relationship": True, "traversable": False},
            )
        )
        edges_imb.append(LayoutEdge(12, 1, int(Direction.south)))

        simp_imb = WarpSeverer().simplify(LayoutGraph(rooms=rooms_imb, edges=tuple(edges_imb)))
        assert len(simp_imb.severed_chords) == 1
        assert simp_imb.severed_chords[0].src == 12 and simp_imb.severed_chords[0].dst == 1
        assert any(
            e.src == 11 and e.dst == 12 and e.metadata.get("external_relationship")
            for e in simp_imb.graph.edges
        )


# ---------------------------------------------------------------------------
# 3. Stage 3-5 MILP, Packing, Renderers & CLI Tests
# ---------------------------------------------------------------------------


class TestStage3To5Relationships:
    """Tests for MILP solving, packing, terrain scaling, rendering, and CLI integration."""

    def test_spatial_link_binds_unlinked_layers(self) -> None:
        # Bridge (1 <-> 2) and River (3 <-> 4) share no structural exits; spatial_link aligns 1 above 3.
        rooms = {
            1: _make_room(1, (Exit(int(Direction.east), 2),), name="Bridge West"),
            2: _make_room(2, (Exit(int(Direction.west), 1),), name="Bridge East"),
            3: _make_room(3, (Exit(int(Direction.south), 4),), name="River North"),
            4: _make_room(4, (Exit(int(Direction.north), 3),), name="River South"),
        }
        wg = _make_world_graph(rooms)
        rels = (
            RoomRelationship(
                RelationshipKind.SPATIAL_LINK,
                src=1,
                dst=3,
                displacement=(0, 0, -1),
                bidirectional=True,
            ),
        )
        layout = HierarchicalLayoutSolver.production().solve(
            wg, LayoutOptions(relationships=rels)
        )
        assert layout.diagnostics.status in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE)
        assert_zero_coordinate_collisions(layout)

        c = layout.coordinates
        assert c[1].x == c[3].x
        assert c[1].y == c[3].y
        assert c[1].z > c[3].z

    def test_exit_slope_non_45_degree_independent_axis_lengths(self) -> None:
        # Cycle from independent-axis test forces 1->2 to have |dx| != |dz| and 3->4 |dx| != |dz|.
        rooms = {
            1: _make_room(1, (Exit(int(Direction.east), 2), Exit(int(Direction.up), 4))),
            2: _make_room(2, (Exit(int(Direction.west), 1), Exit(int(Direction.west), 3))),
            3: _make_room(3, (Exit(int(Direction.east), 2), Exit(int(Direction.west), 4))),
            4: _make_room(4, (Exit(int(Direction.east), 3), Exit(int(Direction.down), 1))),
        }
        wg = _make_world_graph(rooms)
        rels = (
            RoomRelationship(
                RelationshipKind.EXIT_SLOPE,
                src=1,
                dst=2,
                displacement=(1, 0, -1),
                bidirectional=True,
            ),
            RoomRelationship(
                RelationshipKind.EXIT_SLOPE,
                src=3,
                dst=4,
                displacement=(-1, 0, 1),
                bidirectional=True,
            ),
        )
        layout = HierarchicalLayoutSolver.production().solve(
            wg, LayoutOptions(relationships=rels)
        )
        assert layout.diagnostics.status in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE)
        assert_zero_coordinate_collisions(layout)

        c = layout.coordinates
        assert c[2].x > c[1].x and c[1].z > c[2].z
        assert c[4].x < c[3].x and c[4].z > c[3].z
        # At least one sloped edge must have unequal planar and vertical step lengths.
        assert (abs(c[2].x - c[1].x) != abs(c[2].z - c[1].z)) or (
            abs(c[4].x - c[3].x) != abs(c[4].z - c[3].z)
        )

    @pytest.mark.parametrize(
        ("cycle_dirs", "relation", "min_dist", "axis_attr", "expected_sign"),
        [
            ([1, 0, 3, 2, 1, 2, 3, 0], AxisRelation.SAME_X, 1, "x", 0),
            ([1, 0, 3, 2, 1, 2, 3, 0], AxisRelation.EAST_OF, 2, "x", 1),
            ([1, 0, 3, 2, 1, 2, 3, 0], AxisRelation.WEST_OF, 2, "x", -1),
            ([0, 1, 2, 3, 0, 3, 2, 1], AxisRelation.SAME_Y, 1, "y", 0),
            ([0, 1, 2, 3, 0, 3, 2, 1], AxisRelation.NORTH_OF, 2, "y", 1),
            ([0, 1, 2, 3, 0, 3, 2, 1], AxisRelation.SOUTH_OF, 2, "y", -1),
            ([4, 1, 5, 2, 4, 3, 5, 0], AxisRelation.SAME_Z, 1, "z", 0),
            ([4, 1, 5, 2, 4, 3, 5, 0], AxisRelation.ABOVE, 2, "z", 1),
            ([4, 1, 5, 2, 4, 3, 5, 0], AxisRelation.BELOW, 2, "z", -1),
        ],
    )
    def test_axis_constraint_intra_component_all_relations(
        self,
        cycle_dirs: list[int],
        relation: AxisRelation,
        min_dist: int,
        axis_attr: str,
        expected_sign: int,
    ) -> None:
        wg = _make_directed_cycle(cycle_dirs)
        rel = RoomRelationship(
            kind=RelationshipKind.AXIS_CONSTRAINT,
            src=4,
            dst=1,
            relation=relation,
            min_distance=min_dist,
        )
        layout = HierarchicalLayoutSolver.production().solve(
            wg, LayoutOptions(relationships=(rel,))
        )
        assert layout.diagnostics.status in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE)
        assert_zero_coordinate_collisions(layout)

        v_src = getattr(layout.coordinates[4], axis_attr)
        v_dst = getattr(layout.coordinates[1], axis_attr)
        if expected_sign == 0:
            assert v_src == v_dst
        elif expected_sign > 0:
            assert v_src - v_dst >= min_dist
        else:
            assert v_dst - v_src >= min_dist

    def test_axis_constraint_contradicted_graceful_soft_degradation(self) -> None:
        # 1 -> East -> 2 structurally forbids 1 east_of 2; contradicted constraint must degrade softly.
        rooms = {
            1: _make_room(1, (Exit(int(Direction.east), 2),)),
            2: _make_room(2, (Exit(int(Direction.west), 1), Exit(int(Direction.east), 3))),
            3: _make_room(3, (Exit(int(Direction.west), 2),)),
        }
        wg = _make_world_graph(rooms)
        rels = (
            RoomRelationship(
                RelationshipKind.AXIS_CONSTRAINT,
                src=1,
                dst=2,
                relation=AxisRelation.EAST_OF,
                min_distance=2,
            ),
            RoomRelationship(
                RelationshipKind.AXIS_CONSTRAINT,
                src=1,
                dst=3,
                relation=AxisRelation.SAME_X,
            ),
        )
        layout = HierarchicalLayoutSolver.production().solve(
            wg, LayoutOptions(relationships=rels)
        )
        assert layout.diagnostics.status in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE)
        assert_zero_coordinate_collisions(layout)
        # Structural East exit remains intact despite contradicted axis constraints.
        assert layout.coordinates[2].x > layout.coordinates[1].x
        assert layout.coordinates[3].x > layout.coordinates[2].x

        # Mutually contradicting axis constraints: first is enforced, second degrades softly.
        wg_cycle = _make_directed_cycle([1, 0, 3, 2, 1, 2, 3, 0])
        mutual_rels = (
            RoomRelationship(
                RelationshipKind.AXIS_CONSTRAINT,
                src=4,
                dst=1,
                relation=AxisRelation.EAST_OF,
                min_distance=2,
            ),
            RoomRelationship(
                RelationshipKind.AXIS_CONSTRAINT,
                src=4,
                dst=1,
                relation=AxisRelation.WEST_OF,
                min_distance=2,
            ),
        )
        mutual_layout = HierarchicalLayoutSolver.production().solve(
            wg_cycle, LayoutOptions(relationships=mutual_rels)
        )
        assert mutual_layout.diagnostics.status in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE)
        assert_zero_coordinate_collisions(mutual_layout)
        assert mutual_layout.coordinates[4].x - mutual_layout.coordinates[1].x >= 2

    def test_axis_constraint_across_decomposed_children(self) -> None:
        # Cycle {1, 2, 3, 4} with two bridge-cut pendant children 2<->20(N) and 4<->40(S).
        # Constraint on (20, 40) attaches at the parent LCA cluster and enforces min_distance.
        rooms = {
            1: _make_room(1, (Exit(1, 2), Exit(0, 4))),
            2: _make_room(2, (Exit(3, 1), Exit(0, 3), Exit(0, 20))),
            3: _make_room(3, (Exit(2, 2), Exit(3, 4))),
            4: _make_room(4, (Exit(1, 3), Exit(2, 1), Exit(2, 40))),
            20: _make_room(20, (Exit(2, 2),)),
            40: _make_room(40, (Exit(0, 4),)),
        }
        wg = _make_world_graph(rooms)
        rels = (
            RoomRelationship(
                RelationshipKind.AXIS_CONSTRAINT,
                src=20,
                dst=40,
                relation=AxisRelation.NORTH_OF,
                min_distance=5,
            ),
        )
        layout = HierarchicalLayoutSolver.production().solve(
            wg, LayoutOptions(relationships=rels)
        )
        assert layout.diagnostics.status in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE)
        assert_zero_coordinate_collisions(layout)
        assert layout.coordinates[20].y - layout.coordinates[40].y >= 5

    def test_cross_component_packing_pure_axis_constraints(self) -> None:
        rooms = {
            1: _make_room(1, (Exit(int(Direction.east), 2),)),
            2: _make_room(2, (Exit(int(Direction.west), 1),)),
            3: _make_room(3, (Exit(int(Direction.east), 4),)),
            4: _make_room(4, (Exit(int(Direction.west), 3),)),
        }
        wg = _make_world_graph(rooms)
        rels = (
            RoomRelationship(RelationshipKind.AXIS_CONSTRAINT, src=3, dst=1, relation=AxisRelation.SAME_X),
            RoomRelationship(
                RelationshipKind.AXIS_CONSTRAINT,
                src=3,
                dst=1,
                relation=AxisRelation.NORTH_OF,
                min_distance=2,
            ),
            RoomRelationship(
                RelationshipKind.AXIS_CONSTRAINT,
                src=3,
                dst=1,
                relation=AxisRelation.ABOVE,
                min_distance=1,
            ),
        )
        layout = HierarchicalLayoutSolver.production().solve(
            wg, LayoutOptions(relationships=rels)
        )
        assert layout.diagnostics.status in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE)
        assert_zero_coordinate_collisions(layout)
        c = layout.coordinates
        assert c[3].x == c[1].x
        assert c[3].y - c[1].y >= 2
        assert c[3].z - c[1].z >= 1

    def test_cross_component_packing_combined_with_severed_link(self) -> None:
        # 1->3 shares North ray with 1<->2, so WarpSeverer severs 1->3 across components.
        # Combined cross_component_severed_edges + cross_component_axis_constraints place {3, 4}.
        rooms = {
            1: _make_room(1, (Exit(int(Direction.north), 2), Exit(int(Direction.north), 3))),
            2: _make_room(2, (Exit(int(Direction.south), 1),)),
            3: _make_room(3, (Exit(int(Direction.east), 4),)),
            4: _make_room(4, (Exit(int(Direction.west), 3),)),
        }
        wg = _make_world_graph(rooms)
        rels = (
            RoomRelationship(
                RelationshipKind.AXIS_CONSTRAINT,
                src=3,
                dst=1,
                relation=AxisRelation.ABOVE,
                min_distance=1,
            ),
            RoomRelationship(
                RelationshipKind.AXIS_CONSTRAINT,
                src=3,
                dst=1,
                relation=AxisRelation.EAST_OF,
                min_distance=2,
            ),
        )
        layout = HierarchicalLayoutSolver.production().solve(
            wg, LayoutOptions(relationships=rels)
        )
        assert layout.diagnostics.status in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE)
        assert_zero_coordinate_collisions(layout)
        c = layout.coordinates
        assert c[3].z - c[1].z >= 1
        assert c[3].x - c[1].x >= 2

    def test_custom_multiaxis_bridge_cut_and_block_cut_decomposition(self) -> None:
        # BridgeCut helper & SolveTreeNode.cut_contract reconstruction
        contract = BridgeCut(
            bridge_edge=(1, 2),
            direction=int(Direction.east),
            displacement=(1, 0, -1),
        )
        assert bridge_cut_displacement(contract) == (1, 0, -1)
        assert bridge_cut_displacement(BridgeCut(bridge_edge=(1, 2), direction=int(Direction.east))) == (1, 0, 0)

        node_from_meta = SolveTreeNode(
            node_id="b_meta",
            node_type=TreeNodeType.BLOCK,
            rooms=frozenset({2}),
            metadata={
                "cut_type": "bridge",
                "bridge_edge": (1, 2),
                "direction": int(Direction.east),
                "anchor_vnum": 1,
                "displacement": (1, 0, -1),
            },
        )
        reconstructed = node_from_meta.cut_contract
        assert isinstance(reconstructed, BridgeCut)
        assert reconstructed.displacement == (1, 0, -1)
        assert bridge_cut_displacement(reconstructed) == (1, 0, -1)

        # BlockCutDecompositionPass on a triangle {1, 2, 3} with a multi-axis sloped bridge 3 <-> 4
        rooms = {
            1: _make_room(1, (Exit(1, 2), Exit(0, 3))),
            2: _make_room(2, (Exit(3, 1), Exit(0, 3))),
            3: _make_room(3, (Exit(2, 1), Exit(2, 2), Exit(1, 4))),
            4: _make_room(4, (Exit(3, 3),)),
        }
        wg = _make_world_graph(rooms)
        rels = (
            RoomRelationship(
                RelationshipKind.EXIT_SLOPE,
                src=3,
                dst=4,
                displacement=(1, 0, -1),
                bidirectional=True,
            ),
        )
        lg = LayoutGraph.from_world_graph(wg, rels)
        tree = BlockCutDecompositionPass(graph=lg).apply(SolveTree.seed(lg))
        assert len(tree.root.children) == 1
        bridge_child = tree.root.children[0]
        assert isinstance(bridge_child.cut_contract, BridgeCut)
        assert bridge_child.cut_contract.displacement == (1, 0, -1)
        assert bridge_child.metadata["displacement"] == (1, 0, -1)

        layout = HierarchicalLayoutSolver.production().solve(
            wg, LayoutOptions(relationships=rels)
        )
        assert layout.diagnostics.status in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE)
        assert_zero_coordinate_collisions(layout)
        assert layout.coordinates[4].x > layout.coordinates[3].x
        assert layout.coordinates[4].z < layout.coordinates[3].z

    def test_warp_ramp_chord_and_cross_component_custom_displacement(self) -> None:
        # WarpRampChord preserves custom 3D displacement through _attach_warp_ramp_chords & _build_warp_ramp_edges
        rooms = {i: _make_room(i) for i in (1, 2, 3, 4)}
        c1 = SolveTreeNode("c1", TreeNodeType.RIGID_CLUSTER, frozenset({1, 2}))
        c2 = SolveTreeNode("c2", TreeNodeType.RIGID_CLUSTER, frozenset({3, 4}))
        root_wr = SolveTreeNode("root", TreeNodeType.BLOCK, frozenset(), children=(c1, c2))
        st_wr = SolveTree(root=root_wr, components=(root_wr,), graph=LayoutGraph(rooms=rooms, edges=()))
        severed = (
            LayoutEdge(
                2,
                4,
                int(Direction.east),
                displacement=(1, 0, -1),
                metadata={"warp_ramp_axes": (1,)},
            ),
        )
        st_attached = _attach_warp_ramp_chords(st_wr, severed)
        chords = st_attached.root.warp_ramp_chords
        assert len(chords) == 1
        assert chords[0].displacement == (1, 0, -1)

        inv = inventory_cluster(
            st_attached.root,
            {
                "c1": NodeSolution("c1", {1: Coord3D(0, 0, 0), 2: Coord3D(1, 0, 0)}),
                "c2": NodeSolution("c2", {3: Coord3D(0, 0, 0), 4: Coord3D(1, 0, 0)}),
            },
            LayoutGraph(rooms=rooms, edges=()),
        )
        assert len(inv.active_edges) == 1
        wr_ae = inv.active_edges[0]
        assert wr_ae.direction == (1, 0, -1)
        assert wr_ae.independent_axes is True
        assert wr_ae.axis_min_lengths == (1, 0, 1)
        assert wr_ae.warp_ramp_axes == (1,)

        # Cross-component 4-tuple severed edge + reverse/upper-only/conflicting axis constraints in packing
        comp0 = SolveTreeNode("comp_0", TreeNodeType.BICONNECTED_BLOCK, frozenset({1}))
        comp1 = SolveTreeNode("comp_1", TreeNodeType.BICONNECTED_BLOCK, frozenset({2}))
        comp2 = SolveTreeNode("comp_2", TreeNodeType.BICONNECTED_BLOCK, frozenset({3}))
        wr_base = SolveTreeNode("world_root", TreeNodeType.WORLD_ROOT, frozenset(), children=(comp0, comp1, comp2))
        st_cc = _attach_cross_component_severed_edges(
            SolveTree(root=wr_base, components=(comp0, comp1, comp2)),
            (LayoutEdge(1, 2, int(Direction.east), displacement=(1, 0, -1)),),
        )
        assert st_cc.root.metadata["cross_component_severed_edges"] == ((1, 2, 1, (1, 0, -1)),)

        wr_with_ac = SolveTreeNode(
            "world_root",
            TreeNodeType.WORLD_ROOT,
            frozenset(),
            children=(comp0, comp1, comp2),
            metadata={
                **st_cc.root.metadata,
                "cross_component_axis_constraints": (
                    AxisConstraint(1, 3, 0, "gt", min_distance=2),
                    AxisConstraint(1, 3, 1, "eq"),
                    AxisConstraint(1, 3, 2, "lt", min_distance=1),
                ),
            },
        )
        sols_cc = {
            "comp_0": NodeSolution("comp_0", {1: Coord3D(0, 0, 0)}),
            "comp_1": NodeSolution("comp_1", {2: Coord3D(0, 0, 0)}),
            "comp_2": NodeSolution("comp_2", {3: Coord3D(0, 0, 0)}),
        }
        g_cc = LayoutGraph(rooms={1: rooms[1], 2: rooms[2], 3: rooms[3]}, edges=())
        packed = pack_world_root_components(wr_with_ac, sols_cc, LayoutOptions(), graph=g_cc)
        coords = packed.metadata["all_room_coordinates"]
        assert coords[2].x > coords[1].x and coords[2].z < coords[1].z
        assert coords[1].x - coords[3].x >= 2
        assert coords[3].y == coords[1].y
        assert coords[3].z - coords[1].z >= 1

        # Conflicting cross-component bounds (eff_lo > eff_hi) resolve cleanly without collision
        wr_conf = SolveTreeNode(
            "world_root",
            TreeNodeType.WORLD_ROOT,
            frozenset(),
            children=(comp0, comp1),
            metadata={
                "cross_component_axis_constraints": (
                    AxisConstraint(2, 1, 1, "gt", min_distance=5),
                    AxisConstraint(2, 1, 1, "lt", min_distance=1),
                ),
            },
        )
        packed_conf = pack_world_root_components(
            wr_conf,
            {
                "comp_0": NodeSolution("comp_0", {1: Coord3D(0, 0, 0)}),
                "comp_1": NodeSolution("comp_1", {2: Coord3D(0, 0, 0)}),
            },
            LayoutOptions(),
            graph=LayoutGraph(rooms={1: rooms[1], 2: rooms[2]}, edges=()),
        )
        conf_coords = packed_conf.metadata["all_room_coordinates"]
        assert conf_coords[1] != conf_coords[2]

    def test_reactive_split_and_tree_axis_constraint_helpers(self) -> None:
        # 1. _child_covered_exit_axes with multi-axis inventory edge and solve_3d_deformation_diagnostic
        c_split = SolveTreeNode(
            "c_split",
            TreeNodeType.RIGID_CLUSTER,
            frozenset({10, 11}),
            metadata={"cut_type": "split_pair", "poles": (10, 11)},
        )
        c_sol = NodeSolution("c_split", {10: Coord3D(0, 0, 0), 11: Coord3D(1, 0, 0)})
        parent_node = SolveTreeNode("p", TreeNodeType.BLOCK, frozenset({1, 2}), children=(c_split,))
        inv_diag = ClusterInventory(
            node=parent_node,
            rooms=(1, 2),
            children=(c_split,),
            child_solutions={"c_split": c_sol},
            boundary_ports=frozenset(),
            active_edges=(
                ActiveEdge(
                    edge_id="e_indep",
                    src=1,
                    dst=("c_split", 10),
                    direction=(1, 0, -1),
                    min_length=1,
                    associated_rooms=frozenset({1}),
                    associated_children=frozenset({"c_split"}),
                    independent_axes=True,
                    axis_min_lengths=(1, 0, 1),
                ),
                ActiveEdge(
                    edge_id="e_2",
                    src=("c_split", 11),
                    dst=2,
                    direction=(0, 0, 1),
                    min_length=1,
                    associated_rooms=frozenset({2}),
                    associated_children=frozenset({"c_split"}),
                ),
                ActiveEdge(
                    edge_id="e_12",
                    src=1,
                    dst=2,
                    direction=(1, 0, 0),
                    min_length=1,
                    associated_rooms=frozenset({1, 2}),
                    associated_children=frozenset(),
                ),
            ),
            child_alignments=(),
            gateway_anchors={"c_split": frozenset()},
            aligned_children=frozenset(),
            equated_children=frozenset(),
            axis_constraints=(
                ClusterAxisConstraint(
                    "ac_gt",
                    ("c_split", 11),
                    ("c_split", 10),
                    axis=0,
                    operator="gt",
                    min_distance=3,
                    hard=True,
                ),
                ClusterAxisConstraint(
                    "ac_eq",
                    ("c_split", 11),
                    ("c_split", 10),
                    axis=1,
                    operator="eq",
                    min_distance=0,
                    hard=True,
                ),
                ClusterAxisConstraint(
                    "ac_lt",
                    ("c_split", 10),
                    ("c_split", 11),
                    axis=0,
                    operator="lt",
                    min_distance=2,
                    hard=True,
                ),
                ClusterAxisConstraint(
                    "ac_soft",
                    ("c_split", 10),
                    ("c_split", 11),
                    axis=2,
                    operator="gt",
                    min_distance=5,
                    hard=False,
                ),
            ),
        )
        diag_graph = LayoutGraph(
            rooms={i: _make_room(i) for i in (1, 2, 10, 11)},
            edges=(
                LayoutEdge(1, 10, int(Direction.east), displacement=(1, 0, -1)),
                LayoutEdge(11, 2, int(Direction.up)),
                LayoutEdge(1, 2, int(Direction.east)),
                LayoutEdge(10, 11, int(Direction.east)),
                LayoutEdge(11, 10, int(Direction.west)),
            ),
        )
        any_axes_inv, both_axes_inv = _child_covered_exit_axes(c_split, inv_diag, diag_graph)
        assert any_axes_inv == {0, 2}
        assert both_axes_inv == {2}
        any_axes_g, both_axes_g = _child_covered_exit_axes(c_split, None, diag_graph)
        assert any_axes_g == {0, 2}
        assert both_axes_g == {2}

        diag_reqs = solve_3d_deformation_diagnostic(inv_diag, [c_split], graph=diag_graph)
        assert diag_reqs == [("c_split", {10}, {11}, (1, 0, 0))]

        # 2. split_child_along_direction + _with_split_promoted_axis_constraints across unpacked 2-cut shell
        kept_ac = AxisConstraint(2, 4, 1, "eq")
        stranded_ac = AxisConstraint(4, 5, 0, "gt", min_distance=1)
        sc_node = SolveTreeNode(
            "sc",
            TreeNodeType.SERIES_LOOP,
            frozenset({4, 5}),
            metadata={
                "cut_type": "split_pair",
                "poles": (2, 3),
                "cut_contract": SplitPairCut((2, 3)),
                "axis_constraints": (stranded_ac, kept_ac),
            },
        )
        c_outer = SolveTreeNode(
            "c_outer",
            TreeNodeType.RIGID_CLUSTER,
            frozenset({2, 3}),
            children=(sc_node,),
            metadata={"cut_type": "bridge", "anchor_vnum": 1, "bridge_edge": (1, 2), "direction": 0},
        )
        parent_shell = SolveTreeNode("parent", TreeNodeType.BLOCK, frozenset({1}), children=(c_outer,))
        g_shell = LayoutGraph(
            rooms={i: _make_room(i) for i in (1, 2, 3, 4, 5)},
            edges=(
                LayoutEdge(1, 2, int(Direction.north)),
                LayoutEdge(2, 1, int(Direction.south)),
                LayoutEdge(2, 4, int(Direction.east)),
                LayoutEdge(4, 2, int(Direction.west)),
                LayoutEdge(4, 5, int(Direction.east)),
                LayoutEdge(5, 4, int(Direction.west)),
                LayoutEdge(5, 3, int(Direction.east)),
                LayoutEdge(3, 5, int(Direction.west)),
                LayoutEdge(2, 3, int(Direction.east)),
                LayoutEdge(3, 2, int(Direction.west)),
            ),
        )
        split_res = split_child_along_direction(c_outer, {4}, {5}, (1, 0, 0), {1}, g_shell, "s1")
        assert split_res is not None
        (piece_s, piece_t), unpacked = split_res
        assert [n.node_id for n in unpacked] == ["sc"]
        assert piece_s.metadata.get("axis_constraints") == (kept_ac,)
        assert "axis_constraints" not in piece_t.metadata

        promoted = _with_split_promoted_axis_constraints(parent_shell, [piece_s, piece_t])
        assert promoted.metadata.get("axis_constraints") == (stranded_ac,)

    def test_terrain_scales_1_1_2_with_exit_slope_and_spatial_link(self) -> None:
        rooms = {
            1: _make_room(1, (Exit(int(Direction.east), 2),), sector=1, terrain=TerrainType.CITY),
            2: _make_room(
                2,
                (Exit(int(Direction.west), 1), Exit(int(Direction.south), 4)),
                sector=1,
                terrain=TerrainType.CITY,
            ),
            3: _make_room(3, (Exit(int(Direction.east), 4),), sector=2, terrain=TerrainType.FIELD),
            4: _make_room(
                4,
                (Exit(int(Direction.west), 3), Exit(int(Direction.north), 2)),
                sector=2,
                terrain=TerrainType.FIELD,
            ),
        }
        wg = _make_world_graph(rooms)
        rels = (
            RoomRelationship(
                RelationshipKind.SPATIAL_LINK,
                src=1,
                dst=3,
                displacement=(0, 0, -1),
                bidirectional=True,
            ),
            RoomRelationship(
                RelationshipKind.EXIT_SLOPE,
                src=2,
                dst=4,
                slope_z=-1,
                bidirectional=True,
            ),
        )
        layout = HierarchicalLayoutSolver.production().solve(
            wg,
            LayoutOptions(terrain_scales=TERRAIN_SCALES_1_1_2, relationships=rels),
        )
        assert layout.diagnostics.status in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE)
        assert layout.coord_unit == 2
        assert layout.room_scales[1] == 1
        assert layout.room_scales[3] == 2
        assert layout.room_scales[4] == 2
        assert_zero_coordinate_collisions(layout)

        c = layout.coordinates
        assert c[1].x == c[3].x and c[1].y == c[3].y and c[1].z > c[3].z
        assert c[2].x == c[4].x and c[2].y > c[4].y and c[2].z > c[4].z

    def test_renderers_emit_zero_fake_exits_for_spatial_links(self, tmp_path: Path) -> None:
        rooms = {
            1: _make_room(1, (Exit(int(Direction.east), 2),), name="Bridge W"),
            2: _make_room(2, (Exit(int(Direction.west), 1),), name="Bridge E"),
            3: _make_room(3, (Exit(int(Direction.east), 4),), name="River W"),
            4: _make_room(4, (Exit(int(Direction.west), 3),), name="River E"),
        }
        wg = _make_world_graph(rooms, name="Bridge Over River")
        rels = (
            RoomRelationship(
                RelationshipKind.SPATIAL_LINK,
                src=1,
                dst=3,
                displacement=(0, 0, -1),
                bidirectional=True,
            ),
        )
        layout = HierarchicalLayoutSolver.production().solve(
            wg, LayoutOptions(relationships=rels)
        )
        expected_exits = {
            v: sorted((Direction(e.direction).name, e.dst_vnum) for e in r.exits)
            for v, r in wg.rooms.items()
        }

        # JSON renderer
        json_path = tmp_path / "bridge.json"
        JSONRenderer().render(wg, layout, json_path)
        json_payload = json.loads(json_path.read_text(encoding="utf-8"))
        assert json_payload == build_area_json(wg, layout)
        for room_entry in json_payload["rooms"]:
            actual = sorted((ex["direction"], ex["dst"]) for ex in room_entry["exits"])
            assert actual == expected_exits[room_entry["vnum"]]

        # HTML renderer
        html_path = tmp_path / "bridge.html"
        HTMLRenderer().render(wg, layout, html_path)
        html_text = html_path.read_text(encoding="utf-8")
        match = re.search(
            r'<script id="romutil-data" type="application/json">\s*(.*?)\s*</script>',
            html_text,
            re.DOTALL,
        )
        assert match is not None
        embedded_data = json.loads(match.group(1).replace("<\\/", "</"))
        for room_entry in embedded_data["rooms"]:
            actual = sorted((ex["direction"], ex["dst"]) for ex in room_entry["exits"])
            assert actual == expected_exits[room_entry["vnum"]]

        # SVG renderer: exact line count equals WorldGraph exits and hover descriptions have no fake exits.
        svg_path = tmp_path / "bridge.svg"
        SVGRenderer().render(wg, layout, svg_path)
        svg_root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
        ns = {"svg": "http://www.w3.org/2000/svg"}
        lines = svg_root.findall(".//svg:line", ns)
        assert len(lines) == len(wg.exits) == 4
        exit_labels = [
            "".join(el.itertext())
            for el in svg_root.findall(".//svg:tspan", ns)
            if "Exits:" in "".join(el.itertext())
        ]
        assert len(exit_labels) == 4
        for label in exit_labels:
            assert "down" not in label
            assert "up" not in label

    def test_cli_repeatable_relationships_and_error_handling(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Tiny 4-room ROM area fixture: 1 <-> 2 East (bridge), 3 <-> 4 East (river)
        area_file = tmp_path / "bridge.are"
        area_file.write_text(
            "#AREA\nbridge.are~\nBridge Test~\n{ All } tester Bridge Test~\n1 4\n\n"
            "#ROOMS\n"
            "#1\nBridge West~\nTop bridge.\n~\n0 0 1\nD1\n~\n~\n0 0 2\nS\n"
            "#2\nBridge East~\nTop east.\n~\n0 0 1\nD3\n~\n~\n0 0 1\nS\n"
            "#3\nRiver West~\nBottom river.\n~\n0 0 6\nD1\n~\n~\n0 0 4\nS\n"
            "#4\nRiver East~\nBottom east.\n~\n0 0 6\nD3\n~\n~\n0 0 3\nS\n"
            "#0\n\n#$\n",
            encoding="latin-1",
        )
        rel_a = tmp_path / "rel_a.json"
        rel_b = tmp_path / "rel_b.json"
        rel_a.write_text(
            json.dumps(
                {
                    "relationships": [
                        {"kind": "spatial_link", "src": 1, "dst": 3, "direction": "down"}
                    ]
                }
            ),
            encoding="utf-8",
        )
        rel_b.write_text(
            json.dumps(
                [
                    {
                        "kind": "axis_constraint",
                        "src": 2,
                        "dst": 4,
                        "relation": "east_of",
                        "min_distance": 2,
                    }
                ]
            ),
            encoding="utf-8",
        )

        outbase = str(tmp_path / "cli_rels")
        monkeypatch.setattr(
            "sys.argv",
            [
                "romutil",
                str(area_file),
                "-outbase",
                outbase,
                "-f",
                "json",
                "--relationships",
                str(rel_a),
                "--relationships",
                str(rel_b),
            ],
        )
        with pytest.raises(SystemExit) as exc:
            cli()
        assert exc.value.code == 0

        data = json.loads((tmp_path / "cli_rels.json").read_text(encoding="utf-8"))
        by_vnum = {r["vnum"]: r["coords"] for r in data["rooms"]}
        assert by_vnum[1]["x"] == by_vnum[3]["x"]
        assert by_vnum[1]["y"] == by_vnum[3]["y"]
        assert by_vnum[1]["z"] > by_vnum[3]["z"]
        assert by_vnum[2]["x"] - by_vnum[4]["x"] >= 2

        # Missing relationships file -> non-zero SystemExit
        monkeypatch.setattr(
            "sys.argv",
            ["romutil", str(area_file), "--relationships", str(tmp_path / "missing.json")],
        )
        with pytest.raises(SystemExit) as missing_exc:
            cli()
        assert missing_exc.value.code != 0

        # Invalid JSON / schema -> non-zero SystemExit
        bad_rel = tmp_path / "bad_rel.json"
        bad_rel.write_text('{"relationships": [{"kind": "bogus"}]}', encoding="utf-8")
        monkeypatch.setattr(
            "sys.argv",
            ["romutil", str(area_file), "--relationships", str(bad_rel)],
        )
        with pytest.raises(SystemExit) as bad_exc:
            cli()
        assert bad_exc.value.code != 0

        # main() accepts single Path/str, sequence of Paths, sequence of RoomRelationship, and rejects invalid type.
        out_single = str(tmp_path / "main_single")
        with pytest.raises(SystemExit) as exc_single:
            main([area_file], outbase=out_single, fmt="json", relationships=rel_a)
        assert exc_single.value.code == 0
        assert (tmp_path / "main_single.json").exists()

        out_multi = str(tmp_path / "main_multi")
        rel_paths: list[Path | str] = [rel_a, str(rel_b)]
        with pytest.raises(SystemExit) as exc_multi:
            main([area_file], outbase=out_multi, fmt="json", relationships=rel_paths)
        assert exc_multi.value.code == 0
        assert (tmp_path / "main_multi.json").exists()

        out_objs = str(tmp_path / "main_objs")
        rel_objs = [
            RoomRelationship(RelationshipKind.SPATIAL_LINK, src=1, dst=3, displacement=(0, 0, -1))
        ]
        with pytest.raises(SystemExit) as exc_objs:
            main([area_file], outbase=out_objs, fmt="json", relationships=rel_objs)
        assert exc_objs.value.code == 0
        objs_data = json.loads((tmp_path / "main_objs.json").read_text(encoding="utf-8"))
        objs_coords = {r["vnum"]: r["coords"] for r in objs_data["rooms"]}
        assert objs_coords[1]["z"] > objs_coords[3]["z"]

        with pytest.raises(TypeError, match="relationships must be a sequence"):
            main([area_file], outbase=None, relationships=[123])  # type: ignore[arg-type]

        with pytest.raises(TypeError):
            main([area_file], outbase=None, relationships=42)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 4. Authentic Area Integration Tests
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestAuthenticAreaRelationships:
    """End-to-end integration tests with Midgaard and Moria area fixtures."""

    def test_midgaard_full_relationships(self) -> None:
        wg = _load_fixture_world_graph("midgaard.are")
        rels = load_relationships(EXAMPLES_REL_DIR / "midgaard.json")
        layout = HierarchicalLayoutSolver.production().solve(
            wg, LayoutOptions(timeout_seconds=30, relationships=rels)
        )
        assert layout.diagnostics.status in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE)
        assert_zero_coordinate_collisions(layout)

        c = layout.coordinates
        for bridge_vnum, river_vnum in ((3051, 3200), (3254, 3202), (3253, 3205)):
            assert c[bridge_vnum].x == c[river_vnum].x
            assert c[bridge_vnum].y == c[river_vnum].y
            assert c[bridge_vnum].z > c[river_vnum].z

        # 3049 (Levee) is north and above 3203 (river surface)
        assert c[3049].x == c[3203].x
        assert c[3049].y > c[3203].y
        assert c[3049].z > c[3203].z

        # 3150 (Kate's Diner) is south and above 3203 (river surface)
        assert c[3150].x == c[3203].x
        assert c[3150].y < c[3203].y
        assert c[3150].z > c[3203].z

    def test_midgaard_bridges_only_spatial_links(self) -> None:
        wg = _load_fixture_world_graph("midgaard.are")
        all_rels = load_relationships(EXAMPLES_REL_DIR / "midgaard.json")
        bridges_only = tuple(r for r in all_rels if r.kind is RelationshipKind.SPATIAL_LINK)
        assert len(bridges_only) == 3

        layout = HierarchicalLayoutSolver.production().solve(
            wg, LayoutOptions(timeout_seconds=30, relationships=bridges_only)
        )
        assert layout.diagnostics.status in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE)
        assert_zero_coordinate_collisions(layout)

        c = layout.coordinates
        for bridge_vnum, river_vnum in ((3051, 3200), (3254, 3202), (3253, 3205)):
            assert c[bridge_vnum].x == c[river_vnum].x
            assert c[bridge_vnum].y == c[river_vnum].y
            assert c[bridge_vnum].z > c[river_vnum].z

    def test_moria_slopes(self) -> None:
        wg = _load_fixture_world_graph("moria.are")
        rels = load_relationships(EXAMPLES_REL_DIR / "moria.json")
        layout = HierarchicalLayoutSolver.production().solve(
            wg, LayoutOptions(timeout_seconds=30, relationships=rels)
        )
        assert layout.diagnostics.status in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE)
        assert_zero_coordinate_collisions(layout)

        c = layout.coordinates
        # Sloping tunnels across tiers
        assert c[4060].x > c[4059].x and c[4059].z > c[4060].z
        assert c[4052].y > c[4100].y and c[4052].z > c[4100].z
        assert c[4104].x > c[4152].x and c[4104].z > c[4152].z

        # UP/DOWN vertical holes preserved
        assert c[4020].z > c[4064].z
        assert c[4021].z > c[4115].z
        assert c[4074].z > c[4171].z

        # 4 distinct Z levels across {4059, 4060, 4100, 4152}
        assert len({c[v].z for v in (4059, 4060, 4100, 4152)}) == 4

    def test_canyon_mesa_slopes(self) -> None:
        wg = _load_fixture_world_graph("canyon.are")
        all_rels = load_relationships(EXAMPLES_REL_DIR / "midgaard_region.json")
        canyon_rels = tuple(r for r in all_rels if r.src in wg.rooms and r.dst in wg.rooms)
        assert len(canyon_rels) == 6

        layout = HierarchicalLayoutSolver.production().solve(
            wg, LayoutOptions(timeout_seconds=30, relationships=canyon_rels)
        )
        assert layout.diagnostics.status == SolverStatus.OPTIMAL
        assert_zero_coordinate_collisions(layout)

        c = layout.coordinates
        # Canyon floor -> Mesa West/East slopes maintain exact X alignment (zero transverse shear)
        assert c[9253].x == c[9217].x
        assert c[9254].x == c[9219].x
        assert c[9253].y > c[9217].y
        assert c[9254].y > c[9219].y
        assert c[9253].z > c[9217].z
        assert c[9254].z > c[9219].z
        assert c[9253].z == c[9254].z
        assert c[9254].x > c[9253].x

        # Remaining canyon slopes preserve directional alignment and descending Z steps
        assert c[9206].x == c[9205].x and c[9206].y > c[9205].y and c[9206].z < c[9205].z
        assert c[9225].x == c[9223].x and c[9225].y < c[9223].y and c[9225].z < c[9223].z
        assert c[9226].x == c[9224].x and c[9226].y < c[9224].y and c[9226].z < c[9224].z
        assert c[9248].x == c[9246].x and c[9248].y > c[9246].y and c[9248].z < c[9246].z

    def test_eastern_corridor_sands_and_river_hints(self) -> None:
        corridor_files = (
            "midgaard.are",
            "midennir.are",
            "thalos.are",
            "gnome.are",
            "eastern.are",
            "pyramid.are",
            "mega1.are",
            "newthalos.are",
        )
        parser = Parser()
        parsed_areas = [
            parser.parse((AREAS_DIR / fname).read_text(encoding="latin-1"))
            for fname in corridor_files
        ]
        wg = WorldGraph.from_area_data(merge_areas(parsed_areas, title="eastern_corridor"))
        all_rels = load_relationships(EXAMPLES_REL_DIR / "midgaard_region.json")
        corridor_rels = tuple(
            r for r in all_rels if r.src in wg.rooms and r.dst in wg.rooms
        )

        layout = HierarchicalLayoutSolver.production().solve(
            wg, LayoutOptions(timeout_seconds=20, relationships=corridor_rels)
        )
        assert layout.diagnostics.status in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE)
        assert_zero_coordinate_collisions(layout)

        c = layout.coordinates
        # Midgaard East Gate stays cleanly north of river without vertical shear
        assert c[3053].y - c[3205].y >= 4

        # Sands of Sorrow (#5027) sits directly south and below Near the Sands of Sorrow (#3530)
        # and stretches east past Dwarf Forest (#3502) and Gnome Village junction (#3526).
        assert c[5027].x == c[3530].x
        assert c[5027].y < c[3530].y
        assert c[5027].z < c[3530].z
        assert c[5027].x > c[3502].x
        assert c[5027].x > c[3526].x

        # Nomad Camp remains south of Eastern Road and Pyramid lies east of Strange Glowing Sand
        assert c[5060].y < c[3530].y
        assert c[8700].x - c[5062].x >= 2

        # River rapids descend from On the River (#3205) into A long tunnel (#5001),
        # keeping the mountain tunnel out of ground_inside_rooms.
        from romutil.layout.milp.inventory import (
            _collect_ground_inside_rooms,
            _collect_surface_rooms,
        )

        assert c[5001].z < c[3205].z
        lg_corr = LayoutGraph.from_world_graph(wg, corridor_rels)
        surf_corr = _collect_surface_rooms(lg_corr)
        gi_corr = _collect_ground_inside_rooms(lg_corr, surf_corr)
        assert not ({5001, 5002, 5003, 5004} & gi_corr)

        # River of Lost Souls (#9734) flows east of Gnome Village's eastern mountain clearing (#1561)
        assert c[9734].x > c[1561].x


class TestMidgaardRegionRelationshipsCatalog:
    """Fast structural and topological validation for examples/relationships/midgaard_region.json."""

    def test_midgaard_region_relationships_valid_and_non_degrading(self) -> None:
        from scripts.build_pages import _MIDGAARD_REGION_FILES
        from tests.conftest import require_showcase_area_dir

        rels = load_relationships(EXAMPLES_REL_DIR / "midgaard_region.json")
        assert len(rels) > 0

        areas_dir = require_showcase_area_dir("quickmud", _MIDGAARD_REGION_FILES)
        parser = Parser()
        parsed_areas = [
            parser.parse((areas_dir / fname).read_text(encoding="latin-1"))
            for fname in _MIDGAARD_REGION_FILES
        ]
        wg = WorldGraph.from_area_data(merge_areas(parsed_areas, title="midgaard_region"))

        horizontal_dirs = {
            int(Direction.north),
            int(Direction.east),
            int(Direction.south),
            int(Direction.west),
            int(Direction.northeast),
            int(Direction.northwest),
            int(Direction.southeast),
            int(Direction.southwest),
        }
        for rel in rels:
            assert rel.src in wg.rooms, f"src vnum {rel.src} not found in midgaard_region"
            assert rel.dst in wg.rooms, f"dst vnum {rel.dst} not found in midgaard_region"
            if rel.kind is RelationshipKind.EXIT_SLOPE:
                matching_horizontal = [
                    ex
                    for ex in wg.rooms[rel.src].exits
                    if ex.dst_vnum == rel.dst and int(ex.direction) in horizontal_dirs
                ]
                assert matching_horizontal, (
                    f"exit_slope {rel.src}->{rel.dst} has no horizontal exit in midgaard_region"
                )

        base_simp = ChainedSimplifier([HallwayCompactor(), WarpSeverer()]).simplify(
            LayoutGraph.from_world_graph(wg)
        )
        hinted_simp = ChainedSimplifier([HallwayCompactor(), WarpSeverer()]).simplify(
            LayoutGraph.from_world_graph(wg, rels)
        )
        assert len(hinted_simp.severed_chords) <= len(base_simp.severed_chords)
        assert len(hinted_simp.severed_chords) <= 154

    def test_dylan_cliffs_placed_east_of_midgaard_east_wall(self) -> None:
        """The #9167 east_of #3253 hint keeps Dylan east of Midgaard's East Wall with a short south hop."""
        from romutil.models import is_surface_terrain

        subset_files = (
            "midgaard.are",
            "redferne.are",
            "dylan.are",
            "hood.are",
            "grave.are",
            "midennir.are",
            "eastern.are",
        )
        parser = Parser()
        parsed_areas = [
            parser.parse((AREAS_DIR / fname).read_text(encoding="latin-1"))
            for fname in subset_files
        ]
        wg = WorldGraph.from_area_data(merge_areas(parsed_areas, title="midgaard_dylan"))
        all_rels = load_relationships(EXAMPLES_REL_DIR / "midgaard_region.json")
        subset_rels = tuple(r for r in all_rels if r.src in wg.rooms and r.dst in wg.rooms)
        assert any(
            r.kind is RelationshipKind.AXIS_CONSTRAINT
            and r.src == 9167
            and r.dst == 3253
            and r.relation is AxisRelation.EAST_OF
            for r in subset_rels
        )

        sol = HierarchicalLayoutSolver().solve(
            wg,
            LayoutOptions(timeout_seconds=15, relationships=subset_rels, surface_separation=True),
        )
        assert_zero_coordinate_collisions(sol)
        c = sol.coordinates
        east_wall_x = c[3253].x
        dylan_surface = [
            v for v, r in wg.rooms.items() if r.area_file == "dylan.are" and is_surface_terrain(r.terrain)
        ]
        assert dylan_surface
        assert all(c[v].x > east_wall_x for v in dylan_surface)
        for v in (*range(9167, 9170), *range(9154, 9157), *range(9144, 9153), *range(9111, 9123)):
            if v in c:
                assert c[v].x > east_wall_x

        assert abs(c[9101].y - c[7900].y) <= 3
        assert c[9103].x > east_wall_x
        assert c[3120].x < east_wall_x

        mg_surface_xy = {
            (c[v].x, c[v].y)
            for v, r in wg.rooms.items()
            if r.area_file == "midgaard.are" and is_surface_terrain(r.terrain)
        }
        dylan_surface_xy = {(c[v].x, c[v].y) for v in dylan_surface}
        assert not (mg_surface_xy & dylan_surface_xy)

    def test_mahntor_keep_clear_of_wyvern_trails_and_buildings(self) -> None:
        """Mahn-Tor Keep stays clear of Wyvern's outdoor trails automatically and all rooms with the hint."""
        from collections import defaultdict
        from romutil.layout.milp.inventory import _collect_ground_inside_rooms, _collect_surface_rooms
        from romutil.models import is_surface_terrain

        subset_files = ("thalos.are", "mahntor.are", "wyvern.are", "canyon.are")
        parser = Parser()
        parsed_areas = [
            parser.parse((AREAS_DIR / fname).read_text(encoding="latin-1"))
            for fname in subset_files
        ]
        wg = WorldGraph.from_area_data(merge_areas(parsed_areas, title="mahntor_wyvern"))
        all_rels = load_relationships(EXAMPLES_REL_DIR / "midgaard_region.json")
        subset_rels = tuple(r for r in all_rels if r.src in wg.rooms and r.dst in wg.rooms)
        assert any(
            r.kind is RelationshipKind.AXIS_CONSTRAINT
            and r.src == 2397
            and r.dst == 1712
            and r.relation is AxisRelation.NORTH_OF
            for r in subset_rels
        )
        rels_without_hint = tuple(
            r for r in subset_rels if not (r.src == 2397 and r.dst == 1712)
        )

        # Part A: Without the #2397 north_of #1712 hint, surface and building-over-surface clearance
        # prevent any Mahn-Tor surface or Keep ground-level INSIDE room from overhanging Wyvern trails.
        sol_a = HierarchicalLayoutSolver().solve(
            wg,
            LayoutOptions(timeout_seconds=15, relationships=rels_without_hint, surface_separation=True),
        )
        assert_zero_coordinate_collisions(sol_a)
        ca = sol_a.coordinates
        lg_a = LayoutGraph.from_world_graph(wg, rels_without_hint)
        surf_a = _collect_surface_rooms(lg_a)
        gi_a = _collect_ground_inside_rooms(lg_a, surf_a)

        surf_xy_a: dict[tuple[int, int], set[str]] = defaultdict(set)
        for v, r in wg.rooms.items():
            if v in surf_a:
                surf_xy_a[(ca[v].x, ca[v].y)].add(r.area_file)
        assert not [xy for xy, areas in surf_xy_a.items() if len(areas) > 1]

        wv_trail_cells = {
            (ca[v].x, ca[v].y): ca[v].z
            for v, r in wg.rooms.items()
            if r.area_file == "wyvern.are" and v in surf_a
        }
        # Include the straight horizontal #5267 -> #1701 -> #1702 road segment
        for u, v in ((5267, 1701), (1701, 1702)):
            if ca[u].y == ca[v].y:
                for x in range(min(ca[u].x, ca[v].x), max(ca[u].x, ca[v].x) + 1):
                    wv_trail_cells.setdefault((x, ca[u].y), ca[u].z)
        for v, r in wg.rooms.items():
            if r.area_file == "mahntor.are" and v in gi_a:
                xy = (ca[v].x, ca[v].y)
                if xy in wv_trail_cells:
                    assert ca[v].z <= wv_trail_cells[xy]

        # Part B: With the #2397 north_of #1712 hint, Mahn-Tor and Wyvern share ZERO XY cells of any terrain.
        sol_b = HierarchicalLayoutSolver().solve(
            wg,
            LayoutOptions(timeout_seconds=15, relationships=subset_rels, surface_separation=True),
        )
        assert_zero_coordinate_collisions(sol_b)
        cb = sol_b.coordinates
        assert cb[2397].y > cb[1712].y
        mt_xy_b = {(cb[v].x, cb[v].y) for v, r in wg.rooms.items() if r.area_file == "mahntor.are"}
        wv_xy_b = {(cb[v].x, cb[v].y) for v, r in wg.rooms.items() if r.area_file == "wyvern.are"}
        assert not (mt_xy_b & wv_xy_b)
        surf_xy_b: dict[tuple[int, int], set[str]] = defaultdict(set)
        for v, r in wg.rooms.items():
            if is_surface_terrain(r.terrain):
                surf_xy_b[(cb[v].x, cb[v].y)].add(r.area_file)
        assert not [xy for xy, areas in surf_xy_b.items() if len(areas) > 1]

    def test_mahntor_stays_south_of_eastern_road(self) -> None:
        """Unit surface corridor protection keeps Mahn-Tor south of the Eastern Road (#3502..#3532)."""
        import dataclasses

        subset_files = ("midennir.are", "thalos.are", "wyvern.are", "mahntor.are")
        parser = Parser()
        parsed_areas = [
            parser.parse((AREAS_DIR / fname).read_text(encoding="latin-1"))
            for fname in subset_files
        ]
        merged = merge_areas(parsed_areas, title="eastern_road_mahntor")
        # Append a lightweight eastern road continuation mirroring New Thalos past #3532 (#9669).
        road_vnums = [9669] + [99000 + i for i in range(1, 25)]
        stub_rooms = []
        for i, v in enumerate(road_vnums):
            exits = [Exit(int(Direction.west), 3532 if i == 0 else road_vnums[i - 1])]
            if i + 1 < len(road_vnums):
                exits.append(Exit(int(Direction.east), road_vnums[i + 1]))
            stub_rooms.append(
                Room(
                    vnum=v,
                    name=f"Eastern Road {i}",
                    description="",
                    terrain=TerrainType.FIELD,
                    exits=tuple(exits),
                    area_file="road_stub.are",
                )
            )
        merged = dataclasses.replace(merged, rooms=merged.rooms + tuple(stub_rooms))
        wg = WorldGraph.from_area_data(merged)
        all_rels = load_relationships(EXAMPLES_REL_DIR / "midgaard_region.json")
        subset_rels = tuple(r for r in all_rels if r.src in wg.rooms and r.dst in wg.rooms)

        sol = HierarchicalLayoutSolver().solve(
            wg,
            LayoutOptions(timeout_seconds=15, relationships=subset_rels, surface_separation=True),
        )
        assert_zero_coordinate_collisions(sol)
        c = sol.coordinates
        road_y = c[3525].y
        mt_north = [v for v, r in wg.rooms.items() if r.area_file == "mahntor.are" and c[v].y >= road_y]
        assert not mt_north, f"Mahn-Tor crossed Eastern Road (y={road_y}): {mt_north[:10]}"
        assert c[2397].y > c[1712].y
        mt_xy = {(c[v].x, c[v].y) for v, r in wg.rooms.items() if r.area_file == "mahntor.are"}
        wv_xy = {(c[v].x, c[v].y) for v, r in wg.rooms.items() if r.area_file == "wyvern.are"}
        assert not (mt_xy & wv_xy)

    def test_shire_solves_due_west_of_temple_inside_midgaard(self) -> None:
        """The #3054 south_of #3302 hint keeps Temple inside Midgaard with Shire due west."""
        subset_files = ("midgaard.are", "shire.are", "haon.are")
        parser = Parser()
        parsed_areas = [
            parser.parse((AREAS_DIR / fname).read_text(encoding="latin-1"))
            for fname in subset_files
        ]
        wg = WorldGraph.from_area_data(merge_areas(parsed_areas, title="midgaard_shire_temple"))
        all_rels = load_relationships(EXAMPLES_REL_DIR / "midgaard_region.json")
        subset_rels = tuple(r for r in all_rels if r.src in wg.rooms and r.dst in wg.rooms)
        assert any(
            r.kind is RelationshipKind.AXIS_CONSTRAINT
            and r.src == 3054
            and r.dst == 3302
            and r.relation is AxisRelation.SOUTH_OF
            for r in subset_rels
        )

        sol = HierarchicalLayoutSolver().solve(
            wg,
            LayoutOptions(timeout_seconds=15, relationships=subset_rels, surface_separation=True),
        )
        assert_zero_coordinate_collisions(sol)
        c = sol.coordinates
        assert c[3054].y < c[3302].y
        assert c[3001].x == c[3005].x
        assert c[3001].z > c[3005].z
        assert c[1150].x == c[3001].x
        assert c[1150].y == c[3001].y
        assert c[1150].z < c[3005].z
        assert c[1149].y == c[1150].y

    def test_air_sky_grid_aligned_above_midgaard_landmarks(self) -> None:
        """The 15 air->midgaard spatial_link hints align the 4x5x2 sky grid directly above Midgaard."""
        expected_pairs = (
            (1016, 3001),
            (1018, 3014),
            (1020, 3025),
            (1012, 3009),
            (1013, 3013),
            (1014, 3020),
            (1015, 3024),
            (1007, 3033),
            (1008, 3012),
            (1009, 3017),
            (1010, 3044),
            (1002, 3257),
            (1003, 3040),
            (1004, 3042),
            (1005, 3043),
        )
        subset_files = ("midgaard.are", "air.are", "shire.are")
        parser = Parser()
        parsed_areas = [
            parser.parse((AREAS_DIR / fname).read_text(encoding="latin-1"))
            for fname in subset_files
        ]
        wg = WorldGraph.from_area_data(merge_areas(parsed_areas, title="midgaard_air_shire"))
        all_rels = load_relationships(EXAMPLES_REL_DIR / "midgaard_region.json")
        subset_rels = tuple(r for r in all_rels if r.src in wg.rooms and r.dst in wg.rooms)

        air_links = {
            (r.src, r.dst)
            for r in subset_rels
            if r.kind is RelationshipKind.SPATIAL_LINK
            and r.displacement == (0, 0, -1)
            and r.bidirectional
        }
        for pair in expected_pairs:
            assert pair in air_links, f"Missing bidirectional downward spatial_link for {pair}"

        sol = HierarchicalLayoutSolver.production().solve(
            wg,
            LayoutOptions(timeout_seconds=30, relationships=subset_rels),
        )
        assert_zero_coordinate_collisions(sol)
        c = sol.coordinates

        for air_vnum, mid_vnum in (*expected_pairs, (1017, 3005)):
            assert c[air_vnum].x == c[mid_vnum].x, f"#{air_vnum} x != #{mid_vnum} x"
            assert c[air_vnum].y == c[mid_vnum].y, f"#{air_vnum} y != #{mid_vnum} y"
            assert c[air_vnum].z > c[mid_vnum].z, f"#{air_vnum} z <= #{mid_vnum} z"

        for lower_vnum in range(1001, 1021):
            upper_vnum = lower_vnum + 20
            assert c[upper_vnum].x == c[lower_vnum].x
            assert c[upper_vnum].y == c[lower_vnum].y
            assert c[upper_vnum].z > c[lower_vnum].z

        ground_z = c[3005].z
        ground_vnums = (
            3005, 3014, 3025, 3009, 3013, 3020, 3024,
            3033, 3012, 3017, 3044, 3257, 3040, 3042, 3043,
        )
        for vnum in ground_vnums:
            assert c[vnum].z == ground_z, f"Ground room #{vnum} drifted to z={c[vnum].z} (expected {ground_z})"


class TestContendedChildBridgePromotion:
    """Verify _promote_axis_constraint_bridges splits contended rigid BridgeCut children."""

    @staticmethod
    def _build_grid_with_two_room_wing() -> WorldGraph:
        # 2x5 rigid grid (10..14 north row, 20..24 south row) with wing 24 -S-> 30 -W-> 31
        rooms: dict[int, Room] = {}
        for x in range(5):
            top = 10 + x
            bot = 20 + x
            top_exits: list[Exit] = [Exit(int(Direction.south), bot)]
            bot_exits: list[Exit] = [Exit(int(Direction.north), top)]
            if x > 0:
                top_exits.append(Exit(int(Direction.west), top - 1))
                bot_exits.append(Exit(int(Direction.west), bot - 1))
            if x < 4:
                top_exits.append(Exit(int(Direction.east), top + 1))
                bot_exits.append(Exit(int(Direction.east), bot + 1))
            if bot == 24:
                bot_exits.append(Exit(int(Direction.south), 30))
            rooms[top] = _make_room(top, tuple(top_exits), name=f"Top {x}", terrain=TerrainType.CITY)
            rooms[bot] = _make_room(bot, tuple(bot_exits), name=f"Bot {x}", terrain=TerrainType.CITY)

        rooms[30] = _make_room(
            30,
            (Exit(int(Direction.north), 24), Exit(int(Direction.west), 31)),
            name="Wing Entry",
            terrain=TerrainType.CITY,
        )
        rooms[31] = _make_room(
            31,
            (Exit(int(Direction.east), 30),),
            name="Wing End",
            terrain=TerrainType.CITY,
        )
        return _make_world_graph(rooms)

    def test_splits_contended_bridge_child_and_satisfies_both_constraints(self) -> None:
        from romutil.layout.hierarchy.pipeline import _promote_axis_constraint_bridges

        wg = self._build_grid_with_two_room_wing()
        rels = (
            RoomRelationship(RelationshipKind.AXIS_CONSTRAINT, 30, 14, relation=AxisRelation.SAME_X, min_distance=0),
            RoomRelationship(RelationshipKind.AXIS_CONSTRAINT, 31, 10, relation=AxisRelation.SAME_X, min_distance=0),
        )
        solver = HierarchicalLayoutSolver()
        lg = LayoutGraph.from_world_graph(wg, rels)
        simp = ChainedSimplifier([HallwayCompactor(), WarpSeverer()]).simplify(lg)
        tree = solver.tree_builder.build_tree(simp)

        def _find_rooms(node: SolveTreeNode, target: frozenset[int]) -> bool:
            if node.rooms == target:
                return True
            return any(_find_rooms(ch, target) for ch in node.children)

        # After bridge promotion, {30, 31} must have been split into {30} and promoted {31}.
        assert not _find_rooms(tree.root, frozenset({30, 31}))
        assert _find_rooms(tree.root, frozenset({30}))
        assert _find_rooms(tree.root, frozenset({31}))

        # Verify calling _promote_axis_constraint_bridges directly is idempotent here.
        tree_again = _promote_axis_constraint_bridges(tree, simp.graph.axis_constraints)
        assert _find_rooms(tree_again.root, frozenset({30}))
        assert _find_rooms(tree_again.root, frozenset({31}))

        sol = solver.solve(wg, LayoutOptions(timeout_seconds=15, relationships=rels))
        assert_zero_coordinate_collisions(sol)
        c = sol.coordinates
        assert c[30].x == c[14].x
        assert c[31].x == c[10].x
        assert c[14].x - c[10].x >= 4

    def test_internal_axis_constraint_does_not_split_bridge_child(self) -> None:
        wg = self._build_grid_with_two_room_wing()
        rels = (
            RoomRelationship(RelationshipKind.AXIS_CONSTRAINT, 31, 30, relation=AxisRelation.WEST_OF, min_distance=1),
        )
        solver = HierarchicalLayoutSolver()
        lg = LayoutGraph.from_world_graph(wg, rels)
        simp = ChainedSimplifier([HallwayCompactor(), WarpSeverer()]).simplify(lg)
        tree = solver.tree_builder.build_tree(simp)

        def _find_rooms(node: SolveTreeNode, target: frozenset[int]) -> bool:
            if node.rooms == target:
                return True
            return any(_find_rooms(ch, target) for ch in node.children)

        assert _find_rooms(tree.root, frozenset({30, 31}))
        assert not _find_rooms(tree.root, frozenset({31}))


class TestDarkhavenRegionRelationshipsCatalog:
    """Structural and solve verification for examples/relationships/darkhaven_region.json."""

    @staticmethod
    def _load_darkhaven_world_graph() -> WorldGraph:
        from romutil.parser import parse_file
        from scripts.build_pages import _DARKHAVEN_REGION_FILES
        from tests.conftest import require_showcase_area_dir

        smaug_dir = require_showcase_area_dir("smaugfuss", _DARKHAVEN_REGION_FILES)
        parsed_areas = [parse_file(str(smaug_dir / fname)) for fname in _DARKHAVEN_REGION_FILES]
        return WorldGraph.from_area_data(merge_areas(parsed_areas, title="darkhaven_region"))

    def test_darkhaven_region_relationships_valid_and_non_degrading(self) -> None:
        rels = load_relationships(EXAMPLES_REL_DIR / "darkhaven_region.json")
        assert len(rels) == 38

        wg = self._load_darkhaven_world_graph()
        assert len(wg.rooms) == 1296
        horizontal_dirs = {
            int(Direction.north),
            int(Direction.east),
            int(Direction.south),
            int(Direction.west),
            int(Direction.northeast),
            int(Direction.northwest),
            int(Direction.southeast),
            int(Direction.southwest),
        }
        for rel in rels:
            assert rel.src in wg.rooms, f"src vnum {rel.src} not found in darkhaven_region"
            assert rel.dst in wg.rooms, f"dst vnum {rel.dst} not found in darkhaven_region"
            if rel.kind is RelationshipKind.EXIT_SLOPE:
                matching_horizontal = [
                    ex
                    for ex in wg.rooms[rel.src].exits
                    if ex.dst_vnum == rel.dst and int(ex.direction) in horizontal_dirs
                ]
                assert matching_horizontal, (
                    f"exit_slope {rel.src}->{rel.dst} has no horizontal exit in darkhaven_region"
                )

        base_simp = ChainedSimplifier([HallwayCompactor(), WarpSeverer()]).simplify(
            LayoutGraph.from_world_graph(wg)
        )
        hinted_simp = ChainedSimplifier([HallwayCompactor(), WarpSeverer()]).simplify(
            LayoutGraph.from_world_graph(wg, rels)
        )
        base_pairs = {(sc.src, sc.dst) for sc in base_simp.severed_chords}
        hint_pairs = {(sc.src, sc.dst) for sc in hinted_simp.severed_chords}
        assert len(base_pairs) == 91
        assert base_pairs - hint_pairs == set()
        assert hint_pairs - base_pairs == {(1529, 1585)}

    @pytest.mark.slow
    def test_darkhaven_region_hints_solve_clean_and_satisfy_all_constraints(self) -> None:
        rels = load_relationships(EXAMPLES_REL_DIR / "darkhaven_region.json")
        wg = self._load_darkhaven_world_graph()

        sol = HierarchicalLayoutSolver().solve(
            wg,
            LayoutOptions(timeout_seconds=60, relationships=rels, surface_separation=True),
        )
        assert len(sol.coordinates) == 1296
        assert_zero_coordinate_collisions(sol)
        c = sol.coordinates

        # Verify all 38 relationships are satisfied.
        for rel in rels:
            c1, c2 = c[rel.src], c[rel.dst]
            if rel.kind is RelationshipKind.SPATIAL_LINK:
                assert rel.displacement is not None
                for delta, req in zip(
                    (c2.x - c1.x, c2.y - c1.y, c2.z - c1.z),
                    rel.displacement,
                ):
                    if req == 0:
                        assert delta == 0, f"spatial_link {rel.src}->{rel.dst} violated zero axis"
                    elif req > 0:
                        assert delta > 0, f"spatial_link {rel.src}->{rel.dst} violated + axis"
                    else:
                        assert delta < 0, f"spatial_link {rel.src}->{rel.dst} violated - axis"
            elif rel.kind is RelationshipKind.EXIT_SLOPE:
                assert rel.slope_z is not None
                if rel.slope_z < 0:
                    assert c2.z < c1.z, f"exit_slope {rel.src}->{rel.dst} did not descend"
                else:
                    assert c2.z > c1.z, f"exit_slope {rel.src}->{rel.dst} did not ascend"
            elif rel.kind is RelationshipKind.AXIS_CONSTRAINT:
                assert rel.relation is not None
                ax, op = rel.relation.to_axis_operator()
                p1 = (c1.x, c1.y, c1.z)[ax]
                p2 = (c2.x, c2.y, c2.z)[ax]
                if op == "eq":
                    assert p1 == p2, f"axis_constraint {rel.src} {rel.relation} {rel.dst} failed"
                elif op == "gt":
                    assert p1 - p2 >= rel.min_distance, (
                        f"axis_constraint {rel.src} {rel.relation} {rel.dst} failed"
                    )
                else:
                    assert p2 - p1 >= rel.min_distance, (
                        f"axis_constraint {rel.src} {rel.relation} {rel.dst} failed"
                    )

        # Spot-check key landmarks and verify zero edge crossings on the city ground Z-level.
        city_z = c[21000].z
        assert c[3504].x == c[21075].x == c[21301].x
        assert c[21303].x == c[21296].x and c[21303].y == c[21296].y and c[21303].z < c[21296].z
        assert c[21297].z < c[21275].z
        assert c[21146].y < c[21069].y and c[21146].z == c[21069].z
        assert c[21340].y > c[21339].y and c[21340].z == c[21339].z
        assert c[3405].y < c[3604].y and c[3405].x == c[3604].x
        assert c[6500].z < c[3502].z
        assert c[6503].z > c[6502].z > c[6501].z
        assert c[8908].z < c[8905].z
        assert c[7903].x > c[7910].x
        assert c[7912].z > c[7900].z
        assert c[1547].x > c[1546].x and c[1547].z == c[1546].z
        assert c[2467].z > c[2492].z
        assert c[9875].x > c[21020].x
        assert c[9881].x < c[21015].x
        assert c[9893].y < c[21048].y
        assert c[10300].z < c[21280].z

        def _orient(ax: int, ay: int, bx: int, by: int, cx: int, cy: int) -> int:
            return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

        ground_segs: list[tuple[int, int, int, int, int, int]] = []
        for v, room in wg.rooms.items():
            cv = c[v]
            if cv.z != city_z:
                continue
            for ex in room.exits:
                u = ex.dst_vnum
                if u not in c or v >= u or int(ex.direction) == 10:
                    continue
                cu = c[u]
                if cu.z == city_z:
                    ground_segs.append((v, u, cv.x, cv.y, cu.x, cu.y))

        crossings = []
        for i in range(len(ground_segs)):
            v1, u1, x1, y1, x2, y2 = ground_segs[i]
            for j in range(i + 1, len(ground_segs)):
                v2, u2, x3, y3, x4, y4 = ground_segs[j]
                if len({v1, u1, v2, u2}) < 4:
                    continue
                if (
                    _orient(x1, y1, x2, y2, x3, y3) * _orient(x1, y1, x2, y2, x4, y4) < 0
                    and _orient(x3, y3, x4, y4, x1, y1) * _orient(x3, y3, x4, y4, x2, y2) < 0
                ):
                    crossings.append((ground_segs[i], ground_segs[j]))
        assert crossings == [], f"Unexpected ground-plane crossings: {crossings}"
