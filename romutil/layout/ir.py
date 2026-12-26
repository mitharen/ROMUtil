"""Intermediate representations for the hierarchical layout solver pipeline."""

from __future__ import annotations

import collections
from dataclasses import dataclass, field, replace
from enum import Enum
import logging
from typing import Any, Collection, Mapping, Sequence

from romutil.layout.geometry.primitives import BoundingBox3D
from romutil.models import Direction, Room, TerrainType
from romutil.relationships import (
    AxisConstraint,
    RelationshipKind,
    RoomRelationship,
)
from romutil.types import Coord3D, WorldGraph

logger = logging.getLogger(__name__)

_DIRECTION_OFFSETS: dict[Direction, tuple[int, int, int]] = {
    Direction.north: (0, 1, 0),
    Direction.east: (1, 0, 0),
    Direction.south: (0, -1, 0),
    Direction.west: (-1, 0, 0),
    Direction.up: (0, 0, 1),
    Direction.down: (0, 0, -1),
    Direction.northeast: (1, 1, 0),
    Direction.northwest: (-1, 1, 0),
    Direction.southeast: (1, -1, 0),
    Direction.southwest: (-1, -1, 0),
}

_OFFSET_TO_DIRECTION: dict[tuple[int, int, int], Direction] = {
    vec: direction for direction, vec in _DIRECTION_OFFSETS.items()
}


def direction_to_displacement(direction: int | Direction) -> tuple[int, int, int]:
    """Convert an exit direction or integer into a 3D displacement vector (dx, dy, dz)."""
    if isinstance(direction, Direction):
        d = direction
    else:
        d = Direction(direction)
    return _DIRECTION_OFFSETS[d]


def invert_displacement(disp: tuple[int, int, int]) -> tuple[int, int, int]:
    """Return the negated 3D displacement tuple."""
    return (-int(disp[0]), -int(disp[1]), -int(disp[2]))


def displacement_to_direction_hint(disp: tuple[int, int, int]) -> int:
    """Return the closest canonical Direction integer for a 3D displacement tuple."""
    norm = (int(disp[0]), int(disp[1]), int(disp[2]))
    if norm in _OFFSET_TO_DIRECTION:
        return int(_OFFSET_TO_DIRECTION[norm])
    planar = (norm[0], norm[1], 0)
    if planar in _OFFSET_TO_DIRECTION:
        return int(_OFFSET_TO_DIRECTION[planar])
    raise ValueError(f"Displacement {disp!r} cannot be mapped to a canonical Direction.")


class TreeNodeType(str, Enum):
    """Canonical classification for hierarchical solve tree nodes."""

    WORLD_ROOT = "world_root"
    RIGID_CLUSTER = "rigid_cluster"
    SERIES_LOOP = "series_loop"
    SPLIT_PAIR_CONTAINER = "split_pair_container"
    BLOCK = "block"
    BICONNECTED_BLOCK = "biconnected_block"
    EMPTY = "empty"


class CutType(str, Enum):
    """Topological cut classification defining boundary interfaces between solve tree nodes."""

    ARTICULATION_POINT = "articulation_point"
    BRIDGE = "bridge"
    SPLIT_PAIR = "split_pair"
    WARP_CYCLE = "warp_cycle"


@dataclass(frozen=True)
class SplitPairCut:
    """Cut contract for a 2-cut split-pair separating a component at two poles."""

    poles: tuple[int, int]

    def __post_init__(self) -> None:
        if not isinstance(self.poles, tuple):
            object.__setattr__(self, "poles", tuple(self.poles))


@dataclass(frozen=True)
class ArticulationPointCut:
    """Cut contract for a 1-cut articulation point vertex."""

    anchor_vnum: int


@dataclass(frozen=True)
class BridgeCut:
    """Cut contract for a 1-cut bridge edge."""

    bridge_edge: tuple[int, int]
    direction: int
    weight: int = 1
    anchor_vnum: int | None = None
    displacement: tuple[int, int, int] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.bridge_edge, tuple):
            object.__setattr__(self, "bridge_edge", tuple(self.bridge_edge))
        if self.displacement is not None and not isinstance(self.displacement, tuple):
            object.__setattr__(self, "displacement", tuple(int(c) for c in self.displacement))


@dataclass(frozen=True)
class LayoutEdge:
    """Directed edge in a LayoutGraph connecting room vnums."""

    src: int
    dst: int
    direction: int
    weight: int = 1
    cut: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)
    displacement: tuple[int, int, int] | None = None

    def __post_init__(self) -> None:
        if self.displacement is not None and not isinstance(self.displacement, tuple):
            object.__setattr__(self, "displacement", tuple(int(c) for c in self.displacement))


def get_edge_displacement(edge: LayoutEdge) -> tuple[int, int, int]:
    """Return the effective 3D displacement vector for a LayoutEdge."""
    if edge.displacement is not None:
        return edge.displacement
    return direction_to_displacement(edge.direction)


def bridge_cut_displacement(contract: BridgeCut) -> tuple[int, int, int]:
    """Return the effective 3D displacement vector for a BridgeCut contract."""
    if contract.displacement is not None:
        return contract.displacement
    return direction_to_displacement(contract.direction)


@dataclass(frozen=True)
class LayoutGraph:
    """Internal graph representation of room topologies and layout edges."""

    rooms: Mapping[int, Room]
    edges: Sequence[LayoutEdge]
    coord_unit: int | None = None
    virtual_rooms: frozenset[int] = frozenset()
    axis_constraints: tuple[AxisConstraint, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.edges, tuple):
            object.__setattr__(self, "edges", tuple(self.edges))
        if not isinstance(self.virtual_rooms, frozenset):
            object.__setattr__(self, "virtual_rooms", frozenset(self.virtual_rooms))
        if not isinstance(self.axis_constraints, tuple):
            object.__setattr__(self, "axis_constraints", tuple(self.axis_constraints))

    @classmethod
    def from_world_graph(
        cls,
        graph: WorldGraph,
        relationships: Sequence[RoomRelationship] = (),
    ) -> LayoutGraph:
        """Convert a WorldGraph into a LayoutGraph, optionally applying external relationships."""
        edges: list[LayoutEdge] = []
        ext_sources: dict[int, set[int]] = collections.defaultdict(set)
        ext_dirs: dict[int, set[int]] = collections.defaultdict(set)
        for room in graph.rooms.values():
            for exit_def in room.exits:
                if exit_def.dst_vnum < 0:
                    continue
                try:
                    direction_to_displacement(exit_def.direction)
                except ValueError:
                    continue
                edges.append(
                    LayoutEdge(
                        src=room.vnum,
                        dst=exit_def.dst_vnum,
                        direction=exit_def.direction,
                    )
                )
                if exit_def.dst_vnum not in graph.rooms:
                    ext_sources[exit_def.dst_vnum].add(room.vnum)
                    ext_dirs[exit_def.dst_vnum].add(int(exit_def.direction))

        rooms = dict(graph.rooms)
        virtual_rooms: set[int] = set()
        for dst in sorted(ext_sources):
            if len(ext_sources[dst]) >= 2 and len(ext_dirs[dst]) >= 2:
                rooms[dst] = Room(
                    vnum=dst,
                    name=f"<external:{dst}>",
                    description="",
                    sector=0,
                    terrain=TerrainType.INSIDE,
                    exits=(),
                )
                virtual_rooms.add(dst)

        axis_constraints: list[AxisConstraint] = []
        for rel in relationships:
            if rel.src not in rooms or rel.dst not in rooms:
                continue

            if rel.kind == RelationshipKind.EXIT_SLOPE:
                matched = False
                for idx, edge in enumerate(edges):
                    if edge.src == rel.src and edge.dst == rel.dst:
                        try:
                            base_disp = get_edge_displacement(edge)
                        except ValueError:
                            continue
                        new_disp = (
                            (base_disp[0], base_disp[1], rel.slope_z)
                            if rel.slope_z is not None
                            else rel.displacement
                        )
                        assert new_disp is not None
                        edges[idx] = replace(
                            edge,
                            weight=max(edge.weight, rel.min_distance),
                            displacement=new_disp,
                            metadata={
                                **edge.metadata,
                                "external_relationship": True,
                                "exit_slope": True,
                            },
                        )
                        matched = True
                    elif rel.bidirectional and edge.src == rel.dst and edge.dst == rel.src:
                        try:
                            rev_base = get_edge_displacement(edge)
                        except ValueError:
                            continue
                        if rel.slope_z is not None:
                            new_rev_disp = (rev_base[0], rev_base[1], -rel.slope_z)
                        else:
                            assert rel.displacement is not None
                            new_rev_disp = invert_displacement(rel.displacement)
                        edges[idx] = replace(
                            edge,
                            weight=max(edge.weight, rel.min_distance),
                            displacement=new_rev_disp,
                            metadata={
                                **edge.metadata,
                                "external_relationship": True,
                                "exit_slope": True,
                            },
                        )
                        matched = True
                if not matched:
                    logger.warning(
                        "External exit_slope relationship %d -> %d matched no loaded exit; ignoring.",
                        rel.src,
                        rel.dst,
                    )
            elif rel.kind == RelationshipKind.SPATIAL_LINK:
                assert rel.displacement is not None
                disp = rel.displacement
                dir_hint = displacement_to_direction_hint(disp)
                disp_field = None if sum(1 for c in disp if c != 0) == 1 else disp
                link_meta = {
                    "external_relationship": True,
                    "traversable": False,
                }
                edges.append(
                    LayoutEdge(
                        src=rel.src,
                        dst=rel.dst,
                        direction=dir_hint,
                        weight=rel.min_distance,
                        displacement=disp_field,
                        metadata=link_meta,
                    )
                )
                if rel.bidirectional:
                    inv_disp = invert_displacement(disp)
                    inv_hint = displacement_to_direction_hint(inv_disp)
                    inv_disp_field = (
                        None if sum(1 for c in inv_disp if c != 0) == 1 else inv_disp
                    )
                    edges.append(
                        LayoutEdge(
                            src=rel.dst,
                            dst=rel.src,
                            direction=inv_hint,
                            weight=rel.min_distance,
                            displacement=inv_disp_field,
                            metadata=dict(link_meta),
                        )
                    )
            elif rel.kind == RelationshipKind.AXIS_CONSTRAINT:
                axis_constraints.append(rel.to_axis_constraint())

        return cls(
            rooms=rooms,
            edges=tuple(edges),
            virtual_rooms=frozenset(virtual_rooms),
            axis_constraints=tuple(axis_constraints),
        )


@dataclass(frozen=True)
class CorridorSegment:
    """Collapsed corridor segment between two endpoint room vnums."""

    start_vnum: int
    end_vnum: int
    direction: int
    intermediate_vnums: Sequence[int] = field(default_factory=tuple)
    step_lengths: tuple[int, ...] = ()
    transverse_extent: tuple[int, int] = (0, 0)
    intermediate_scales: tuple[int, ...] = ()
    intermediate_surface: tuple[bool, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.intermediate_vnums, tuple):
            object.__setattr__(self, "intermediate_vnums", tuple(self.intermediate_vnums))
        if not isinstance(self.step_lengths, tuple):
            object.__setattr__(self, "step_lengths", tuple(int(s) for s in self.step_lengths))
        if not isinstance(self.intermediate_scales, tuple):
            object.__setattr__(self, "intermediate_scales", tuple(int(s) for s in self.intermediate_scales))
        if not isinstance(self.intermediate_surface, tuple):
            object.__setattr__(self, "intermediate_surface", tuple(bool(s) for s in self.intermediate_surface))


@dataclass(frozen=True)
class WarpRampChord:
    """Severed chord relaxed along one or two warp-ramp coordinate axes."""

    src: int
    dst: int
    direction: int
    warp_ramp_axes: tuple[int, ...]
    weight: int = 1
    is_compacted: bool = False
    transverse_extent: tuple[int, int] = (0, 0)
    displacement: tuple[int, int, int] | None = None

    def __post_init__(self) -> None:
        normalized = tuple(sorted({int(a) for a in self.warp_ramp_axes}))
        if self.warp_ramp_axes != normalized:
            object.__setattr__(self, "warp_ramp_axes", normalized)


@dataclass(frozen=True)
class SimplifiedGraph:
    """Graph simplified by collapsing linear corridors and severing chords."""

    graph: LayoutGraph
    corridors: Sequence[CorridorSegment] = field(default_factory=tuple)
    severed_chords: Sequence[LayoutEdge] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.corridors, tuple):
            object.__setattr__(self, "corridors", tuple(self.corridors))
        if not isinstance(self.severed_chords, tuple):
            object.__setattr__(self, "severed_chords", tuple(self.severed_chords))


@dataclass(frozen=True)
class SolveTreeNode:
    """Node in a hierarchical solve tree representing a cluster or component."""

    node_id: str
    node_type: TreeNodeType | str
    rooms: frozenset[int] | Collection[int]
    children: Sequence[SolveTreeNode] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.node_type, str) and not isinstance(self.node_type, TreeNodeType):
            try:
                object.__setattr__(self, "node_type", TreeNodeType(self.node_type))
            except ValueError:
                pass
        if not isinstance(self.rooms, frozenset):
            object.__setattr__(self, "rooms", frozenset(self.rooms))
        if not isinstance(self.children, tuple):
            object.__setattr__(self, "children", tuple(self.children))

    @property
    def cut_type(self) -> CutType | None:
        """Inspect and return the CutType for this node if defined in metadata or contract."""
        contract = self.cut_contract
        if contract is not None:
            if isinstance(contract, SplitPairCut):
                return CutType.SPLIT_PAIR
            if isinstance(contract, ArticulationPointCut):
                return CutType.ARTICULATION_POINT
            if isinstance(contract, BridgeCut):
                return CutType.BRIDGE
        raw_cut = self.metadata.get("cut_type")
        if isinstance(raw_cut, CutType):
            return raw_cut
        if isinstance(raw_cut, str):
            try:
                return CutType(raw_cut)
            except ValueError:
                pass
        if "poles" in self.metadata:
            return CutType.SPLIT_PAIR
        if "bridge_edge" in self.metadata:
            return CutType.BRIDGE
        if "anchor_vnum" in self.metadata:
            return CutType.ARTICULATION_POINT
        return None

    @property
    def cut_contract(self) -> SplitPairCut | ArticulationPointCut | BridgeCut | None:
        """Inspect and return the structured cut contract for this node."""
        contract = self.metadata.get("cut_contract")
        if isinstance(contract, (SplitPairCut, ArticulationPointCut, BridgeCut)):
            return contract
        raw_cut = self.metadata.get("cut_type")
        parsed_cut: CutType | None = None
        if isinstance(raw_cut, CutType):
            parsed_cut = raw_cut
        elif isinstance(raw_cut, str):
            try:
                parsed_cut = CutType(raw_cut)
            except ValueError:
                pass
        if parsed_cut == CutType.SPLIT_PAIR or (parsed_cut is None and "poles" in self.metadata):
            poles = self.metadata.get("poles")
            if poles is not None and len(poles) == 2:
                return SplitPairCut(poles=(int(poles[0]), int(poles[1])))
        if parsed_cut == CutType.BRIDGE or (parsed_cut is None and "bridge_edge" in self.metadata):
            edge = self.metadata.get("bridge_edge")
            if edge is not None and len(edge) == 2:
                raw_anchor = self.metadata.get("anchor_vnum")
                raw_disp = self.metadata.get("displacement")
                disp = (
                    (int(raw_disp[0]), int(raw_disp[1]), int(raw_disp[2]))
                    if raw_disp is not None
                    else None
                )
                return BridgeCut(
                    bridge_edge=(int(edge[0]), int(edge[1])),
                    direction=int(self.metadata.get("direction", 0)),
                    weight=int(self.metadata.get("weight", 1)),
                    anchor_vnum=int(raw_anchor) if raw_anchor is not None else None,
                    displacement=disp,
                )
        if parsed_cut == CutType.ARTICULATION_POINT or (
            parsed_cut is None and "anchor_vnum" in self.metadata
        ):
            anchor = self.metadata.get("anchor_vnum")
            if anchor is not None:
                return ArticulationPointCut(anchor_vnum=int(anchor))
        return None

    @property
    def warp_ramp_chords(self) -> tuple[WarpRampChord, ...]:
        """Return warp-ramp chords assigned to this LCA solve tree node."""
        raw = self.metadata.get("warp_ramp_chords", ())
        if not raw:
            return ()
        return tuple(c for c in raw if isinstance(c, WarpRampChord))


@dataclass(frozen=True)
class SolveTree:
    """Hierarchical decomposition solve tree."""

    root: SolveTreeNode
    components: Sequence[SolveTreeNode] = field(default_factory=tuple)
    graph: LayoutGraph | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.components, tuple):
            object.__setattr__(self, "components", tuple(self.components))

    @classmethod
    def seed(cls, graph: LayoutGraph) -> SolveTree:
        """Initialize a seed SolveTree containing all rooms in the graph."""
        if not graph.rooms:
            return cls(
                root=SolveTreeNode(
                    node_id="root",
                    node_type=TreeNodeType.EMPTY,
                    rooms=frozenset(),
                ),
                components=(),
                graph=graph,
            )
        root = SolveTreeNode(
            node_id="seed_root",
            node_type=TreeNodeType.BLOCK,
            rooms=frozenset(graph.rooms.keys()),
        )
        return cls(root=root, components=(root,), graph=graph)


@dataclass(frozen=True)
class NodeSolution:
    """Solved 3D spatial layout coordinates for a single solve tree node."""

    node_id: str
    local_coordinates: Mapping[int, Coord3D]
    sub_boxes: tuple[BoundingBox3D, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    port_coordinates: Mapping[int, Coord3D] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.sub_boxes, tuple):
            object.__setattr__(self, "sub_boxes", tuple(self.sub_boxes))
        if not isinstance(self.port_coordinates, dict):
            object.__setattr__(self, "port_coordinates", dict(self.port_coordinates))

    @property
    def coordinates(self) -> Mapping[int, Coord3D]:
        """Return canonical coordinates strictly for owned rooms."""
        return self.local_coordinates

    @property
    def bounding_box(self) -> BoundingBox3D | None:
        """Compute the minimal enclosing 3D bounding box over sub-boxes or constituent coordinates."""
        if self.sub_boxes:
            return BoundingBox3D(
                min_x=min(b.min_x for b in self.sub_boxes),
                max_x=max(b.max_x for b in self.sub_boxes),
                min_y=min(b.min_y for b in self.sub_boxes),
                max_y=max(b.max_y for b in self.sub_boxes),
                min_z=min(b.min_z for b in self.sub_boxes),
                max_z=max(b.max_z for b in self.sub_boxes),
            )
        all_coords = self.metadata.get("all_room_coordinates")
        if all_coords:
            return BoundingBox3D.from_coordinates(all_coords.values())
        if self.local_coordinates:
            return BoundingBox3D.from_coordinates(self.local_coordinates.values())
        return None


@dataclass(frozen=True)
class TreeSolution:
    """Combined solutions for all solve tree nodes."""

    node_solutions: Mapping[str, NodeSolution]
