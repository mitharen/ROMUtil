"""Stage 1: Inventory and interface classification for layout cluster MILP."""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
from typing import Any, Collection, Mapping, Sequence
import weakref

from romutil.layout.geometry import BoundingBox3D, decompose_into_orthogonal_sub_boxes
from romutil.layout.ir import (
    ArticulationPointCut,
    BridgeCut,
    CutType,
    LayoutEdge,
    LayoutGraph,
    NodeSolution,
    SolveTreeNode,
    SplitPairCut,
    TreeNodeType,
    WarpRampChord,
    bridge_cut_displacement,
    direction_to_displacement,
    get_edge_displacement,
)
from romutil.layout.positional_dag import (
    AXIS_NAMES,
    NodeRef,
    PositionalConstraintDAG,
)
from romutil.models import TerrainType, compute_room_footprints, is_surface_terrain, scale_to_extent
from romutil.relationships import AxisConstraint
from romutil.types import Coord3D, LayoutOptions

EndpointRef = int | tuple[str, int]

_ExtendedFootprintCacheEntry = tuple[
    weakref.ref[LayoutGraph],
    dict[
        frozenset[tuple[Any, int]] | None,
        tuple[int, dict[int, int], dict[int, tuple[int, int]]],
    ],
]
_EXTENDED_FOOTPRINT_CACHE: dict[int, _ExtendedFootprintCacheEntry] = {}

_GraphEdgeLookup = tuple[
    dict[tuple[int, int, tuple[int, int, int]], LayoutEdge],
    dict[tuple[int, int], LayoutEdge],
    dict[frozenset[int], LayoutEdge],
]
_GRAPH_EDGE_LOOKUP_CACHE: dict[int, tuple[weakref.ref[LayoutGraph], _GraphEdgeLookup]] = {}


@dataclass(frozen=True)
class ActiveEdge:
    """Active layout edge between room or boundary port endpoints."""

    edge_id: str
    src: EndpointRef
    dst: EndpointRef
    direction: tuple[int, int, int]
    min_length: int
    associated_rooms: frozenset[int]
    associated_children: frozenset[str]
    allow_transverse_slack: bool = False
    is_compacted: bool | None = None
    src_extent: tuple[int, int] = (0, 0)
    dst_extent: tuple[int, int] = (0, 0)
    transverse_extent: tuple[int, int] = (0, 0)
    warp_ramp_axes: tuple[int, ...] = ()
    independent_axes: bool = False
    axis_min_lengths: tuple[int, int, int] | None = None
    is_surface_corridor: bool = False

    def get_axis_min_length(self, axis: int) -> int:
        """Return minimum step length along the given coordinate axis."""
        if self.axis_min_lengths is not None:
            return self.axis_min_lengths[axis]
        if self.direction[axis] != 0:
            return self.min_length
        return 0


def is_cardinal_edge(ae: ActiveEdge) -> bool:
    """Return True if ae follows a single cardinal axis (X, Y, or Z)."""
    return sum(1 for d in ae.direction if d != 0) == 1


def is_planar_diagonal_edge(ae: ActiveEdge) -> bool:
    """Return True if ae is a coupled 45-degree planar diagonal (NE, NW, SE, or SW)."""
    dx, dy, dz = ae.direction
    return dx != 0 and dy != 0 and dz == 0 and not bool(getattr(ae, "independent_axes", False))


def is_supported_corridor_edge(ae: ActiveEdge) -> bool:
    """Return True if ae is a cardinal or coupled planar 45-degree diagonal corridor."""
    return is_cardinal_edge(ae) or is_planar_diagonal_edge(ae)


def corridor_endpoint_margins(ae: ActiveEdge) -> tuple[int, int]:
    """Return (src_margin, dst_margin) along active planar axes until exiting endpoint footprints."""
    dx, dy, _dz = ae.direction
    src_lo, src_hi = getattr(ae, "src_extent", (0, 0))
    dst_lo, dst_hi = getattr(ae, "dst_extent", (0, 0))
    src_margins: list[int] = []
    dst_margins: list[int] = []
    if dx != 0:
        src_margins.append(src_hi if dx > 0 else src_lo)
        dst_margins.append(dst_lo if dx > 0 else dst_hi)
    if dy != 0:
        src_margins.append(src_hi if dy > 0 else src_lo)
        dst_margins.append(dst_lo if dy > 0 else dst_hi)
    if not src_margins:
        return (0, 0)
    return (min(src_margins), min(dst_margins))


@dataclass(frozen=True)
class ClusterAxisConstraint:
    """Resolved axis constraint within a cluster's MILP entities."""

    constraint_id: str
    src: EndpointRef
    dst: EndpointRef
    axis: int
    operator: str
    min_distance: int
    hard: bool = True
    associated_rooms: frozenset[int] = frozenset()
    associated_children: frozenset[str] = frozenset()


@dataclass(frozen=True)
class SoftAttractionEdge:
    """Soft L1 attraction edge emitted when warp-ramp primary ordering conflicts with Stage 0."""

    edge_id: str
    src: EndpointRef
    dst: EndpointRef
    associated_rooms: frozenset[int] = frozenset()
    associated_children: frozenset[str] = frozenset()


def resolve_endpoint_node_offset_from_solutions(
    ref: EndpointRef,
    child_solutions: Mapping[str, NodeSolution] | None,
) -> tuple[NodeRef, tuple[int, int, int]]:
    """Map an endpoint reference to its base DAG node and 3D integer coordinate offset."""
    if isinstance(ref, int):
        return ref, (0, 0, 0)

    cid, v = ref
    if child_solutions and cid in child_solutions:
        c_sol = child_solutions[cid]
        loc = get_child_coordinate(c_sol, v)
        if loc is None and hasattr(c_sol, "local_coordinates") and v in c_sol.local_coordinates:
            loc = c_sol.local_coordinates[v]
        if loc is not None:
            return cid, (int(loc.x), int(loc.y), int(loc.z))

    return cid, (0, 0, 0)


def get_child_coordinate(c_sol: NodeSolution, vnum: int) -> Coord3D | None:
    """Extract local coordinate for a room or boundary port from a child solution."""
    if vnum in c_sol.local_coordinates:
        return c_sol.local_coordinates[vnum]
    if hasattr(c_sol, "port_coordinates") and vnum in c_sol.port_coordinates:
        return c_sol.port_coordinates[vnum]
    if "port_coordinates" in c_sol.metadata and vnum in c_sol.metadata["port_coordinates"]:
        return c_sol.metadata["port_coordinates"][vnum]
    if "all_room_coordinates" in c_sol.metadata and vnum in c_sol.metadata["all_room_coordinates"]:
        return c_sol.metadata["all_room_coordinates"][vnum]
    return None


def get_all_child_coordinates(c_sol: NodeSolution) -> Mapping[int, Coord3D]:
    """Return all known coordinates for child rooms and boundary ports."""
    coords = dict(c_sol.local_coordinates)
    if hasattr(c_sol, "port_coordinates") and c_sol.port_coordinates:
        coords.update(c_sol.port_coordinates)
    elif "port_coordinates" in c_sol.metadata:
        coords.update(c_sol.metadata["port_coordinates"])
    if "all_room_coordinates" in c_sol.metadata:
        coords.update(c_sol.metadata["all_room_coordinates"])
    return coords


def _get_child_owned_rooms(child: SolveTreeNode, c_sol: NodeSolution) -> set[int]:
    """Return integer room IDs owned by a child or its descendants."""
    local_coords = getattr(c_sol, "local_coordinates", None)
    owned_rooms: set[int] = (
        {r for r in local_coords if isinstance(r, int)}
        if isinstance(local_coords, Mapping)
        else set()
    )
    meta = getattr(c_sol, "metadata", None)
    all_room_coords = (
        meta.get("all_room_coordinates", {}) if meta is not None and hasattr(meta, "get") else {}
    )
    if isinstance(all_room_coords, Mapping):
        owned_rooms.update(r for r in all_room_coords if isinstance(r, int))

    stack: list[SolveTreeNode] = [child]
    visited: set[int] = set()
    while stack:
        cur = stack.pop()
        cur_id = id(cur)
        if cur_id in visited:
            continue
        visited.add(cur_id)
        cur_rooms = getattr(cur, "rooms", None)
        if isinstance(cur_rooms, (set, frozenset, tuple, list)):
            owned_rooms.update(r for r in cur_rooms if isinstance(r, int))
        cur_children = getattr(cur, "children", None)
        if isinstance(cur_children, (tuple, list, set, frozenset)):
            stack.extend(cur_children)

    return owned_rooms


def _get_child_external_ports(
    child: SolveTreeNode,
    c_sol: NodeSolution,
    *,
    all_child_owned_rooms: Collection[int] | None = None,
) -> set[int]:
    """Return non-owned external boundary ports referenced by a child or its solution."""
    owned_rooms = _get_child_owned_rooms(child, c_sol)

    contract_external: set[int] = set()
    contract = getattr(child, "cut_contract", None)
    if isinstance(contract, SplitPairCut):
        poles = getattr(contract, "poles", None)
        if isinstance(poles, (tuple, list)):
            contract_external.update(int(p) for p in poles if isinstance(p, (int, str)))
    elif isinstance(contract, (ArticulationPointCut, BridgeCut)):
        anc = getattr(contract, "anchor_vnum", None)
        if isinstance(anc, (int, str)) and int(anc) not in owned_rooms:
            contract_external.add(int(anc))
    elif contract is None:
        child_meta = getattr(child, "metadata", None)
        if isinstance(child_meta, Mapping):
            raw_poles = child_meta.get("poles")
            if isinstance(raw_poles, (tuple, list)) and len(raw_poles) == 2:
                for p in raw_poles:
                    if isinstance(p, (int, str)):
                        contract_external.add(int(p))
            raw_anc = child_meta.get("anchor_vnum")
            if isinstance(raw_anc, (int, str)) and int(raw_anc) not in owned_rooms:
                contract_external.add(int(raw_anc))

    ports: set[int] = set(get_child_boundary_ports(child))
    port_coords = getattr(c_sol, "port_coordinates", None)
    if isinstance(port_coords, Mapping) and port_coords:
        ports.update(p for p in port_coords if isinstance(p, int))
    meta = getattr(c_sol, "metadata", None)
    meta_ports = meta.get("port_coordinates", {}) if meta is not None and hasattr(meta, "get") else {}
    if isinstance(meta_ports, Mapping):
        ports.update(p for p in meta_ports if isinstance(p, int))

    non_owned_ports = ports - owned_rooms
    if all_child_owned_rooms is None:
        return non_owned_ports | contract_external
    return contract_external | (non_owned_ports & set(all_child_owned_rooms))


@dataclass(frozen=True)
class ChildChildAlignment:
    """Alignment equality between two sibling child boundary ports."""

    base_child_id: str
    target_child_id: str
    base_coord: Coord3D
    target_coord: Coord3D


@dataclass(frozen=True)
class SplitPairResult:
    """Classification results produced by SplitPairHandler."""

    split_children_by_poles: dict[tuple[int, int], list[SolveTreeNode]]
    child_alignments: tuple[ChildChildAlignment, ...]
    equated_children: frozenset[frozenset[str]]
    corridor_edges: tuple[ActiveEdge, ...]
    gateway_anchors: Mapping[str, frozenset[int]]
    aligned_children: frozenset[str]

    @property
    def active_edges(self) -> tuple[ActiveEdge, ...]:
        """All active edges produced by the split-pair handler."""
        return self.corridor_edges


@dataclass(frozen=True)
class GatewayCutResult:
    """Classification results produced by GatewayCutHandler."""

    active_edges: tuple[ActiveEdge, ...]
    gateway_anchors: Mapping[str, frozenset[int]]
    aligned_children: frozenset[str]
    equated_children: frozenset[frozenset[str]]


@dataclass(frozen=True)
class InterChildBridgeResult:
    """Classification results produced by InterChildBridgeHandler."""

    active_edges: tuple[ActiveEdge, ...]
    aligned_children: frozenset[str]


@dataclass(frozen=True)
class ClusterInventory:
    """Inventory of rooms, children, interfaces, and active edges for cluster layout."""

    node: SolveTreeNode
    rooms: tuple[int, ...]
    children: tuple[SolveTreeNode, ...]
    child_solutions: Mapping[str, NodeSolution]
    boundary_ports: frozenset[int]
    active_edges: tuple[ActiveEdge, ...]
    child_alignments: tuple[ChildChildAlignment, ...]
    gateway_anchors: Mapping[str, frozenset[int]]
    aligned_children: frozenset[str]
    equated_children: frozenset[frozenset[str]]
    child_sub_boxes: Mapping[str, tuple[BoundingBox3D, ...]] = field(default_factory=dict)
    graph: LayoutGraph | None = None
    coord_unit: int = 1
    room_scales: Mapping[int, int] = field(default_factory=dict)
    room_extents: Mapping[int, tuple[int, int]] = field(default_factory=dict)
    soft_attraction_edges: tuple[SoftAttractionEdge, ...] = ()
    axis_constraints: tuple[ClusterAxisConstraint, ...] = ()
    surface_rooms: frozenset[int] = frozenset()
    child_surface_boxes: Mapping[str, tuple[BoundingBox3D, ...]] = field(default_factory=dict)
    ground_inside_rooms: frozenset[int] = frozenset()
    child_building_boxes: Mapping[str, tuple[BoundingBox3D, ...]] = field(default_factory=dict)
    child_surface_3d_boxes: Mapping[str, tuple[BoundingBox3D, ...]] = field(default_factory=dict)


def get_child_boundary_ports(child: SolveTreeNode) -> set[int]:
    """Return the set of room IDs that act as boundary ports for this child."""
    ports: set[int] = set()
    contract = child.cut_contract
    if isinstance(contract, SplitPairCut):
        ports.update(contract.poles)
    elif isinstance(contract, (ArticulationPointCut, BridgeCut)):
        anchor = getattr(contract, "anchor_vnum", None)
        if anchor is not None:
            ports.add(int(anchor))
        elif "anchor_vnum" in child.metadata:
            raw_anchor = child.metadata.get("anchor_vnum")
            if raw_anchor is not None:
                ports.add(int(raw_anchor))
    elif (
        child.cut_type == CutType.SPLIT_PAIR
        or child.metadata.get("cut_type") in (CutType.SPLIT_PAIR, "split_pair")
        or "poles" in child.metadata
    ):
        raw_poles = child.metadata.get("poles")
        if raw_poles and len(raw_poles) == 2:
            ports.add(int(raw_poles[0]))
            ports.add(int(raw_poles[1]))
    elif (
        child.cut_type in (CutType.ARTICULATION_POINT, CutType.BRIDGE)
        or child.metadata.get("cut_type")
        in (CutType.ARTICULATION_POINT, "articulation_point", CutType.BRIDGE, "bridge")
        or "anchor_vnum" in child.metadata
    ):
        raw_anchor = child.metadata.get("anchor_vnum")
        if raw_anchor is not None:
            ports.add(int(raw_anchor))

    if "boundary_ports" in child.metadata:
        for p in child.metadata["boundary_ports"]:
            ports.add(int(p))
    contract_ports = getattr(child.cut_contract, "boundary_ports", None)
    if contract_ports:
        for p in contract_ports:
            ports.add(int(p))
    return ports


def get_child_contract_interface_rooms(child: SolveTreeNode) -> set[int]:
    """Return anchor and pole rooms exposed as external interfaces by child cut contract."""
    ports: set[int] = set()
    contract = child.cut_contract
    if isinstance(contract, SplitPairCut):
        ports.update(contract.poles)
    elif isinstance(contract, (ArticulationPointCut, BridgeCut)):
        anchor = getattr(contract, "anchor_vnum", None)
        if anchor is not None:
            ports.add(int(anchor))
        bridge_edge = getattr(contract, "bridge_edge", None)
        if bridge_edge is not None:
            ports.update(int(v) for v in bridge_edge)
    elif "poles" in child.metadata:
        raw_poles = child.metadata["poles"]
        if len(raw_poles) == 2:
            ports.add(int(raw_poles[0]))
            ports.add(int(raw_poles[1]))
    elif "anchor_vnum" in child.metadata:
        raw_anchor = child.metadata.get("anchor_vnum")
        if raw_anchor is not None:
            ports.add(int(raw_anchor))

    if "boundary_ports" in child.metadata:
        for p in child.metadata["boundary_ports"]:
            ports.add(int(p))
    contract_ports = getattr(child.cut_contract, "boundary_ports", None)
    if contract_ports:
        for p in contract_ports:
            ports.add(int(p))
    return ports


def get_child_strictly_interior_rooms(
    child: SolveTreeNode,
    child_solution: NodeSolution | None,
) -> set[int]:
    """Return rooms in child solution that are internal and not contract interface ports."""
    if child_solution is None:
        return set()
    all_rooms = set(child_solution.local_coordinates.keys())
    if "all_room_coordinates" in child_solution.metadata:
        all_rooms.update(child_solution.metadata["all_room_coordinates"].keys())
    interface_ports = get_child_contract_interface_rooms(child)
    return all_rooms - interface_ports



def _expand_room_cells(
    coord: Coord3D,
    extent: tuple[int, int],
) -> set[Coord3D]:
    """Expand a room center coordinate into its closed 3D integer footprint cells."""
    lo, hi = extent
    if lo == 0 and hi == 0:
        return {coord}
    return {
        Coord3D(x, y, coord.z)
        for x in range(coord.x - lo, coord.x + hi + 1)
        for y in range(coord.y - lo, coord.y + hi + 1)
    }


def _boxes_overlap(a: BoundingBox3D, b: BoundingBox3D) -> bool:
    """Return True if two inclusive axis-aligned 3D boxes intersect."""
    return (
        a.min_x <= b.max_x
        and b.min_x <= a.max_x
        and a.min_y <= b.max_y
        and b.min_y <= a.max_y
        and a.min_z <= b.max_z
        and b.min_z <= a.max_z
    )


def _subtract_box(box: BoundingBox3D, hole: BoundingBox3D) -> list[BoundingBox3D]:
    """Return disjoint axis-aligned boxes partitioning ``box \\ hole``."""
    if not _boxes_overlap(box, hole):
        return [box]
    ix0 = max(box.min_x, hole.min_x)
    ix1 = min(box.max_x, hole.max_x)
    iy0 = max(box.min_y, hole.min_y)
    iy1 = min(box.max_y, hole.max_y)
    iz0 = max(box.min_z, hole.min_z)
    iz1 = min(box.max_z, hole.max_z)

    out: list[BoundingBox3D] = []
    if box.min_x < ix0:
        out.append(BoundingBox3D(box.min_x, ix0 - 1, box.min_y, box.max_y, box.min_z, box.max_z))
    if ix1 < box.max_x:
        out.append(BoundingBox3D(ix1 + 1, box.max_x, box.min_y, box.max_y, box.min_z, box.max_z))
    if box.min_y < iy0:
        out.append(BoundingBox3D(ix0, ix1, box.min_y, iy0 - 1, box.min_z, box.max_z))
    if iy1 < box.max_y:
        out.append(BoundingBox3D(ix0, ix1, iy1 + 1, box.max_y, box.min_z, box.max_z))
    if box.min_z < iz0:
        out.append(BoundingBox3D(ix0, ix1, iy0, iy1, box.min_z, iz0 - 1))
    if iz1 < box.max_z:
        out.append(BoundingBox3D(ix0, ix1, iy0, iy1, iz1 + 1, box.max_z))
    return out


def derive_child_sub_boxes(
    child: SolveTreeNode,
    child_solution: NodeSolution,
    boundary_ports: frozenset[int] | None = None,
    room_extents: Mapping[int, tuple[int, int]] | None = None,
) -> tuple[BoundingBox3D, ...]:
    """Derive orthogonal keep-out sub-boxes for a child component within parent context.

    Because child solutions strictly contain interior rooms, keep-out footprints
    naturally and cleanly bound only interior rooms.

    Args:
        child: SolveTreeNode representing the child cluster.
        child_solution: Solved NodeSolution for the child cluster.
        boundary_ports: Optional boundary port room IDs to exclude if present.
        room_extents: Optional mapping of room vnum to (lo, hi) footprint half-extents.

    Returns:
        Tuple of disjoint BoundingBox3D instances representing keep-out obstacles.
    """
    if boundary_ports is None:
        boundary_ports = frozenset(get_child_boundary_ports(child))
    extents = room_extents or {}

    port_footprints: list[tuple[Coord3D, tuple[int, int]]] = []
    seen_port_footprints: set[tuple[Coord3D, tuple[int, int]]] = set()

    def _add_port_footprint(coord: Coord3D, ext: tuple[int, int]) -> None:
        key = (coord, ext)
        if key not in seen_port_footprints:
            seen_port_footprints.add(key)
            port_footprints.append(key)

    for u, coord in child_solution.local_coordinates.items():
        if u in boundary_ports:
            _add_port_footprint(coord, extents.get(u, (0, 0)))
    if hasattr(child_solution, "port_coordinates"):
        for u, coord in child_solution.port_coordinates.items():
            if u in boundary_ports:
                _add_port_footprint(coord, extents.get(u, (0, 0)))
    if "all_room_coordinates" in child_solution.metadata:
        all_rooms = child_solution.metadata["all_room_coordinates"]
        for u in boundary_ports:
            if u in all_rooms:
                _add_port_footprint(all_rooms[u], extents.get(u, (0, 0)))

    # If the child solution has pre-computed sub-boxes (e.g. from normalization or explicit test fixture)
    if child_solution.sub_boxes:
        boundary_port_boxes = [
            BoundingBox3D(
                coord.x - lo,
                coord.x + hi,
                coord.y - lo,
                coord.y + hi,
                coord.z,
                coord.z,
            )
            for coord, (lo, hi) in port_footprints
            if -lo <= hi
        ]
        if not boundary_port_boxes or not any(
            _boxes_overlap(sbox, hole)
            for sbox in child_solution.sub_boxes
            for hole in boundary_port_boxes
        ):
            return child_solution.sub_boxes

        # Carve boundary port footprints geometrically without voxel enumeration
        remaining = list(child_solution.sub_boxes)
        for hole in boundary_port_boxes:
            next_remaining: list[BoundingBox3D] = []
            for sbox in remaining:
                next_remaining.extend(_subtract_box(sbox, hole))
            remaining = next_remaining
            if not remaining:
                return ()
        return tuple(remaining)

    boundary_port_coords: set[Coord3D] = set()
    for coord, ext in port_footprints:
        boundary_port_coords.update(_expand_room_cells(coord, ext))

    # For leaf children without pre-computed sub-boxes
    if not child.children:
        interior_cells = set()
        for u, coord in child_solution.local_coordinates.items():
            if isinstance(u, int) and u not in boundary_ports:
                for cell in _expand_room_cells(coord, extents.get(u, (0, 0))):
                    if cell not in boundary_port_coords:
                        interior_cells.add(cell)
        if "all_room_coordinates" in child_solution.metadata:
            for u, coord in child_solution.metadata["all_room_coordinates"].items():
                if u not in boundary_ports:
                    ext = extents.get(u, (0, 0)) if isinstance(u, int) else (0, 0)
                    for cell in _expand_room_cells(coord, ext):
                        if cell not in boundary_port_coords:
                            interior_cells.add(cell)
        if not interior_cells:
            return ()
        return decompose_into_orthogonal_sub_boxes(interior_cells)

    # For composite children, derive occupied cells from constituent interior rooms and translated child sub-boxes
    occupied_cells: set[Coord3D] = set()
    if "all_room_coordinates" in child_solution.metadata:
        for u, coord in child_solution.metadata["all_room_coordinates"].items():
            if u not in boundary_ports:
                ext = extents.get(u, (0, 0)) if isinstance(u, int) else (0, 0)
                for cell in _expand_room_cells(coord, ext):
                    if cell not in boundary_port_coords:
                        occupied_cells.add(cell)
    else:
        for u, coord in child_solution.local_coordinates.items():
            if u not in boundary_ports:
                ext = extents.get(u, (0, 0)) if isinstance(u, int) else (0, 0)
                for cell in _expand_room_cells(coord, ext):
                    if cell not in boundary_port_coords:
                        occupied_cells.add(cell)

    child_offsets = child_solution.metadata.get("child_offsets", {})
    child_sub_boxes_map = child_solution.metadata.get("child_sub_boxes", {})

    for k in child.children:
        k_id = k.node_id
        offset = child_offsets.get(k_id)
        if offset is None:
            continue

        sboxes = child_sub_boxes_map.get(k_id)
        if sboxes is None:
            continue

        for sbox in sboxes:
            for x in range(sbox.min_x, sbox.max_x + 1):
                for y in range(sbox.min_y, sbox.max_y + 1):
                    for z in range(sbox.min_z, sbox.max_z + 1):
                        cell = Coord3D(x + offset.x, y + offset.y, z + offset.z)
                        if cell not in boundary_port_coords:
                            occupied_cells.add(cell)

    if occupied_cells:
        return decompose_into_orthogonal_sub_boxes(occupied_cells)

    bbox = child_solution.bounding_box
    if bbox is not None:
        return (bbox,)
    return ()


def _collect_surface_rooms(graph: LayoutGraph) -> frozenset[int]:
    """Collect real ground-surface room IDs, including compacted corridor intermediates."""
    surface: set[int] = {
        vnum
        for vnum, room in graph.rooms.items()
        if vnum not in graph.virtual_rooms
        and is_surface_terrain(getattr(room, "terrain", None))
    }
    for edge in graph.edges:
        corr = edge.metadata.get("corridor") if edge.metadata else None
        if corr is None or not corr.intermediate_vnums:
            continue
        inter_surf = getattr(corr, "intermediate_surface", ())
        if len(inter_surf) == len(corr.intermediate_vnums):
            for vnum, is_surf in zip(corr.intermediate_vnums, inter_surf):
                if is_surf:
                    surface.add(vnum)
        elif corr.start_vnum in surface and corr.end_vnum in surface:
            surface.update(corr.intermediate_vnums)
    return frozenset(surface)


def _collect_ground_inside_rooms(
    graph: LayoutGraph,
    surface_rooms: frozenset[int],
) -> frozenset[int]:
    """Collect ground-level INSIDE rooms reachable horizontally (dz == 0) from surface rooms."""
    if not surface_rooms:
        return frozenset()
    h_adj: dict[int, set[int]] = collections.defaultdict(set)
    planar_corridors: list[LayoutEdge] = []
    for edge in graph.edges:
        if edge.cut:
            continue
        try:
            _dx, _dy, dz = get_edge_displacement(edge)
        except ValueError:
            continue
        if dz != 0:
            continue
        h_adj[edge.src].add(edge.dst)
        h_adj[edge.dst].add(edge.src)
        corr = edge.metadata.get("corridor") if edge.metadata else None
        if corr is not None and corr.intermediate_vnums:
            planar_corridors.append(edge)

    seeds = {
        vnum
        for vnum in surface_rooms
        if vnum in graph.rooms and vnum not in graph.virtual_rooms
    }
    ground_inside: set[int] = set()
    visited = set(seeds)
    queue = collections.deque(seeds)
    while queue:
        u = queue.popleft()
        for nb in h_adj.get(u, ()):
            if nb in visited or nb not in graph.rooms or nb in graph.virtual_rooms:
                continue
            if getattr(graph.rooms[nb], "terrain", None) == TerrainType.INSIDE:
                visited.add(nb)
                ground_inside.add(nb)
                queue.append(nb)

    for edge in planar_corridors:
        if edge.src not in visited or edge.dst not in visited:
            continue
        corr = edge.metadata["corridor"]
        inter_surf = getattr(corr, "intermediate_surface", ())
        if len(inter_surf) == len(corr.intermediate_vnums):
            for vnum, is_surf in zip(corr.intermediate_vnums, inter_surf):
                if not is_surf and vnum not in surface_rooms:
                    ground_inside.add(vnum)
        elif edge.src in ground_inside and edge.dst in ground_inside:
            for vnum in corr.intermediate_vnums:
                if vnum not in surface_rooms:
                    ground_inside.add(vnum)

    return frozenset(ground_inside)


def _derive_filtered_child_boxes(
    child: SolveTreeNode,
    child_solution: NodeSolution,
    *,
    allowed_rooms: frozenset[int],
    project_z0: bool,
    boundary_ports: frozenset[int] | None = None,
    room_extents: Mapping[int, tuple[int, int]] | None = None,
    include_surface_corridors: bool = False,
) -> tuple[BoundingBox3D, ...]:
    """Derive orthogonal keep-out boxes for interior child rooms matching allowed_rooms."""
    surf_corrs = (
        child_solution.metadata.get("surface_corridor_coordinates")
        if include_surface_corridors and child_solution.metadata
        else None
    )
    if not allowed_rooms and not surf_corrs:
        return ()
    if boundary_ports is None:
        boundary_ports = frozenset(get_child_boundary_ports(child))
    extents = room_extents or {}

    all_coords = (
        child_solution.metadata.get("all_room_coordinates") if child_solution.metadata else None
    )
    source_coords = all_coords if all_coords else child_solution.local_coordinates

    cells: set[Coord3D] = set()
    if allowed_rooms:
        for u, coord in source_coords.items():
            if isinstance(u, int) and u in allowed_rooms and u not in boundary_ports:
                target_z = 0 if project_z0 else coord.z
                cells.update(
                    _expand_room_cells(Coord3D(coord.x, coord.y, target_z), extents.get(u, (0, 0)))
                )

    if surf_corrs:
        port_coords_map = getattr(child_solution, "port_coordinates", {}) or {}
        port_xy: set[tuple[int, int]] = set()
        for p in boundary_ports:
            p_coord = source_coords.get(p)
            if p_coord is None:
                p_coord = port_coords_map.get(p)
            if p_coord is not None:
                for c in _expand_room_cells(p_coord, extents.get(p, (0, 0))):
                    port_xy.add((c.x, c.y))
        for coord in surf_corrs.values():
            if (coord.x, coord.y) in port_xy:
                continue
            target_z = 0 if project_z0 else coord.z
            cells.add(Coord3D(coord.x, coord.y, target_z))

    if not cells:
        return ()
    return decompose_into_orthogonal_sub_boxes(cells)


def derive_child_surface_boxes(
    child: SolveTreeNode,
    child_solution: NodeSolution,
    *,
    surface_rooms: frozenset[int],
    boundary_ports: frozenset[int] | None = None,
    room_extents: Mapping[int, tuple[int, int]] | None = None,
) -> tuple[BoundingBox3D, ...]:
    """Derive 2D-projected (z=0) keep-out rectangles for interior surface rooms of a child.

    Boundary ports are excluded strictly by room ID so an interior surface room stacked
    vertically above or below a boundary port retains its XY keep-out footprint for
    unrelated surface entities.
    """
    return _derive_filtered_child_boxes(
        child=child,
        child_solution=child_solution,
        allowed_rooms=surface_rooms,
        project_z0=True,
        boundary_ports=boundary_ports,
        room_extents=room_extents,
        include_surface_corridors=True,
    )


def derive_child_surface_3d_boxes(
    child: SolveTreeNode,
    child_solution: NodeSolution,
    *,
    surface_rooms: frozenset[int],
    boundary_ports: frozenset[int] | None = None,
    room_extents: Mapping[int, tuple[int, int]] | None = None,
) -> tuple[BoundingBox3D, ...]:
    """Derive true-Z orthogonal keep-out boxes for interior surface rooms of a child."""
    return _derive_filtered_child_boxes(
        child=child,
        child_solution=child_solution,
        allowed_rooms=surface_rooms,
        project_z0=False,
        boundary_ports=boundary_ports,
        room_extents=room_extents,
        include_surface_corridors=True,
    )


def derive_child_building_boxes(
    child: SolveTreeNode,
    child_solution: NodeSolution,
    *,
    ground_inside_rooms: frozenset[int],
    boundary_ports: frozenset[int] | None = None,
    room_extents: Mapping[int, tuple[int, int]] | None = None,
) -> tuple[BoundingBox3D, ...]:
    """Derive true-Z orthogonal keep-out boxes for interior ground-level INSIDE rooms of a child."""
    return _derive_filtered_child_boxes(
        child=child,
        child_solution=child_solution,
        allowed_rooms=ground_inside_rooms,
        project_z0=False,
        boundary_ports=boundary_ports,
        room_extents=room_extents,
    )


class SplitPairHandler:
    """Classifies split-pair children, anchor alignments, and transverse slack corridors."""

    def __init__(
        self,
        node: SolveTreeNode,
        child_solutions: Mapping[str, NodeSolution],
        graph: LayoutGraph,
        boundary_ports: frozenset[int] | None = None,
    ) -> None:
        self.node = node
        self.child_solutions = child_solutions
        self.graph = graph
        self.rooms = tuple(sorted(node.rooms))
        self.room_set = set(self.rooms)
        self.boundary_ports = frozenset(boundary_ports or ())
        self.children = tuple(node.children)
        child_strictly_interior: set[int] = set()
        for child in self.children:
            child_strictly_interior.update(
                get_child_strictly_interior_rooms(child, self.child_solutions.get(child.node_id))
            )
        self.external_ports = frozenset(p for p in self.boundary_ports if p not in child_strictly_interior)
        self.all_local_rooms = set(self.rooms) | set(self.external_ports)

    def group_split_children(self) -> dict[tuple[int, int], list[SolveTreeNode]]:
        """Identify split-pair children and group them by canonical poles (min, max)."""
        split_children_by_poles: dict[tuple[int, int], list[SolveTreeNode]] = {}
        for child in self.children:
            if child.node_id not in self.child_solutions:
                continue
            poles: tuple[int, int] | None = None
            contract = child.cut_contract
            if isinstance(contract, SplitPairCut):
                poles = contract.poles
            elif contract is None:
                if (
                    child.cut_type == CutType.SPLIT_PAIR
                    or child.metadata.get("cut_type") in (CutType.SPLIT_PAIR, "split_pair")
                    or "poles" in child.metadata
                ):
                    raw_poles = child.metadata.get("poles")
                    if raw_poles and len(raw_poles) == 2:
                        poles = (int(raw_poles[0]), int(raw_poles[1]))

            if poles is not None:
                p0, p1 = poles[0], poles[1]
                c_sol = self.child_solutions[child.node_id]
                if get_child_coordinate(c_sol, p0) is not None and get_child_coordinate(c_sol, p1) is not None:
                    can_pair = (min(p0, p1), max(p0, p1))
                    split_children_by_poles.setdefault(can_pair, []).append(child)

        # Support container-level split metadata
        if self.node.cut_type in (CutType.SPLIT_PAIR, "split_pair") or (
            self.node.node_type in (TreeNodeType.SPLIT_PAIR_CONTAINER, "split_pair_container")
            and "poles" in self.node.metadata
        ):
            raw_node_poles = self.node.metadata.get("poles")
            if raw_node_poles and len(raw_node_poles) == 2:
                np0, np1 = int(raw_node_poles[0]), int(raw_node_poles[1])
                can_pair = (min(np0, np1), max(np0, np1))
                for child in self.children:
                    if child.node_id in self.child_solutions:
                        c_sol = self.child_solutions[child.node_id]
                        if get_child_coordinate(c_sol, np0) is not None and get_child_coordinate(c_sol, np1) is not None:
                            if child not in split_children_by_poles.get(can_pair, []):
                                split_children_by_poles.setdefault(can_pair, []).append(child)

        return split_children_by_poles

    def _find_children_with_parent_corridors(
        self,
        split_children_by_poles: Mapping[tuple[int, int], Sequence[SolveTreeNode]],
    ) -> set[str]:
        """Identify children that connect to parent rooms via boundary port corridor exits."""
        result: set[str] = set()
        for (p0, p1), split_children in split_children_by_poles.items():
            for sc in split_children:
                if sc.node_id not in self.child_solutions:
                    continue
                c_sol = self.child_solutions[sc.node_id]
                c_coords = c_sol.local_coordinates
                for edge in self.graph.edges:
                    if edge.cut or {edge.src, edge.dst} == {p0, p1}:
                        continue
                    if edge.src in self.all_local_rooms and edge.dst in self.all_local_rooms:
                        continue
                    if (
                        (edge.src in self.all_local_rooms and edge.dst in c_coords and edge.dst not in self.all_local_rooms)
                        or (edge.dst in self.all_local_rooms and edge.src in c_coords and edge.src not in self.all_local_rooms)
                    ):
                        try:
                            get_edge_displacement(edge)
                            result.add(sc.node_id)
                            break
                        except ValueError:
                            pass
        return result

    def align_children(
        self,
        split_children_by_poles: Mapping[tuple[int, int], Sequence[SolveTreeNode]],
        room_anchored_children: dict[int, list[str]] | None = None,
        children_with_corridors: set[str] | None = None,
    ) -> tuple[
        list[ChildChildAlignment],
        set[frozenset[str]],
        dict[str, set[int]],
        set[str],
    ]:
        """Align split-pair children to sibling children."""
        if room_anchored_children is None:
            room_anchored_children = {}
        if children_with_corridors is None:
            children_with_corridors = self._find_children_with_parent_corridors(split_children_by_poles)

        child_alignments: list[ChildChildAlignment] = []
        equated_children: set[frozenset[str]] = set()
        gateway_anchors: dict[str, set[int]] = {c.node_id: set() for c in self.children}
        aligned_children: set[str] = set()

        for (p0, p1), split_children in split_children_by_poles.items():
            if not split_children:
                continue

            for child in split_children:
                if child.node_id in children_with_corridors:
                    aligned_children.add(child.node_id)

            if len(split_children) > 1 and p0 not in self.room_set and p1 not in self.room_set:
                base_child = split_children[0]
                base_sol = self.child_solutions[base_child.node_id]
                base_pc0 = get_child_coordinate(base_sol, p0)
                base_pc1 = get_child_coordinate(base_sol, p1)
                if base_pc0 is not None and base_pc1 is not None:
                    base_vec = (
                        base_pc1.x - base_pc0.x,
                        base_pc1.y - base_pc0.y,
                        base_pc1.z - base_pc0.z,
                    )
                    for child in split_children[1:]:
                        c_sol = self.child_solutions[child.node_id]
                        pc0 = get_child_coordinate(c_sol, p0)
                        pc1 = get_child_coordinate(c_sol, p1)
                        if pc0 is not None and pc1 is not None:
                            child_vec = (
                                pc1.x - pc0.x,
                                pc1.y - pc0.y,
                                pc1.z - pc0.z,
                            )
                            child_alignments.append(
                                ChildChildAlignment(
                                    base_child_id=base_child.node_id,
                                    target_child_id=child.node_id,
                                    base_coord=base_pc0,
                                    target_coord=pc0,
                                )
                            )
                            if base_vec == child_vec:
                                child_alignments.append(
                                    ChildChildAlignment(
                                        base_child_id=base_child.node_id,
                                        target_child_id=child.node_id,
                                        base_coord=base_pc1,
                                        target_coord=pc1,
                                    )
                                )
                            equated_children.add(frozenset({base_child.node_id, child.node_id}))
                    for idx1 in range(len(split_children)):
                        for idx2 in range(idx1 + 1, len(split_children)):
                            equated_children.add(
                                frozenset({split_children[idx1].node_id, split_children[idx2].node_id})
                            )

        return (
            child_alignments,
            equated_children,
            gateway_anchors,
            aligned_children,
        )

    def build_corridor_active_edges(
        self,
        split_children_by_poles: Mapping[tuple[int, int], Sequence[SolveTreeNode]],
        equated_children: set[frozenset[str]],
    ) -> tuple[list[ActiveEdge], dict[str, set[int]], set[str]]:
        """Build active edges for external parent-to-split, inter-split, and split-pair span corridors."""
        corridor_edges: list[ActiveEdge] = []
        gateway_anchors: dict[str, set[int]] = {c.node_id: set() for c in self.children}
        aligned_children: set[str] = set()
        seen_split_corridors: set[frozenset[EndpointRef]] = set()
        other_split_children: list[
            tuple[SolveTreeNode, Mapping[int, Coord3D], set[int]]
        ] = [
            (
                other,
                get_all_child_coordinates(self.child_solutions[other.node_id])
                if other.node_id in self.child_solutions
                else {},
                get_child_boundary_ports(other),
            )
            for other in self.children
            if (
                other.cut_type == CutType.SPLIT_PAIR
                or isinstance(other.cut_contract, SplitPairCut)
                or other.metadata.get("cut_type") in (CutType.SPLIT_PAIR, "split_pair")
            )
        ]

        for (p0, p1), split_children in split_children_by_poles.items():
            for sc in split_children:
                c_coords = get_all_child_coordinates(self.child_solutions[sc.node_id])
                for edge in self.graph.edges:
                    if edge.cut or (edge.src not in c_coords and edge.dst not in c_coords):
                        continue
                    if {edge.src, edge.dst} == {p0, p1}:
                        continue
                    if edge.src in self.all_local_rooms and edge.dst in self.all_local_rooms:
                        continue
                    try:
                        disp = get_edge_displacement(edge)
                    except ValueError:
                        continue

                    # Parent room to split-pair child room
                    if edge.src in self.all_local_rooms and edge.dst in c_coords and edge.dst not in self.all_local_rooms:
                        u, v = edge.src, edge.dst
                        corridor_key: frozenset[EndpointRef] = frozenset([u, (sc.node_id, v)])
                        if corridor_key not in seen_split_corridors:
                            seen_split_corridors.add(corridor_key)
                            corridor_edges.append(
                                ActiveEdge(
                                    edge_id=f"ext_{sc.node_id}_{u}_{v}",
                                    src=u,
                                    dst=(sc.node_id, v),
                                    direction=disp,
                                    min_length=max(1, edge.weight),
                                    associated_rooms=frozenset({u}),
                                    associated_children=frozenset({sc.node_id}),
                                    allow_transverse_slack=True,
                                )
                            )
                            gateway_anchors[sc.node_id].add(u)
                            aligned_children.add(sc.node_id)
                    elif edge.dst in self.all_local_rooms and edge.src in c_coords and edge.src not in self.all_local_rooms:
                        u, v = edge.dst, edge.src
                        corridor_key_rev: frozenset[EndpointRef] = frozenset([u, (sc.node_id, v)])
                        if corridor_key_rev not in seen_split_corridors:
                            seen_split_corridors.add(corridor_key_rev)
                            corridor_edges.append(
                                ActiveEdge(
                                    edge_id=f"ext_{sc.node_id}_{v}_{u}",
                                    src=(sc.node_id, v),
                                    dst=u,
                                    direction=disp,
                                    min_length=max(1, edge.weight),
                                    associated_rooms=frozenset({u}),
                                    associated_children=frozenset({sc.node_id}),
                                    allow_transverse_slack=True,
                                )
                            )
                            gateway_anchors[sc.node_id].add(u)
                            aligned_children.add(sc.node_id)
                    else:
                        # Inter-child edge to split-pair boundary ports
                        for other, other_coords, other_ports in other_split_children:
                            if other.node_id == sc.node_id:
                                continue
                            if frozenset({other.node_id, sc.node_id}) in equated_children:
                                continue
                            if edge.src == edge.dst:
                                continue
                            if (edge.src in c_coords and edge.dst in c_coords) or (
                                edge.src in other_coords and edge.dst in other_coords
                            ):
                                continue

                            if (
                                edge.src in other_ports
                                and edge.dst in c_coords
                                and edge.src not in c_coords
                                and edge.dst not in other_coords
                            ):
                                corridor_key_ic1: frozenset[EndpointRef] = frozenset([(other.node_id, edge.src), (sc.node_id, edge.dst)])
                                if corridor_key_ic1 not in seen_split_corridors:
                                    seen_split_corridors.add(corridor_key_ic1)
                                    corridor_edges.append(
                                        ActiveEdge(
                                            edge_id=f"ext_{other.node_id}_{sc.node_id}_{edge.src}_{edge.dst}",
                                            src=(other.node_id, edge.src),
                                            dst=(sc.node_id, edge.dst),
                                            direction=disp,
                                            min_length=max(1, edge.weight),
                                            associated_rooms=frozenset(),
                                            associated_children=frozenset({other.node_id, sc.node_id}),
                                            allow_transverse_slack=True,
                                        )
                                    )
                                    aligned_children.add(sc.node_id)
                            elif (
                                edge.dst in other_ports
                                and edge.src in c_coords
                                and edge.dst not in c_coords
                                and edge.src not in other_coords
                            ):
                                corridor_key_ic2: frozenset[EndpointRef] = frozenset([(sc.node_id, edge.src), (other.node_id, edge.dst)])
                                if corridor_key_ic2 not in seen_split_corridors:
                                    seen_split_corridors.add(corridor_key_ic2)
                                    corridor_edges.append(
                                        ActiveEdge(
                                            edge_id=f"ext_{sc.node_id}_{other.node_id}_{edge.src}_{edge.dst}",
                                            src=(sc.node_id, edge.src),
                                            dst=(other.node_id, edge.dst),
                                            direction=disp,
                                            min_length=max(1, edge.weight),
                                            associated_rooms=frozenset(),
                                            associated_children=frozenset({sc.node_id, other.node_id}),
                                            allow_transverse_slack=True,
                                        )
                                    )
                                    aligned_children.add(sc.node_id)

        # Couple split-pair containers whose poles are in parent room set via active edges
        for (p0, p1), split_children in split_children_by_poles.items():
            if p0 in self.all_local_rooms and p1 in self.all_local_rooms:
                if len(split_children) > 1 and p0 not in self.room_set and p1 not in self.room_set:
                    continue
                for sc in split_children:
                    if sc.node_id in aligned_children:
                        continue
                    if sc.node_id not in self.child_solutions:
                        continue
                    c_sol = self.child_solutions[sc.node_id]
                    pc0 = get_child_coordinate(c_sol, p0)
                    pc1 = get_child_coordinate(c_sol, p1)
                    if pc0 is None or pc1 is None:
                        continue
                    pdx = pc1.x - pc0.x
                    pdy = pc1.y - pc0.y
                    pdz = pc1.z - pc0.z
                    max_d = max(abs(pdx), abs(pdy), abs(pdz))
                    L_min = max(1, max_d)
                    if abs(pdx) == max_d:
                        split_dir = (1 if pdx >= 0 else -1, 0, 0)
                    elif abs(pdy) == max_d:
                        split_dir = (0, 1 if pdy >= 0 else -1, 0)
                    else:
                        split_dir = (0, 0, 1 if pdz >= 0 else -1)

                    corridor_edges.append(
                        ActiveEdge(
                            edge_id=f"sp_port_{sc.node_id}_{p0}",
                            src=p0,
                            dst=(sc.node_id, p0),
                            direction=(0, 0, 0),
                            min_length=0,
                            associated_rooms=frozenset({p0}),
                            associated_children=frozenset({sc.node_id}),
                        )
                    )
                    corridor_edges.append(
                        ActiveEdge(
                            edge_id=f"sp_span_{sc.node_id}_{p0}_{p1}",
                            src=p0,
                            dst=p1,
                            direction=split_dir,
                            min_length=L_min,
                            associated_rooms=frozenset({p0, p1}),
                            associated_children=frozenset({sc.node_id}),
                            allow_transverse_slack=True,
                        )
                    )
                    gateway_anchors[sc.node_id].update({p0, p1})
                    aligned_children.add(sc.node_id)

        return corridor_edges, gateway_anchors, aligned_children

    def process(
        self,
        room_anchored_children: dict[int, list[str]] | None = None,
        aligned_children: set[str] | None = None,
    ) -> SplitPairResult:
        """Run split-pair classification, producing alignments, equated sets, and active edges."""
        if room_anchored_children is None:
            room_anchored_children = {}

        grouped = self.group_split_children()
        children_with_corridors = self._find_children_with_parent_corridors(grouped)
        (
            child_alignments,
            equated_children,
            gateway_anchors,
            stage_aligned,
        ) = self.align_children(
            split_children_by_poles=grouped,
            room_anchored_children=room_anchored_children,
            children_with_corridors=children_with_corridors,
        )

        corridor_edges, corridor_gw, corridor_aligned = self.build_corridor_active_edges(
            split_children_by_poles=grouped,
            equated_children=equated_children,
        )

        for cid, anchors in corridor_gw.items():
            gateway_anchors[cid].update(anchors)

        all_aligned = set(stage_aligned) | set(corridor_aligned)
        if aligned_children:
            all_aligned.update(aligned_children)

        # Propagate alignment across equated siblings, alignments, and active edges
        changed = True
        while changed:
            changed = False
            for pair in equated_children:
                c1, c2 = tuple(pair)
                if c1 in all_aligned and c2 not in all_aligned:
                    all_aligned.add(c2)
                    changed = True
                elif c2 in all_aligned and c1 not in all_aligned:
                    all_aligned.add(c1)
                    changed = True
            for c_align in child_alignments:
                b_id, t_id = c_align.base_child_id, c_align.target_child_id
                if b_id in all_aligned and t_id not in all_aligned:
                    all_aligned.add(t_id)
                    changed = True
                elif t_id in all_aligned and b_id not in all_aligned:
                    all_aligned.add(b_id)
                    changed = True
            for ce in corridor_edges:
                c_list = list(ce.associated_children)
                if len(c_list) == 2:
                    ca, cb = c_list[0], c_list[1]
                    if ca in all_aligned and cb not in all_aligned:
                        all_aligned.add(cb)
                        changed = True
                    elif cb in all_aligned and ca not in all_aligned:
                        all_aligned.add(ca)
                        changed = True

        return SplitPairResult(
            split_children_by_poles=grouped,
            child_alignments=tuple(child_alignments),
            equated_children=frozenset(equated_children),
            corridor_edges=tuple(corridor_edges),
            gateway_anchors={k: frozenset(v) for k, v in gateway_anchors.items()},
            aligned_children=frozenset(all_aligned),
        )


class GatewayCutHandler:
    """Processes 1-cut children (CutType.ARTICULATION_POINT, CutType.BRIDGE).

    Detects doorway edges connecting parent rooms to child doorway rooms,
    producing gateway room alignments and gateway corridor active edges.
    """

    def __init__(
        self,
        node: SolveTreeNode,
        child_solutions: Mapping[str, NodeSolution],
        graph: LayoutGraph,
        all_local_rooms: frozenset[int] | None = None,
        seen_edges: set[frozenset[int]] | None = None,
    ) -> None:
        self.node = node
        self.child_solutions = child_solutions
        self.graph = graph
        self.rooms = tuple(sorted(node.rooms))
        self.all_local_rooms = (
            all_local_rooms if all_local_rooms is not None else frozenset(self.rooms)
        )
        self.room_set = set(self.all_local_rooms)
        self.children = tuple(node.children)
        self.seen_edges = seen_edges if seen_edges is not None else set()

    def process_articulation_points(
        self,
        aligned_children: set[str],
        room_anchored_children: dict[int, list[str]] | None = None,
    ) -> tuple[list[ActiveEdge], dict[str, set[int]], set[str], set[frozenset[str]]]:
        """Align 1-cut articulation point children to incident parent rooms via active edges."""
        if room_anchored_children is None:
            room_anchored_children = {}

        active_edges: list[ActiveEdge] = []
        gateway_anchors: dict[str, set[int]] = {c.node_id: set() for c in self.children}
        new_aligned: set[str] = set()
        equated: set[frozenset[str]] = set()

        for child in self.children:
            c_sol = self.child_solutions.get(child.node_id)
            if not c_sol:
                continue
            ports: set[int] = set()
            contract = child.cut_contract
            if isinstance(contract, ArticulationPointCut):
                ports.add(contract.anchor_vnum)
            elif (
                contract is None
                and child.cut_type != CutType.BRIDGE
                and (
                    child.cut_type == CutType.ARTICULATION_POINT
                    or child.metadata.get("cut_type")
                    in (CutType.ARTICULATION_POINT, "articulation_point")
                    or "anchor_vnum" in child.metadata
                )
            ):
                raw_a = child.metadata.get("anchor_vnum")
                if raw_a is not None:
                    ports.add(int(raw_a))

            c_all_coords = get_all_child_coordinates(c_sol)
            ext_ports = _get_child_external_ports(child, c_sol)
            child_rooms = {
                r
                for r in c_all_coords
                if isinstance(r, int) and r not in self.room_set and r not in ext_ports
            }

            for a in sorted(ports):
                if a in self.room_set:
                    found_edge = False
                    for edge in self.graph.edges:
                        if edge.cut:
                            continue
                        edge_pair = frozenset({edge.src, edge.dst})
                        if edge.src == a and edge.dst in child_rooms:
                            if edge_pair in self.seen_edges:
                                found_edge = True
                                continue
                            try:
                                disp = get_edge_displacement(edge)
                                self.seen_edges.add(edge_pair)
                                active_edges.append(
                                    ActiveEdge(
                                        edge_id=f"gw_{child.node_id}_{edge.src}_{edge.dst}",
                                        src=edge.src,
                                        dst=(child.node_id, edge.dst),
                                        direction=disp,
                                        min_length=max(1, edge.weight),
                                        associated_rooms=frozenset({edge.src}),
                                        associated_children=frozenset({child.node_id}),
                                    )
                                )
                                gateway_anchors[child.node_id].add(a)
                                new_aligned.add(child.node_id)
                                found_edge = True
                            except ValueError:
                                pass
                        elif edge.dst == a and edge.src in child_rooms:
                            if edge_pair in self.seen_edges:
                                found_edge = True
                                continue
                            try:
                                disp = get_edge_displacement(edge)
                                self.seen_edges.add(edge_pair)
                                active_edges.append(
                                    ActiveEdge(
                                        edge_id=f"gw_{child.node_id}_{edge.src}_{edge.dst}",
                                        src=(child.node_id, edge.src),
                                        dst=edge.dst,
                                        direction=disp,
                                        min_length=max(1, edge.weight),
                                        associated_rooms=frozenset({edge.dst}),
                                        associated_children=frozenset({child.node_id}),
                                    )
                                )
                                gateway_anchors[child.node_id].add(a)
                                new_aligned.add(child.node_id)
                                found_edge = True
                            except ValueError:
                                pass

                    if not found_edge:
                        p_a = None
                        if hasattr(c_sol, "port_coordinates") and a in c_sol.port_coordinates:
                            p_a = c_sol.port_coordinates[a]
                        elif "port_coordinates" in c_sol.metadata and a in c_sol.metadata["port_coordinates"]:
                            p_a = c_sol.metadata["port_coordinates"][a]
                        elif a in c_all_coords:
                            p_a = c_all_coords[a]

                        if p_a is not None:
                            ax = p_a.x if isinstance(p_a, Coord3D) else p_a[0]
                            ay = p_a.y if isinstance(p_a, Coord3D) else p_a[1]
                            az = p_a.z if isinstance(p_a, Coord3D) else p_a[2]
                            for v in sorted(child_rooms):
                                p_v = c_all_coords[v]
                                vx = p_v.x if isinstance(p_v, Coord3D) else p_v[0]
                                vy = p_v.y if isinstance(p_v, Coord3D) else p_v[1]
                                vz = p_v.z if isinstance(p_v, Coord3D) else p_v[2]
                                manhattan = abs(vx - ax) + abs(vy - ay) + abs(vz - az)
                                if manhattan == 1:
                                    disp = (vx - ax, vy - ay, vz - az)
                                    edge_pair = frozenset({a, v})
                                    if edge_pair in self.seen_edges:
                                        continue
                                    self.seen_edges.add(edge_pair)
                                    active_edges.append(
                                        ActiveEdge(
                                            edge_id=f"gw_{child.node_id}_{a}_{v}",
                                            src=a,
                                            dst=(child.node_id, v),
                                            direction=disp,
                                            min_length=1,
                                            associated_rooms=frozenset({a}),
                                            associated_children=frozenset({child.node_id}),
                                        )
                                    )
                                    gateway_anchors[child.node_id].add(a)
                                    new_aligned.add(child.node_id)
                                    break

        return active_edges, gateway_anchors, new_aligned, equated

    def process_doorway_bridges(
        self,
        aligned_children: set[str],
    ) -> tuple[list[ActiveEdge], dict[str, set[int]], set[str]]:
        """Build gateway active edges for 1-cut bridge cuts and doorway corridors."""
        active_edges: list[ActiveEdge] = []
        gateway_anchors: dict[str, set[int]] = {c.node_id: set() for c in self.children}
        new_aligned: set[str] = set()

        for child in self.children:
            if child.node_id in aligned_children or child.node_id in new_aligned:
                continue
            c_sol = self.child_solutions.get(child.node_id)
            if not c_sol:
                continue
            c_all_coords = get_all_child_coordinates(c_sol)
            ext_ports = _get_child_external_ports(child, c_sol)
            child_rooms = {
                r
                for r in c_all_coords
                if isinstance(r, int) and r not in self.room_set and r not in ext_ports
            }

            contract = child.cut_contract
            if isinstance(contract, BridgeCut):
                u, v = contract.bridge_edge
                weight = contract.weight
                edge_pair = frozenset({u, v})
                if edge_pair not in self.seen_edges:
                    if u in self.room_set and v in child_rooms:
                        try:
                            disp = bridge_cut_displacement(contract)
                            self.seen_edges.add(edge_pair)
                            active_edges.append(
                                ActiveEdge(
                                    edge_id=f"gw_{child.node_id}_{u}_{v}",
                                    src=u,
                                    dst=(child.node_id, v),
                                    direction=disp,
                                    min_length=max(1, weight),
                                    associated_rooms=frozenset({u}),
                                    associated_children=frozenset({child.node_id}),
                                )
                            )
                            gateway_anchors[child.node_id].add(u)
                            new_aligned.add(child.node_id)
                            continue
                        except ValueError:
                            pass
                    elif v in self.room_set and u in child_rooms:
                        try:
                            disp = bridge_cut_displacement(contract)
                            self.seen_edges.add(edge_pair)
                            active_edges.append(
                                ActiveEdge(
                                    edge_id=f"gw_{child.node_id}_{u}_{v}",
                                    src=(child.node_id, u),
                                    dst=v,
                                    direction=disp,
                                    min_length=max(1, weight),
                                    associated_rooms=frozenset({v}),
                                    associated_children=frozenset({child.node_id}),
                                )
                            )
                            gateway_anchors[child.node_id].add(v)
                            new_aligned.add(child.node_id)
                            continue
                        except ValueError:
                            pass

            for edge in self.graph.edges:
                if edge.cut:
                    continue
                edge_pair = frozenset({edge.src, edge.dst})
                if edge_pair in self.seen_edges:
                    continue
                if edge.src in self.room_set and edge.dst in child_rooms:
                    try:
                        disp = get_edge_displacement(edge)
                        self.seen_edges.add(edge_pair)
                        active_edges.append(
                            ActiveEdge(
                                edge_id=f"gw_{child.node_id}_{edge.src}_{edge.dst}",
                                src=edge.src,
                                dst=(child.node_id, edge.dst),
                                direction=disp,
                                min_length=max(1, edge.weight),
                                associated_rooms=frozenset({edge.src}),
                                associated_children=frozenset({child.node_id}),
                            )
                        )
                        gateway_anchors[child.node_id].add(edge.src)
                        new_aligned.add(child.node_id)
                        break
                    except ValueError:
                        pass
                elif edge.dst in self.room_set and edge.src in child_rooms:
                    try:
                        disp = get_edge_displacement(edge)
                        self.seen_edges.add(edge_pair)
                        active_edges.append(
                            ActiveEdge(
                                edge_id=f"gw_{child.node_id}_{edge.src}_{edge.dst}",
                                src=(child.node_id, edge.src),
                                dst=edge.dst,
                                direction=disp,
                                min_length=max(1, edge.weight),
                                associated_rooms=frozenset({edge.dst}),
                                associated_children=frozenset({child.node_id}),
                            )
                        )
                        gateway_anchors[child.node_id].add(edge.dst)
                        new_aligned.add(child.node_id)
                        break
                    except ValueError:
                        pass

        return active_edges, gateway_anchors, new_aligned

    def _process_severed_gateway_edges(
        self,
    ) -> tuple[list[ActiveEdge], dict[str, set[int]], set[str]]:
        """Build gateway active edges for severed edges touching parent or external port rooms."""
        active_edges: list[ActiveEdge] = []
        gateway_anchors: dict[str, set[int]] = {c.node_id: set() for c in self.children}
        new_aligned: set[str] = set()

        severed_pairs: set[frozenset[int]] = set()
        for raw_e in self.node.metadata.get("severed_bridge_edges", ()):
            severed_pairs.add(frozenset(raw_e))
        for child in self.children:
            for raw_e in child.metadata.get("severed_bridge_edges", ()):
                severed_pairs.add(frozenset(raw_e))

        if not severed_pairs:
            return active_edges, gateway_anchors, new_aligned

        child_owned: dict[str, set[int]] = {}
        for child in self.children:
            c_sol = self.child_solutions.get(child.node_id)
            if not c_sol:
                continue
            c_all_coords = get_all_child_coordinates(c_sol)
            ext_ports = _get_child_external_ports(child, c_sol)
            child_owned[child.node_id] = {
                r
                for r in c_all_coords
                if isinstance(r, int) and r not in self.room_set and r not in ext_ports
            }

        for edge in self.graph.edges:
            if edge.cut:
                continue
            edge_pair = frozenset({edge.src, edge.dst})
            if edge_pair not in severed_pairs or edge_pair in self.seen_edges:
                continue
            try:
                disp = get_edge_displacement(edge)
            except ValueError:
                continue

            for child in self.children:
                owned = child_owned.get(child.node_id)
                if not owned:
                    continue
                if edge.src in self.room_set and edge.dst in owned:
                    self.seen_edges.add(edge_pair)
                    active_edges.append(
                        ActiveEdge(
                            edge_id=f"gw_{child.node_id}_{edge.src}_{edge.dst}",
                            src=edge.src,
                            dst=(child.node_id, edge.dst),
                            direction=disp,
                            min_length=max(1, edge.weight),
                            associated_rooms=frozenset({edge.src}),
                            associated_children=frozenset({child.node_id}),
                            allow_transverse_slack=True,
                        )
                    )
                    gateway_anchors[child.node_id].add(edge.src)
                    new_aligned.add(child.node_id)
                    break
                if edge.dst in self.room_set and edge.src in owned:
                    self.seen_edges.add(edge_pair)
                    active_edges.append(
                        ActiveEdge(
                            edge_id=f"gw_{child.node_id}_{edge.src}_{edge.dst}",
                            src=(child.node_id, edge.src),
                            dst=edge.dst,
                            direction=disp,
                            min_length=max(1, edge.weight),
                            associated_rooms=frozenset({edge.dst}),
                            associated_children=frozenset({child.node_id}),
                            allow_transverse_slack=True,
                        )
                    )
                    gateway_anchors[child.node_id].add(edge.dst)
                    new_aligned.add(child.node_id)
                    break

        return active_edges, gateway_anchors, new_aligned

    def process(
        self,
        aligned_children: set[str] | None = None,
        room_anchored_children: dict[int, list[str]] | None = None,
    ) -> GatewayCutResult:
        """Process both articulation points and doorway bridge connections."""
        if aligned_children is None:
            aligned_children = set()
        if room_anchored_children is None:
            room_anchored_children = {}

        art_edges, gw_anchors_art, art_aligned, equated = self.process_articulation_points(
            aligned_children=aligned_children,
            room_anchored_children=room_anchored_children,
        )
        combined_aligned = aligned_children | art_aligned
        brg_edges, gw_anchors_brg, brg_aligned = self.process_doorway_bridges(
            aligned_children=combined_aligned,
        )
        sev_edges, gw_anchors_sev, sev_aligned = self._process_severed_gateway_edges()
        edges = [*art_edges, *brg_edges, *sev_edges]
        all_gw_anchors: dict[str, set[int]] = {c.node_id: set() for c in self.children}
        for k, v in gw_anchors_art.items():
            all_gw_anchors[k].update(v)
        for k, v in gw_anchors_brg.items():
            all_gw_anchors[k].update(v)
        for k, v in gw_anchors_sev.items():
            all_gw_anchors[k].update(v)

        return GatewayCutResult(
            active_edges=tuple(edges),
            gateway_anchors={k: frozenset(v) for k, v in all_gw_anchors.items()},
            aligned_children=frozenset(art_aligned | brg_aligned | sev_aligned),
            equated_children=frozenset(equated),
        )


class InterChildBridgeHandler:
    """Classifies edges connecting two distinct child clusters across the layout graph."""

    def __init__(
        self,
        node: SolveTreeNode,
        child_solutions: Mapping[str, NodeSolution],
        graph: LayoutGraph,
        seen_edges: set[frozenset[int]] | None = None,
        all_local_rooms: frozenset[int] | None = None,
    ) -> None:
        self.node = node
        self.child_solutions = child_solutions
        self.graph = graph
        self.children = tuple(node.children)
        self.seen_edges = seen_edges if seen_edges is not None else set()
        self.all_local_rooms = (
            all_local_rooms if all_local_rooms is not None else frozenset(node.rooms)
        )

    def process(
        self,
        aligned_children: set[str] | None = None,
        equated_children: set[frozenset[str]] | None = None,
    ) -> InterChildBridgeResult:
        """Identify and construct active edges bridging distinct child clusters."""
        if aligned_children is None:
            aligned_children = set()
        if equated_children is None:
            equated_children = set()

        active_edges: list[ActiveEdge] = []
        new_aligned: set[str] = set()

        if len(self.children) <= 1:
            return InterChildBridgeResult(
                active_edges=(),
                aligned_children=frozenset(),
            )

        current_aligned = set(aligned_children)
        seen_bridges: set[frozenset[tuple[str, int]]] = set()

        # Collect designated severed corridor bridge edges from node and child metadata
        severed_bridge_edges: set[frozenset[int]] = set()
        if "severed_bridge_edges" in self.node.metadata:
            for edge in self.node.metadata["severed_bridge_edges"]:
                severed_bridge_edges.add(frozenset(edge))
        for child in self.children:
            if "severed_bridge_edges" in child.metadata:
                for edge in child.metadata["severed_bridge_edges"]:
                    severed_bridge_edges.add(frozenset(edge))

        # Build map of available interface coordinates for each child (excluding parent and external port rooms)
        parent_rooms = set(self.all_local_rooms)
        all_child_owned_rooms: set[int] = set()
        for child in self.children:
            c_sol = self.child_solutions.get(child.node_id)
            if c_sol:
                all_child_owned_rooms.update(_get_child_owned_rooms(child, c_sol))

        child_coords: dict[str, dict[int, Coord3D]] = {}
        for child in self.children:
            cid = child.node_id
            c_sol = self.child_solutions.get(cid)
            if not c_sol:
                continue
            coords: Mapping[int, Coord3D] = get_all_child_coordinates(c_sol)
            ext_ports = _get_child_external_ports(
                child, c_sol, all_child_owned_rooms=all_child_owned_rooms
            )
            child_coords[cid] = {
                r: pt
                for r, pt in coords.items()
                if isinstance(r, int) and r not in parent_rooms and r not in ext_ports
            }

        # 1. 1-cut BridgeCut contracts between sibling children
        for child in self.children:
            c_sol = self.child_solutions.get(child.node_id)
            if not c_sol:
                continue
            c_coords = child_coords.get(child.node_id, {})

            contract = child.cut_contract
            if isinstance(contract, BridgeCut):
                u, v = contract.bridge_edge
                if u in parent_rooms or v in parent_rooms:
                    continue
                edge_pair = frozenset({u, v})
                if edge_pair in self.seen_edges:
                    continue
                for other in self.children:
                    if other.node_id == child.node_id:
                        continue
                    if frozenset({other.node_id, child.node_id}) in equated_children:
                        continue
                    other_coords = child_coords.get(other.node_id, {})
                    if u in other_coords and v in c_coords:
                        bridge_key = frozenset({(other.node_id, u), (child.node_id, v)})
                        if bridge_key not in seen_bridges:
                            seen_bridges.add(bridge_key)
                            self.seen_edges.add(edge_pair)
                            try:
                                disp = bridge_cut_displacement(contract)
                                active_edges.append(
                                    ActiveEdge(
                                        edge_id=f"ccb_{other.node_id}_{child.node_id}_{u}_{v}",
                                        src=(other.node_id, u),
                                        dst=(child.node_id, v),
                                        direction=disp,
                                        min_length=max(1, contract.weight),
                                        associated_rooms=frozenset(),
                                        associated_children=frozenset({other.node_id, child.node_id}),
                                        allow_transverse_slack=False,
                                    )
                                )
                            except ValueError:
                                pass
                    elif v in other_coords and u in c_coords:
                        bridge_key = frozenset({(child.node_id, u), (other.node_id, v)})
                        if bridge_key not in seen_bridges:
                            seen_bridges.add(bridge_key)
                            self.seen_edges.add(edge_pair)
                            try:
                                disp = bridge_cut_displacement(contract)
                                active_edges.append(
                                    ActiveEdge(
                                        edge_id=f"ccb_{child.node_id}_{other.node_id}_{u}_{v}",
                                        src=(child.node_id, u),
                                        dst=(other.node_id, v),
                                        direction=disp,
                                        min_length=max(1, contract.weight),
                                        associated_rooms=frozenset(),
                                        associated_children=frozenset({child.node_id, other.node_id}),
                                        allow_transverse_slack=False,
                                    )
                                )
                            except ValueError:
                                pass

        room_to_children: dict[int, list[str]] = {}
        for cid, coords in child_coords.items():
            for r in coords:
                room_to_children.setdefault(r, []).append(cid)

        # 2. Designated severed corridor bridges from TransverseSNodeSplitPass
        seen_severed_pairs: set[frozenset[int]] = set()
        if severed_bridge_edges:
            for edge in self.graph.edges:
                if edge.cut:
                    continue
                u, v = edge.src, edge.dst
                edge_pair = frozenset({u, v})
                if edge_pair not in severed_bridge_edges or edge_pair in seen_severed_pairs or edge_pair in self.seen_edges:
                    continue
                if u in parent_rooms or v in parent_rooms:
                    continue
                if u not in room_to_children or v not in room_to_children:
                    continue
                try:
                    disp = get_edge_displacement(edge)
                except ValueError:
                    continue

                for c1_id in room_to_children[u]:
                    for c2_id in room_to_children[v]:
                        if c1_id == c2_id:
                            continue
                        bridge_key = frozenset({(c1_id, u), (c2_id, v)})
                        if bridge_key in seen_bridges:
                            continue
                        seen_bridges.add(bridge_key)
                        seen_severed_pairs.add(edge_pair)
                        self.seen_edges.add(edge_pair)

                        active_edges.append(
                            ActiveEdge(
                                edge_id=f"ccb_{c1_id}_{c2_id}_{u}_{v}",
                                src=(c1_id, u),
                                dst=(c2_id, v),
                                direction=disp,
                                min_length=max(1, edge.weight),
                                associated_rooms=frozenset(),
                                associated_children=frozenset({c1_id, c2_id}),
                                allow_transverse_slack=True,
                            )
                        )
                        break
                    if edge_pair in self.seen_edges:
                        break

        # 3. Universal scan of all uncut graph edges between distinct children
        for edge in self.graph.edges:
            if edge.cut:
                continue
            u, v = edge.src, edge.dst
            if u in parent_rooms or v in parent_rooms:
                continue
            if u not in room_to_children or v not in room_to_children:
                continue
            edge_pair = frozenset({u, v})
            if edge_pair in self.seen_edges:
                continue

            try:
                disp = get_edge_displacement(edge)
            except ValueError:
                continue

            for c1_id in room_to_children[u]:
                for c2_id in room_to_children[v]:
                    if c1_id == c2_id:
                        continue
                    if frozenset({c1_id, c2_id}) in equated_children:
                        continue
                    bridge_key = frozenset({(c1_id, u), (c2_id, v)})
                    if bridge_key in seen_bridges:
                        continue
                    seen_bridges.add(bridge_key)
                    self.seen_edges.add(edge_pair)

                    active_edges.append(
                        ActiveEdge(
                            edge_id=f"ccb_{c1_id}_{c2_id}_{u}_{v}",
                            src=(c1_id, u),
                            dst=(c2_id, v),
                            direction=disp,
                            min_length=max(1, edge.weight),
                            associated_rooms=frozenset(),
                            associated_children=frozenset({c1_id, c2_id}),
                            allow_transverse_slack=True,
                        )
                    )
                    break
                if edge_pair in self.seen_edges:
                    break

        # 4. Propagate alignment along active edges connecting unaligned to aligned children
        changed = True
        while changed:
            changed = False
            for ae in active_edges:
                c_pair = list(ae.associated_children)
                if len(c_pair) != 2:
                    continue
                c1, c2 = c_pair[0], c_pair[1]
                if c1 in current_aligned and c2 not in current_aligned:
                    current_aligned.add(c2)
                    new_aligned.add(c2)
                    changed = True
                elif c2 in current_aligned and c1 not in current_aligned:
                    current_aligned.add(c1)
                    new_aligned.add(c1)
                    changed = True

        return InterChildBridgeResult(
            active_edges=tuple(active_edges),
            aligned_children=frozenset(new_aligned),
        )


def _build_internal_room_edges(
    graph: LayoutGraph,
    rooms: Sequence[int],
    seen_edges: set[frozenset[int]] | None = None,
) -> list[ActiveEdge]:
    """Build active edges between parent rooms from uncut graph edges."""
    room_set = set(rooms)
    active_edges: list[ActiveEdge] = []
    if not rooms:
        return active_edges

    seen_pairs: set[frozenset[int]] = set(seen_edges) if seen_edges is not None else set()
    for e in graph.edges:
        if not e.cut and e.src in room_set and e.dst in room_set and e.src != e.dst:
            try:
                disp = get_edge_displacement(e)
            except ValueError:
                continue

            pair = frozenset({e.src, e.dst})
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            if seen_edges is not None:
                seen_edges.add(pair)

            active_edges.append(
                ActiveEdge(
                    edge_id=f"int_{e.src}_{e.dst}",
                    src=e.src,
                    dst=e.dst,
                    direction=disp,
                    min_length=max(1, e.weight),
                    associated_rooms=frozenset({e.src, e.dst}),
                    associated_children=frozenset(),
                )
            )

    return active_edges


def _collect_extended_footprints(
    graph: LayoutGraph,
    options: LayoutOptions | None,
) -> tuple[int, dict[int, int], dict[int, tuple[int, int]]]:
    """Compute world-coherent footprints including compacted corridor intermediate rooms."""
    terrain_scales = options.terrain_scales if options is not None else None
    scales_key: frozenset[tuple[Any, int]] | None = (
        frozenset((k, int(v)) for k, v in terrain_scales.items())
        if terrain_scales is not None
        else None
    )

    graph_id = id(graph)
    cache_bucket: (
        dict[
            frozenset[tuple[Any, int]] | None,
            tuple[int, dict[int, int], dict[int, tuple[int, int]]],
        ]
        | None
    ) = None
    entry = _EXTENDED_FOOTPRINT_CACHE.get(graph_id)
    if entry is not None and entry[0]() is graph:
        cache_bucket = entry[1]
        cached = cache_bucket.get(scales_key)
        if cached is not None:
            coord_unit, cached_scales, cached_extents = cached
            return coord_unit, dict(cached_scales), dict(cached_extents)

    corridor_scales: dict[int, int] = {}
    for edge in graph.edges:
        corr = edge.metadata.get("corridor") if edge.metadata else None
        if corr is not None and corr.intermediate_vnums and corr.intermediate_scales:
            for vnum, scale in zip(corr.intermediate_vnums, corr.intermediate_scales):
                corridor_scales[vnum] = int(scale)

    resolved_unit = graph.coord_unit
    coord_unit, room_scales, room_extents = compute_room_footprints(
        graph.rooms,
        terrain_scales=terrain_scales,
        coord_unit=resolved_unit,
    )
    if resolved_unit is None and any(s % 2 == 0 for s in corridor_scales.values()) and coord_unit == 1:
        coord_unit, room_scales, room_extents = compute_room_footprints(
            graph.rooms,
            terrain_scales=terrain_scales,
            coord_unit=2,
        )

    for vnum, scale in corridor_scales.items():
        room_scales.setdefault(vnum, scale)
        room_extents.setdefault(vnum, scale_to_extent(scale, coord_unit))

    if cache_bucket is None:
        try:
            def _evict_footprint(ref: weakref.ref[LayoutGraph], gid: int = graph_id) -> None:
                cur = _EXTENDED_FOOTPRINT_CACHE.get(gid)
                if cur is not None and cur[0] is ref:
                    _EXTENDED_FOOTPRINT_CACHE.pop(gid, None)

            graph_ref = weakref.ref(graph, _evict_footprint)
            cache_bucket = {}
            _EXTENDED_FOOTPRINT_CACHE[graph_id] = (graph_ref, cache_bucket)
        except TypeError:
            cache_bucket = None

    if cache_bucket is not None:
        cache_bucket[scales_key] = (coord_unit, dict(room_scales), dict(room_extents))
    return coord_unit, room_scales, room_extents


def _get_graph_edge_lookup(graph: LayoutGraph) -> _GraphEdgeLookup:
    """Build or retrieve cached (exact_map, dir_map, undir_map) lookups for a LayoutGraph."""
    graph_id = id(graph)
    entry = _GRAPH_EDGE_LOOKUP_CACHE.get(graph_id)
    if entry is not None and entry[0]() is graph:
        return entry[1]

    exact_map: dict[tuple[int, int, tuple[int, int, int]], LayoutEdge] = {}
    dir_map: dict[tuple[int, int], LayoutEdge] = {}
    undir_map: dict[frozenset[int], LayoutEdge] = {}
    for edge in graph.edges:
        if edge.cut:
            continue
        try:
            disp = get_edge_displacement(edge)
        except ValueError:
            disp = (0, 0, 0)
        exact_map.setdefault((edge.src, edge.dst, disp), edge)
        dir_map.setdefault((edge.src, edge.dst), edge)
        undir_map.setdefault(frozenset({edge.src, edge.dst}), edge)

    lookup: _GraphEdgeLookup = (exact_map, dir_map, undir_map)
    try:
        def _evict_lookup(ref: weakref.ref[LayoutGraph], gid: int = graph_id) -> None:
            cur = _GRAPH_EDGE_LOOKUP_CACHE.get(gid)
            if cur is not None and cur[0] is ref:
                _GRAPH_EDGE_LOOKUP_CACHE.pop(gid, None)

        graph_ref = weakref.ref(graph, _evict_lookup)
        _GRAPH_EDGE_LOOKUP_CACHE[graph_id] = (graph_ref, lookup)
    except TypeError:
        pass
    return lookup


def _finalize_active_edges(
    active_edges: Sequence[ActiveEdge],
    graph: LayoutGraph,
    room_extents: Mapping[int, tuple[int, int]],
    surface_rooms: frozenset[int] = frozenset(),
) -> tuple[ActiveEdge, ...]:
    """Populate endpoint footprints, corridor transverse extents, and terrain-scaled min lengths."""
    from dataclasses import replace

    if not active_edges:
        return ()

    exact_map, dir_map, undir_map = _get_graph_edge_lookup(graph)

    finalized: list[ActiveEdge] = []
    for ae in active_edges:
        src_vnum = ae.src[1] if isinstance(ae.src, tuple) else ae.src
        dst_vnum = ae.dst[1] if isinstance(ae.dst, tuple) else ae.dst
        src_ext = room_extents.get(src_vnum, (0, 0)) if isinstance(src_vnum, int) else (0, 0)
        dst_ext = room_extents.get(dst_vnum, (0, 0)) if isinstance(dst_vnum, int) else (0, 0)

        if ae.edge_id.startswith("sp_port_"):
            finalized.append(
                replace(
                    ae,
                    is_compacted=False,
                    src_extent=(0, 0),
                    dst_extent=(0, 0),
                    transverse_extent=(0, 0),
                    is_surface_corridor=False,
                )
            )
            continue

        if ae.edge_id.startswith("sp_span_"):
            finalized.append(
                replace(
                    ae,
                    is_compacted=False,
                    src_extent=src_ext,
                    dst_extent=dst_ext,
                    transverse_extent=(0, 0),
                    is_surface_corridor=False,
                )
            )
            continue

        le = None
        if isinstance(src_vnum, int) and isinstance(dst_vnum, int):
            inv_dir = (-ae.direction[0], -ae.direction[1], -ae.direction[2])
            le = (
                exact_map.get((src_vnum, dst_vnum, ae.direction))
                or exact_map.get((dst_vnum, src_vnum, inv_dir))
                or dir_map.get((src_vnum, dst_vnum))
                or undir_map.get(frozenset({src_vnum, dst_vnum}))
            )

        is_compacted = bool(le is not None and le.metadata and le.metadata.get("is_compacted"))
        corridor = le.metadata.get("corridor") if (le is not None and le.metadata) else None
        t_ext = corridor.transverse_extent if corridor is not None else (0, 0)
        dx, dy, dz = ae.direction
        is_non_traversable = bool(
            le is not None and le.metadata and le.metadata.get("traversable") is False
        )
        indep = bool(
            le is not None
            and le.displacement is not None
            and sum(1 for c in ae.direction if c != 0) > 1
        )
        is_horiz_planar = dz == 0 and (
            sum(1 for c in ae.direction if c != 0) == 1
            or (dx != 0 and dy != 0 and not indep)
        )
        is_surf_corr = bool(
            is_horiz_planar
            and not ae.edge_id.startswith("wr_")
            and not is_non_traversable
            and (
                (
                    is_compacted
                    and corridor is not None
                    and any(v in surface_rooms for v in corridor.intermediate_vnums)
                )
                or (
                    isinstance(src_vnum, int)
                    and isinstance(dst_vnum, int)
                    and src_vnum in surface_rooms
                    and dst_vnum in surface_rooms
                )
            )
        )
        axis_min_lengths: tuple[int, int, int] | None = None
        if indep:
            planar_min = max(ae.min_length, src_ext[1] + dst_ext[0] + 1)
            z_min = max(1, ae.min_length)
            axis_min_lengths = (
                planar_min if dx != 0 else 0,
                planar_min if dy != 0 else 0,
                z_min if dz != 0 else 0,
            )
            primary_ax = next(ax for ax, c in enumerate((dx, dy, dz)) if c != 0)
            min_len = axis_min_lengths[primary_ax]
        elif dx != 0 or dy != 0:
            min_len = max(ae.min_length, src_ext[1] + dst_ext[0] + 1)
        elif dz != 0:
            min_len = max(ae.min_length, 1)
        else:
            min_len = ae.min_length

        finalized.append(
            replace(
                ae,
                min_length=min_len,
                is_compacted=is_compacted,
                src_extent=src_ext,
                dst_extent=dst_ext,
                transverse_extent=t_ext,
                independent_axes=indep,
                axis_min_lengths=axis_min_lengths,
                is_surface_corridor=is_surf_corr,
            )
        )
    return tuple(finalized)


def _build_warp_ramp_edges(
    *,
    node: SolveTreeNode,
    all_local_rooms: frozenset[int],
    children: Sequence[SolveTreeNode],
    child_solutions: Mapping[str, NodeSolution],
    child_alignments: Sequence[ChildChildAlignment],
    existing_active_edges: Sequence[ActiveEdge],
    room_extents: Mapping[int, tuple[int, int]],
    seen_edges: set[frozenset[int]],
    graph: LayoutGraph | None = None,
    child_sub_boxes: Mapping[str, tuple[BoundingBox3D, ...]] | None = None,
) -> tuple[tuple[ActiveEdge, ...], tuple[SoftAttractionEdge, ...]]:
    """Convert LCA warp-ramp chords into warp-ramp ActiveEdges or soft L1 attraction edges."""
    raw_chords = node.metadata.get("warp_ramp_chords", ())
    chords = [c for c in raw_chords if isinstance(c, WarpRampChord)]
    if not chords:
        return (), ()

    occupied_rays: dict[tuple[int, tuple[int, int, int]], set[int]] = collections.defaultdict(set)
    if graph is not None:
        for e in graph.edges:
            if e.cut or e.src == e.dst:
                continue
            try:
                ed = get_edge_displacement(e)
            except ValueError:
                continue
            if ed == (0, 0, 0):
                continue
            occupied_rays[(e.src, ed)].add(e.dst)
            occupied_rays[(e.dst, (-ed[0], -ed[1], -ed[2]))].add(e.src)

    all_child_owned: set[int] = set()
    child_owned_by_cid: dict[str, set[int]] = {}
    for child in children:
        c_sol = child_solutions.get(child.node_id)
        if c_sol is not None:
            owned = _get_child_owned_rooms(child, c_sol)
            child_owned_by_cid[child.node_id] = owned
            all_child_owned.update(owned)

    room_to_child: dict[int, str] = {}
    for child in children:
        cid = child.node_id
        c_sol = child_solutions.get(cid)
        if c_sol is None:
            continue
        ext_ports = _get_child_external_ports(
            child, c_sol, all_child_owned_rooms=all_child_owned
        )
        c_coords = get_all_child_coordinates(c_sol)
        for r in child_owned_by_cid.get(cid, ()):
            if r not in all_local_rooms and r not in ext_ports and r in c_coords:
                room_to_child.setdefault(r, cid)

    def _map_endpoint(room_vnum: int) -> tuple[EndpointRef, str | None] | None:
        if room_vnum in all_local_rooms:
            return room_vnum, None
        cid = room_to_child.get(room_vnum)
        if cid is not None:
            return (cid, room_vnum), cid
        return None

    stage0_dag = PositionalConstraintDAG()
    relaxed_dag = PositionalConstraintDAG()
    for c_align in child_alignments:
        for axis, attr in enumerate(AXIS_NAMES):
            w = int(getattr(c_align.base_coord, attr)) - int(
                getattr(c_align.target_coord, attr)
            )
            stage0_dag.add_equality(
                axis, c_align.base_child_id, c_align.target_child_id, w
            )
            relaxed_dag.add_equality(
                axis, c_align.base_child_id, c_align.target_child_id, w
            )

    for ae in existing_active_edges:
        sn, so = resolve_endpoint_node_offset_from_solutions(ae.src, child_solutions)
        dn, do = resolve_endpoint_node_offset_from_solutions(ae.dst, child_solutions)
        for axis, d_val in enumerate(ae.direction):
            if d_val > 0:
                w_edge = ae.get_axis_min_length(axis) * d_val + so[axis] - do[axis]
                stage0_dag.add_edge(axis, sn, dn, w_edge)
                relaxed_dag.add_edge(axis, sn, dn, w_edge)
            elif d_val < 0:
                w_edge = ae.get_axis_min_length(axis) * (-d_val) + do[axis] - so[axis]
                stage0_dag.add_edge(axis, dn, sn, w_edge)
                relaxed_dag.add_edge(axis, dn, sn, w_edge)
            elif axis not in getattr(ae, "warp_ramp_axes", ()):
                stage0_dag.add_equality(axis, sn, dn, so[axis] - do[axis])
                if not ae.allow_transverse_slack:
                    relaxed_dag.add_equality(axis, sn, dn, so[axis] - do[axis])

    def _is_self_blocked_by_own_sub_boxes(
        *,
        p_ax: int,
        min_len: int,
        endpoints: Sequence[
            tuple[
                str,
                NodeRef,
                tuple[int, int, int],
                tuple[int, int],
                NodeRef,
                tuple[int, int, int],
                tuple[int, int],
                int,
            ]
        ],
    ) -> bool:
        for cid, my_node, my_off, my_ext, other_node, other_off, other_ext, out_sign in endpoints:
            my_margin_out = (
                (my_ext[1] + 1 if out_sign > 0 else my_ext[0] + 1) if p_ax < 2 else 1
            )
            other_margin_in = (
                (other_ext[0] + 1 if out_sign > 0 else other_ext[1] + 1) if p_ax < 2 else 1
            )
            for sb in (child_sub_boxes or {}).get(cid, ()):
                sb_min = (sb.min_x, sb.min_y, sb.min_z)
                sb_max = (sb.max_x, sb.max_y, sb.max_z)
                if not all(
                    sb_min[ax] <= my_off[ax] <= sb_max[ax]
                    for ax in (0, 1, 2)
                    if ax != p_ax
                ):
                    continue
                if out_sign > 0:
                    if sb_max[p_ax] < my_off[p_ax] + my_margin_out:
                        continue
                    if (
                        sb_min[p_ax] <= my_off[p_ax] + min_len - other_margin_in
                        or not relaxed_dag.can_add_edge(
                            p_ax,
                            other_node,
                            my_node,
                            other_off[p_ax] - other_margin_in - sb_min[p_ax] + 1,
                        )
                    ):
                        return True
                else:
                    if sb_min[p_ax] > my_off[p_ax] - my_margin_out:
                        continue
                    if (
                        sb_max[p_ax] >= my_off[p_ax] - min_len + other_margin_in
                        or not relaxed_dag.can_add_edge(
                            p_ax,
                            my_node,
                            other_node,
                            sb_max[p_ax] + 1 - other_off[p_ax] - other_margin_in,
                        )
                    ):
                        return True
        return False

    warp_edges: list[ActiveEdge] = []
    soft_edges: list[SoftAttractionEdge] = []

    for chord in chords:
        if chord.src == chord.dst:
            continue
        pair = frozenset({chord.src, chord.dst})
        if pair in seen_edges:
            continue
        mapped_src = _map_endpoint(chord.src)
        mapped_dst = _map_endpoint(chord.dst)
        if mapped_src is None or mapped_dst is None:
            continue
        ep_src, src_cid = mapped_src
        ep_dst, dst_cid = mapped_dst
        if src_cid is not None and src_cid == dst_cid:
            continue
        if chord.displacement is not None:
            disp = chord.displacement
        else:
            try:
                disp = direction_to_displacement(chord.direction)
            except ValueError:
                continue

        src_ext = room_extents.get(chord.src, (0, 0))
        dst_ext = room_extents.get(chord.dst, (0, 0))
        dx, dy, dz = disp
        indep = bool(chord.displacement is not None and sum(1 for c in disp if c != 0) > 1)
        axis_min_lengths: tuple[int, int, int] | None = None
        if indep:
            planar_min = max(chord.weight, src_ext[1] + dst_ext[0] + 1)
            z_min = max(1, chord.weight)
            axis_min_lengths = (
                planar_min if dx != 0 else 0,
                planar_min if dy != 0 else 0,
                z_min if dz != 0 else 0,
            )
            primary_ax = next(ax for ax, c in enumerate(disp) if c != 0)
            min_len = axis_min_lengths[primary_ax]
        elif dx != 0 or dy != 0:
            min_len = max(chord.weight, src_ext[1] + dst_ext[0] + 1)
        else:
            min_len = max(chord.weight, 1)
        assoc_rooms = frozenset(
            r for r in (chord.src, chord.dst) if r in all_local_rooms
        )
        assoc_children = frozenset(
            cid for cid in (src_cid, dst_cid) if cid is not None
        )

        sn, so = resolve_endpoint_node_offset_from_solutions(ep_src, child_solutions)
        dn, do = resolve_endpoint_node_offset_from_solutions(ep_dst, child_solutions)
        warp_axes = tuple(sorted({int(a) for a in chord.warp_ramp_axes}))
        compatible = (
            bool(warp_axes)
            and all(ax in (0, 1, 2) and disp[ax] == 0 for ax in warp_axes)
            and any(d != 0 for d in disp)
        )
        is_planar_ramp = dz == 0 and 2 not in warp_axes
        if compatible and is_planar_ramp:
            inv_disp = (-dx, -dy, -dz)
            if (occupied_rays.get((chord.src, disp), set()) - {chord.dst}) or (
                occupied_rays.get((chord.dst, inv_disp), set()) - {chord.src}
            ):
                compatible = False
        if compatible and sum(1 for c in disp if c != 0) == 1:
            p_ax = next(ax for ax, c in enumerate(disp) if c != 0)
            p_sign = disp[p_ax]
            ep_checks: list[
                tuple[
                    str,
                    NodeRef,
                    tuple[int, int, int],
                    tuple[int, int],
                    NodeRef,
                    tuple[int, int, int],
                    tuple[int, int],
                    int,
                ]
            ] = []
            if src_cid is not None:
                ep_checks.append((src_cid, sn, so, src_ext, dn, do, dst_ext, p_sign))
            if dst_cid is not None:
                ep_checks.append((dst_cid, dn, do, dst_ext, sn, so, src_ext, -p_sign))
            if ep_checks and _is_self_blocked_by_own_sub_boxes(
                p_ax=p_ax,
                min_len=min_len,
                endpoints=ep_checks,
            ):
                compatible = False
        pending_edges: list[tuple[int, NodeRef, NodeRef, int]] = []
        if compatible:
            for axis, d_val in enumerate(disp):
                if d_val == 0:
                    continue
                req_len = (
                    axis_min_lengths[axis]
                    if axis_min_lengths is not None
                    else min_len
                )
                if d_val > 0:
                    u_dag, v_dag = sn, dn
                    w = req_len * d_val + so[axis] - do[axis]
                else:
                    u_dag, v_dag = dn, sn
                    w = req_len * (-d_val) + do[axis] - so[axis]
                if not stage0_dag.can_add_edge(axis, u_dag, v_dag, w):
                    compatible = False
                    break
                pending_edges.append((axis, u_dag, v_dag, w))

        seen_edges.add(pair)
        if compatible:
            for axis, u_dag, v_dag, w in pending_edges:
                stage0_dag.add_edge(axis, u_dag, v_dag, w)
                relaxed_dag.add_edge(axis, u_dag, v_dag, w)
            if is_planar_ramp:
                occupied_rays[(chord.src, disp)].add(chord.dst)
                occupied_rays[(chord.dst, (-dx, -dy, -dz))].add(chord.src)
            warp_edges.append(
                ActiveEdge(
                    edge_id=f"wr_{chord.src}_{chord.dst}",
                    src=ep_src,
                    dst=ep_dst,
                    direction=disp,
                    min_length=min_len,
                    associated_rooms=assoc_rooms,
                    associated_children=assoc_children,
                    allow_transverse_slack=True,
                    is_compacted=chord.is_compacted,
                    src_extent=src_ext,
                    dst_extent=dst_ext,
                    transverse_extent=chord.transverse_extent,
                    warp_ramp_axes=warp_axes,
                    independent_axes=indep,
                    axis_min_lengths=axis_min_lengths,
                )
            )
        else:
            soft_edges.append(
                SoftAttractionEdge(
                    edge_id=f"soft_{chord.src}_{chord.dst}",
                    src=ep_src,
                    dst=ep_dst,
                    associated_rooms=assoc_rooms,
                    associated_children=assoc_children,
                )
            )

    return tuple(warp_edges), tuple(soft_edges)


def _build_axis_constraints(
    *,
    node: SolveTreeNode,
    all_local_rooms: frozenset[int],
    children: Sequence[SolveTreeNode],
    child_solutions: Mapping[str, NodeSolution],
    child_alignments: Sequence[ChildChildAlignment],
    active_edges: Sequence[ActiveEdge],
) -> tuple[ClusterAxisConstraint, ...]:
    """Resolve LCA AxisConstraint records against the cluster's relaxed difference-constraint DAG."""
    raw_constraints = node.metadata.get("axis_constraints", ())
    constraints = [c for c in raw_constraints if isinstance(c, AxisConstraint)]
    if not constraints:
        return ()

    all_child_owned: set[int] = set()
    child_owned_by_cid: dict[str, set[int]] = {}
    child_coords_by_cid: dict[str, Mapping[int, Any]] = {}
    for child in children:
        cid = child.node_id
        c_sol = child_solutions.get(cid)
        if c_sol is not None:
            child_owned_by_cid[cid] = _get_child_owned_rooms(child, c_sol)
            all_child_owned.update(child_owned_by_cid[cid])
            child_coords_by_cid[cid] = get_all_child_coordinates(c_sol)

    room_to_child: dict[int, str] = {}
    fallback_room_to_child: dict[int, str] = {}
    for child in children:
        cid = child.node_id
        c_sol = child_solutions.get(cid)
        if c_sol is None:
            continue
        ext_ports = _get_child_external_ports(
            child, c_sol, all_child_owned_rooms=all_child_owned
        )
        c_coords = child_coords_by_cid[cid]
        for r in child_owned_by_cid.get(cid, ()):
            if r not in all_local_rooms and r not in ext_ports and r in c_coords:
                room_to_child.setdefault(r, cid)
        for r in c_coords:
            if isinstance(r, int) and r not in all_local_rooms:
                fallback_room_to_child.setdefault(r, cid)

    def _map_endpoint(room_vnum: int) -> tuple[EndpointRef, str | None] | None:
        if room_vnum in all_local_rooms:
            return room_vnum, None
        cid = room_to_child.get(room_vnum)
        if cid is not None:
            return (cid, room_vnum), cid
        cid = fallback_room_to_child.get(room_vnum)
        if cid is not None:
            return (cid, room_vnum), cid
        return None

    dag = PositionalConstraintDAG()
    for c_align in child_alignments:
        for axis, attr in enumerate(AXIS_NAMES):
            w = int(getattr(c_align.base_coord, attr)) - int(
                getattr(c_align.target_coord, attr)
            )
            dag.add_equality(axis, c_align.base_child_id, c_align.target_child_id, w)

    for ae in active_edges:
        sn, so = resolve_endpoint_node_offset_from_solutions(ae.src, child_solutions)
        dn, do = resolve_endpoint_node_offset_from_solutions(ae.dst, child_solutions)
        warp_axes = getattr(ae, "warp_ramp_axes", ())
        for axis, d_val in enumerate(ae.direction):
            if d_val > 0:
                req_len = ae.get_axis_min_length(axis)
                dag.add_edge(axis, sn, dn, req_len * d_val + so[axis] - do[axis])
            elif d_val < 0:
                req_len = ae.get_axis_min_length(axis)
                dag.add_edge(axis, dn, sn, req_len * (-d_val) + do[axis] - so[axis])
            elif not ae.allow_transverse_slack and axis not in warp_axes:
                dag.add_equality(axis, sn, dn, so[axis] - do[axis])

    resolved: list[ClusterAxisConstraint] = []
    for idx, c in enumerate(constraints):
        if c.src == c.dst:
            continue
        mapped_src = _map_endpoint(c.src)
        mapped_dst = _map_endpoint(c.dst)
        if mapped_src is None or mapped_dst is None:
            continue
        ep_src, src_cid = mapped_src
        ep_dst, dst_cid = mapped_dst
        if src_cid is not None and src_cid == dst_cid:
            continue

        sn, so = resolve_endpoint_node_offset_from_solutions(ep_src, child_solutions)
        dn, do = resolve_endpoint_node_offset_from_solutions(ep_dst, child_solutions)
        ax = c.axis
        md = 0 if c.operator == "eq" else max(1, c.min_distance)

        is_hard = False
        if c.operator == "eq":
            w_sd = so[ax] - do[ax]
            w_ds = do[ax] - so[ax]
            if dag.can_add_edge(ax, sn, dn, w_sd) and dag.can_add_edge(ax, dn, sn, w_ds):
                dag.add_equality(ax, sn, dn, w_sd)
                is_hard = True
        elif c.operator == "gt":
            w = md + do[ax] - so[ax]
            if dag.can_add_edge(ax, dn, sn, w):
                dag.add_edge(ax, dn, sn, w)
                is_hard = True
        elif c.operator == "lt":
            w = md + so[ax] - do[ax]
            if dag.can_add_edge(ax, sn, dn, w):
                dag.add_edge(ax, sn, dn, w)
                is_hard = True

        assoc_rooms = frozenset(r for r in (c.src, c.dst) if r in all_local_rooms)
        assoc_children = frozenset(cid for cid in (src_cid, dst_cid) if cid is not None)
        resolved.append(
            ClusterAxisConstraint(
                constraint_id=f"ax_{idx}_{c.src}_{c.dst}_{ax}_{c.operator}",
                src=ep_src,
                dst=ep_dst,
                axis=ax,
                operator=c.operator,
                min_distance=md,
                hard=is_hard,
                associated_rooms=assoc_rooms,
                associated_children=assoc_children,
            )
        )

    return tuple(resolved)


def inventory_cluster(
    node: SolveTreeNode,
    child_solutions: Mapping[str, NodeSolution],
    graph: LayoutGraph,
    options: LayoutOptions | None = None,
    boundary_ports: frozenset[int] | None = None,
) -> ClusterInventory:
    """Inventory rooms, child components, boundary ports, alignments, and active edges.

    Ingests the cluster node, solved child clusters, layout graph, and options,
    classifying all boundary interfaces and building active edges including internal
    room edges, gateway bridges, articulation points, split-pair boundary port edges,
    and inter-child bridges.

    Args:
        node: SolveTreeNode representing the cluster to lay out.
        child_solutions: Mapping of child node_id to already-solved NodeSolution.
        graph: Underlying LayoutGraph with room definitions and exit edges.
        options: Optional layout configuration parameters.
        boundary_ports: Optional explicit boundary ports overriding node cut contracts.

    Returns:
        ClusterInventory containing classified interfaces, alignments, and active edges.
    """
    rooms = tuple(sorted(node.rooms))
    children = tuple(node.children)
    child_ids = [c.node_id for c in children]
    if boundary_ports is None:
        boundary_ports = frozenset(get_child_boundary_ports(node))

    coord_unit, room_scales, room_extents = _collect_extended_footprints(graph, options)

    aligned_children: set[str] = set()

    gateway_anchors: dict[str, set[int]] = {c.node_id: set() for c in children}
    room_anchored_children: dict[int, list[str]] = {}

    child_strictly_interior: set[int] = set()
    for child in children:
        child_strictly_interior.update(
            get_child_strictly_interior_rooms(child, child_solutions.get(child.node_id))
        )

    external_ports = {p for p in boundary_ports if p not in child_strictly_interior}
    all_local_rooms = frozenset(rooms) | external_ports
    if not all_local_rooms and child_ids:
        aligned_children.add(child_ids[0])

    seen_edges: set[frozenset[int]] = set()

    # 1. Split-pair children classification & active edges
    split_handler = SplitPairHandler(
        node=node,
        child_solutions=child_solutions,
        graph=graph,
        boundary_ports=boundary_ports,
    )
    split_res = split_handler.process(
        room_anchored_children=room_anchored_children,
        aligned_children=aligned_children,
    )

    aligned_children.update(split_res.aligned_children)
    for cid, anchors in split_res.gateway_anchors.items():
        gateway_anchors[cid].update(anchors)

    equated_children: set[frozenset[str]] = set(split_res.equated_children)

    for ae in split_res.active_edges:
        u = ae.src if isinstance(ae.src, int) else ae.src[1]
        v = ae.dst if isinstance(ae.dst, int) else ae.dst[1]
        seen_edges.add(frozenset({u, v}))

    # 2. 1-cut articulation points and gateway doorway bridges
    gateway_handler = GatewayCutHandler(
        node=node,
        child_solutions=child_solutions,
        graph=graph,
        all_local_rooms=all_local_rooms,
        seen_edges=seen_edges,
    )
    gw_res = gateway_handler.process(
        aligned_children=aligned_children,
        room_anchored_children=room_anchored_children,
    )

    aligned_children.update(gw_res.aligned_children)
    for cid, anchors in gw_res.gateway_anchors.items():
        gateway_anchors[cid].update(anchors)
    equated_children.update(gw_res.equated_children)

    # 3. Inter-child bridges
    bridge_handler = InterChildBridgeHandler(
        node=node,
        child_solutions=child_solutions,
        graph=graph,
        seen_edges=seen_edges,
        all_local_rooms=all_local_rooms,
    )
    bridge_res = bridge_handler.process(
        aligned_children=aligned_children,
        equated_children=equated_children,
    )
    aligned_children.update(bridge_res.aligned_children)

    # 4. Keep-out sub-boxes (physical 3D, ground-surface 2D/3D, and ground-level INSIDE buildings) for children
    use_surface_sep = options is None or bool(getattr(options, "surface_separation", True))
    surface_rooms = _collect_surface_rooms(graph) if use_surface_sep else frozenset()
    ground_inside_rooms = (
        _collect_ground_inside_rooms(graph, surface_rooms)
        if (use_surface_sep and surface_rooms)
        else frozenset()
    )
    child_sub_boxes: dict[str, tuple[BoundingBox3D, ...]] = {}
    child_surface_boxes: dict[str, tuple[BoundingBox3D, ...]] = {}
    child_surface_3d_boxes: dict[str, tuple[BoundingBox3D, ...]] = {}
    child_building_boxes: dict[str, tuple[BoundingBox3D, ...]] = {}
    for child in children:
        if child.node_id in child_solutions:
            child_ports = set(get_child_boundary_ports(child))
            for (p0, p1), s_children in split_res.split_children_by_poles.items():
                if any(c.node_id == child.node_id for c in s_children):
                    child_ports.add(p0)
                    child_ports.add(p1)
            # Exclude only external interface ports, never rooms exclusively owned by this child
            child_ports = (child_ports - set(child.rooms)) | (
                (child_ports | set(child_solutions[child.node_id].local_coordinates.keys()))
                & (set(rooms) | set(boundary_ports))
            )
            frozen_ports = frozenset(child_ports)
            c_sol = child_solutions[child.node_id]
            child_sub_boxes[child.node_id] = derive_child_sub_boxes(
                child=child,
                child_solution=c_sol,
                boundary_ports=frozen_ports,
                room_extents=room_extents,
            )
            if use_surface_sep and surface_rooms:
                child_surface_boxes[child.node_id] = derive_child_surface_boxes(
                    child=child,
                    child_solution=c_sol,
                    surface_rooms=surface_rooms,
                    boundary_ports=frozen_ports,
                    room_extents=room_extents,
                )
                child_surface_3d_boxes[child.node_id] = derive_child_surface_3d_boxes(
                    child=child,
                    child_solution=c_sol,
                    surface_rooms=surface_rooms,
                    boundary_ports=frozen_ports,
                    room_extents=room_extents,
                )
            else:
                child_surface_boxes[child.node_id] = ()
                child_surface_3d_boxes[child.node_id] = ()
            if use_surface_sep and ground_inside_rooms:
                child_building_boxes[child.node_id] = derive_child_building_boxes(
                    child=child,
                    child_solution=c_sol,
                    ground_inside_rooms=ground_inside_rooms,
                    boundary_ports=frozen_ports,
                    room_extents=room_extents,
                )
            else:
                child_building_boxes[child.node_id] = ()
        else:
            child_sub_boxes[child.node_id] = ()
            child_surface_boxes[child.node_id] = ()
            child_surface_3d_boxes[child.node_id] = ()
            child_building_boxes[child.node_id] = ()

    # 5. Direct internal and boundary interface edges
    direct_edges = _build_internal_room_edges(
        graph=graph,
        rooms=sorted(all_local_rooms),
        seen_edges=seen_edges,
    )

    # Combine active edges in deterministic order and attach footprint extents
    raw_active_edges: list[ActiveEdge] = [
        *split_res.active_edges,
        *gw_res.active_edges,
        *bridge_res.active_edges,
        *direct_edges,
    ]
    active_edges = _finalize_active_edges(raw_active_edges, graph, room_extents, surface_rooms)

    warp_active_edges, soft_attraction_edges = _build_warp_ramp_edges(
        node=node,
        all_local_rooms=all_local_rooms,
        children=children,
        child_solutions=child_solutions,
        child_alignments=split_res.child_alignments,
        existing_active_edges=active_edges,
        room_extents=room_extents,
        seen_edges=seen_edges,
        graph=graph,
        child_sub_boxes=child_sub_boxes,
    )
    active_edges = (*active_edges, *warp_active_edges)
    axis_constraints = _build_axis_constraints(
        node=node,
        all_local_rooms=all_local_rooms,
        children=children,
        child_solutions=child_solutions,
        child_alignments=split_res.child_alignments,
        active_edges=active_edges,
    )

    return ClusterInventory(
        node=node,
        rooms=rooms,
        children=children,
        child_solutions=child_solutions,
        boundary_ports=boundary_ports,
        active_edges=active_edges,
        child_alignments=split_res.child_alignments,
        gateway_anchors={k: frozenset(v) for k, v in gateway_anchors.items()},
        aligned_children=frozenset(aligned_children),
        equated_children=frozenset(equated_children),
        child_sub_boxes=child_sub_boxes,
        graph=graph,
        coord_unit=coord_unit,
        room_scales=room_scales,
        room_extents=room_extents,
        soft_attraction_edges=soft_attraction_edges,
        axis_constraints=axis_constraints,
        surface_rooms=surface_rooms,
        child_surface_boxes=child_surface_boxes,
        ground_inside_rooms=ground_inside_rooms,
        child_building_boxes=child_building_boxes,
        child_surface_3d_boxes=child_surface_3d_boxes,
    )


__all__ = [
    "ActiveEdge",
    "ChildChildAlignment",
    "ClusterAxisConstraint",
    "ClusterInventory",
    "EndpointRef",
    "GatewayCutHandler",
    "GatewayCutResult",
    "InterChildBridgeHandler",
    "InterChildBridgeResult",
    "SoftAttractionEdge",
    "SplitPairHandler",
    "SplitPairResult",
    "corridor_endpoint_margins",
    "derive_child_building_boxes",
    "derive_child_sub_boxes",
    "derive_child_surface_3d_boxes",
    "derive_child_surface_boxes",
    "get_all_child_coordinates",
    "get_child_boundary_ports",
    "get_child_coordinate",
    "inventory_cluster",
    "is_cardinal_edge",
    "is_planar_diagonal_edge",
    "is_supported_corridor_edge",
    "resolve_endpoint_node_offset_from_solutions",
]
