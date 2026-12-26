"""Stage 3: Geometric clearance and separation constraints for layout cluster MILP."""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
import hashlib
import logging
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from romutil.layout.geometry import (
    BoundingBox3D,
    Segment3D,
    segment_room_penetration,
    segments_intersect_3d,
)
from romutil.layout.milp.clearance_boxes import (
    ExactCollisionCutGrower,
    GrownClearanceCut,
    extract_entity_coord as _extract_entity_coord,
)
from romutil.layout.milp.constraints import add_disjunctive_box_separation
from romutil.layout.milp.inventory import (
    ActiveEdge,
    corridor_endpoint_margins,
    direction_to_displacement,
    get_child_coordinate,
    is_planar_diagonal_edge,
    is_supported_corridor_edge,
)
from romutil.layout.milp.spatial_dag import (
    ALL_DIRECTIONS,
    ClusterPositionalDAG,
    PLANAR_AND_DOWN_DIRECTIONS,
    PLANAR_DIRECTIONS,
)
from romutil.layout.hierarchy.spqr import SplitPairCut
from romutil.types import Coord3D

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from romutil.layout.ir import NodeSolution, SolveTreeNode
    from romutil.layout.milp.formulation import ClusterFormulation
    from romutil.layout.milp.inventory import ClusterInventory
    from romutil.layout.milp.solver import SolvedClusterExtraction


@dataclass(frozen=True)
class RoomClearanceBox:
    """Clearance box representing a local parent room or boundary port."""

    vnum: int


@dataclass(frozen=True)
class ChildSubClearanceBox:
    """Clearance box representing a child cluster keep-out sub-box."""

    child_id: str
    box_index: int


@dataclass(frozen=True)
class CorridorClearanceBox:
    """Clearance box representing an active corridor edge segment."""

    edge_index: int
    edge_id: str = ""
    kind: str = "internal"


ClearanceEntity = (
    RoomClearanceBox
    | ChildSubClearanceBox
    | CorridorClearanceBox
)


@dataclass(frozen=True)
class ClearanceViolation:
    """Detected geometric collision or clearance violation between cluster layout entities."""

    category: str
    item_a: Any
    item_b: Any
    description: str = ""
    overlap_volume: int = 1


BUILDING_OVERHANG_CATEGORIES: frozenset[str] = frozenset(
    {
        "building_child_surface_child",
        "building_room_surface_child",
        "building_child_surface_room",
        "building_room_surface_room",
        "building_child_surface_corridor",
        "building_room_surface_corridor",
    }
)

SURFACE_VIOLATION_CATEGORIES: frozenset[str] = (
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

VIOLATION_TIER_PRIORITY: Mapping[str, int] = {
    "child_child": 0,
    "room_child": 1,
    "parent_room": 2,
    "corridor_child": 3,
    "corridor_room": 4,
    "corridor_crossing": 5,
    "surface_child_child": 6,
    "surface_room_child": 7,
    "surface_room": 8,
    "surface_corridor_child": 9,
    "surface_corridor_room": 10,
    "surface_corridor_crossing": 11,
    "building_child_surface_child": 12,
    "building_room_surface_child": 13,
    "building_child_surface_room": 14,
    "building_room_surface_room": 15,
    "building_child_surface_corridor": 16,
    "building_room_surface_corridor": 17,
}


@dataclass(frozen=True)
class _PendingCut:
    """Unified cut candidate for tier-budgeted Big-M constraint injection."""

    category: str
    norm_key: tuple[Any, ...]
    pair: tuple[Any, Any]
    valid_dirs: tuple[str, ...]
    grown: GrownClearanceCut | None = None
    skip_key: tuple[Any, ...] | None = None


@dataclass
class _SurfaceCutBatch:
    """Transactional checkpoint for a surface cut batch and any secondary physical cuts."""

    comp_names: list[str]
    surface_norm_keys: list[tuple[Any, ...]]
    surface_skip_keys: list[tuple[Any, ...]]
    extra_norm_keys: list[tuple[Any, ...]] = field(default_factory=list)
    unsat_watermark: int = 0
    confirmed: bool = False


def _unwrap_child_id(item: Any) -> str:
    """Extract canonical child node ID from a clearance reference."""
    if isinstance(item, ChildSubClearanceBox):
        return item.child_id
    if hasattr(item, "child_id"):
        return str(item.child_id)
    if isinstance(item, (tuple, list)) and len(item) == 2 and isinstance(item[0], str):
        return item[0]
    return str(item)


def _unwrap_room_id(item: Any) -> Any:
    """Extract canonical room VNUM from a clearance reference."""
    if isinstance(item, RoomClearanceBox):
        return item.vnum
    if hasattr(item, "vnum"):
        return item.vnum
    return item


def _unwrap_edge_id(item: Any) -> Any:
    """Extract canonical corridor edge index from a clearance reference."""
    if isinstance(item, CorridorClearanceBox):
        return item.edge_index
    if hasattr(item, "edge_index"):
        return item.edge_index
    return item


def _surface_skip_key(category: str, item_a: Any, item_b: Any) -> tuple[Any, ...]:
    """Return macro-level skip key for a ground-surface or building-overhang violation pair."""
    if category == "surface_child_child":
        c1 = _unwrap_child_id(item_a)
        c2 = _unwrap_child_id(item_b)
        return ("surface_child_child", min(c1, c2), max(c1, c2))
    if category == "surface_room_child":
        return ("surface_room_child", _unwrap_room_id(item_a), _unwrap_child_id(item_b))
    if category == "surface_corridor_child":
        return ("surface_corridor_child", _unwrap_edge_id(item_a), _unwrap_child_id(item_b))
    if category == "surface_room":
        u1 = _unwrap_room_id(item_a)
        u2 = _unwrap_room_id(item_b)
        first, second = (u1, u2) if _item_sort_key(u1) <= _item_sort_key(u2) else (u2, u1)
        return ("surface_room", first, second)
    if category == "surface_corridor_room":
        return ("surface_corridor_room", _unwrap_edge_id(item_a), _unwrap_room_id(item_b))
    if category == "surface_corridor_crossing":
        e1 = _unwrap_edge_id(item_a)
        e2 = _unwrap_edge_id(item_b)
        return ("surface_corridor_crossing", min(e1, e2), max(e1, e2))
    if category == "building_child_surface_child":
        return ("building_child_surface_child", _unwrap_child_id(item_a), _unwrap_child_id(item_b))
    if category == "building_room_surface_child":
        return ("building_room_surface_child", _unwrap_room_id(item_a), _unwrap_child_id(item_b))
    if category == "building_child_surface_room":
        return ("building_child_surface_room", _unwrap_child_id(item_a), _unwrap_room_id(item_b))
    if category == "building_room_surface_room":
        return ("building_room_surface_room", _unwrap_room_id(item_a), _unwrap_room_id(item_b))
    if category == "building_child_surface_corridor":
        return ("building_child_surface_corridor", _unwrap_child_id(item_a), _unwrap_edge_id(item_b))
    if category == "building_room_surface_corridor":
        return ("building_room_surface_corridor", _unwrap_room_id(item_a), _unwrap_edge_id(item_b))
    return (category, item_a, item_b)


def _item_sort_key(it: Any) -> tuple[int, Any]:
    """Return a deterministic ordering key for symmetric collision pair canonicalization."""
    if isinstance(it, int):
        return (0, it)
    if isinstance(it, RoomClearanceBox):
        return (0, it.vnum)
    if isinstance(it, ChildSubClearanceBox):
        return (1, (it.child_id, it.box_index))
    if isinstance(it, CorridorClearanceBox):
        return (2, (0, it.edge_index))
    if isinstance(it, tuple):
        return (3, it)
    return (4, str(it))


def _normalize_violation_pair(
    viol: ClearanceViolation,
) -> tuple[str, tuple[Any, ...], tuple[Any, Any]]:
    """Return canonical (category, norm_key, pair) for deduplication."""
    cat = viol.category
    a = viol.item_a
    b = viol.item_b
    if cat in (
        "parent_room",
        "child_child",
        "corridor_crossing",
        "surface_room",
        "surface_child_child",
        "surface_corridor_crossing",
    ):
        first, second = (a, b) if _item_sort_key(a) <= _item_sort_key(b) else (b, a)
        return cat, (cat, first, second), (first, second)
    return cat, (cat, a, b), (a, b)


def _macro_entity_key(it: Any) -> tuple[str, Any]:
    """Return macro-level entity key for per-pass deduplication and hashing."""
    if isinstance(it, int):
        return ("room", it)
    if isinstance(it, RoomClearanceBox):
        return ("room", it.vnum)
    if isinstance(it, ChildSubClearanceBox):
        return ("child", it.child_id)
    if isinstance(it, CorridorClearanceBox):
        return ("corridor", ("edge", it.edge_index))
    if (
        isinstance(it, tuple)
        and len(it) == 2
        and isinstance(it[0], str)
        and isinstance(it[1], int)
    ):
        if it[0] == "edge":
            return ("corridor", it)
        return ("child", it[0])
    return ("other", str(it))


def _edge_diag_dirs(ae: ActiveEdge) -> tuple[str, ...]:
    """Return required SAT diagonal direction codes for a coupled planar diagonal edge."""
    if not is_planar_diagonal_edge(ae):
        return ()
    return ("dp", "dm") if ae.direction[0] * ae.direction[1] > 0 else ("sp", "sm")


def _pair_extra_diag_dirs(
    category: str,
    item_a: Any,
    item_b: Any,
    inventory: Any,
) -> tuple[str, ...]:
    """Return deduplicated diagonal SAT direction codes required for a clearance pair."""
    if inventory is None:
        return ()
    active_edges = getattr(inventory, "active_edges", ())
    if not isinstance(active_edges, (list, tuple)):
        return ()
    edge_items: tuple[Any, ...]
    if category in (
        "corridor_room",
        "corridor_child",
        "surface_corridor_room",
        "surface_corridor_child",
    ):
        edge_items = (item_a,)
    elif category in (
        "building_room_surface_corridor",
        "building_child_surface_corridor",
    ):
        edge_items = (item_b,)
    elif category in ("corridor_crossing", "surface_corridor_crossing"):
        edge_items = (item_a, item_b)
    else:
        return ()

    dirs: list[str] = []
    for item in edge_items:
        idx = _unwrap_edge_id(item)
        if isinstance(idx, int) and 0 <= idx < len(active_edges):
            for d_code in _edge_diag_dirs(active_edges[idx]):
                if d_code not in dirs:
                    dirs.append(d_code)
    return tuple(dirs)


def _diag_segment_intersects_xy_box(
    ae: ActiveEdge,
    p1: tuple[int, int, int],
    c_min_x: int,
    c_max_x: int,
    c_min_y: int,
    c_max_y: int,
    b_min_x: int,
    b_max_x: int,
    b_min_y: int,
    b_max_y: int,
) -> tuple[bool, int]:
    """Return (intersects, cell_count) for a planar 45-degree diagonal segment vs an XY box."""
    ix0 = max(c_min_x, b_min_x)
    ix1 = min(c_max_x, b_max_x)
    iy0 = max(c_min_y, b_min_y)
    iy1 = min(c_max_y, b_max_y)
    if ix0 > ix1 or iy0 > iy1:
        return False, 0
    if ae.direction[0] * ae.direction[1] > 0:
        u_seg = p1[0] - p1[1]
        if not (b_min_x - b_max_y <= u_seg <= b_max_x - b_min_y):
            return False, 0
        lo = max(ix0, iy0 + u_seg)
        hi = min(ix1, iy1 + u_seg)
    else:
        v_seg = p1[0] + p1[1]
        if not (b_min_x + b_min_y <= v_seg <= b_max_x + b_max_y):
            return False, 0
        lo = max(ix0, v_seg - iy1)
        hi = min(ix1, v_seg - iy0)
    if lo > hi:
        return False, 0
    return True, hi - lo + 1


def _corridor_xy_sat_overlap(
    ae1: ActiveEdge,
    p1_1: tuple[int, int, int],
    box1_xy: tuple[int, int, int, int],
    ae2: ActiveEdge,
    p1_2: tuple[int, int, int],
    box2_xy: tuple[int, int, int, int],
) -> tuple[bool, int]:
    """Return (overlaps, overlap_volume) in XY using exact SAT for planar diagonal corridors."""
    x0_1, x1_1, y0_1, y1_1 = box1_xy
    x0_2, x1_2, y0_2, y1_2 = box2_xy
    ix0 = max(x0_1, x0_2)
    ix1 = min(x1_1, x1_2)
    iy0 = max(y0_1, y0_2)
    iy1 = min(y1_1, y1_2)
    if ix0 > ix1 or iy0 > iy1:
        return False, 0
    diag1 = is_planar_diagonal_edge(ae1)
    diag2 = is_planar_diagonal_edge(ae2)
    if not diag1 and not diag2:
        return True, (ix1 - ix0 + 1) * (iy1 - iy0 + 1)
    if diag1 and not diag2:
        return _diag_segment_intersects_xy_box(
            ae1, p1_1, x0_1, x1_1, y0_1, y1_1, x0_2, x1_2, y0_2, y1_2
        )
    if diag2 and not diag1:
        return _diag_segment_intersects_xy_box(
            ae2, p1_2, x0_2, x1_2, y0_2, y1_2, x0_1, x1_1, y0_1, y1_1
        )
    s1_pos = ae1.direction[0] * ae1.direction[1] > 0
    s2_pos = ae2.direction[0] * ae2.direction[1] > 0
    if s1_pos:
        u1 = (p1_1[0] - p1_1[1], p1_1[0] - p1_1[1])
        v1 = (x0_1 + y0_1, x1_1 + y1_1)
    else:
        u1 = (x0_1 - y1_1, x1_1 - y0_1)
        v1 = (p1_1[0] + p1_1[1], p1_1[0] + p1_1[1])
    if s2_pos:
        u2 = (p1_2[0] - p1_2[1], p1_2[0] - p1_2[1])
        v2 = (x0_2 + y0_2, x1_2 + y1_2)
    else:
        u2 = (x0_2 - y1_2, x1_2 - y0_2)
        v2 = (p1_2[0] + p1_2[1], p1_2[0] + p1_2[1])
    if max(u1[0], u2[0]) > min(u1[1], u2[1]):
        return False, 0
    if max(v1[0], v2[0]) > min(v1[1], v2[1]):
        return False, 0
    if s1_pos and s2_pos:
        return True, max(1, (min(v1[1], v2[1]) - max(v1[0], v2[0])) // 2 + 1)
    if not s1_pos and not s2_pos:
        return True, max(1, (min(u1[1], u2[1]) - max(u1[0], u2[0])) // 2 + 1)
    return True, 1


class ClearanceConstraintBuilder:
    """Builder enforcing disjunctive Big-M geometric clearance and separation constraints."""

    def __init__(self, formulation: ClusterFormulation) -> None:
        self.formulation = formulation
        self.separated_pairs: set[tuple[Any, ...]] = set()
        self.spatial_dag = ClusterPositionalDAG.from_formulation(formulation)
        self.zero_shear_dag = ClusterPositionalDAG.from_formulation(
            formulation, ignore_transverse_slack=True
        )
        self.unsatisfiable_collisions: list[ClearanceViolation] = []
        self.unsatisfiable_collision_reasons: list[dict[str, str]] = []
        self.skipped_surface_pairs: set[tuple[Any, ...]] = set()
        self._surface_cut_batches: list[_SurfaceCutBatch] = []
        self._cut_grower: ExactCollisionCutGrower | None = None
        self._injected_model_components: list[str] = []

    def activate_zero_shear_spatial_dag(self) -> None:
        """Use the zero-shear DAG for Stage-0 cut pruning while transverse slack is locked."""
        self.spatial_dag = self.zero_shear_dag
        self._cut_grower = None

    def reset_cuts_and_rebuild_dag(self, *, allow_z_slack: bool = False) -> None:
        """Remove previously injected cuts and rebuild spatial DAG for current slack axes."""
        model = getattr(self.formulation, "model", None)
        if model is not None:
            for comp_name in self._injected_model_components:
                if hasattr(model, comp_name):
                    model.del_component(comp_name)
        self._injected_model_components.clear()
        self.separated_pairs.clear()
        self.unsatisfiable_collisions.clear()
        self.unsatisfiable_collision_reasons.clear()
        self.skipped_surface_pairs.clear()
        self._surface_cut_batches.clear()
        self._cut_grower = None
        self.spatial_dag = ClusterPositionalDAG.from_formulation(
            self.formulation, allow_z_slack=allow_z_slack
        )

    def reset_for_z_slack_unlock(self) -> None:
        """Remove previously injected cuts and rebuild spatial DAG with Z slack enabled."""
        self.reset_cuts_and_rebuild_dag(allow_z_slack=True)

    def has_active_surface_cuts(self) -> bool:
        """Return True if any rollbackable surface-separation cut batch is active."""
        return bool(self._surface_cut_batches)

    def confirm_pending_surface_batch(self) -> None:
        """Mark the latest surface cut batch as confirmed once physical clearance succeeds."""
        if self._surface_cut_batches:
            self._surface_cut_batches[-1].confirmed = True

    def rollback_last_surface_batch(self, *, mark_skipped: bool) -> int:
        """Remove the most recently injected surface cut batch and any attached secondary cuts."""
        if not self._surface_cut_batches:
            return 0
        batch = self._surface_cut_batches.pop()
        model = getattr(self.formulation, "model", None)
        if model is not None:
            for comp_name in batch.comp_names:
                if hasattr(model, comp_name):
                    model.del_component(comp_name)
        comp_set = set(batch.comp_names)
        self._injected_model_components = [
            name for name in self._injected_model_components if name not in comp_set
        ]
        for key in batch.surface_norm_keys:
            self.separated_pairs.discard(key)
            if mark_skipped:
                self.skipped_surface_pairs.add(key)
        for key in batch.extra_norm_keys:
            self.separated_pairs.discard(key)
        if mark_skipped:
            for skip_key in batch.surface_skip_keys:
                self.skipped_surface_pairs.add(skip_key)
        del self.unsatisfiable_collisions[batch.unsat_watermark :]
        del self.unsatisfiable_collision_reasons[batch.unsat_watermark :]
        return len(batch.surface_norm_keys)

    def filter_actionable_surface_violations(
        self,
        violations: Sequence[ClearanceViolation],
    ) -> list[ClearanceViolation]:
        """Filter surface overlaps to those not skipped and separable under the zero-shear DAG."""
        inventory = getattr(self.formulation, "inventory", None)
        actionable: list[ClearanceViolation] = []
        for viol in violations:
            cat, norm_key, pair = _normalize_violation_pair(viol)
            skip_key = _surface_skip_key(cat, pair[0], pair[1])
            if norm_key in self.skipped_surface_pairs or skip_key in self.skipped_surface_pairs:
                continue
            cand_dirs = (
                PLANAR_AND_DOWN_DIRECTIONS
                if cat in BUILDING_OVERHANG_CATEGORIES
                else PLANAR_DIRECTIONS
            )
            valid_dirs, _ = self.zero_shear_dag.filter_candidate_directions(
                pair[0], pair[1], cat, inventory, candidate_dirs=cand_dirs
            )
            extra_diag = _pair_extra_diag_dirs(cat, pair[0], pair[1], inventory)
            if extra_diag:
                valid_diag, _ = self.zero_shear_dag.filter_extra_diagonal_directions(
                    extra_diag, pair[0], pair[1], cat, inventory
                )
                for d_code in valid_diag:
                    if d_code not in valid_dirs:
                        valid_dirs.append(d_code)
            if not valid_dirs:
                self.skipped_surface_pairs.add(norm_key)
                continue
            actionable.append(viol)
        return actionable

    def _get_cut_grower(self) -> ExactCollisionCutGrower | None:
        """Lazily initialize the exact collision cut grower when cluster inventory supports it."""
        if self._cut_grower is not None:
            return self._cut_grower
        inventory = getattr(self.formulation, "inventory", None)
        child_sub_boxes = getattr(inventory, "child_sub_boxes", None)
        active_edges = getattr(inventory, "active_edges", None)
        rooms = getattr(inventory, "rooms", None)
        if (
            inventory is None
            or not isinstance(child_sub_boxes, Mapping)
            or not isinstance(active_edges, (list, tuple))
            or not isinstance(rooms, (list, tuple))
        ):
            return None
        self._cut_grower = ExactCollisionCutGrower(
            inventory,
            self.spatial_dag,
            zero_shear_dag=self.zero_shear_dag,
            zero_shear_locked=(self.spatial_dag is self.zero_shear_dag),
        )
        return self._cut_grower

    def _get_child_origin_box(self, cid: str) -> tuple[Any, Any, Any, Any, Any, Any]:
        """Return zero-width point box for child cid's local origin variable."""
        m = self.formulation.model
        return (m.cx[cid], m.cx[cid], m.cy[cid], m.cy[cid], m.cz[cid], m.cz[cid])

    def _get_child_offset_box(
        self, target: tuple[str, BoundingBox3D]
    ) -> tuple[Any, Any, Any, Any, Any, Any]:
        """Return symbolic 3D box for child cid translated by a grown obstacle box."""
        m = self.formulation.model
        cid, box = target
        return (
            m.cx[cid] + box.min_x,
            m.cx[cid] + box.max_x,
            m.cy[cid] + box.min_y,
            m.cy[cid] + box.max_y,
            m.cz[cid] + box.min_z,
            m.cz[cid] + box.max_z,
        )

    @property
    def local_rooms(self) -> tuple[int, ...]:
        """Return the local rooms and external boundary ports instantiated in formulation.model.x."""
        if hasattr(self.formulation, "local_rooms"):
            return self.formulation.local_rooms
        if hasattr(self.formulation.model, "x"):
            return tuple(sorted(self.formulation.model.x.keys()))
        return self.formulation.inventory.rooms

    def add_parent_room_separation(self) -> None:
        """Enforce pairwise room-room non-overlap separation among parent rooms and boundary ports."""
        rooms = self.local_rooms
        if len(rooms) > 1:
            parent_pairs = [
                (rooms[i], rooms[j])
                for i in range(len(rooms))
                for j in range(i + 1, len(rooms))
            ]
            for p in parent_pairs:
                self.separated_pairs.add(
                    ("parent_room", min(p[0], p[1]), max(p[0], p[1]))
                )
            add_disjunctive_box_separation(
                model=self.formulation.model,
                pairs=parent_pairs,
                get_box_a=self.formulation.get_room_box,
                get_box_b=self.formulation.get_room_box,
                prefix="parent_room",
                m_big=self.formulation.m_big,
            )

    def add_child_child_separation(self) -> None:
        """Enforce pairwise child-child sub-box separation across all child clusters."""
        children = self.formulation.inventory.children
        child_solutions = self.formulation.inventory.child_solutions
        child_sub_boxes = self.formulation.inventory.child_sub_boxes

        child_pairs: list[tuple[tuple[str, int], tuple[str, int]]] = []
        for i in range(len(children)):
            for j in range(i + 1, len(children)):
                c1 = children[i]
                c2 = children[j]
                if c1.node_id == c2.node_id:
                    continue
                sol1 = child_solutions.get(c1.node_id)
                sol2 = child_solutions.get(c2.node_id)
                sb1 = child_sub_boxes.get(c1.node_id, ())
                sb2 = child_sub_boxes.get(c2.node_id, ())
                if sol1 and sol2 and sb1 and sb2:
                    for k1 in range(len(sb1)):
                        for k2 in range(len(sb2)):
                            pair = ((c1.node_id, k1), (c2.node_id, k2))
                            child_pairs.append(pair)
                            self.separated_pairs.add(
                                (
                                    "child_child",
                                    min(pair[0], pair[1]),
                                    max(pair[0], pair[1]),
                                )
                            )

        if child_pairs:
            add_disjunctive_box_separation(
                model=self.formulation.model,
                pairs=child_pairs,
                get_box_a=self.formulation.get_child_sub_box,
                get_box_b=self.formulation.get_child_sub_box,
                prefix="child_child",
                m_big=self.formulation.m_big,
            )

    def add_room_child_separation(self) -> None:
        """Enforce parent room vs. child sub-box clearance."""
        rooms = self.local_rooms
        children = self.formulation.inventory.children
        child_solutions = self.formulation.inventory.child_solutions
        gateway_anchors = self.formulation.inventory.gateway_anchors
        child_sub_boxes = self.formulation.inventory.child_sub_boxes

        room_child_pairs: list[tuple[int, tuple[str, int]]] = []
        if rooms:
            for child in children:
                c_sol = child_solutions.get(child.node_id)
                sb = child_sub_boxes.get(child.node_id, ())
                if c_sol and sb:
                    for u in rooms:
                        if u not in c_sol.local_coordinates:
                            for k in range(len(sb)):
                                pair = (u, (child.node_id, k))
                                room_child_pairs.append(pair)
                                self.separated_pairs.add(("room_child", pair[0], pair[1]))

        if room_child_pairs:
            add_disjunctive_box_separation(
                model=self.formulation.model,
                pairs=room_child_pairs,
                get_box_a=self.formulation.get_room_box,
                get_box_b=self.formulation.get_child_sub_box,
                prefix="room_child",
                m_big=self.formulation.m_big,
            )

    def get_corridor_interior_box(self, item: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
        """Return 3D bounding box for active edge interior segment."""
        if isinstance(item, CorridorClearanceBox):
            ae = self.formulation.inventory.active_edges[item.edge_index]
        elif isinstance(item, int):
            ae = self.formulation.inventory.active_edges[item]
        else:
            raise ValueError(f"Unknown corridor item reference: {item}")

        if (
            getattr(ae, "is_compacted", False)
            and getattr(ae, "allow_transverse_slack", False)
            and hasattr(type(self.formulation), "get_corridor_envelope_box")
        ):
            return self.formulation.get_corridor_envelope_box(ae, interior=True)
        return self.formulation.get_corridor_interior_box(ae)

    def get_corridor_room_box(self, item: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
        """Return 3D interior box for corridor-vs-room separation, including transverse slack."""
        if isinstance(item, CorridorClearanceBox):
            ae = self.formulation.inventory.active_edges[item.edge_index]
        elif isinstance(item, int):
            ae = self.formulation.inventory.active_edges[item]
        else:
            raise ValueError(f"Unknown corridor item reference: {item}")

        if hasattr(type(self.formulation), "get_corridor_envelope_box"):
            return self.formulation.get_corridor_envelope_box(ae, interior=True)
        return self.formulation.get_corridor_interior_box(ae)

    def get_corridor_full_box(self, item: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
        """Return 3D bounding box for active edge entire segment."""
        if isinstance(item, CorridorClearanceBox):
            return self.formulation.get_corridor_full_box(
                self.formulation.inventory.active_edges[item.edge_index]
            )
        elif isinstance(item, int):
            return self.formulation.get_corridor_full_box(
                self.formulation.inventory.active_edges[item]
            )
        raise ValueError(f"Unknown corridor item reference: {item}")

    def get_corridor_interior_diag(
        self,
        item: Any,
    ) -> tuple[Any, Any, Any, Any] | None:
        """Return SAT diagonal projections for an active edge's interior segment."""
        idx = _unwrap_edge_id(item)
        if not isinstance(idx, int):
            return None
        ae = self.formulation.inventory.active_edges[idx]
        if hasattr(type(self.formulation), "get_corridor_diag_bounds"):
            return self.formulation.get_corridor_diag_bounds(ae, interior=True)
        return None

    def get_corridor_full_diag(
        self,
        item: Any,
    ) -> tuple[Any, Any, Any, Any] | None:
        """Return SAT diagonal projections for an active edge's full segment."""
        idx = _unwrap_edge_id(item)
        if not isinstance(idx, int):
            return None
        ae = self.formulation.inventory.active_edges[idx]
        if hasattr(type(self.formulation), "get_corridor_diag_bounds"):
            return self.formulation.get_corridor_diag_bounds(ae, interior=False)
        return None

    def add_corridor_room_separation(self) -> None:
        """Enforce corridor segment non-penetration against third-party parent rooms and boundary ports."""
        rooms = self.local_rooms
        active_edges = self.formulation.inventory.active_edges
        child_solutions = self.formulation.inventory.child_solutions
        edge_indices = list(range(len(active_edges)))

        corridor_room_pairs: list[tuple[int, int]] = []
        allowed_dirs: dict[tuple[int, int], Sequence[str]] = {}
        has_diag = False
        if rooms and edge_indices:
            for i, ae in enumerate(active_edges):
                if not is_supported_corridor_edge(ae):
                    continue
                extra_diag = _edge_diag_dirs(ae)
                for w in rooms:
                    if w in ae.associated_rooms:
                        continue
                    if any(
                        w in child_solutions[cid].local_coordinates
                        or w in getattr(child_solutions[cid], "port_coordinates", {})
                        for cid in ae.associated_children
                        if cid in child_solutions
                    ):
                        continue
                    pair = (i, w)
                    corridor_room_pairs.append(pair)
                    self.separated_pairs.add(("corridor_room", pair[0], pair[1]))
                    if extra_diag:
                        has_diag = True
                        allowed_dirs[pair] = ALL_DIRECTIONS + extra_diag
                    else:
                        allowed_dirs[pair] = ALL_DIRECTIONS

        if corridor_room_pairs:
            add_disjunctive_box_separation(
                model=self.formulation.model,
                pairs=corridor_room_pairs,
                get_box_a=self.get_corridor_room_box,
                get_box_b=self.formulation.get_room_box,
                prefix="corridor_room",
                m_big=self.formulation.m_big,
                allowed_directions=allowed_dirs if has_diag else None,
                get_diag_a=self.get_corridor_interior_diag if has_diag else None,
                get_diag_b=None,
            )

    def add_corridor_child_separation(self) -> None:
        """Enforce corridor segment non-penetration against sibling child sub-boxes."""
        active_edges = self.formulation.inventory.active_edges
        children = self.formulation.inventory.children
        child_solutions = self.formulation.inventory.child_solutions
        child_sub_boxes = self.formulation.inventory.child_sub_boxes
        edge_indices = list(range(len(active_edges)))

        corridor_child_pairs: list[tuple[int, tuple[str, int]]] = []
        allowed_dirs: dict[tuple[int, tuple[str, int]], Sequence[str]] = {}
        has_diag = False
        if len(children) > 0 and edge_indices:
            for i, ae in enumerate(active_edges):
                if ae.edge_id.startswith("sp_"):
                    continue
                if not is_supported_corridor_edge(ae):
                    continue
                extra_diag = _edge_diag_dirs(ae)
                for s_child in children:
                    s_id = s_child.node_id
                    s_sol = child_solutions.get(s_id)
                    sb = child_sub_boxes.get(s_id, ())
                    if not s_sol or not sb:
                        continue

                    for k in range(len(sb)):
                        pair = (i, (s_id, k))
                        corridor_child_pairs.append(pair)
                        self.separated_pairs.add(("corridor_child", pair[0], pair[1]))
                        if extra_diag:
                            has_diag = True
                            allowed_dirs[pair] = ALL_DIRECTIONS + extra_diag
                        else:
                            allowed_dirs[pair] = ALL_DIRECTIONS

        if corridor_child_pairs:
            add_disjunctive_box_separation(
                model=self.formulation.model,
                pairs=corridor_child_pairs,
                get_box_a=self.get_corridor_interior_box,
                get_box_b=self.formulation.get_child_sub_box,
                prefix="corridor_child",
                m_big=self.formulation.m_big,
                allowed_directions=allowed_dirs if has_diag else None,
                get_diag_a=self.get_corridor_interior_diag if has_diag else None,
                get_diag_b=None,
            )

    def add_corridor_crossing_separation(self) -> None:
        """Enforce corridor crossing separation between non-incident corridor segments."""
        active_edges = self.formulation.inventory.active_edges

        crossing_pairs: list[tuple[int, int]] = []
        allowed_dirs: dict[tuple[int, int], Sequence[str]] = {}
        has_diag = False
        for i1 in range(len(active_edges)):
            ae1 = active_edges[i1]
            if ae1.edge_id.startswith("sp_"):
                continue
            if not is_supported_corridor_edge(ae1):
                continue
            is_diag1 = is_planar_diagonal_edge(ae1)
            act1 = (
                "x"
                if ae1.direction[0] != 0
                else ("y" if ae1.direction[1] != 0 else "z")
            )
            extra1 = _edge_diag_dirs(ae1)
            for i2 in range(i1 + 1, len(active_edges)):
                ae2 = active_edges[i2]
                if ae2.edge_id.startswith("sp_"):
                    continue
                if not is_supported_corridor_edge(ae2):
                    continue
                is_diag2 = is_planar_diagonal_edge(ae2)
                act2 = (
                    "x"
                    if ae2.direction[0] != 0
                    else ("y" if ae2.direction[1] != 0 else "z")
                )
                if not is_diag1 and not is_diag2 and act1 == act2:
                    continue
                incident = bool(
                    ae1.associated_rooms & ae2.associated_rooms
                ) or bool({ae1.src, ae1.dst} & {ae2.src, ae2.dst})
                if not incident:
                    pair = (i1, i2)
                    crossing_pairs.append(pair)
                    self.separated_pairs.add(
                        ("corridor_crossing", pair[0], pair[1])
                    )
                    extra_diag = list(extra1)
                    for d_code in _edge_diag_dirs(ae2):
                        if d_code not in extra_diag:
                            extra_diag.append(d_code)
                    if extra_diag:
                        has_diag = True
                        allowed_dirs[pair] = ALL_DIRECTIONS + tuple(extra_diag)
                    else:
                        allowed_dirs[pair] = ALL_DIRECTIONS

        if crossing_pairs:
            add_disjunctive_box_separation(
                model=self.formulation.model,
                pairs=crossing_pairs,
                get_box_a=self.get_corridor_full_box,
                get_box_b=self.get_corridor_full_box,
                prefix="corridor_crossing",
                m_big=self.formulation.m_big,
                allowed_directions=allowed_dirs if has_diag else None,
                get_diag_a=self.get_corridor_full_diag if has_diag else None,
                get_diag_b=self.get_corridor_full_diag if has_diag else None,
            )

    def _resolve_group_cut(
        self,
        items: Sequence[ClearanceViolation],
        grower: ExactCollisionCutGrower | None,
        extraction: SolvedClusterExtraction | None,
        inventory: Any,
        batch_seen: set[tuple[Any, ...]],
    ) -> _PendingCut | None:
        """Pick the highest-penetration resolvable cut for one macro entity pair."""
        for viol in items:
            is_viol_surface = viol.category in SURFACE_VIOLATION_CATEGORIES
            viol_skip_key = (
                _surface_skip_key(viol.category, viol.item_a, viol.item_b)
                if is_viol_surface
                else None
            )
            if viol_skip_key is not None and viol_skip_key in self.skipped_surface_pairs:
                continue
            if grower is not None and extraction is not None:
                grown = grower.try_grow_cut(
                    viol.category, viol.item_a, viol.item_b, extraction
                )
                if (
                    grown is not None
                    and grown.norm_key not in self.separated_pairs
                    and grown.norm_key not in self.skipped_surface_pairs
                    and grown.norm_key not in batch_seen
                ):
                    pair = (grown.entity_a, (grown.target_child_id, grown.obstacle_box))
                    return _PendingCut(
                        category=viol.category,
                        norm_key=grown.norm_key,
                        pair=pair,
                        valid_dirs=grown.valid_dirs,
                        grown=grown,
                        skip_key=viol_skip_key,
                    )

            cat, norm_key, pair = _normalize_violation_pair(viol)
            is_surface = cat in SURFACE_VIOLATION_CATEGORIES
            skip_key = (
                _surface_skip_key(cat, pair[0], pair[1])
                if is_surface
                else None
            )
            if (
                norm_key in self.separated_pairs
                or (
                    is_surface
                    and (
                        norm_key in self.skipped_surface_pairs
                        or (skip_key is not None and skip_key in self.skipped_surface_pairs)
                    )
                )
                or norm_key in batch_seen
            ):
                continue
            if is_surface:
                cand_dirs = (
                    PLANAR_AND_DOWN_DIRECTIONS
                    if cat in BUILDING_OVERHANG_CATEGORIES
                    else PLANAR_DIRECTIONS
                )
                valid_dirs, pruned_reasons = self.zero_shear_dag.filter_candidate_directions(
                    pair[0], pair[1], cat, inventory, candidate_dirs=cand_dirs
                )
                extra_diag = _pair_extra_diag_dirs(cat, pair[0], pair[1], inventory)
                if extra_diag:
                    valid_diag, diag_pruned = self.zero_shear_dag.filter_extra_diagonal_directions(
                        extra_diag, pair[0], pair[1], cat, inventory
                    )
                    pruned_reasons.update(diag_pruned)
                    for d_code in valid_diag:
                        if d_code not in valid_dirs:
                            valid_dirs.append(d_code)
                if not valid_dirs:
                    self.skipped_surface_pairs.add(norm_key)
                    continue
            else:
                valid_dirs, pruned_reasons = self.spatial_dag.filter_candidate_directions(
                    pair[0], pair[1], cat, inventory
                )
                extra_diag = _pair_extra_diag_dirs(cat, pair[0], pair[1], inventory)
                if extra_diag:
                    valid_diag, diag_pruned = self.spatial_dag.filter_extra_diagonal_directions(
                        extra_diag, pair[0], pair[1], cat, inventory
                    )
                    pruned_reasons.update(diag_pruned)
                    for d_code in valid_diag:
                        if d_code not in valid_dirs:
                            valid_dirs.append(d_code)
                if not valid_dirs:
                    self.unsatisfiable_collisions.append(viol)
                    self.unsatisfiable_collision_reasons.append(dict(pruned_reasons))
                    self.separated_pairs.add(norm_key)
                    logger.warning(
                        "Detected unresolvable geometric deadlock (UNSATISFIABLE_COLLISION) between %s and %s in category '%s'. "
                        "All 6 separation directions contradicted by positional constraint DAG: %s",
                        pair[0],
                        pair[1],
                        cat,
                        pruned_reasons,
                    )
                    continue

            if pruned_reasons:
                logger.debug(
                    "Pruned %d contradicted separation directions for (%s, %s) in category '%s': %s",
                    len(pruned_reasons),
                    pair[0],
                    pair[1],
                    cat,
                    pruned_reasons,
                )

            return _PendingCut(
                category=cat,
                norm_key=norm_key,
                pair=pair,
                valid_dirs=tuple(valid_dirs),
                grown=None,
                skip_key=skip_key,
            )
        return None

    def inject_clearance_cuts(
        self,
        violations: Sequence[ClearanceViolation],
        max_cuts_per_pass: int | None = None,
        *,
        extraction: SolvedClusterExtraction | None = None,
    ) -> int:
        """Inject disjunctive Big-M separation cuts for detected collision violations.

        Sorts candidate un-separated violations according to priority tier and limits
        newly injected cuts to at most `max_cuts_per_pass` (defaulting to
        `formulation.options.max_cuts_per_pass` or 20) per pass to prevent branch-and-bound
        explosion. When `extraction` is supplied, synthesizes exact collision-time
        configuration-space and hole-filled obstacle boxes when valid; otherwise uses
        the exact detected entity sub-boxes.

        Args:
            violations: Sequence of ClearanceViolation instances detected in the current extraction.
            max_cuts_per_pass: Optional override for the maximum number of cuts to inject in this pass.
            extraction: Optional current iteration extraction for collision-time cut growth.

        Returns:
            Number of newly injected separation constraints.
        """
        if not violations:
            return 0

        if max_cuts_per_pass is not None:
            budget = max_cuts_per_pass
        else:
            opts = getattr(self.formulation, "options", None)
            budget = getattr(opts, "max_cuts_per_pass", 20) if opts is not None else 20

        if budget <= 0:
            return 0

        inventory = getattr(self.formulation, "inventory", None)
        grower = self._get_cut_grower() if extraction is not None else None
        unsat_before = len(self.unsatisfiable_collisions)

        macro_groups: dict[
            tuple[int, tuple[tuple[str, Any], tuple[str, Any]]],
            list[ClearanceViolation],
        ] = collections.defaultdict(list)
        for viol in violations:
            tier = VIOLATION_TIER_PRIORITY.get(viol.category, 5)
            m_a = _macro_entity_key(viol.item_a)
            m_b = _macro_entity_key(viol.item_b)
            m_pair = (m_a, m_b) if m_a <= m_b else (m_b, m_a)
            macro_groups[(tier, m_pair)].append(viol)

        pass_iteration = getattr(self, "_pass_iteration", 0)
        self._pass_iteration = pass_iteration + 1

        candidates_by_tier: dict[int, list[tuple[int, int, _PendingCut]]] = collections.defaultdict(list)
        batch_seen: set[tuple[Any, ...]] = set()
        for (tier, m_pair), group_viols in sorted(macro_groups.items(), key=lambda kv: kv[0][0]):
            h = int(
                hashlib.sha256(f"{m_pair}_{pass_iteration}".encode("utf-8")).hexdigest(),
                16,
            )
            group_viols.sort(key=lambda v: v.overlap_volume, reverse=True)
            pending = self._resolve_group_cut(
                group_viols, grower, extraction, inventory, batch_seen
            )
            if pending is not None:
                batch_seen.add(pending.norm_key)
                candidates_by_tier[tier].append((tier, h, pending))

        if not candidates_by_tier:
            return 0

        for tier_list in candidates_by_tier.values():
            tier_list.sort(key=lambda x: x[1])

        macro_tiers = (0, 1, 2)
        corridor_tiers = (3, 4, 5)
        has_macro = any(t in candidates_by_tier for t in macro_tiers)
        has_corridor = any(t in candidates_by_tier for t in corridor_tiers)

        selected: list[_PendingCut] = []
        if has_macro and has_corridor and budget >= 4:
            corridor_quota = max(1, budget // 3)
            macro_quota = budget - corridor_quota

            macro_pool = [cand for t in macro_tiers for cand in candidates_by_tier.get(t, ())]
            corridor_pool = [cand for t in corridor_tiers for cand in candidates_by_tier.get(t, ())]

            selected_macro = [x[2] for x in macro_pool[:macro_quota]]
            selected.extend(selected_macro)

            actual_corridor_budget = budget - len(selected_macro)
            selected.extend([x[2] for x in corridor_pool[:actual_corridor_budget]])

            if len(selected) < budget and len(macro_pool) > len(selected_macro):
                remainder = budget - len(selected)
                selected.extend(
                    [x[2] for x in macro_pool[len(selected_macro) : len(selected_macro) + remainder]]
                )
        else:
            all_cands = [cand for t in sorted(candidates_by_tier) for cand in candidates_by_tier[t]]
            selected = [x[2] for x in all_cands[:budget]]

        if not selected:
            return 0

        std_pairs_by_cat: dict[str, list[tuple[Any, Any]]] = collections.defaultdict(list)
        std_dirs_by_cat: dict[str, dict[tuple[Any, Any], list[str]]] = collections.defaultdict(dict)
        grown_pairs_by_kind: dict[str, list[tuple[Any, Any]]] = collections.defaultdict(list)
        grown_dirs_by_kind: dict[str, dict[tuple[Any, Any], list[str]]] = collections.defaultdict(dict)
        surface_norm_keys: list[tuple[Any, ...]] = []
        surface_skip_keys: list[tuple[Any, ...]] = []
        non_surface_norm_keys: list[tuple[Any, ...]] = []

        for cut in selected:
            self.separated_pairs.add(cut.norm_key)
            if cut.category in SURFACE_VIOLATION_CATEGORIES:
                surface_norm_keys.append(cut.norm_key)
                if cut.skip_key is not None:
                    surface_skip_keys.append(cut.skip_key)
            else:
                non_surface_norm_keys.append(cut.norm_key)
            if cut.grown is not None:
                grown_pairs_by_kind[cut.grown.kind].append(cut.pair)
                grown_dirs_by_kind[cut.grown.kind][cut.pair] = list(cut.valid_dirs)
            else:
                std_pairs_by_cat[cut.category].append(cut.pair)
                std_dirs_by_cat[cut.category][cut.pair] = list(cut.valid_dirs)

        std_box_getters: Mapping[str, tuple[Any, Any]] = {
            "parent_room": (self.formulation.get_room_box, self.formulation.get_room_box),
            "room_child": (self.formulation.get_room_box, self.formulation.get_child_sub_box),
            "child_child": (self.formulation.get_child_sub_box, self.formulation.get_child_sub_box),
            "corridor_room": (self.get_corridor_room_box, self.formulation.get_room_box),
            "corridor_child": (self.get_corridor_interior_box, self.formulation.get_child_sub_box),
            "corridor_crossing": (self.get_corridor_full_box, self.get_corridor_full_box),
            "surface_room": (self.formulation.get_room_box, self.formulation.get_room_box),
            "surface_room_child": (self.formulation.get_room_box, self.formulation.get_child_surface_box),
            "surface_child_child": (self.formulation.get_child_surface_box, self.formulation.get_child_surface_box),
            "surface_corridor_room": (self.get_corridor_room_box, self.formulation.get_room_box),
            "surface_corridor_child": (self.get_corridor_interior_box, self.formulation.get_child_surface_box),
            "surface_corridor_crossing": (
                self.get_corridor_interior_box,
                self.get_corridor_interior_box,
            ),
            "building_child_surface_child": (
                self.formulation.get_child_building_box,
                self.formulation.get_child_surface_3d_box,
            ),
            "building_room_surface_child": (
                self.formulation.get_room_box,
                self.formulation.get_child_surface_3d_box,
            ),
            "building_child_surface_room": (
                self.formulation.get_child_building_box,
                self.formulation.get_room_box,
            ),
            "building_room_surface_room": (
                self.formulation.get_room_box,
                self.formulation.get_room_box,
            ),
            "building_child_surface_corridor": (
                self.formulation.get_child_building_box,
                self.get_corridor_interior_box,
            ),
            "building_room_surface_corridor": (
                self.formulation.get_room_box,
                self.get_corridor_room_box,
            ),
        }
        std_diag_getters: Mapping[str, tuple[Any, Any]] = {
            "corridor_room": (self.get_corridor_interior_diag, None),
            "corridor_child": (self.get_corridor_interior_diag, None),
            "corridor_crossing": (self.get_corridor_full_diag, self.get_corridor_full_diag),
            "surface_corridor_room": (self.get_corridor_interior_diag, None),
            "surface_corridor_child": (self.get_corridor_interior_diag, None),
            "surface_corridor_crossing": (
                self.get_corridor_interior_diag,
                self.get_corridor_interior_diag,
            ),
            "building_child_surface_corridor": (None, self.get_corridor_interior_diag),
            "building_room_surface_corridor": (None, self.get_corridor_interior_diag),
        }
        surface_grown_kinds = frozenset(
            {
                "mink_surface_child_child",
                "grown_surface_room_child",
                "grown_surface_corridor_child",
                "mink_building_child_surface_child",
            }
        )
        model = self.formulation.model
        has_comp_map = hasattr(model, "component_map") and callable(model.component_map)
        before_names = set(model.component_map().keys()) if has_comp_map else set()
        surface_comp_names: list[str] = []
        non_surface_comp_names: list[str] = []
        for cat, pairs in std_pairs_by_cat.items():
            getters = std_box_getters.get(cat)
            if getters is None:
                continue
            diag_getters = std_diag_getters.get(cat, (None, None))
            sub_before = set(model.component_map().keys()) if has_comp_map else None
            add_disjunctive_box_separation(
                model=model,
                pairs=pairs,
                get_box_a=getters[0],
                get_box_b=getters[1],
                prefix=cat,
                m_big=self.formulation.m_big,
                allowed_directions=std_dirs_by_cat[cat],
                get_diag_a=diag_getters[0],
                get_diag_b=diag_getters[1],
            )
            if sub_before is not None:
                target_comps = (
                    surface_comp_names if cat in SURFACE_VIOLATION_CATEGORIES else non_surface_comp_names
                )
                for comp_name in model.component_map().keys():
                    if comp_name not in sub_before:
                        target_comps.append(comp_name)

        grown_box_getters: Mapping[str, tuple[Any, Any]] = {
            "mink_child_child": (self._get_child_origin_box, self._get_child_offset_box),
            "grown_corridor_child": (self.get_corridor_interior_box, self._get_child_offset_box),
            "grown_room_child": (self.formulation.get_room_box, self._get_child_offset_box),
            "mink_surface_child_child": (self._get_child_origin_box, self._get_child_offset_box),
            "grown_surface_corridor_child": (self.get_corridor_interior_box, self._get_child_offset_box),
            "grown_surface_room_child": (self.formulation.get_room_box, self._get_child_offset_box),
            "mink_building_child_surface_child": (
                self._get_child_origin_box,
                self._get_child_offset_box,
            ),
        }
        for kind, pairs in grown_pairs_by_kind.items():
            getters = grown_box_getters[kind]
            sub_before = set(model.component_map().keys()) if has_comp_map else None
            add_disjunctive_box_separation(
                model=model,
                pairs=pairs,
                get_box_a=getters[0],
                get_box_b=getters[1],
                prefix=kind,
                m_big=self.formulation.m_big,
                allowed_directions=grown_dirs_by_kind[kind],
            )
            if sub_before is not None:
                target_comps = (
                    surface_comp_names if kind in surface_grown_kinds else non_surface_comp_names
                )
                for comp_name in model.component_map().keys():
                    if comp_name not in sub_before:
                        target_comps.append(comp_name)

        if has_comp_map:
            for comp_name in model.component_map().keys():
                if comp_name not in before_names:
                    self._injected_model_components.append(comp_name)

        if surface_norm_keys:
            self._surface_cut_batches.append(
                _SurfaceCutBatch(
                    comp_names=surface_comp_names,
                    surface_norm_keys=surface_norm_keys,
                    surface_skip_keys=surface_skip_keys,
                    extra_norm_keys=[],
                    unsat_watermark=unsat_before,
                    confirmed=False,
                )
            )
        elif (
            non_surface_norm_keys
            and self._surface_cut_batches
            and not self._surface_cut_batches[-1].confirmed
        ):
            self._surface_cut_batches[-1].comp_names.extend(non_surface_comp_names)
            self._surface_cut_batches[-1].extra_norm_keys.extend(non_surface_norm_keys)

        return len(selected)

    def build(self) -> None:
        """Apply all disjunctive Big-M geometric clearance constraints."""
        self.add_parent_room_separation()
        self.add_child_child_separation()
        self.add_room_child_separation()
        self.add_corridor_room_separation()
        self.add_corridor_child_separation()
        self.add_corridor_crossing_separation()


def _extract_child_sub_box_bounds(
    key: tuple[str, int] | ChildSubClearanceBox,
    extraction: SolvedClusterExtraction,
    inventory: ClusterInventory,
) -> tuple[int, int, int, int, int, int]:
    """Retrieve absolute bounding box (min_x, max_x, min_y, max_y, min_z, max_z) for a child sub-box."""
    if isinstance(key, ChildSubClearanceBox):
        cid, k = key.child_id, key.box_index
    else:
        cid, k = key
    cx, cy, cz = extraction.raw_child_offsets[cid]
    raw_sb = inventory.child_sub_boxes[cid][k]
    sb = (
        raw_sb
        if isinstance(raw_sb, BoundingBox3D)
        else BoundingBox3D.from_coordinates([raw_sb[0], raw_sb[1]])
    )
    return (
        cx + sb.min_x,
        cx + sb.max_x,
        cy + sb.min_y,
        cy + sb.max_y,
        cz + sb.min_z,
        cz + sb.max_z,
    )


def _corridor_interior_aabb(
    ae: ActiveEdge,
    p1: tuple[int, int, int],
    p2: tuple[int, int, int],
) -> tuple[int, int, int, int, int, int]:
    """Compute the axis-aligned interior box of corridor ae excluding endpoint footprints."""
    dx, dy, dz = ae.direction
    src_m, dst_m = corridor_endpoint_margins(ae)
    t_lo, t_hi = getattr(ae, "transverse_extent", (0, 0))
    compacted = bool(getattr(ae, "is_compacted", False))

    if dx > 0:
        x_min, x_max = p1[0] + src_m + 1, p2[0] - dst_m - 1
    elif dx < 0:
        x_min, x_max = p2[0] + dst_m + 1, p1[0] - src_m - 1
    elif compacted:
        x_min, x_max = min(p1[0], p2[0]) - t_lo, max(p1[0], p2[0]) + t_hi
    else:
        x_min, x_max = p1[0] - t_lo, p1[0] + t_hi

    if dy > 0:
        y_min, y_max = p1[1] + src_m + 1, p2[1] - dst_m - 1
    elif dy < 0:
        y_min, y_max = p2[1] + dst_m + 1, p1[1] - src_m - 1
    elif compacted:
        y_min, y_max = min(p1[1], p2[1]) - t_lo, max(p1[1], p2[1]) + t_hi
    else:
        y_min, y_max = p1[1] - t_lo, p1[1] + t_hi

    if dz > 0:
        z_min, z_max = p1[2] + 1, p2[2] - 1
    elif dz < 0:
        z_min, z_max = p2[2] + 1, p1[2] - 1
    elif compacted:
        z_min, z_max = min(p1[2], p2[2]), max(p1[2], p2[2])
    else:
        z_min, z_max = p1[2], p1[2]

    return (x_min, x_max, y_min, y_max, z_min, z_max)


def _corridor_full_aabb(
    ae: ActiveEdge,
    p1: tuple[int, int, int],
    p2: tuple[int, int, int],
) -> tuple[int, int, int, int, int, int]:
    """Compute the axis-aligned full box of corridor ae (endpoints + transverse extent)."""
    dx, dy, dz = ae.direction
    t_lo, t_hi = getattr(ae, "transverse_extent", (0, 0))
    if dx != 0:
        x_min, x_max = min(p1[0], p2[0]), max(p1[0], p2[0])
    else:
        x_min, x_max = p1[0] - t_lo, p1[0] + t_hi
    if dy != 0:
        y_min, y_max = min(p1[1], p2[1]), max(p1[1], p2[1])
    else:
        y_min, y_max = p1[1] - t_lo, p1[1] + t_hi
    if dz != 0:
        z_min, z_max = min(p1[2], p2[2]), max(p1[2], p2[2])
    else:
        z_min, z_max = p1[2], p1[2]
    return (x_min, x_max, y_min, y_max, z_min, z_max)


def detect_cluster_collisions(
    formulation: ClusterFormulation,
    extraction: SolvedClusterExtraction,
) -> list[ClearanceViolation]:
    """Detect geometric collisions across all clearance categories from solved cluster coordinates.

    Evaluates exact coordinates and child offsets to identify active collisions across
    all six clearance categories:
      1. Room–Room: 3D footprint overlap between parent rooms and boundary ports.
      2. Room–Child: Parent room footprint penetrating a child keep-out sub-box.
      3. Child–Child: 3D AABB intersection between non-shared child keep-out sub-boxes.
      4. Corridor–Room: Corridor interior overlapping a third-party parent room footprint.
      5. Corridor–Child: Corridor interior segment penetrating a sibling child keep-out sub-box.
      6. Corridor–Corridor: Non-incident orthogonal corridor segments crossing in 3D.

    Args:
        formulation: ClusterFormulation containing inventory, graph, and model metadata.
        extraction: SolvedClusterExtraction containing solved parent/port coords and child offsets.

    Returns:
        List of ClearanceViolation objects representing the detected geometric collisions.
    """
    violations: list[ClearanceViolation] = []
    inventory = formulation.inventory
    rooms = tuple(
        sorted(set(inventory.rooms) | set(inventory.boundary_ports))
    )
    parent_coords: dict[int, tuple[int, int, int]] = {}
    parent_coords.update(extraction.raw_parent_coords)
    parent_coords.update(extraction.raw_port_coords)

    room_extents = getattr(inventory, "room_extents", {})
    children = inventory.children
    child_solutions = inventory.child_solutions
    child_sub_boxes = inventory.child_sub_boxes
    active_edges = inventory.active_edges

    # Category 1: Room-Room Collisions
    for i in range(len(rooms)):
        u = rooms[i]
        coord_u = parent_coords.get(u)
        if coord_u is None:
            continue
        u_lo, u_hi = room_extents.get(u, (0, 0))
        u_x0, u_x1 = coord_u[0] - u_lo, coord_u[0] + u_hi
        u_y0, u_y1 = coord_u[1] - u_lo, coord_u[1] + u_hi
        for j in range(i + 1, len(rooms)):
            v = rooms[j]
            coord_v = parent_coords.get(v)
            if coord_v is None or coord_u[2] != coord_v[2]:
                continue
            v_lo, v_hi = room_extents.get(v, (0, 0))
            v_x0, v_x1 = coord_v[0] - v_lo, coord_v[0] + v_hi
            v_y0, v_y1 = coord_v[1] - v_lo, coord_v[1] + v_hi
            if max(u_x0, v_x0) <= min(u_x1, v_x1) and max(u_y0, v_y0) <= min(u_y1, v_y1):
                ov_x = min(u_x1, v_x1) - max(u_x0, v_x0) + 1
                ov_y = min(u_y1, v_y1) - max(u_y0, v_y0) + 1
                violations.append(
                    ClearanceViolation(
                        category="parent_room",
                        item_a=u,
                        item_b=v,
                        description=(
                            f"Parent room/port {u} at {coord_u} and {v} at {coord_v} overlap."
                        ),
                        overlap_volume=ov_x * ov_y,
                    )
                )

    # Category 2: Room-Child Collisions
    for child in children:
        cid = child.node_id
        c_sol = child_solutions.get(cid)
        sb = child_sub_boxes.get(cid, ())
        if not c_sol or not sb or cid not in extraction.raw_child_offsets:
            continue
        for u in rooms:
            if u in c_sol.local_coordinates:
                continue
            u_coord = parent_coords.get(u)
            if u_coord is None:
                continue
            ux, uy, uz = u_coord
            u_lo, u_hi = room_extents.get(u, (0, 0))
            u_x0, u_x1 = ux - u_lo, ux + u_hi
            u_y0, u_y1 = uy - u_lo, uy + u_hi
            for k in range(len(sb)):
                min_x, max_x, min_y, max_y, min_z, max_z = _extract_child_sub_box_bounds(
                    (cid, k), extraction, inventory
                )
                if (
                    max(u_x0, min_x) <= min(u_x1, max_x)
                    and max(u_y0, min_y) <= min(u_y1, max_y)
                    and min_z <= uz <= max_z
                ):
                    ov_x = min(u_x1, max_x) - max(u_x0, min_x) + 1
                    ov_y = min(u_y1, max_y) - max(u_y0, min_y) + 1
                    vol = ov_x * ov_y
                    violations.append(
                        ClearanceViolation(
                            category="room_child",
                            item_a=u,
                            item_b=(cid, k),
                            description=(
                                f"Room {u} at {u_coord} overlaps child '{cid}' sub-box {k} "
                                f"bounds ({min_x}..{max_x}, {min_y}..{max_y}, {min_z}..{max_z})."
                            ),
                            overlap_volume=vol,
                        )
                    )

    # Category 3: Child-Child Collisions
    for i in range(len(children)):
        for j in range(i + 1, len(children)):
            c1 = children[i]
            c2 = children[j]
            if c1.node_id == c2.node_id:
                continue
            sol1 = child_solutions.get(c1.node_id)
            sol2 = child_solutions.get(c2.node_id)
            sb1 = child_sub_boxes.get(c1.node_id, ())
            sb2 = child_sub_boxes.get(c2.node_id, ())
            if not sol1 or not sol2 or not sb1 or not sb2:
                continue
            if (
                c1.node_id not in extraction.raw_child_offsets
                or c2.node_id not in extraction.raw_child_offsets
            ):
                continue
            for k1 in range(len(sb1)):
                box1 = _extract_child_sub_box_bounds(
                    (c1.node_id, k1), extraction, inventory
                )
                for k2 in range(len(sb2)):
                    box2 = _extract_child_sub_box_bounds(
                        (c2.node_id, k2), extraction, inventory
                    )
                    if (
                        max(box1[0], box2[0]) <= min(box1[1], box2[1])
                        and max(box1[2], box2[2]) <= min(box1[3], box2[3])
                        and max(box1[4], box2[4]) <= min(box1[5], box2[5])
                    ):
                        ov_x = min(box1[1], box2[1]) - max(box1[0], box2[0]) + 1
                        ov_y = min(box1[3], box2[3]) - max(box1[2], box2[2]) + 1
                        ov_z = min(box1[5], box2[5]) - max(box1[4], box2[4]) + 1
                        vol = ov_x * ov_y * ov_z
                        violations.append(
                            ClearanceViolation(
                                category="child_child",
                                item_a=(c1.node_id, k1),
                                item_b=(c2.node_id, k2),
                                description=(
                                    f"Child '{c1.node_id}' sub-box {k1} overlaps "
                                    f"child '{c2.node_id}' sub-box {k2}."
                                ),
                                overlap_volume=vol,
                            )
                        )

    # Category 4: Corridor-Room Collisions
    parent_rooms = rooms
    for i, ae in enumerate(active_edges):
        if not is_supported_corridor_edge(ae):
            continue
        is_diag = is_planar_diagonal_edge(ae)
        try:
            p1 = _extract_entity_coord(ae.src, extraction, inventory)
            p2 = _extract_entity_coord(ae.dst, extraction, inventory)
        except KeyError:
            continue
        dx, dy, dz = ae.direction
        c_min_x, c_max_x, c_min_y, c_max_y, c_min_z, c_max_z = _corridor_interior_aabb(ae, p1, p2)
        if c_min_x > c_max_x or c_min_y > c_max_y or c_min_z > c_max_z:
            continue
        if is_diag:
            is_aligned = p1[2] == p2[2]
        else:
            is_aligned = (
                (dx != 0 and p1[1] == p2[1] and p1[2] == p2[2])
                or (dy != 0 and p1[0] == p2[0] and p1[2] == p2[2])
                or (dz != 0 and p1[0] == p2[0] and p1[1] == p2[1])
            )
        use_aabb = is_aligned or bool(getattr(ae, "is_compacted", False))
        seg = None if use_aabb else Segment3D(Coord3D(*p1), Coord3D(*p2))

        for w in parent_rooms:
            if w in ae.associated_rooms:
                continue
            if any(
                w in child_solutions[cid].local_coordinates
                or w in getattr(child_solutions[cid], "port_coordinates", {})
                for cid in ae.associated_children
                if cid in child_solutions
            ):
                continue
            w_coord = parent_coords.get(w)
            if w_coord is None:
                continue
            wx, wy, wz = w_coord
            w_lo, w_hi = room_extents.get(w, (0, 0))
            if use_aabb:
                if is_diag:
                    hit = (
                        c_min_z <= wz <= c_max_z
                        and _diag_segment_intersects_xy_box(
                            ae,
                            p1,
                            c_min_x,
                            c_max_x,
                            c_min_y,
                            c_max_y,
                            wx - w_lo,
                            wx + w_hi,
                            wy - w_lo,
                            wy + w_hi,
                        )[0]
                    )
                else:
                    hit = (
                        c_min_z <= wz <= c_max_z
                        and max(c_min_x, wx - w_lo) <= min(c_max_x, wx + w_hi)
                        and max(c_min_y, wy - w_lo) <= min(c_max_y, wy + w_hi)
                    )
                if hit:
                    violations.append(
                        ClearanceViolation(
                            category="corridor_room",
                            item_a=i,
                            item_b=w,
                            description=(
                                f"Corridor '{ae.edge_id}' interior overlaps parent room {w} at {w_coord}."
                            ),
                        )
                    )
            elif seg is not None:
                if dz != 0 and not (c_min_z <= wz <= c_max_z):
                    continue
                if dx != 0 and dy != 0:
                    rx_min, rx_max = max(wx - w_lo, c_min_x), min(wx + w_hi, c_max_x)
                    ry_min, ry_max = max(wy - w_lo, c_min_y), min(wy + w_hi, c_max_y)
                elif dx != 0:
                    rx_min, rx_max = max(wx - w_lo, c_min_x), min(wx + w_hi, c_max_x)
                    ry_min, ry_max = wy - w_lo, wy + w_hi
                elif dy != 0:
                    rx_min, rx_max = wx - w_lo, wx + w_hi
                    ry_min, ry_max = max(wy - w_lo, c_min_y), min(wy + w_hi, c_max_y)
                else:
                    rx_min, rx_max = wx - w_lo, wx + w_hi
                    ry_min, ry_max = wy - w_lo, wy + w_hi
                if any(
                    segment_room_penetration(seg, Coord3D(rx, ry, wz))
                    for rx in range(rx_min, rx_max + 1)
                    for ry in range(ry_min, ry_max + 1)
                ):
                    violations.append(
                        ClearanceViolation(
                            category="corridor_room",
                            item_a=i,
                            item_b=w,
                            description=(
                                f"Corridor '{ae.edge_id}' interior overlaps parent room {w} at {w_coord}."
                            ),
                        )
                    )

    # Category 5: Corridor-Child Collisions
    for i, ae in enumerate(active_edges):
        if ae.edge_id.startswith("sp_"):
            continue
        if not is_supported_corridor_edge(ae):
            continue
        is_diag = is_planar_diagonal_edge(ae)
        try:
            p1 = _extract_entity_coord(ae.src, extraction, inventory)
            p2 = _extract_entity_coord(ae.dst, extraction, inventory)
        except KeyError:
            continue
        c_min_x, c_max_x, c_min_y, c_max_y, c_min_z, c_max_z = _corridor_interior_aabb(ae, p1, p2)

        if c_min_x > c_max_x or c_min_y > c_max_y or c_min_z > c_max_z:
            continue

        for s_child in children:
            s_id = s_child.node_id
            s_sol = child_solutions.get(s_id)
            sb = child_sub_boxes.get(s_id, ())
            if not s_sol or not sb or s_id not in extraction.raw_child_offsets:
                continue

            for k in range(len(sb)):
                box = _extract_child_sub_box_bounds(
                    (s_id, k), extraction, inventory
                )
                if max(c_min_z, box[4]) > min(c_max_z, box[5]):
                    continue
                ov_z = min(c_max_z, box[5]) - max(c_min_z, box[4]) + 1
                if is_diag:
                    hit, ov_cells = _diag_segment_intersects_xy_box(
                        ae, p1, c_min_x, c_max_x, c_min_y, c_max_y, box[0], box[1], box[2], box[3]
                    )
                    vol = ov_cells * ov_z
                elif (
                    max(c_min_x, box[0]) <= min(c_max_x, box[1])
                    and max(c_min_y, box[2]) <= min(c_max_y, box[3])
                ):
                    hit = True
                    ov_x = min(c_max_x, box[1]) - max(c_min_x, box[0]) + 1
                    ov_y = min(c_max_y, box[3]) - max(c_min_y, box[2]) + 1
                    vol = ov_x * ov_y * ov_z
                else:
                    hit = False
                    vol = 0
                if hit:
                    violations.append(
                        ClearanceViolation(
                            category="corridor_child",
                            item_a=i,
                            item_b=(s_id, k),
                            description=(
                                f"Corridor '{ae.edge_id}' interior intersects sibling child '{s_id}' sub-box {k}."
                            ),
                            overlap_volume=vol,
                        )
                    )

    # Category 6: Corridor-Corridor Collisions
    for i1 in range(len(active_edges)):
        ae1 = active_edges[i1]
        if ae1.edge_id.startswith("sp_"):
            continue
        if not is_supported_corridor_edge(ae1):
            continue
        is_diag1 = is_planar_diagonal_edge(ae1)
        act1 = (
            "x" if ae1.direction[0] != 0 else ("y" if ae1.direction[1] != 0 else "z")
        )
        try:
            p1_a = _extract_entity_coord(ae1.src, extraction, inventory)
            p1_b = _extract_entity_coord(ae1.dst, extraction, inventory)
        except KeyError:
            continue
        seg1 = Segment3D(Coord3D(*p1_a), Coord3D(*p1_b))
        t1 = getattr(ae1, "transverse_extent", (0, 0))
        corr_box1 = _corridor_full_aabb(ae1, p1_a, p1_b) if seg1.is_axis_aligned() else None

        for i2 in range(i1 + 1, len(active_edges)):
            ae2 = active_edges[i2]
            if ae2.edge_id.startswith("sp_"):
                continue
            if not is_supported_corridor_edge(ae2):
                continue
            is_diag2 = is_planar_diagonal_edge(ae2)
            act2 = (
                "x"
                if ae2.direction[0] != 0
                else ("y" if ae2.direction[1] != 0 else "z")
            )
            if not is_diag1 and not is_diag2 and act1 == act2:
                continue
            incident = bool(
                ae1.associated_rooms & ae2.associated_rooms
            ) or bool({ae1.src, ae1.dst} & {ae2.src, ae2.dst})
            if incident:
                continue
            try:
                p2_a = _extract_entity_coord(ae2.src, extraction, inventory)
                p2_b = _extract_entity_coord(ae2.dst, extraction, inventory)
            except KeyError:
                continue
            seg2 = Segment3D(Coord3D(*p2_a), Coord3D(*p2_b))
            crosses = segments_intersect_3d(seg1, seg2)
            if not crosses and (
                t1 != (0, 0) or getattr(ae2, "transverse_extent", (0, 0)) != (0, 0)
            ):
                if not is_diag1 and not is_diag2 and corr_box1 is not None and seg2.is_axis_aligned():
                    corr_box2 = _corridor_full_aabb(ae2, p2_a, p2_b)
                    crosses = (
                        max(corr_box1[0], corr_box2[0]) <= min(corr_box1[1], corr_box2[1])
                        and max(corr_box1[2], corr_box2[2]) <= min(corr_box1[3], corr_box2[3])
                        and max(corr_box1[4], corr_box2[4]) <= min(corr_box1[5], corr_box2[5])
                    )
                elif (
                    is_diag1
                    and not is_diag2
                    and seg2.is_axis_aligned()
                    and p1_a[2] == p1_b[2] == p2_a[2]
                ):
                    cb1 = _corridor_full_aabb(ae1, p1_a, p1_b)
                    cb2 = _corridor_full_aabb(ae2, p2_a, p2_b)
                    crosses, _ = _diag_segment_intersects_xy_box(
                        ae1, p1_a, cb1[0], cb1[1], cb1[2], cb1[3], cb2[0], cb2[1], cb2[2], cb2[3]
                    )
                elif (
                    is_diag2
                    and not is_diag1
                    and seg1.is_axis_aligned()
                    and p2_a[2] == p2_b[2] == p1_a[2]
                ):
                    cb1 = _corridor_full_aabb(ae1, p1_a, p1_b)
                    cb2 = _corridor_full_aabb(ae2, p2_a, p2_b)
                    crosses, _ = _diag_segment_intersects_xy_box(
                        ae2, p2_a, cb2[0], cb2[1], cb2[2], cb2[3], cb1[0], cb1[1], cb1[2], cb1[3]
                    )
            if crosses:
                violations.append(
                    ClearanceViolation(
                        category="corridor_crossing",
                        item_a=i1,
                        item_b=i2,
                        description=(
                            f"Corridors '{ae1.edge_id}' and '{ae2.edge_id}' cross in 3D."
                        ),
                    )
                )

    # Layer 2: Ground-surface 2D XY overlaps across distinct Z levels
    surface_rooms: frozenset[int] = getattr(inventory, "surface_rooms", frozenset())
    child_surface_boxes: Mapping[str, tuple[BoundingBox3D, ...]] = getattr(
        inventory, "child_surface_boxes", {}
    )
    if surface_rooms or child_surface_boxes:
        def _extract_child_surface_bounds(
            cid: str,
            k: int,
        ) -> tuple[int, int, int, int]:
            cx, cy, _cz = extraction.raw_child_offsets[cid]
            raw_sb = child_surface_boxes[cid][k]
            sb = (
                raw_sb
                if isinstance(raw_sb, BoundingBox3D)
                else BoundingBox3D.from_coordinates([raw_sb[0], raw_sb[1]])
            )
            return (
                cx + sb.min_x,
                cx + sb.max_x,
                cy + sb.min_y,
                cy + sb.max_y,
            )

        # Surface Category 1: surface_room (different Z only; same Z handled by parent_room)
        if surface_rooms:
            surf_parent_rooms = [u for u in rooms if u in surface_rooms]
            for i in range(len(surf_parent_rooms)):
                u = surf_parent_rooms[i]
                coord_u = parent_coords.get(u)
                if coord_u is None:
                    continue
                u_lo, u_hi = room_extents.get(u, (0, 0))
                u_x0, u_x1 = coord_u[0] - u_lo, coord_u[0] + u_hi
                u_y0, u_y1 = coord_u[1] - u_lo, coord_u[1] + u_hi
                for j in range(i + 1, len(surf_parent_rooms)):
                    v = surf_parent_rooms[j]
                    coord_v = parent_coords.get(v)
                    if coord_v is None or coord_u[2] == coord_v[2]:
                        continue
                    v_lo, v_hi = room_extents.get(v, (0, 0))
                    v_x0, v_x1 = coord_v[0] - v_lo, coord_v[0] + v_hi
                    v_y0, v_y1 = coord_v[1] - v_lo, coord_v[1] + v_hi
                    if max(u_x0, v_x0) <= min(u_x1, v_x1) and max(u_y0, v_y0) <= min(u_y1, v_y1):
                        ov_x = min(u_x1, v_x1) - max(u_x0, v_x0) + 1
                        ov_y = min(u_y1, v_y1) - max(u_y0, v_y0) + 1
                        violations.append(
                            ClearanceViolation(
                                category="surface_room",
                                item_a=u,
                                item_b=v,
                                description=(
                                    f"Surface room {u} at {coord_u} and surface room {v} at {coord_v} overlap in XY."
                                ),
                                overlap_volume=ov_x * ov_y,
                            )
                        )

        # Surface Category 2: surface_room_child
        if surface_rooms and child_surface_boxes:
            for child in children:
                cid = child.node_id
                c_sol = child_solutions.get(cid)
                ssb = child_surface_boxes.get(cid, ())
                if not c_sol or not ssb or cid not in extraction.raw_child_offsets:
                    continue
                for u in rooms:
                    if u not in surface_rooms or u in c_sol.local_coordinates:
                        continue
                    u_coord = parent_coords.get(u)
                    if u_coord is None:
                        continue
                    ux, uy, _uz = u_coord
                    u_lo, u_hi = room_extents.get(u, (0, 0))
                    u_x0, u_x1 = ux - u_lo, ux + u_hi
                    u_y0, u_y1 = uy - u_lo, uy + u_hi
                    for k in range(len(ssb)):
                        min_x, max_x, min_y, max_y = _extract_child_surface_bounds(cid, k)
                        if max(u_x0, min_x) <= min(u_x1, max_x) and max(u_y0, min_y) <= min(u_y1, max_y):
                            ov_x = min(u_x1, max_x) - max(u_x0, min_x) + 1
                            ov_y = min(u_y1, max_y) - max(u_y0, min_y) + 1
                            violations.append(
                                ClearanceViolation(
                                    category="surface_room_child",
                                    item_a=u,
                                    item_b=(cid, k),
                                    description=(
                                        f"Surface room {u} at {u_coord} overlaps child '{cid}' "
                                        f"surface sub-box {k} XY bounds ({min_x}..{max_x}, {min_y}..{max_y})."
                                    ),
                                    overlap_volume=ov_x * ov_y,
                                )
                            )

        # Surface Category 3: surface_child_child
        if child_surface_boxes:
            for i in range(len(children)):
                for j in range(i + 1, len(children)):
                    c1 = children[i]
                    c2 = children[j]
                    if c1.node_id == c2.node_id:
                        continue
                    sol1 = child_solutions.get(c1.node_id)
                    sol2 = child_solutions.get(c2.node_id)
                    ssb1 = child_surface_boxes.get(c1.node_id, ())
                    ssb2 = child_surface_boxes.get(c2.node_id, ())
                    if not sol1 or not sol2 or not ssb1 or not ssb2:
                        continue
                    if (
                        c1.node_id not in extraction.raw_child_offsets
                        or c2.node_id not in extraction.raw_child_offsets
                    ):
                        continue
                    for k1 in range(len(ssb1)):
                        b1 = _extract_child_surface_bounds(c1.node_id, k1)
                        for k2 in range(len(ssb2)):
                            b2 = _extract_child_surface_bounds(c2.node_id, k2)
                            if max(b1[0], b2[0]) <= min(b1[1], b2[1]) and max(b1[2], b2[2]) <= min(b1[3], b2[3]):
                                ov_x = min(b1[1], b2[1]) - max(b1[0], b2[0]) + 1
                                ov_y = min(b1[3], b2[3]) - max(b1[2], b2[2]) + 1
                                violations.append(
                                    ClearanceViolation(
                                        category="surface_child_child",
                                        item_a=(c1.node_id, k1),
                                        item_b=(c2.node_id, k2),
                                        description=(
                                            f"Child '{c1.node_id}' surface sub-box {k1} overlaps "
                                            f"child '{c2.node_id}' surface sub-box {k2} in XY."
                                        ),
                                        overlap_volume=ov_x * ov_y,
                                    )
                                )

        # Surface Categories 4 & 5: compacted and unit planar surface corridors
        for i, ae in enumerate(active_edges):
            if not getattr(ae, "is_surface_corridor", False):
                continue
            if ae.direction[2] != 0 or not is_supported_corridor_edge(ae):
                continue
            is_diag = is_planar_diagonal_edge(ae)
            try:
                p1 = _extract_entity_coord(ae.src, extraction, inventory)
                p2 = _extract_entity_coord(ae.dst, extraction, inventory)
            except KeyError:
                continue
            c_min_x, c_max_x, c_min_y, c_max_y, _c_min_z, _c_max_z = _corridor_interior_aabb(ae, p1, p2)
            if c_min_x > c_max_x or c_min_y > c_max_y:
                continue

            if surface_rooms:
                for w in rooms:
                    if w not in surface_rooms or w in ae.associated_rooms:
                        continue
                    if any(
                        w in child_solutions[cid].local_coordinates
                        or w in getattr(child_solutions[cid], "port_coordinates", {})
                        for cid in ae.associated_children
                        if cid in child_solutions
                    ):
                        continue
                    w_coord = parent_coords.get(w)
                    if w_coord is None or w_coord[2] == p1[2]:
                        continue
                    wx, wy, _wz = w_coord
                    w_lo, w_hi = room_extents.get(w, (0, 0))
                    if is_diag:
                        hit, ov_vol = _diag_segment_intersects_xy_box(
                            ae,
                            p1,
                            c_min_x,
                            c_max_x,
                            c_min_y,
                            c_max_y,
                            wx - w_lo,
                            wx + w_hi,
                            wy - w_lo,
                            wy + w_hi,
                        )
                    elif (
                        max(c_min_x, wx - w_lo) <= min(c_max_x, wx + w_hi)
                        and max(c_min_y, wy - w_lo) <= min(c_max_y, wy + w_hi)
                    ):
                        hit = True
                        ov_x = min(c_max_x, wx + w_hi) - max(c_min_x, wx - w_lo) + 1
                        ov_y = min(c_max_y, wy + w_hi) - max(c_min_y, wy - w_lo) + 1
                        ov_vol = ov_x * ov_y
                    else:
                        hit = False
                        ov_vol = 0
                    if hit:
                        violations.append(
                            ClearanceViolation(
                                category="surface_corridor_room",
                                item_a=i,
                                item_b=w,
                                description=(
                                    f"Surface corridor '{ae.edge_id}' interior overlaps surface room {w} at {w_coord} in XY."
                                ),
                                overlap_volume=ov_vol,
                            )
                        )

            if child_surface_boxes and not ae.edge_id.startswith("sp_"):
                for s_child in children:
                    s_id = s_child.node_id
                    s_sol = child_solutions.get(s_id)
                    ssb = child_surface_boxes.get(s_id, ())
                    if not s_sol or not ssb or s_id not in extraction.raw_child_offsets:
                        continue
                    for k in range(len(ssb)):
                        min_x, max_x, min_y, max_y = _extract_child_surface_bounds(s_id, k)
                        if is_diag:
                            hit, ov_vol = _diag_segment_intersects_xy_box(
                                ae, p1, c_min_x, c_max_x, c_min_y, c_max_y, min_x, max_x, min_y, max_y
                            )
                        elif (
                            max(c_min_x, min_x) <= min(c_max_x, max_x)
                            and max(c_min_y, min_y) <= min(c_max_y, max_y)
                        ):
                            hit = True
                            ov_x = min(c_max_x, max_x) - max(c_min_x, min_x) + 1
                            ov_y = min(c_max_y, max_y) - max(c_min_y, min_y) + 1
                            ov_vol = ov_x * ov_y
                        else:
                            hit = False
                            ov_vol = 0
                        if hit:
                            violations.append(
                                ClearanceViolation(
                                    category="surface_corridor_child",
                                    item_a=i,
                                    item_b=(s_id, k),
                                    description=(
                                        f"Surface corridor '{ae.edge_id}' interior intersects child '{s_id}' "
                                        f"surface sub-box {k} in XY."
                                    ),
                                    overlap_volume=ov_vol,
                                )
                            )

        # Surface Category 6: surface_corridor_crossing (distinct Z, strict interiors)
        surf_corr_segments: list[tuple[int, ActiveEdge, tuple[int, int, int], int, int, int, int, int]] = []
        for i, ae in enumerate(active_edges):
            if not getattr(ae, "is_surface_corridor", False):
                continue
            if ae.edge_id.startswith("sp_"):
                continue
            if ae.direction[2] != 0 or not is_supported_corridor_edge(ae):
                continue
            try:
                p1 = _extract_entity_coord(ae.src, extraction, inventory)
                p2 = _extract_entity_coord(ae.dst, extraction, inventory)
            except KeyError:
                continue
            c_min_x, c_max_x, c_min_y, c_max_y, _c_min_z, _c_max_z = _corridor_interior_aabb(
                ae, p1, p2
            )
            if c_min_x > c_max_x or c_min_y > c_max_y:
                continue
            surf_corr_segments.append((i, ae, p1, c_min_x, c_max_x, c_min_y, c_max_y, p1[2]))

        for idx1 in range(len(surf_corr_segments)):
            i1, ae1, p1_1, x0_1, x1_1, y0_1, y1_1, z1 = surf_corr_segments[idx1]
            for idx2 in range(idx1 + 1, len(surf_corr_segments)):
                i2, ae2, p1_2, x0_2, x1_2, y0_2, y1_2, z2 = surf_corr_segments[idx2]
                if z1 == z2:
                    continue
                incident = bool(ae1.associated_rooms & ae2.associated_rooms) or bool(
                    {ae1.src, ae1.dst} & {ae2.src, ae2.dst}
                )
                if incident:
                    continue
                hit, ov_vol = _corridor_xy_sat_overlap(
                    ae1,
                    p1_1,
                    (x0_1, x1_1, y0_1, y1_1),
                    ae2,
                    p1_2,
                    (x0_2, x1_2, y0_2, y1_2),
                )
                if hit:
                    violations.append(
                        ClearanceViolation(
                            category="surface_corridor_crossing",
                            item_a=i1,
                            item_b=i2,
                            description=(
                                f"Surface corridor '{ae1.edge_id}' (z={z1}) interior overlaps "
                                f"surface corridor '{ae2.edge_id}' (z={z2}) interior in XY."
                            ),
                            overlap_volume=ov_vol,
                        )
                    )

    # Layer 2b: Asymmetric ground-level INSIDE buildings strictly above outdoor surfaces (z_bldg > z_surf)
    ground_inside_rooms: frozenset[int] = getattr(inventory, "ground_inside_rooms", frozenset())
    child_building_boxes: Mapping[str, tuple[BoundingBox3D, ...]] = getattr(
        inventory, "child_building_boxes", {}
    )
    child_surface_3d_boxes: Mapping[str, tuple[BoundingBox3D, ...]] = getattr(
        inventory, "child_surface_3d_boxes", {}
    )
    if (ground_inside_rooms or child_building_boxes) and (surface_rooms or child_surface_3d_boxes):
        def _extract_child_3d_box(
            box_map: Mapping[str, tuple[BoundingBox3D, ...]],
            cid: str,
            k: int,
        ) -> tuple[int, int, int, int, int, int]:
            cx, cy, cz = extraction.raw_child_offsets[cid]
            raw_sb = box_map[cid][k]
            sb = (
                raw_sb
                if isinstance(raw_sb, BoundingBox3D)
                else BoundingBox3D.from_coordinates([raw_sb[0], raw_sb[1]])
            )
            return (
                cx + sb.min_x,
                cx + sb.max_x,
                cy + sb.min_y,
                cy + sb.max_y,
                cz + sb.min_z,
                cz + sb.max_z,
            )

        bldg_parent_rooms = [u for u in rooms if u in ground_inside_rooms]
        surf_parent_rooms = [v for v in rooms if v in surface_rooms]

        # 1. building_room_surface_room
        for u in bldg_parent_rooms:
            cu = parent_coords.get(u)
            if cu is None:
                continue
            u_lo, u_hi = room_extents.get(u, (0, 0))
            ux0, ux1, uy0, uy1 = cu[0] - u_lo, cu[0] + u_hi, cu[1] - u_lo, cu[1] + u_hi
            for v in surf_parent_rooms:
                cv = parent_coords.get(v)
                if cv is None or cu[2] <= cv[2]:
                    continue
                v_lo, v_hi = room_extents.get(v, (0, 0))
                vx0, vx1, vy0, vy1 = cv[0] - v_lo, cv[0] + v_hi, cv[1] - v_lo, cv[1] + v_hi
                if max(ux0, vx0) <= min(ux1, vx1) and max(uy0, vy0) <= min(uy1, vy1):
                    ov_x = min(ux1, vx1) - max(ux0, vx0) + 1
                    ov_y = min(uy1, vy1) - max(uy0, vy0) + 1
                    violations.append(
                        ClearanceViolation(
                            category="building_room_surface_room",
                            item_a=u,
                            item_b=v,
                            description=(
                                f"Ground-level INSIDE room {u} at {cu} overhangs surface room {v} at {cv}."
                            ),
                            overlap_volume=ov_x * ov_y,
                        )
                    )

        # 2. building_room_surface_child
        if bldg_parent_rooms and child_surface_3d_boxes:
            for child in children:
                cid = child.node_id
                c_sol = child_solutions.get(cid)
                sbs = child_surface_3d_boxes.get(cid, ())
                if not c_sol or not sbs or cid not in extraction.raw_child_offsets:
                    continue
                for u in bldg_parent_rooms:
                    if u in c_sol.local_coordinates:
                        continue
                    cu = parent_coords.get(u)
                    if cu is None:
                        continue
                    u_lo, u_hi = room_extents.get(u, (0, 0))
                    ux0, ux1, uy0, uy1 = cu[0] - u_lo, cu[0] + u_hi, cu[1] - u_lo, cu[1] + u_hi
                    for k in range(len(sbs)):
                        sx0, sx1, sy0, sy1, _sz0, sz1 = _extract_child_3d_box(
                            child_surface_3d_boxes, cid, k
                        )
                        if (
                            cu[2] > sz1
                            and max(ux0, sx0) <= min(ux1, sx1)
                            and max(uy0, sy0) <= min(uy1, sy1)
                        ):
                            ov_x = min(ux1, sx1) - max(ux0, sx0) + 1
                            ov_y = min(uy1, sy1) - max(uy0, sy0) + 1
                            violations.append(
                                ClearanceViolation(
                                    category="building_room_surface_child",
                                    item_a=u,
                                    item_b=(cid, k),
                                    description=(
                                        f"Ground-level INSIDE room {u} at {cu} overhangs child '{cid}' "
                                        f"surface sub-box {k} (z <= {sz1})."
                                    ),
                                    overlap_volume=ov_x * ov_y,
                                )
                            )

        # 3. building_child_surface_room
        if child_building_boxes and surf_parent_rooms:
            for child in children:
                cid = child.node_id
                c_sol = child_solutions.get(cid)
                bbs = child_building_boxes.get(cid, ())
                if not c_sol or not bbs or cid not in extraction.raw_child_offsets:
                    continue
                for k in range(len(bbs)):
                    bx0, bx1, by0, by1, bz0, _bz1 = _extract_child_3d_box(
                        child_building_boxes, cid, k
                    )
                    for v in surf_parent_rooms:
                        if v in c_sol.local_coordinates:
                            continue
                        cv = parent_coords.get(v)
                        if cv is None or bz0 <= cv[2]:
                            continue
                        v_lo, v_hi = room_extents.get(v, (0, 0))
                        vx0, vx1, vy0, vy1 = cv[0] - v_lo, cv[0] + v_hi, cv[1] - v_lo, cv[1] + v_hi
                        if max(bx0, vx0) <= min(bx1, vx1) and max(by0, vy0) <= min(by1, vy1):
                            ov_x = min(bx1, vx1) - max(bx0, vx0) + 1
                            ov_y = min(by1, vy1) - max(by0, vy0) + 1
                            violations.append(
                                ClearanceViolation(
                                    category="building_child_surface_room",
                                    item_a=(cid, k),
                                    item_b=v,
                                    description=(
                                        f"Child '{cid}' building sub-box {k} (z >= {bz0}) "
                                        f"overhangs surface room {v} at {cv}."
                                    ),
                                    overlap_volume=ov_x * ov_y,
                                )
                            )

        # 4. building_child_surface_child (ordered asymmetric pairs)
        if child_building_boxes and child_surface_3d_boxes:
            for i in range(len(children)):
                c1 = children[i]
                cid1 = c1.node_id
                bbs1 = child_building_boxes.get(cid1, ())
                if not bbs1 or not child_solutions.get(cid1) or cid1 not in extraction.raw_child_offsets:
                    continue
                for j in range(len(children)):
                    if i == j:
                        continue
                    c2 = children[j]
                    cid2 = c2.node_id
                    if cid1 == cid2:
                        continue
                    sbs2 = child_surface_3d_boxes.get(cid2, ())
                    if not sbs2 or not child_solutions.get(cid2) or cid2 not in extraction.raw_child_offsets:
                        continue
                    for k1 in range(len(bbs1)):
                        bx0, bx1, by0, by1, bz0, _bz1 = _extract_child_3d_box(
                            child_building_boxes, cid1, k1
                        )
                        for k2 in range(len(sbs2)):
                            sx0, sx1, sy0, sy1, _sz0, sz1 = _extract_child_3d_box(
                                child_surface_3d_boxes, cid2, k2
                            )
                            if (
                                bz0 > sz1
                                and max(bx0, sx0) <= min(bx1, sx1)
                                and max(by0, sy0) <= min(by1, sy1)
                            ):
                                ov_x = min(bx1, sx1) - max(bx0, sx0) + 1
                                ov_y = min(by1, sy1) - max(by0, sy0) + 1
                                violations.append(
                                    ClearanceViolation(
                                        category="building_child_surface_child",
                                        item_a=(cid1, k1),
                                        item_b=(cid2, k2),
                                        description=(
                                            f"Child '{cid1}' building sub-box {k1} (z >= {bz0}) overhangs "
                                            f"child '{cid2}' surface sub-box {k2} (z <= {sz1})."
                                        ),
                                        overlap_volume=ov_x * ov_y,
                                    )
                                )

        # 5 & 6. building_room_surface_corridor / building_child_surface_corridor
        for i, ae in enumerate(active_edges):
            if not getattr(ae, "is_surface_corridor", False):
                continue
            if ae.direction[2] != 0 or not is_supported_corridor_edge(ae):
                continue
            is_diag = is_planar_diagonal_edge(ae)
            try:
                p1 = _extract_entity_coord(ae.src, extraction, inventory)
                p2 = _extract_entity_coord(ae.dst, extraction, inventory)
            except KeyError:
                continue
            cx0, cx1, cy0, cy1, _cz0, cz1 = _corridor_interior_aabb(ae, p1, p2)
            if cx0 > cx1 or cy0 > cy1:
                continue

            for u in bldg_parent_rooms:
                if u in ae.associated_rooms:
                    continue
                if any(
                    u in child_solutions[cid].local_coordinates
                    or u in getattr(child_solutions[cid], "port_coordinates", {})
                    for cid in ae.associated_children
                    if cid in child_solutions
                ):
                    continue
                cu = parent_coords.get(u)
                if cu is None or cu[2] <= cz1:
                    continue
                u_lo, u_hi = room_extents.get(u, (0, 0))
                if is_diag:
                    hit, ov_vol = _diag_segment_intersects_xy_box(
                        ae,
                        p1,
                        cx0,
                        cx1,
                        cy0,
                        cy1,
                        cu[0] - u_lo,
                        cu[0] + u_hi,
                        cu[1] - u_lo,
                        cu[1] + u_hi,
                    )
                elif (
                    max(cx0, cu[0] - u_lo) <= min(cx1, cu[0] + u_hi)
                    and max(cy0, cu[1] - u_lo) <= min(cy1, cu[1] + u_hi)
                ):
                    hit = True
                    ov_x = min(cx1, cu[0] + u_hi) - max(cx0, cu[0] - u_lo) + 1
                    ov_y = min(cy1, cu[1] + u_hi) - max(cy0, cu[1] - u_lo) + 1
                    ov_vol = ov_x * ov_y
                else:
                    hit = False
                    ov_vol = 0
                if hit:
                    violations.append(
                        ClearanceViolation(
                            category="building_room_surface_corridor",
                            item_a=u,
                            item_b=i,
                            description=(
                                f"Ground-level INSIDE room {u} at {cu} overhangs surface corridor "
                                f"'{ae.edge_id}' (z <= {cz1})."
                            ),
                            overlap_volume=ov_vol,
                        )
                    )

            if child_building_boxes and not ae.edge_id.startswith("sp_"):
                for b_child in children:
                    b_id = b_child.node_id
                    bbs = child_building_boxes.get(b_id, ())
                    if not bbs or not child_solutions.get(b_id) or b_id not in extraction.raw_child_offsets:
                        continue
                    for k in range(len(bbs)):
                        bx0, bx1, by0, by1, bz0, _bz1 = _extract_child_3d_box(
                            child_building_boxes, b_id, k
                        )
                        if bz0 <= cz1:
                            continue
                        if is_diag:
                            hit, ov_vol = _diag_segment_intersects_xy_box(
                                ae, p1, cx0, cx1, cy0, cy1, bx0, bx1, by0, by1
                            )
                        elif max(bx0, cx0) <= min(bx1, cx1) and max(by0, cy0) <= min(by1, cy1):
                            hit = True
                            ov_x = min(bx1, cx1) - max(bx0, cx0) + 1
                            ov_y = min(by1, cy1) - max(by0, cy0) + 1
                            ov_vol = ov_x * ov_y
                        else:
                            hit = False
                            ov_vol = 0
                        if hit:
                            violations.append(
                                ClearanceViolation(
                                    category="building_child_surface_corridor",
                                    item_a=(b_id, k),
                                    item_b=i,
                                    description=(
                                        f"Child '{b_id}' building sub-box {k} (z >= {bz0}) overhangs "
                                        f"surface corridor '{ae.edge_id}' (z <= {cz1})."
                                    ),
                                    overlap_volume=ov_vol,
                                )
                            )

    return violations


__all__ = [
    "BUILDING_OVERHANG_CATEGORIES",
    "ChildSubClearanceBox",
    "ClearanceConstraintBuilder",
    "ClearanceEntity",
    "ClearanceViolation",
    "CorridorClearanceBox",
    "RoomClearanceBox",
    "SURFACE_VIOLATION_CATEGORIES",
    "VIOLATION_TIER_PRIORITY",
    "_extract_child_sub_box_bounds",
    "_extract_entity_coord",
    "detect_cluster_collisions",
]
