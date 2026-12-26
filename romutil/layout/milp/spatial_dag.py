"""Cluster-level seeding and clearance cut filtering on top of the positional constraint DAG."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from romutil.layout.geometry import BoundingBox3D
from romutil.layout.positional_dag import (
    AXIS_NAMES,
    AXIS_X,
    AXIS_Y,
    AXIS_Z,
    NodeRef,
    PositionalConstraintDAG,
)
from romutil.layout.milp.inventory import (
    ActiveEdge,
    EndpointRef,
    corridor_endpoint_margins,
    is_planar_diagonal_edge,
    resolve_endpoint_node_offset_from_solutions,
)

if TYPE_CHECKING:
    from romutil.layout.milp.formulation import ClusterFormulation
    from romutil.layout.milp.inventory import ClusterInventory

logger = logging.getLogger(__name__)


DIR_RIGHT: str = "r"
DIR_LEFT: str = "l"
DIR_AHEAD: str = "a"
DIR_BEHIND: str = "b"
DIR_UP: str = "u"
DIR_DOWN: str = "d"

PLANAR_DIRECTIONS: tuple[str, ...] = (
    DIR_RIGHT,
    DIR_LEFT,
    DIR_AHEAD,
    DIR_BEHIND,
)

PLANAR_AND_DOWN_DIRECTIONS: tuple[str, ...] = (
    DIR_RIGHT,
    DIR_LEFT,
    DIR_AHEAD,
    DIR_BEHIND,
    DIR_DOWN,
)

ALL_DIRECTIONS: tuple[str, ...] = (
    DIR_RIGHT,
    DIR_LEFT,
    DIR_AHEAD,
    DIR_BEHIND,
    DIR_UP,
    DIR_DOWN,
)

# Maps direction code to (axis_index, sense_a_gt_b)
# sense_a_gt_b is True if item A is strictly greater than item B along axis (A in +axis of B)
DIRECTION_AXIS_MAP: Mapping[str, tuple[int, bool]] = {
    DIR_RIGHT: (AXIS_X, True),
    DIR_LEFT: (AXIS_X, False),
    DIR_AHEAD: (AXIS_Y, True),
    DIR_BEHIND: (AXIS_Y, False),
    DIR_UP: (AXIS_Z, True),
    DIR_DOWN: (AXIS_Z, False),
}



@dataclass(frozen=True)
class SpatialBoundExpr:
    """1D affine coordinate bound expression [min_node + min_const, max_node + max_const]."""

    min_node: NodeRef
    min_const: int
    max_node: NodeRef
    max_const: int


EntitySpatialBounds = tuple[SpatialBoundExpr, SpatialBoundExpr, SpatialBoundExpr]


def resolve_endpoint_node_offset(
    ref: EndpointRef,
    inventory: ClusterInventory | None,
) -> tuple[NodeRef, tuple[int, int, int]]:
    """Map an endpoint reference to its base decision variable node and 3D integer coordinate offset.

    For parent room or boundary port integers, the base variable node is the integer itself
    with zero offset (0, 0, 0).
    For child port references (cid, room_id), the base variable node is the child cluster origin
    identifier (str) with offset equal to the child-local port coordinate.
    """
    child_solutions = getattr(inventory, "child_solutions", None) if inventory is not None else None
    return resolve_endpoint_node_offset_from_solutions(ref, child_solutions)


def _get_child_box_bounds(
    cid: str,
    k_box: int,
    inventory: ClusterInventory | None,
    attr_name: str,
) -> EntitySpatialBounds | None:
    """Retrieve affine bounding expressions for a child box map entry (cid, k_box)."""
    if inventory is None:
        return None
    box_map = getattr(inventory, attr_name, {})
    if cid not in box_map or k_box < 0 or k_box >= len(box_map[cid]):
        return None
    raw_sb = box_map[cid][k_box]
    sb = (
        raw_sb
        if isinstance(raw_sb, BoundingBox3D)
        else BoundingBox3D.from_coordinates([raw_sb[0], raw_sb[1]])
    )
    return (
        SpatialBoundExpr(min_node=cid, min_const=int(sb.min_x), max_node=cid, max_const=int(sb.max_x)),
        SpatialBoundExpr(min_node=cid, min_const=int(sb.min_y), max_node=cid, max_const=int(sb.max_y)),
        SpatialBoundExpr(min_node=cid, min_const=int(sb.min_z), max_node=cid, max_const=int(sb.max_z)),
    )


def _extract_child_box_bounds(
    item: Any,
    inventory: ClusterInventory | None,
    attr_name: str,
) -> EntitySpatialBounds | None:
    """Unwrap a child box reference and return its affine spatial bounds."""
    if hasattr(item, "child_id") and hasattr(item, "box_index"):
        return _get_child_box_bounds(item.child_id, item.box_index, inventory, attr_name)
    if not (
        isinstance(item, (tuple, list))
        and len(item) == 2
        and isinstance(item[0], str)
        and isinstance(item[1], int)
    ):
        return None
    return _get_child_box_bounds(item[0], item[1], inventory, attr_name)


def _room_spatial_bounds(
    vnum: int,
    inventory: ClusterInventory | None,
) -> EntitySpatialBounds:
    """Construct 3D affine bounding box expressions for a room using its terrain half-extents."""
    extents = getattr(inventory, "room_extents", None) if inventory is not None else None
    lo, hi = extents.get(vnum, (0, 0)) if isinstance(extents, Mapping) else (0, 0)
    return (
        SpatialBoundExpr(min_node=vnum, min_const=-lo, max_node=vnum, max_const=hi),
        SpatialBoundExpr(min_node=vnum, min_const=-lo, max_node=vnum, max_const=hi),
        SpatialBoundExpr(min_node=vnum, min_const=0, max_node=vnum, max_const=0),
    )


def _get_corridor_bounds(
    ae: ActiveEdge,
    inventory: ClusterInventory | None,
    full: bool = False,
) -> EntitySpatialBounds:
    """Compute 1D affine coordinate bound expressions for corridor segments.

    Args:
        ae: ActiveEdge representing the corridor connection.
        inventory: ClusterInventory containing child solutions and endpoint references.
        full: If True, include endpoints (full box); if False, exclude endpoint footprints (interior box).
    """
    src_node, src_off = resolve_endpoint_node_offset(ae.src, inventory)
    dst_node, dst_off = resolve_endpoint_node_offset(ae.dst, inventory)
    dx, dy, dz = ae.direction
    src_m, dst_m = corridor_endpoint_margins(ae)
    t_lo, t_hi = getattr(ae, "transverse_extent", (0, 0))

    # X axis
    if dx > 0:
        min_nx, min_cx = src_node, src_off[0] + (0 if full else src_m + 1)
        max_nx, max_cx = dst_node, dst_off[0] - (0 if full else dst_m + 1)
    elif dx < 0:
        min_nx, min_cx = dst_node, dst_off[0] + (0 if full else dst_m + 1)
        max_nx, max_cx = src_node, src_off[0] - (0 if full else src_m + 1)
    else:
        min_nx, min_cx = src_node, src_off[0] - t_lo
        max_nx, max_cx = src_node, src_off[0] + t_hi
    bounds_x = SpatialBoundExpr(min_nx, min_cx, max_nx, max_cx)

    # Y axis
    if dy > 0:
        min_ny, min_cy = src_node, src_off[1] + (0 if full else src_m + 1)
        max_ny, max_cy = dst_node, dst_off[1] - (0 if full else dst_m + 1)
    elif dy < 0:
        min_ny, min_cy = dst_node, dst_off[1] + (0 if full else dst_m + 1)
        max_ny, max_cy = src_node, src_off[1] - (0 if full else src_m + 1)
    else:
        min_ny, min_cy = src_node, src_off[1] - t_lo
        max_ny, max_cy = src_node, src_off[1] + t_hi
    bounds_y = SpatialBoundExpr(min_ny, min_cy, max_ny, max_cy)

    # Z axis
    z_margin = 0 if full else 1
    if dz > 0:
        min_nz, min_cz = src_node, src_off[2] + z_margin
        max_nz, max_cz = dst_node, dst_off[2] - z_margin
    elif dz < 0:
        min_nz, min_cz = dst_node, dst_off[2] + z_margin
        max_nz, max_cz = src_node, src_off[2] - z_margin
    else:
        min_nz, min_cz = src_node, src_off[2]
        max_nz, max_cz = src_node, src_off[2]
    bounds_z = SpatialBoundExpr(min_nz, min_cz, max_nz, max_cz)

    return bounds_x, bounds_y, bounds_z


def get_entity_spatial_bounds(
    item: Any,
    category: str,
    inventory: ClusterInventory | None,
    *,
    is_item_a: bool = True,
) -> EntitySpatialBounds | None:
    """Retrieve 3D affine bounding box expressions for an item in a collision violation category.

    Args:
        item: Layout entity reference (room ID, sub-box key, corridor edge index).
        category: Clearance violation category name.
        inventory: ClusterInventory for resolving child sub-boxes, active edges, and solutions.
        is_item_a: True if item corresponds to item_a in the violation pair; False for item_b.

    Returns:
        3-tuple of SpatialBoundExpr for X, Y, Z axes, or None if the item cannot be resolved.
    """
    if category in ("parent_room", "surface_room", "building_room_surface_room"):
        vnum = item.vnum if hasattr(item, "vnum") else item
        if not isinstance(vnum, int):
            return None
        return _room_spatial_bounds(vnum, inventory)

    if category in ("child_child", "surface_child_child"):
        attr_name = "child_surface_boxes" if category == "surface_child_child" else "child_sub_boxes"
        return _extract_child_box_bounds(item, inventory, attr_name)

    if category == "building_child_surface_child":
        attr_name = "child_building_boxes" if is_item_a else "child_surface_3d_boxes"
        return _extract_child_box_bounds(item, inventory, attr_name)

    if category in ("room_child", "surface_room_child", "building_room_surface_child"):
        if is_item_a:
            vnum = item.vnum if hasattr(item, "vnum") else item
            if not isinstance(vnum, int):
                return None
            return _room_spatial_bounds(vnum, inventory)
        if category == "surface_room_child":
            attr_name = "child_surface_boxes"
        elif category == "building_room_surface_child":
            attr_name = "child_surface_3d_boxes"
        else:
            attr_name = "child_sub_boxes"
        return _extract_child_box_bounds(item, inventory, attr_name)

    if category == "building_child_surface_room":
        if is_item_a:
            return _extract_child_box_bounds(item, inventory, "child_building_boxes")
        vnum = item.vnum if hasattr(item, "vnum") else item
        if not isinstance(vnum, int):
            return None
        return _room_spatial_bounds(vnum, inventory)

    if category in ("building_child_surface_corridor", "building_room_surface_corridor"):
        if is_item_a:
            if category == "building_child_surface_corridor":
                return _extract_child_box_bounds(item, inventory, "child_building_boxes")
            vnum = item.vnum if hasattr(item, "vnum") else item
            if not isinstance(vnum, int):
                return None
            return _room_spatial_bounds(vnum, inventory)
        if inventory is None:
            return None
        active_edges = getattr(inventory, "active_edges", ())
        if hasattr(item, "edge_index"):
            idx = item.edge_index
        elif isinstance(item, int):
            idx = item
        else:
            return None
        if idx < 0 or idx >= len(active_edges):
            return None
        return _get_corridor_bounds(active_edges[idx], inventory, full=False)

    if category in (
        "corridor_room",
        "corridor_child",
        "surface_corridor_room",
        "surface_corridor_child",
    ):
        if is_item_a:
            if inventory is None:
                return None
            if hasattr(item, "edge_index"):
                idx = item.edge_index
                active_edges = getattr(inventory, "active_edges", ())
                if idx < 0 or idx >= len(active_edges):
                    return None
                return _get_corridor_bounds(active_edges[idx], inventory, full=False)
            elif isinstance(item, int):
                active_edges = getattr(inventory, "active_edges", ())
                if item < 0 or item >= len(active_edges):
                    return None
                return _get_corridor_bounds(active_edges[item], inventory, full=False)
            return None
        else:
            if category in ("corridor_room", "surface_corridor_room"):
                vnum = item.vnum if hasattr(item, "vnum") else item
                if not isinstance(vnum, int):
                    return None
                return _room_spatial_bounds(vnum, inventory)
            attr_name = (
                "child_surface_boxes"
                if category == "surface_corridor_child"
                else "child_sub_boxes"
            )
            return _extract_child_box_bounds(item, inventory, attr_name)

    if category in ("corridor_crossing", "surface_corridor_crossing"):
        if inventory is None:
            return None
        active_edges = getattr(inventory, "active_edges", ())
        if hasattr(item, "edge_index"):
            idx = item.edge_index
        elif isinstance(item, int):
            idx = item
        else:
            return None
        if idx < 0 or idx >= len(active_edges):
            return None
        return _get_corridor_bounds(
            active_edges[idx], inventory, full=(category == "corridor_crossing")
        )

    return None


def _entity_diag_bound_exprs(
    item: Any,
    category: str,
    inventory: ClusterInventory | None,
    *,
    is_item_a: bool,
) -> tuple[SpatialBoundExpr, SpatialBoundExpr, SpatialBoundExpr, SpatialBoundExpr] | None:
    """Return (ux, uy, vx, vy) affine bound expressions for diagonal SAT pruning."""
    bounds = get_entity_spatial_bounds(item, category, inventory, is_item_a=is_item_a)
    if bounds is None:
        return None
    bx, by, _bz = bounds
    is_corr = (
        is_item_a
        and category in (
            "corridor_room",
            "corridor_child",
            "surface_corridor_room",
            "surface_corridor_child",
            "corridor_crossing",
            "surface_corridor_crossing",
        )
    ) or (
        not is_item_a
        and category in (
            "corridor_crossing",
            "surface_corridor_crossing",
            "building_room_surface_corridor",
            "building_child_surface_corridor",
        )
    )
    if is_corr and inventory is not None:
        idx = item.edge_index if hasattr(item, "edge_index") else item
        active_edges = getattr(inventory, "active_edges", ())
        if (
            isinstance(idx, int)
            and 0 <= idx < len(active_edges)
            and is_planar_diagonal_edge(active_edges[idx])
        ):
            ae = active_edges[idx]
            sn, soff = resolve_endpoint_node_offset(ae.src, inventory)
            pt_x = SpatialBoundExpr(sn, soff[0], sn, soff[0])
            pt_y = SpatialBoundExpr(sn, soff[1], sn, soff[1])
            if ae.direction[0] * ae.direction[1] > 0:
                return (pt_x, pt_y, bx, by)
            return (bx, by, pt_x, pt_y)
    return (bx, by, bx, by)


class ClusterPositionalDAG(PositionalConstraintDAG):
    """Positional constraint DAG seeded from a cluster formulation, with clearance direction filtering."""

    def check_candidate_direction(
        self,
        axis: int,
        sense_a_gt_b: bool,
        bounds_a: SpatialBoundExpr,
        bounds_b: SpatialBoundExpr,
    ) -> tuple[bool, str]:
        """Check whether a candidate separation direction along an axis is topologically valid.

        Args:
            axis: Coordinate axis index (0 for X, 1 for Y, 2 for Z).
            sense_a_gt_b: True if item A is strictly greater than item B (A in +axis of B);
                False if item B is strictly greater than item A (B in +axis of A).
            bounds_a: SpatialBoundExpr for item A along the axis.
            bounds_b: SpatialBoundExpr for item B along the axis.

        Returns:
            Tuple of (is_valid, explanation_message).
        """
        axis_name = AXIS_NAMES[axis]
        if sense_a_gt_b:
            # Enforce min_A - max_B >= 1
            # (min_node_a + min_const_a) - (max_node_b + max_const_b) >= 1
            # min_node_a - max_node_b >= 1 + max_const_b - min_const_a
            # Directed edge: max_node_b -(d)-> min_node_a
            src_node = bounds_b.max_node
            dst_node = bounds_a.min_node
            d = 1 + bounds_b.max_const - bounds_a.min_const
            desc = f"{dst_node} - {src_node} >= {d}"
        else:
            # Enforce min_B - max_A >= 1
            # (min_node_b + min_const_b) - (max_node_a + max_const_a) >= 1
            # min_node_b - max_node_a >= 1 + max_const_a - min_const_b
            # Directed edge: max_node_a -(d)-> min_node_b
            src_node = bounds_a.max_node
            dst_node = bounds_b.min_node
            d = 1 + bounds_a.max_const - bounds_b.min_const
            desc = f"{dst_node} - {src_node} >= {d}"

        if not self.can_add_edge(axis, src_node, dst_node, d):
            w_existing = self.get_lower_bound(axis, dst_node, src_node)
            upper_bound = -w_existing if w_existing is not None else "0"
            return False, (
                f"Contradicted along axis '{axis_name}': requires {desc}, but DAG enforces "
                f"upper bound <= {upper_bound} (cycle weight {w_existing + d if w_existing is not None else d} > 0)."
            )

        return True, "Feasible"

    def check_candidate_diagonal_direction(
        self,
        d_code: str,
        item_a: Any,
        item_b: Any,
        category: str,
        inventory: ClusterInventory | None,
    ) -> tuple[bool, str]:
        """Check whether a candidate diagonal SAT half-space ('dp', 'dm', 'sp', 'sm') is DAG-feasible."""
        diag_a = _entity_diag_bound_exprs(item_a, category, inventory, is_item_a=True)
        diag_b = _entity_diag_bound_exprs(item_b, category, inventory, is_item_a=False)
        if diag_a is None or diag_b is None:
            return True, "Feasible"
        ux_a, uy_a, vx_a, vy_a = diag_a
        ux_b, uy_b, vx_b, vy_b = diag_b

        def _ub_diff(axis: int, n1: NodeRef, c1: int, n2: NodeRef, c2: int) -> int | None:
            lb = self.get_lower_bound(axis, n1, n2)
            return None if lb is None else -lb + c1 - c2

        if d_code == "dp":
            ub_dx = _ub_diff(AXIS_X, ux_a.min_node, ux_a.min_const, ux_b.max_node, ux_b.max_const)
            ub_dy = _ub_diff(AXIS_Y, uy_b.min_node, uy_b.min_const, uy_a.max_node, uy_a.max_const)
        elif d_code == "dm":
            ub_dx = _ub_diff(AXIS_X, ux_b.min_node, ux_b.min_const, ux_a.max_node, ux_a.max_const)
            ub_dy = _ub_diff(AXIS_Y, uy_a.min_node, uy_a.min_const, uy_b.max_node, uy_b.max_const)
        elif d_code == "sp":
            ub_dx = _ub_diff(AXIS_X, vx_a.min_node, vx_a.min_const, vx_b.max_node, vx_b.max_const)
            ub_dy = _ub_diff(AXIS_Y, vy_a.min_node, vy_a.min_const, vy_b.max_node, vy_b.max_const)
        elif d_code == "sm":
            ub_dx = _ub_diff(AXIS_X, vx_b.min_node, vx_b.min_const, vx_a.max_node, vx_a.max_const)
            ub_dy = _ub_diff(AXIS_Y, vy_b.min_node, vy_b.min_const, vy_a.max_node, vy_a.max_const)
        else:
            return True, "Feasible"

        if ub_dx is not None and ub_dy is not None and ub_dx + ub_dy <= 0:
            return False, (
                f"Contradicted along diagonal '{d_code}': upper bound <= {ub_dx + ub_dy}."
            )
        return True, "Feasible"

    def filter_extra_diagonal_directions(
        self,
        diag_dirs: Sequence[str],
        item_a: Any,
        item_b: Any,
        category: str,
        inventory: ClusterInventory | None,
    ) -> tuple[list[str], dict[str, str]]:
        """Filter diagonal SAT direction codes against the positional constraint DAG."""
        valid: list[str] = []
        pruned: dict[str, str] = {}
        for d_code in diag_dirs:
            is_valid, reason = self.check_candidate_diagonal_direction(
                d_code, item_a, item_b, category, inventory
            )
            if is_valid:
                valid.append(d_code)
            else:
                pruned[d_code] = reason
        return valid, pruned

    def filter_candidate_directions(
        self,
        item_a: Any,
        item_b: Any,
        category: str,
        inventory: ClusterInventory | None,
        candidate_dirs: Sequence[str] = ALL_DIRECTIONS,
    ) -> tuple[list[str], dict[str, str]]:
        """Filter candidate Big-M separation directions against the positional constraint DAG.

        Args:
            item_a: First entity reference in the clearance collision.
            item_b: Second entity reference in the clearance collision.
            category: Collision category (e.g., 'parent_room', 'child_child', 'corridor_room').
            inventory: ClusterInventory containing classified nodes, edges, and sub-boxes.
            candidate_dirs: Candidate separation direction codes to test (defaults to all 6).

        Returns:
            Tuple of (valid_directions, pruned_reasons) where valid_directions contains the allowed
            direction characters and pruned_reasons maps eliminated directions to diagnostics.
        """
        bounds_a = get_entity_spatial_bounds(item_a, category, inventory, is_item_a=True)
        bounds_b = get_entity_spatial_bounds(item_b, category, inventory, is_item_a=False)

        if bounds_a is None or bounds_b is None:
            return list(candidate_dirs), {}

        valid_dirs: list[str] = []
        pruned_reasons: dict[str, str] = {}

        for d_name in candidate_dirs:
            axis, sense = DIRECTION_AXIS_MAP[d_name]
            is_valid, reason = self.check_candidate_direction(
                axis, sense, bounds_a[axis], bounds_b[axis]
            )
            if is_valid:
                valid_dirs.append(d_name)
            else:
                pruned_reasons[d_name] = reason

        return valid_dirs, pruned_reasons

    @classmethod
    def from_formulation(
        cls,
        formulation: ClusterFormulation,
        *,
        allow_z_slack: bool = False,
        ignore_transverse_slack: bool = False,
    ) -> ClusterPositionalDAG:
        """Instantiate and seed a ClusterPositionalDAG from a ClusterFormulation instance.

        Extracts directional minimum distance bounds from active edges and exact coordinate
        equalities from child-child alignments. When ``ignore_transverse_slack`` is True,
        zero-offset equalities are retained even on ``allow_transverse_slack`` edges (while
        still skipping ``warp_ramp_axes``) to represent the zero-shear topological layout.
        """
        dag = cls()
        inventory = getattr(formulation, "inventory", None)
        if inventory is None:
            return dag

        # 1. Seed from child alignments (rigid coordinate equalities)
        child_alignments = getattr(inventory, "child_alignments", ())
        if isinstance(child_alignments, (list, tuple)):
            for c_align in child_alignments:
                base_cid = getattr(c_align, "base_child_id", None)
                target_cid = getattr(c_align, "target_child_id", None)
                base_c = getattr(c_align, "base_coord", None)
                target_c = getattr(c_align, "target_coord", None)
                if base_cid is not None and target_cid is not None and base_c is not None and target_c is not None:
                    for axis, attr in enumerate(AXIS_NAMES):
                        w = int(getattr(base_c, attr)) - int(getattr(target_c, attr))
                        dag.add_equality(axis, base_cid, target_cid, w)

        # 2. Seed from active edges
        active_edges = getattr(inventory, "active_edges", ())
        if isinstance(active_edges, (list, tuple)):
            for ae in active_edges:
                if not hasattr(ae, "direction") or not hasattr(ae, "src") or not hasattr(ae, "dst"):
                    continue
                dx, dy, dz = ae.direction
                min_len = int(getattr(ae, "min_length", 1))
                allow_transverse = bool(getattr(ae, "allow_transverse_slack", False))
                warp_axes = getattr(ae, "warp_ramp_axes", ())

                src_node, src_off = resolve_endpoint_node_offset(ae.src, inventory)
                dst_node, dst_off = resolve_endpoint_node_offset(ae.dst, inventory)

                dims = ((AXIS_X, dx), (AXIS_Y, dy), (AXIS_Z, dz))
                for axis, d_val in dims:
                    req_len = (
                        int(ae.get_axis_min_length(axis))
                        if hasattr(ae, "get_axis_min_length")
                        else min_len
                    )
                    if d_val > 0:
                        w = req_len * d_val + src_off[axis] - dst_off[axis]
                        dag.add_edge(axis, src_node, dst_node, w)
                    elif d_val < 0:
                        w = req_len * (-d_val) + dst_off[axis] - src_off[axis]
                        dag.add_edge(axis, dst_node, src_node, w)
                    elif axis not in warp_axes:
                        if (
                            not ignore_transverse_slack
                            and (axis != AXIS_Z or allow_z_slack)
                            and allow_transverse
                            and any(
                                other_d != 0
                                for other_ax, other_d in dims
                                if other_ax != axis
                            )
                        ):
                            continue
                        dag.add_equality(axis, src_node, dst_node, src_off[axis] - dst_off[axis])

        # 3. Seed from hard axis constraints
        axis_constraints = getattr(inventory, "axis_constraints", ())
        if isinstance(axis_constraints, (list, tuple)):
            for ac in axis_constraints:
                if not getattr(ac, "hard", True):
                    continue
                src_node, src_off = resolve_endpoint_node_offset(ac.src, inventory)
                dst_node, dst_off = resolve_endpoint_node_offset(ac.dst, inventory)
                ax = ac.axis
                if ac.operator == "eq":
                    dag.add_equality(ax, src_node, dst_node, src_off[ax] - dst_off[ax])
                elif ac.operator == "gt":
                    w = ac.min_distance + dst_off[ax] - src_off[ax]
                    dag.add_edge(ax, dst_node, src_node, w)
                elif ac.operator == "lt":
                    w = ac.min_distance + src_off[ax] - dst_off[ax]
                    dag.add_edge(ax, src_node, dst_node, w)

        return dag
