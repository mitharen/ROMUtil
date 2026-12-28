"""Stage 2: Basic MILP formulation for layout cluster optimization."""

from __future__ import annotations

from collections.abc import Collection, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import pyomo.environ as pyo

from romutil.layout.geometry import BoundingBox3D
from romutil.layout.milp.clearance import ClearanceConstraintBuilder
from romutil.layout.milp.clearance_boxes import extract_entity_coord
from romutil.layout.milp.inventory import (
    ActiveEdge,
    ClusterInventory,
    EndpointRef,
    corridor_endpoint_margins,
    get_child_coordinate,
    get_child_strictly_interior_rooms,
    is_planar_diagonal_edge,
)
from romutil.layout.positional_dag import AXIS_NAMES
from romutil.types import LayoutOptions

if TYPE_CHECKING:
    from romutil.layout.milp.solver import SolvedClusterExtraction


def calculate_dynamic_bounds(inventory: ClusterInventory) -> int:
    """Calculate tight dynamic coordinate and Big-M separation bounds for cluster optimization.

    Bounds the coordinate domain and Big-M relaxation values proportional to the cluster's
    topological and geometric scale:
    - Child component bounding spans derived from child solutions and keep-out sub-boxes.
    - Active edge minimum length requirements with stretch headroom.
    - Parent room count scale to ensure collision-free room placement.
    - A tight baseline floor (50) ensuring mathematical soundness for small leaf clusters
      without numerical instability from excessive relaxation constants.

    Args:
        inventory: ClusterInventory containing classified rooms, children, child solutions,
            keep-out sub-boxes, and active edges.

    Returns:
        Integer coordinate bounding value (m_coord).
    """
    baseline_floor = 50

    # 1. Child component bounding spans and local coordinate offsets
    child_spans = 0
    all_child_ids: set[str] = set()
    if inventory.children:
        all_child_ids.update(c.node_id for c in inventory.children)
    if inventory.child_solutions:
        all_child_ids.update(inventory.child_solutions.keys())
    if inventory.child_sub_boxes:
        all_child_ids.update(inventory.child_sub_boxes.keys())

    for cid in all_child_ids:
        boxes: list[BoundingBox3D] = []

        # Collect boxes from child solutions
        if inventory.child_solutions and cid in inventory.child_solutions:
            c_sol = inventory.child_solutions[cid]
            if c_sol.bounding_box is not None:
                boxes.append(c_sol.bounding_box)
            if c_sol.sub_boxes:
                boxes.extend(c_sol.sub_boxes)

        # Collect boxes from derived keep-out sub-boxes
        if inventory.child_sub_boxes and cid in inventory.child_sub_boxes:
            for raw_sb in inventory.child_sub_boxes[cid]:
                if isinstance(raw_sb, BoundingBox3D):
                    boxes.append(raw_sb)
                else:
                    boxes.append(BoundingBox3D.from_coordinates([raw_sb[0], raw_sb[1]]))

        if boxes:
            c_min_x = min(b.min_x for b in boxes)
            c_max_x = max(b.max_x for b in boxes)
            c_min_y = min(b.min_y for b in boxes)
            c_max_y = max(b.max_y for b in boxes)
            c_min_z = min(b.min_z for b in boxes)
            c_max_z = max(b.max_z for b in boxes)

            # Sum of child dimensions (width + height + depth)
            width = c_max_x - c_min_x + 1
            height = c_max_y - c_min_y + 1
            depth = c_max_z - c_min_z + 1
            span = width + height + depth

            # Local origin coordinate offset
            max_offset = max(
                abs(c_min_x),
                abs(c_max_x),
                abs(c_min_y),
                abs(c_max_y),
                abs(c_min_z),
                abs(c_max_z),
            )
            child_spans += max(span, 2 * max_offset)
        else:
            # Default span estimate for unresolved child components
            child_spans += 20

    # 2. Active edge requirements with stretch headroom
    edge_min_sum = 0
    max_edge_min = 0
    for ae in inventory.active_edges:
        lengths = [ae.min_length]
        if getattr(ae, "independent_axes", False):
            nonzero = [ax for ax, c in enumerate(ae.direction) if c != 0]
            for sec_ax in nonzero[1:]:
                lengths.append(ae.get_axis_min_length(sec_ax))
        edge_min_sum += sum(lengths)
        max_edge_min = max(max_edge_min, *lengths)

    for ac in getattr(inventory, "axis_constraints", ()):
        if ac.min_distance > 0:
            edge_min_sum += ac.min_distance
            max_edge_min = max(max_edge_min, ac.min_distance)

    # Multiplier accounts for corridor stretching and detour clearances around obstacles
    edge_scale = max(2 * edge_min_sum, 2 * max_edge_min)

    # 3. Parent room scale proportional to room count and grid resolution
    coord_unit = max(1, int(getattr(inventory, "coord_unit", 1)))
    room_scale = max(len(inventory.rooms), len(inventory.boundary_ports)) * 10 * coord_unit

    total_scale = child_spans + edge_scale + room_scale
    return max(baseline_floor, total_scale)


class ClusterFormulation:
    """MILP formulation model and geometric accessors for layout cluster optimization."""

    def __init__(
        self,
        inventory: ClusterInventory,
        options: LayoutOptions | None = None,
        m_coord: int | None = None,
        w_transverse: float | None = None,
    ) -> None:
        """Initialize the MILP formulation with decision variables and base constraints.

        Args:
            inventory: ClusterInventory containing classified rooms, children, alignments,
                and active edges.
            options: Optional layout configuration parameters.
            m_coord: Optional explicit coordinate bound overriding dynamic calculation.
            w_transverse: Optional explicit transverse slack penalty weight overriding quadratic scaling.
        """
        self.inventory = inventory
        self.options = options
        self.m_coord = m_coord if m_coord is not None else calculate_dynamic_bounds(inventory)
        self.m_big = 2 * self.m_coord
        self.m_scale = max(
            50,
            sum(e.min_length for e in inventory.active_edges),
        )
        self.w_transverse = (
            w_transverse
            if w_transverse is not None
            else 10.0 * (self.m_scale**2)
        )
        self.model = pyo.ConcreteModel()
        self._edge_transverse_slack: dict[tuple[str, str], tuple[Any, Any]] = {}
        self._secondary_axis_keys: list[tuple[int, str, int]] = []
        self._warp_ramp_slack_keys: set[tuple[str, str]] = set()
        self._warp_ramp_edge_ids: set[str] = {
            ae.edge_id
            for ae in inventory.active_edges
            if getattr(ae, "warp_ramp_axes", ())
        }
        self._warp_ramp_expr: Any = 0
        self._build_model()
        self.clearance_builder = ClearanceConstraintBuilder(self)

    def _build_model(self) -> None:
        """Declare variables, fix anchors, and attach baseline constraints and objective."""
        inventory = self.inventory
        model = self.model
        m_coord = self.m_coord

        # Local room and boundary port coordinates
        child_strictly_interior: set[int] = set()
        for child in inventory.children:
            child_strictly_interior.update(
                get_child_strictly_interior_rooms(child, inventory.child_solutions.get(child.node_id))
            )

        external_ports = {p for p in inventory.boundary_ports if p not in child_strictly_interior}
        local_rooms = tuple(sorted(set(inventory.rooms) | external_ports))
        self.local_rooms = local_rooms
        if local_rooms:
            model.x = pyo.Var(local_rooms, domain=pyo.Integers, bounds=(-m_coord, m_coord), initialize=0)
            model.y = pyo.Var(local_rooms, domain=pyo.Integers, bounds=(-m_coord, m_coord), initialize=0)
            model.z = pyo.Var(local_rooms, domain=pyo.Integers, bounds=(-m_coord, m_coord), initialize=0)

            anchor: int | None = None
            if inventory.rooms:
                anchor = min(inventory.rooms)
            elif external_ports:
                anchor = min(external_ports)

            if anchor is not None:
                model.x[anchor].fix(0)
                model.y[anchor].fix(0)
                model.z[anchor].fix(0)

        # Child macro-box origins
        child_ids = [c.node_id for c in inventory.children]
        model.cx = pyo.Var(child_ids, domain=pyo.Integers, bounds=(-m_coord, m_coord), initialize=0)
        model.cy = pyo.Var(child_ids, domain=pyo.Integers, bounds=(-m_coord, m_coord), initialize=0)
        model.cz = pyo.Var(child_ids, domain=pyo.Integers, bounds=(-m_coord, m_coord), initialize=0)

        if not local_rooms and child_ids:
            first_c = child_ids[0]
            model.cx[first_c].fix(0)
            model.cy[first_c].fix(0)
            model.cz[first_c].fix(0)

        # Gateway child-child alignment equalities
        model.align_x = pyo.ConstraintList()
        model.align_y = pyo.ConstraintList()
        model.align_z = pyo.ConstraintList()

        for c_align in inventory.child_alignments:
            model.align_x.add(
                model.cx[c_align.base_child_id] + c_align.base_coord.x
                == model.cx[c_align.target_child_id] + c_align.target_coord.x
            )
            model.align_y.add(
                model.cy[c_align.base_child_id] + c_align.base_coord.y
                == model.cy[c_align.target_child_id] + c_align.target_coord.y
            )
            model.align_z.add(
                model.cz[c_align.base_child_id] + c_align.base_coord.z
                == model.cz[c_align.target_child_id] + c_align.target_coord.z
            )

        # Active edge displacement and transverse slack constraints
        edge_indices = list(range(len(inventory.active_edges)))
        model.s_transverse_p = pyo.VarList(domain=pyo.NonNegativeReals)
        model.s_transverse_m = pyo.VarList(domain=pyo.NonNegativeReals)

        self._secondary_axis_keys = []
        sec_bounds: dict[tuple[int, str], tuple[int, int]] = {}
        primary_axes: dict[int, int] = {}
        for i, ae in enumerate(inventory.active_edges):
            if getattr(ae, "independent_axes", False):
                nonzero = [ax for ax, c in enumerate(ae.direction) if c != 0]
                if nonzero:
                    primary_axes[i] = nonzero[0]
                    for sec_ax in nonzero[1:]:
                        ax_name = AXIS_NAMES[sec_ax]
                        ax_min = ae.get_axis_min_length(sec_ax)
                        self._secondary_axis_keys.append((i, ax_name, ax_min))
                        sec_bounds[(i, ax_name)] = (ax_min, max(m_coord, ax_min))

        if edge_indices:
            model.L = pyo.Var(
                edge_indices,
                domain=pyo.Integers,
                bounds=lambda m, i: (inventory.active_edges[i].min_length, m_coord),
            )
            if self._secondary_axis_keys:
                model.L_axis = pyo.Var(
                    [(i, ax) for i, ax, _ in self._secondary_axis_keys],
                    domain=pyo.Integers,
                    bounds=lambda m, i, ax: sec_bounds[(i, ax)],
                )
            model.edge_x = pyo.ConstraintList()
            model.edge_y = pyo.ConstraintList()
            model.edge_z = pyo.ConstraintList()

            for i, ae in enumerate(inventory.active_edges):
                src_x, src_y, src_z = self.get_point(ae.src)
                dst_x, dst_y, dst_z = self.get_point(ae.dst)
                dx, dy, dz = ae.direction
                warp_axes = getattr(ae, "warp_ramp_axes", ())
                is_indep = bool(getattr(ae, "independent_axes", False))
                primary_ax = primary_axes.get(i)

                for ax_idx, ax_name, d_val, s_coord, d_coord, edge_constrs in (
                    (0, "x", dx, src_x, dst_x, model.edge_x),
                    (1, "y", dy, src_y, dst_y, model.edge_y),
                    (2, "z", dz, src_z, dst_z, model.edge_z),
                ):
                    is_ramp_axis = ax_idx in warp_axes
                    is_transverse = (
                        ae.allow_transverse_slack
                        and any(c != 0 for idx, c in enumerate((dx, dy, dz)) if idx != ax_idx)
                    )
                    if d_val != 0:
                        step_var = (
                            model.L_axis[i, ax_name]
                            if (is_indep and primary_ax is not None and ax_idx != primary_ax)
                            else model.L[i]
                        )
                        edge_constrs.add(d_coord - s_coord == step_var * d_val)
                    elif is_ramp_axis or is_transverse:
                        sp = model.s_transverse_p.add()
                        sm = model.s_transverse_m.add()
                        sp.set_value(0)
                        sm.set_value(0)
                        edge_constrs.add(d_coord - s_coord == sp - sm)
                        key = (ae.edge_id, ax_name)
                        self._edge_transverse_slack[key] = (sp, sm)
                        if is_ramp_axis:
                            self._warp_ramp_slack_keys.add(key)
                    else:
                        edge_constrs.add(d_coord - s_coord == 0)

        model.axis_constraints = pyo.ConstraintList()
        model.s_axis_viol = pyo.VarList(domain=pyo.NonNegativeReals)
        for ac in getattr(inventory, "axis_constraints", ()):
            s_coord = self.get_point(ac.src)[ac.axis]
            d_coord = self.get_point(ac.dst)[ac.axis]
            if ac.hard:
                if ac.operator == "eq":
                    model.axis_constraints.add(s_coord == d_coord)
                elif ac.operator == "gt":
                    model.axis_constraints.add(s_coord - d_coord >= ac.min_distance)
                elif ac.operator == "lt":
                    model.axis_constraints.add(d_coord - s_coord >= ac.min_distance)
            else:
                if ac.operator == "eq":
                    vp = model.s_axis_viol.add()
                    vm = model.s_axis_viol.add()
                    vp.set_value(0)
                    vm.set_value(0)
                    model.axis_constraints.add(s_coord - d_coord == vp - vm)
                elif ac.operator == "gt":
                    viol = model.s_axis_viol.add()
                    viol.set_value(0)
                    model.axis_constraints.add(s_coord - d_coord + viol >= ac.min_distance)
                elif ac.operator == "lt":
                    viol = model.s_axis_viol.add()
                    viol.set_value(0)
                    model.axis_constraints.add(d_coord - s_coord + viol >= ac.min_distance)

        self._build_objective()

    def _build_objective(self) -> None:
        """Formulate multi-objective function with convex piecewise stretch, soft attraction, and transverse penalties."""
        inventory = self.inventory
        model = self.model
        edge_indices = list(range(len(inventory.active_edges)))
        coord_unit = max(1, int(getattr(inventory, "coord_unit", 1)))

        # 1. Piecewise-linear convex stretch penalties
        stretch_expr: Any = 0
        if edge_indices:
            model.s_stretch_1 = pyo.Var(edge_indices, domain=pyo.NonNegativeReals, bounds=(0, 2 * coord_unit))
            model.s_stretch_2 = pyo.Var(edge_indices, domain=pyo.NonNegativeReals, bounds=(0, 4 * coord_unit))
            model.s_stretch_3 = pyo.Var(edge_indices, domain=pyo.NonNegativeReals, bounds=(0, None))
            model.stretch_decompose = pyo.ConstraintList()

            for i in edge_indices:
                min_len = inventory.active_edges[i].min_length
                model.stretch_decompose.add(
                    model.L[i] - min_len
                    == model.s_stretch_1[i] + model.s_stretch_2[i] + model.s_stretch_3[i]
                )

            stretch_expr = sum(
                10.0 * model.s_stretch_1[i]
                + 30.0 * model.s_stretch_2[i]
                + 100.0 * model.s_stretch_3[i]
                for i in edge_indices
            )
        else:
            model.s_stretch_1 = pyo.Var([], domain=pyo.NonNegativeReals)
            model.s_stretch_2 = pyo.Var([], domain=pyo.NonNegativeReals)
            model.s_stretch_3 = pyo.Var([], domain=pyo.NonNegativeReals)

        if self._secondary_axis_keys:
            sec_idx = [(i, ax) for i, ax, _ in self._secondary_axis_keys]
            model.s_axis_stretch_1 = pyo.Var(sec_idx, domain=pyo.NonNegativeReals, bounds=(0, 2 * coord_unit))
            model.s_axis_stretch_2 = pyo.Var(sec_idx, domain=pyo.NonNegativeReals, bounds=(0, 4 * coord_unit))
            model.s_axis_stretch_3 = pyo.Var(sec_idx, domain=pyo.NonNegativeReals, bounds=(0, None))
            model.axis_stretch_decompose = pyo.ConstraintList()
            for i, ax, ax_min in self._secondary_axis_keys:
                model.axis_stretch_decompose.add(
                    model.L_axis[i, ax] - ax_min
                    == model.s_axis_stretch_1[i, ax]
                    + model.s_axis_stretch_2[i, ax]
                    + model.s_axis_stretch_3[i, ax]
                )
            stretch_expr = stretch_expr + sum(
                10.0 * model.s_axis_stretch_1[i, ax]
                + 30.0 * model.s_axis_stretch_2[i, ax]
                + 100.0 * model.s_axis_stretch_3[i, ax]
                for i, ax in sec_idx
            )

        if len(model.s_axis_viol) > 0:
            stretch_expr = stretch_expr + 5000.0 * sum(
                model.s_axis_viol[k] for k in model.s_axis_viol
            )

        # 2. Soft L1 attraction penalty (10.0 per coordinate unit)
        soft_edges = getattr(inventory, "soft_attraction_edges", ())
        if soft_edges:
            soft_keys = [
                (j, ax)
                for j in range(len(soft_edges))
                for ax in ("x", "y", "z")
            ]
            model.s_soft_p = pyo.Var(soft_keys, domain=pyo.NonNegativeReals)
            model.s_soft_m = pyo.Var(soft_keys, domain=pyo.NonNegativeReals)
            model.soft_attraction_eq = pyo.ConstraintList()
            for j, sa in enumerate(soft_edges):
                sx, sy, sz = self.get_point(sa.src)
                dx, dy, dz = self.get_point(sa.dst)
                for ax, sc, dc in (("x", sx, dx), ("y", sy, dy), ("z", sz, dz)):
                    model.soft_attraction_eq.add(
                        dc - sc == model.s_soft_p[j, ax] - model.s_soft_m[j, ax]
                    )
            stretch_expr = stretch_expr + sum(
                10.0 * (model.s_soft_p[k] + model.s_soft_m[k]) for k in soft_keys
            )

        # 3. Single-axis warp-ramp slack (low weight 100.0) & transverse shear penalties
        warp_ramp_penalty: Any = (
            sum(
                100.0 * (self._edge_transverse_slack[key][0] + self._edge_transverse_slack[key][1])
                for key in sorted(self._warp_ramp_slack_keys)
            )
            if self._warp_ramp_slack_keys
            else 0
        )
        non_warp_items = self._non_warp_transverse_slack()
        transverse_penalty: Any = (
            sum(
                (0.1 * self.w_transverse if edge_id in self._warp_ramp_edge_ids else self.w_transverse)
                * (sp + sm)
                for (edge_id, _axis), (sp, sm) in non_warp_items.items()
            )
            if non_warp_items
            else 0
        )

        self._stretch_expr: Any = stretch_expr
        self._warp_ramp_expr = warp_ramp_penalty
        model.obj = pyo.Objective(
            expr=stretch_expr + warp_ramp_penalty + transverse_penalty,
            sense=pyo.minimize,
        )

    def get_point(self, ref: EndpointRef) -> tuple[Any, Any, Any]:
        """Return 3D coordinate expression (x, y, z) for an endpoint reference."""
        if isinstance(ref, int):
            return (self.model.x[ref], self.model.y[ref], self.model.z[ref])
        cid, v = ref
        c_sol = self.inventory.child_solutions[cid]
        loc = get_child_coordinate(c_sol, v)
        if loc is None:
            loc = c_sol.local_coordinates[v]
        return (
            self.model.cx[cid] + loc.x,
            self.model.cy[cid] + loc.y,
            self.model.cz[cid] + loc.z,
        )

    def get_room_box(self, u: int | Any) -> tuple[Any, Any, Any, Any, Any, Any]:
        """Return 3D bounding box (min_x, max_x, min_y, max_y, min_z, max_z) for a parent room."""
        vnum = u.vnum if hasattr(u, "vnum") else u
        px, py, pz = self.get_point(vnum)
        lo, hi = (
            getattr(self.inventory, "room_extents", {}).get(vnum, (0, 0))
            if isinstance(vnum, int)
            else (0, 0)
        )
        return (px - lo, px + hi, py - lo, py + hi, pz, pz)

    def _get_child_box_expr(
        self,
        key: tuple[str, int] | Any,
        attr_name: str,
        *,
        project_z0: bool = False,
    ) -> tuple[Any, Any, Any, Any, Any, Any]:
        """Return 3D affine bounding box expression for a child box map entry."""
        if isinstance(key, tuple):
            cid, k = key
        else:
            cid, k = key.child_id, key.box_index
        raw_sb = getattr(self.inventory, attr_name)[cid][k]
        sb = (
            raw_sb
            if isinstance(raw_sb, BoundingBox3D)
            else BoundingBox3D.from_coordinates([raw_sb[0], raw_sb[1]])
        )
        z_lo: Any = 0 if project_z0 else self.model.cz[cid] + sb.min_z
        z_hi: Any = 0 if project_z0 else self.model.cz[cid] + sb.max_z
        return (
            self.model.cx[cid] + sb.min_x,
            self.model.cx[cid] + sb.max_x,
            self.model.cy[cid] + sb.min_y,
            self.model.cy[cid] + sb.max_y,
            z_lo,
            z_hi,
        )

    def get_child_sub_box(self, key: tuple[str, int] | Any) -> tuple[Any, Any, Any, Any, Any, Any]:
        """Return 3D bounding box for a child sub-box indexed by (child_id, index)."""
        return self._get_child_box_expr(key, "child_sub_boxes", project_z0=False)

    def get_child_surface_box(self, key: tuple[str, int] | Any) -> tuple[Any, Any, Any, Any, Any, Any]:
        """Return 2D-projected surface keep-out box on canonical z=0 for a child surface sub-box."""
        return self._get_child_box_expr(key, "child_surface_boxes", project_z0=True)

    def get_child_surface_3d_box(self, key: tuple[str, int] | Any) -> tuple[Any, Any, Any, Any, Any, Any]:
        """Return true-Z 3D bounding box for a child ground-surface keep-out sub-box."""
        return self._get_child_box_expr(key, "child_surface_3d_boxes", project_z0=False)

    def get_child_building_box(self, key: tuple[str, int] | Any) -> tuple[Any, Any, Any, Any, Any, Any]:
        """Return true-Z 3D bounding box for a child ground-level INSIDE building sub-box."""
        return self._get_child_box_expr(key, "child_building_boxes", project_z0=False)

    def _get_corridor_box(
        self,
        ae: ActiveEdge,
        *,
        interior: bool,
        include_transverse_slack: bool = False,
    ) -> tuple[Any, Any, Any, Any, Any, Any]:
        """Return 3D bounding box for a corridor segment, optionally including transverse and warp-ramp slack."""
        x1, y1, z1 = self.get_point(ae.src)
        x2, y2, z2 = self.get_point(ae.dst)
        dx, dy, dz = ae.direction
        src_lo, src_hi = getattr(ae, "src_extent", (0, 0))
        dst_lo, dst_hi = getattr(ae, "dst_extent", (0, 0))
        t_lo, t_hi = getattr(ae, "transverse_extent", (0, 0))
        warp_axes = getattr(ae, "warp_ramp_axes", ())
        use_slack = include_transverse_slack and (
            ae.allow_transverse_slack or bool(warp_axes)
        )
        slack_x = (
            self._edge_transverse_slack.get((ae.edge_id, "x"))
            if (use_slack or 0 in warp_axes)
            else None
        )
        slack_y = (
            self._edge_transverse_slack.get((ae.edge_id, "y"))
            if (use_slack or 1 in warp_axes)
            else None
        )
        slack_z = (
            self._edge_transverse_slack.get((ae.edge_id, "z"))
            if (use_slack or 2 in warp_axes)
            else None
        )

        src_m, dst_m = corridor_endpoint_margins(ae)

        if dx > 0:
            x_min, x_max = (x1 + src_m + 1, x2 - dst_m - 1) if interior else (x1, x2)
        elif dx < 0:
            x_min, x_max = (x2 + dst_m + 1, x1 - src_m - 1) if interior else (x2, x1)
        else:
            x_min = x1 - t_lo - slack_x[1] if slack_x is not None else x1 - t_lo
            x_max = x1 + t_hi + slack_x[0] if slack_x is not None else x1 + t_hi

        if dy > 0:
            y_min, y_max = (y1 + src_m + 1, y2 - dst_m - 1) if interior else (y1, y2)
        elif dy < 0:
            y_min, y_max = (y2 + dst_m + 1, y1 - src_m - 1) if interior else (y2, y1)
        else:
            y_min = y1 - t_lo - slack_y[1] if slack_y is not None else y1 - t_lo
            y_max = y1 + t_hi + slack_y[0] if slack_y is not None else y1 + t_hi

        z_margin = 1 if interior else 0
        if dz > 0:
            z_min, z_max = (z1 + z_margin, z2 - z_margin)
        elif dz < 0:
            z_min, z_max = (z2 + z_margin, z1 - z_margin)
        else:
            z_min = z1 - slack_z[1] if slack_z is not None else z1
            z_max = z1 + slack_z[0] if slack_z is not None else z1

        return (x_min, x_max, y_min, y_max, z_min, z_max)

    def get_corridor_diag_bounds(
        self,
        ae: ActiveEdge,
        *,
        interior: bool,
    ) -> tuple[Any, Any, Any, Any] | None:
        """Return exact (min_u, max_u, min_v, max_v) SAT diagonal projections for planar diagonals."""
        if not is_planar_diagonal_edge(ae):
            return None
        x1, y1, _z1 = self.get_point(ae.src)
        x_min, x_max, y_min, y_max, _z_min, _z_max = self._get_corridor_box(
            ae, interior=interior, include_transverse_slack=False
        )
        if ae.direction[0] * ae.direction[1] > 0:
            u = x1 - y1
            return (u, u, x_min + y_min, x_max + y_max)
        v = x1 + y1
        return (x_min - y_max, x_max - y_min, v, v)

    def get_corridor_interior_box(self, ae: ActiveEdge) -> tuple[Any, Any, Any, Any, Any, Any]:
        """Return 3D bounding box for a corridor's interior (excluding endpoints)."""
        return self._get_corridor_box(ae, interior=True, include_transverse_slack=False)

    def get_corridor_full_box(self, ae: ActiveEdge) -> tuple[Any, Any, Any, Any, Any, Any]:
        """Return 3D bounding box for an entire corridor segment (including endpoints)."""
        return self._get_corridor_box(ae, interior=False, include_transverse_slack=False)

    def get_corridor_envelope_box(
        self,
        ae: ActiveEdge,
        *,
        interior: bool = True,
    ) -> tuple[Any, Any, Any, Any, Any, Any]:
        """Return 3D corridor bounding box enclosing any permitted transverse slack."""
        return self._get_corridor_box(ae, interior=interior, include_transverse_slack=True)

    def _non_warp_transverse_slack(self) -> dict[tuple[str, str], tuple[Any, Any]]:
        """Return transverse slack variable pairs excluding single-axis warp-ramp keys."""
        return {
            key: pair
            for key, pair in self._edge_transverse_slack.items()
            if key not in self._warp_ramp_slack_keys
        }

    def has_transverse_slack(self) -> bool:
        """Return True if the formulation declares any non-warp-ramp transverse shear slack variables."""
        if self._non_warp_transverse_slack():
            return True
        if self._edge_transverse_slack:
            return False
        return (
            hasattr(self.model, "s_transverse_p") and len(self.model.s_transverse_p) > 0
        ) or (
            hasattr(self.model, "s_transverse_m") and len(self.model.s_transverse_m) > 0
        )

    def lock_transverse_slack(self) -> None:
        """Fix all non-warp-ramp transverse shear slack variables to zero."""
        for sp, sm in self._non_warp_transverse_slack().values():
            sp.fix(0)
            sm.fix(0)

    def unlock_transverse_slack(self) -> None:
        """Unfix all non-warp-ramp transverse shear slack variables so shear can be used if required."""
        for sp, sm in self._non_warp_transverse_slack().values():
            sp.unfix()
            sm.unfix()

    def unlock_vertical_transverse_slack(self) -> bool:
        """Unfix non-warp-ramp planar (X, Y) transverse slack variables for vertical-only (dx == dy == 0, dz != 0) edges."""
        vertical_ids = {
            ae.edge_id
            for ae in self.inventory.active_edges
            if ae.direction[0] == 0
            and ae.direction[1] == 0
            and ae.direction[2] != 0
            and ae.allow_transverse_slack
        }
        if not vertical_ids:
            return False
        unfixed_any = False
        for (edge_id, axis), (sp, sm) in self._non_warp_transverse_slack().items():
            if edge_id in vertical_ids and axis in ("x", "y") and (sp.fixed or sm.fixed):
                sp.unfix()
                sm.unfix()
                unfixed_any = True
        return unfixed_any

    def unlock_horizontal_transverse_slack(self) -> bool:
        """Unfix non-warp-ramp planar (X, Y) transverse slack variables for planar/sloped edges."""
        horiz_ids = {
            ae.edge_id
            for ae in self.inventory.active_edges
            if (ae.direction[0] != 0 or ae.direction[1] != 0) and ae.allow_transverse_slack
        }
        if not horiz_ids:
            return False
        unfixed_any = False
        for (edge_id, axis), (sp, sm) in self._non_warp_transverse_slack().items():
            if edge_id in horiz_ids and axis in ("x", "y") and (sp.fixed or sm.fixed):
                sp.unfix()
                sm.unfix()
                unfixed_any = True
        return unfixed_any

    def unlock_z_transverse_slack(self) -> bool:
        """Unfix non-warp-ramp Z-axis transverse shear slack variables."""
        unfixed_any = False
        for (_edge_id, axis), (sp, sm) in self._non_warp_transverse_slack().items():
            if axis == "z" and (sp.fixed or sm.fixed):
                sp.unfix()
                sm.unfix()
                unfixed_any = True
        return unfixed_any

    def has_locked_z_transverse_slack(self) -> bool:
        """Return True if any non-warp-ramp Z-axis transverse slack variable is fixed."""
        return any(
            axis == "z" and (sp.fixed or sm.fixed)
            for (_edge_id, axis), (sp, sm) in self._non_warp_transverse_slack().items()
        )

    def enforce_min_transverse_slack(
        self,
        min_total: int = 1,
        *,
        horizontal_only: bool = False,
        z_only: bool = False,
    ) -> bool:
        """Enforce a minimum total transverse shear slack to prune infeasible zero-shear regions."""
        if horizontal_only and z_only:
            return False
        non_warp = self._non_warp_transverse_slack()
        if horizontal_only:
            horiz_ids = {
                ae.edge_id
                for ae in self.inventory.active_edges
                if (ae.direction[0] != 0 or ae.direction[1] != 0) and ae.allow_transverse_slack
            }
            svars = [
                v
                for (eid, axis), pair in non_warp.items()
                if eid in horiz_ids and axis in ("x", "y")
                for v in pair
            ]
            cname = "horizontal_transverse_slack_lb"
        elif z_only:
            svars = [
                v
                for (_eid, axis), pair in non_warp.items()
                if axis == "z"
                for v in pair
            ]
            cname = "z_transverse_slack_lb"
        else:
            svars = [v for pair in non_warp.values() for v in pair]
            cname = "transverse_slack_lb"

        if not svars or hasattr(self.model, cname):
            return False
        setattr(self.model, cname, pyo.Constraint(expr=sum(svars) >= min_total))
        return True

    def clear_transverse_slack_lower_bounds(self) -> None:
        """Remove any temporary transverse slack lower-bound constraints from the model."""
        for cname in (
            "transverse_slack_lb",
            "horizontal_transverse_slack_lb",
            "z_transverse_slack_lb",
        ):
            if hasattr(self.model, cname):
                self.model.del_component(cname)

    def enforce_max_transverse_slack(self, max_total: int) -> bool:
        """Enforce a maximum total transverse shear slack bound across non-warp-ramp slack variables."""
        svars = [v for pair in self._non_warp_transverse_slack().values() for v in pair]
        if not svars or max_total < 0:
            return False
        if hasattr(self.model, "transverse_slack_ub"):
            self.model.del_component("transverse_slack_ub")
        self.model.transverse_slack_ub = pyo.Constraint(expr=sum(svars) <= max_total)
        return True

    def clear_transverse_slack_upper_bound(self) -> None:
        """Remove any temporary transverse slack upper-bound constraint from the model."""
        if hasattr(self.model, "transverse_slack_ub"):
            self.model.del_component("transverse_slack_ub")

    def activate_conditioned_shear_objective(self, search_weight: float = 2000.0) -> bool:
        """Temporarily replace the active search objective with a better-conditioned shear penalty."""
        non_warp = self._non_warp_transverse_slack()
        if (
            not non_warp
            or search_weight <= 0
            or search_weight >= self.w_transverse
        ):
            return False
        if hasattr(self.model, "_conditioned_shear_obj"):
            self.model.del_component("_conditioned_shear_obj")
        conditioned_transverse = sum(
            (0.1 * search_weight if edge_id in self._warp_ramp_edge_ids else search_weight)
            * (sp + sm)
            for (edge_id, _axis), (sp, sm) in non_warp.items()
        )
        if hasattr(self.model, "obj"):
            self.model.obj.deactivate()
        self.model._conditioned_shear_obj = pyo.Objective(
            expr=self._stretch_expr + self._warp_ramp_expr + conditioned_transverse,
            sense=pyo.minimize,
        )
        return True

    def restore_base_objective(self) -> None:
        """Remove any temporary conditioned shear objective and reactivate the base objective."""
        if hasattr(self.model, "_conditioned_shear_obj"):
            self.model.del_component("_conditioned_shear_obj")
        if hasattr(self.model, "obj"):
            self.model.obj.activate()

    def _compute_canonical_transverse_shear(
        self,
        extraction: SolvedClusterExtraction | None = None,
        *,
        unfixed_only: bool = False,
    ) -> dict[tuple[str, str], tuple[int, int]]:
        """Compute canonical integer (s_p, s_m) shear pairs for transverse slack edges."""
        edge_by_id = {ae.edge_id: ae for ae in self.inventory.active_edges}
        axis_map = {"x": 0, "y": 1, "z": 2}
        canonical: dict[tuple[str, str], tuple[int, int]] = {}
        for (edge_id, axis), (sp, sm) in self._edge_transverse_slack.items():
            if unfixed_only and sp.fixed and sm.fixed:
                continue
            delta: int | None = None
            if extraction is not None and edge_id in edge_by_id:
                ae = edge_by_id[edge_id]
                try:
                    src_coord = extract_entity_coord(ae.src, extraction, self.inventory)
                    dst_coord = extract_entity_coord(ae.dst, extraction, self.inventory)
                except KeyError:
                    delta = None
                else:
                    axis_idx = axis_map[axis]
                    delta = int(dst_coord[axis_idx] - src_coord[axis_idx])
            if delta is None:
                p_cur = pyo.value(sp, exception=False) or 0.0
                m_cur = pyo.value(sm, exception=False) or 0.0
                delta = int(round(float(p_cur) - float(m_cur)))
            canonical[(edge_id, axis)] = (max(0, delta), max(0, -delta))
        return canonical

    def has_nonzero_transverse_shear(
        self,
        extraction: SolvedClusterExtraction | None = None,
    ) -> bool:
        """Return True if any unfixed non-warp-ramp transverse slack edge carries nonzero canonical shear."""
        if not self.has_transverse_slack():
            return False
        return any(
            p + m > 0
            for key, (p, m) in self._compute_canonical_transverse_shear(
                extraction, unfixed_only=True
            ).items()
            if key not in self._warp_ramp_slack_keys
        )

    def has_nonzero_planar_shear_for_children(
        self,
        extraction: SolvedClusterExtraction | None,
        child_ids: Collection[str],
    ) -> bool:
        """Return True if any non-warp-ramp planar edge touching child_ids carries nonzero shear."""
        if not self.has_transverse_slack() or not child_ids:
            return False
        edge_by_id = {ae.edge_id: ae for ae in self.inventory.active_edges}
        for (edge_id, axis), (p, m) in self._compute_canonical_transverse_shear(
            extraction, unfixed_only=True
        ).items():
            if p + m <= 0 or (edge_id, axis) in self._warp_ramp_slack_keys:
                continue
            ae = edge_by_id.get(edge_id)
            if ae is None or ae.edge_id.startswith("sp_"):
                continue
            dx, dy, dz = ae.direction
            if dz != 0 or abs(dx) + abs(dy) != 1:
                continue
            if any(cid in child_ids for cid in ae.associated_children):
                return True
        return False

    @contextmanager
    def fixed_transverse_slack_stretch_polish(
        self,
        extraction: SolvedClusterExtraction | None = None,
    ) -> Iterator[bool]:
        """Temporarily fix unfixed non-warp-ramp transverse slack to canonical shear and minimize pure stretch."""
        if not self.has_transverse_slack():
            yield False
            return
        canonical = {
            key: val
            for key, val in self._compute_canonical_transverse_shear(
                extraction, unfixed_only=True
            ).items()
            if key not in self._warp_ramp_slack_keys
        }
        if not canonical or sum(p + m for p, m in canonical.values()) == 0:
            yield False
            return

        saved_fixed: list[tuple[Any, bool, Any, bool]] = []
        deactivated_bounds: list[str] = []
        cond_was_active = False
        base_was_active = False
        try:
            for key, (p_val, m_val) in canonical.items():
                sp, sm = self._edge_transverse_slack[key]
                saved_fixed.append((sp, bool(sp.fixed), sm, bool(sm.fixed)))
                sp.fix(p_val)
                sm.fix(m_val)

            for cname in (
                "transverse_slack_lb",
                "horizontal_transverse_slack_lb",
                "z_transverse_slack_lb",
                "transverse_slack_ub",
            ):
                if hasattr(self.model, cname):
                    constr = getattr(self.model, cname)
                    if constr.active:
                        constr.deactivate()
                        deactivated_bounds.append(cname)

            cond_was_active = (
                hasattr(self.model, "_conditioned_shear_obj")
                and self.model._conditioned_shear_obj.active
            )
            base_was_active = hasattr(self.model, "obj") and self.model.obj.active
            if cond_was_active:
                self.model._conditioned_shear_obj.deactivate()
            if base_was_active:
                self.model.obj.deactivate()
            self.model._stretch_polish_obj = pyo.Objective(
                expr=self._stretch_expr + self._warp_ramp_expr,
                sense=pyo.minimize,
            )
            yield True
        finally:
            if hasattr(self.model, "_stretch_polish_obj"):
                self.model.del_component("_stretch_polish_obj")
            if cond_was_active and hasattr(self.model, "_conditioned_shear_obj"):
                self.model._conditioned_shear_obj.activate()
            elif hasattr(self.model, "obj"):
                self.model.obj.activate()
            for cname in deactivated_bounds:
                if hasattr(self.model, cname):
                    getattr(self.model, cname).activate()
            for sp, sp_was_fixed, sm, sm_was_fixed in saved_fixed:
                if not sp_was_fixed:
                    sp.unfix()
                if not sm_was_fixed:
                    sm.unfix()

    def apply_clearances(self) -> None:
        """Enforce disjunctive Big-M geometric clearance and non-overlap constraints."""
        self.clearance_builder.build()


def formulate_cluster_model(
    inventory: ClusterInventory,
    options: LayoutOptions | None = None,
    m_coord: int | None = None,
    w_transverse: float | None = None,
) -> ClusterFormulation:
    """Build the baseline Pyomo model for layout cluster optimization.

    Factory function instantiating ClusterFormulation.

    Args:
        inventory: ClusterInventory containing classified rooms, children, alignments,
            and active edges.
        options: Optional layout configuration parameters.
        m_coord: Optional explicit coordinate bound overriding dynamic calculation.
        w_transverse: Optional explicit transverse slack penalty weight overriding quadratic scaling.

    Returns:
        ClusterFormulation wrapping the Pyomo model and coordinate accessors.
    """
    return ClusterFormulation(
        inventory=inventory,
        options=options,
        m_coord=m_coord,
        w_transverse=w_transverse,
    )


__all__ = [
    "ClusterFormulation",
    "calculate_dynamic_bounds",
    "formulate_cluster_model",
]
