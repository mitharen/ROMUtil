"""Externally specified room relationships for supplementing topological layout solving."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path
from typing import Any

from romutil.models import Direction

_DIRECTION_DISPLACEMENTS: dict[Direction, tuple[int, int, int]] = {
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

_DIRECTION_ALIASES: dict[str, Direction] = {
    "n": Direction.north,
    "north": Direction.north,
    "e": Direction.east,
    "east": Direction.east,
    "s": Direction.south,
    "south": Direction.south,
    "w": Direction.west,
    "west": Direction.west,
    "u": Direction.up,
    "up": Direction.up,
    "d": Direction.down,
    "down": Direction.down,
    "ne": Direction.northeast,
    "northeast": Direction.northeast,
    "nw": Direction.northwest,
    "northwest": Direction.northwest,
    "se": Direction.southeast,
    "southeast": Direction.southeast,
    "sw": Direction.southwest,
    "southwest": Direction.southwest,
}


class RelationshipKind(str, Enum):
    """Kinds of externally specified room relationships."""

    SPATIAL_LINK = "spatial_link"
    EXIT_SLOPE = "exit_slope"
    AXIS_CONSTRAINT = "axis_constraint"


class AxisRelation(str, Enum):
    """Single-axis relative ordering or alignment relations between two rooms."""

    SAME_X = "same_x"
    SAME_Y = "same_y"
    SAME_Z = "same_z"
    EAST_OF = "east_of"
    WEST_OF = "west_of"
    NORTH_OF = "north_of"
    SOUTH_OF = "south_of"
    ABOVE = "above"
    BELOW = "below"

    def to_axis_operator(self) -> tuple[int, str]:
        """Return ``(axis_index, operator)`` representing ``coord(src) <op> coord(dst)``."""
        return _AXIS_RELATION_SPECS[self]


_AXIS_RELATION_SPECS: dict[AxisRelation, tuple[int, str]] = {
    AxisRelation.SAME_X: (0, "eq"),
    AxisRelation.SAME_Y: (1, "eq"),
    AxisRelation.SAME_Z: (2, "eq"),
    AxisRelation.EAST_OF: (0, "gt"),
    AxisRelation.WEST_OF: (0, "lt"),
    AxisRelation.NORTH_OF: (1, "gt"),
    AxisRelation.SOUTH_OF: (1, "lt"),
    AxisRelation.ABOVE: (2, "gt"),
    AxisRelation.BELOW: (2, "lt"),
}


def _validate_strict_int(value: Any, label: str, *, minimum: int | None = None) -> int:
    """Validate an integer value while rejecting booleans and floats."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer, got {value!r}.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{label} must be >= {minimum}, got {value}.")
    return int(value)


def _validate_displacement_tuple(disp: Sequence[Any], label: str = "displacement") -> tuple[int, int, int]:
    """Validate a 3-tuple of unit displacements in {-1, 0, 1} that is non-zero."""
    if isinstance(disp, (str, bytes, bytearray, Mapping)) or len(disp) != 3:
        raise ValueError(f"{label} must be a 3-element sequence [dx, dy, dz], got {disp!r}.")
    coords: list[int] = []
    for idx, val in enumerate(disp):
        if isinstance(val, bool) or not isinstance(val, int) or val not in (-1, 0, 1):
            raise ValueError(
                f"{label}[{idx}] must be an integer in {{-1, 0, 1}}, got {val!r}."
            )
        coords.append(int(val))
    result = (coords[0], coords[1], coords[2])
    if result == (0, 0, 0):
        raise ValueError(f"{label} must be non-zero, got (0, 0, 0).")
    return result


def parse_displacement(spec: str | int | Direction | Sequence[int]) -> tuple[int, int, int]:
    """Parse a direction name, Direction enum/int, compound ``+`` spec, or 3-vector into (dx, dy, dz).

    Examples:
        - ``"down"`` / ``"d"`` -> ``(0, 0, -1)``
        - ``"south+down"`` -> ``(0, -1, -1)``
        - ``"ne+down"`` -> ``(1, 1, -1)``
        - ``[1, 0, -1]`` -> ``(1, 0, -1)``
    """
    if isinstance(spec, Direction):
        return _DIRECTION_DISPLACEMENTS[spec]

    if isinstance(spec, bool):
        raise ValueError(f"Invalid direction specification: {spec!r}.")

    if isinstance(spec, int):
        try:
            return _DIRECTION_DISPLACEMENTS[Direction(spec)]
        except ValueError as exc:
            raise ValueError(f"Unknown numeric direction {spec!r}.") from exc

    if isinstance(spec, str):
        raw = spec.strip()
        if not raw:
            raise ValueError("Direction specification cannot be empty.")
        tokens = [tok.strip().lower() for tok in raw.split("+")]
        if any(not tok for tok in tokens):
            raise ValueError(f"Invalid compound direction {spec!r}: empty component.")
        total = [0, 0, 0]
        touched_axes: set[int] = set()
        for tok in tokens:
            if tok not in _DIRECTION_ALIASES:
                raise ValueError(f"Unknown direction token {tok!r} in {spec!r}.")
            vec = _DIRECTION_DISPLACEMENTS[_DIRECTION_ALIASES[tok]]
            for ax in range(3):
                if vec[ax] != 0:
                    if ax in touched_axes:
                        raise ValueError(
                            f"Conflicting or duplicate components on axis {ax} in direction {spec!r}."
                        )
                    touched_axes.add(ax)
                    total[ax] += vec[ax]
        return _validate_displacement_tuple(total, f"direction {spec!r}")

    if isinstance(spec, Sequence):
        return _validate_displacement_tuple(spec, "displacement")

    raise ValueError(f"Unsupported direction specification {spec!r}.")


@dataclass(frozen=True)
class AxisConstraint:
    """Single-axis relative alignment or ordering constraint between two rooms."""

    src: int
    dst: int
    axis: int
    operator: str
    min_distance: int = 1
    note: str = ""

    def __post_init__(self) -> None:
        src = _validate_strict_int(self.src, "src", minimum=0)
        dst = _validate_strict_int(self.dst, "dst", minimum=0)
        if src == dst:
            raise ValueError(f"AxisConstraint endpoints must differ, got src == dst == {src}.")
        axis = _validate_strict_int(self.axis, "axis")
        if axis not in (0, 1, 2):
            raise ValueError(f"axis must be 0, 1, or 2, got {axis}.")
        if self.operator not in ("eq", "gt", "lt"):
            raise ValueError(f"operator must be 'eq', 'gt', or 'lt', got {self.operator!r}.")
        min_dist = _validate_strict_int(self.min_distance, "min_distance", minimum=0)
        if self.operator == "eq":
            min_dist = 0
        elif min_dist < 1:
            raise ValueError(f"min_distance must be >= 1 for operator {self.operator!r}, got {min_dist}.")
        object.__setattr__(self, "src", src)
        object.__setattr__(self, "dst", dst)
        object.__setattr__(self, "axis", axis)
        object.__setattr__(self, "min_distance", min_dist)
        object.__setattr__(self, "note", str(self.note) if self.note is not None else "")


@dataclass(frozen=True)
class RoomRelationship:
    """Externally specified geometric relationship supplementing MUD area topology."""

    kind: RelationshipKind
    src: int
    dst: int
    displacement: tuple[int, int, int] | None = None
    slope_z: int | None = None
    relation: AxisRelation | None = None
    min_distance: int = 1
    bidirectional: bool = True
    note: str = ""

    def __post_init__(self) -> None:
        kind = (
            self.kind
            if isinstance(self.kind, RelationshipKind)
            else RelationshipKind(str(self.kind).strip().lower())
        )
        src = _validate_strict_int(self.src, "src", minimum=0)
        dst = _validate_strict_int(self.dst, "dst", minimum=0)
        if src == dst:
            raise ValueError(f"Relationship endpoints must differ, got src == dst == {src}.")
        if not isinstance(self.bidirectional, bool):
            raise ValueError(f"bidirectional must be a bool, got {self.bidirectional!r}.")

        disp = (
            _validate_displacement_tuple(self.displacement)
            if self.displacement is not None
            else None
        )
        slope_z = (
            _validate_strict_int(self.slope_z, "slope_z")
            if self.slope_z is not None
            else None
        )
        relation: AxisRelation | None = None
        if self.relation is not None:
            relation = (
                self.relation
                if isinstance(self.relation, AxisRelation)
                else AxisRelation(str(self.relation).strip().lower())
            )

        min_dist = _validate_strict_int(self.min_distance, "min_distance", minimum=0)

        if kind == RelationshipKind.SPATIAL_LINK:
            if disp is None:
                raise ValueError("spatial_link requires a non-zero displacement.")
            if slope_z is not None:
                raise ValueError("spatial_link cannot specify slope_z.")
            if relation is not None:
                raise ValueError("spatial_link cannot specify relation.")
            if min_dist < 1:
                raise ValueError(f"spatial_link min_distance must be >= 1, got {min_dist}.")
        elif kind == RelationshipKind.EXIT_SLOPE:
            if relation is not None:
                raise ValueError("exit_slope cannot specify relation.")
            if (slope_z is None) == (disp is None):
                raise ValueError(
                    "exit_slope must specify exactly one of slope_z or displacement."
                )
            if slope_z is not None and slope_z not in (-1, 1):
                raise ValueError(f"exit_slope slope_z must be -1 or 1, got {slope_z}.")
            if min_dist < 1:
                raise ValueError(f"exit_slope min_distance must be >= 1, got {min_dist}.")
        elif kind == RelationshipKind.AXIS_CONSTRAINT:
            if relation is None:
                raise ValueError("axis_constraint requires a relation.")
            if disp is not None:
                raise ValueError("axis_constraint cannot specify displacement.")
            if slope_z is not None:
                raise ValueError("axis_constraint cannot specify slope_z.")
            _ax, op = relation.to_axis_operator()
            if op == "eq":
                min_dist = 0
            elif min_dist < 1:
                raise ValueError(
                    f"axis_constraint min_distance must be >= 1 for {relation.value!r}, got {min_dist}."
                )

        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "src", src)
        object.__setattr__(self, "dst", dst)
        object.__setattr__(self, "displacement", disp)
        object.__setattr__(self, "slope_z", slope_z)
        object.__setattr__(self, "relation", relation)
        object.__setattr__(self, "min_distance", min_dist)
        object.__setattr__(self, "note", str(self.note) if self.note is not None else "")

    def to_axis_constraint(self) -> AxisConstraint:
        """Convert an ``AXIS_CONSTRAINT`` relationship into an ``AxisConstraint``."""
        if self.kind != RelationshipKind.AXIS_CONSTRAINT or self.relation is None:
            raise ValueError(
                f"Only axis_constraint relationships convert to AxisConstraint, got {self.kind.value!r}."
            )
        axis, operator = self.relation.to_axis_operator()
        return AxisConstraint(
            src=self.src,
            dst=self.dst,
            axis=axis,
            operator=operator,
            min_distance=self.min_distance,
            note=self.note,
        )


def _parse_slope_z(raw_slope: Any) -> int:
    """Parse an exit slope vertical direction ('up'/'u'/1 or 'down'/'d'/-1)."""
    if isinstance(raw_slope, bool):
        raise ValueError(f"Invalid exit slope value: {raw_slope!r}.")
    if isinstance(raw_slope, int):
        if raw_slope in (-1, 1):
            return int(raw_slope)
        raise ValueError(f"Numeric slope must be 1 or -1, got {raw_slope}.")
    if isinstance(raw_slope, str):
        key = raw_slope.strip().lower()
        if key in ("up", "u"):
            return 1
        if key in ("down", "d"):
            return -1
        raise ValueError(f"Unknown slope value {raw_slope!r}; expected 'up' or 'down'.")
    raise ValueError(f"Unsupported slope specification {raw_slope!r}.")


def _parse_relationship_entry(entry: Any, index: int) -> RoomRelationship:
    """Parse and validate a single relationship mapping entry."""
    if not isinstance(entry, Mapping):
        raise ValueError(f"Relationship entry at index {index} must be a JSON object.")

    if "kind" not in entry:
        raise ValueError(f"Relationship entry at index {index} is missing required field 'kind'.")
    raw_kind = entry["kind"]
    if not isinstance(raw_kind, str):
        raise ValueError(
            f"Relationship entry at index {index} field 'kind' must be a string, got {raw_kind!r}."
        )
    try:
        kind = RelationshipKind(raw_kind.strip().lower())
    except ValueError as exc:
        supported = ", ".join(k.value for k in RelationshipKind)
        raise ValueError(
            f"Unknown relationship kind {raw_kind!r} at index {index}. Supported: {supported}."
        ) from exc

    for req in ("src", "dst"):
        if req not in entry:
            raise ValueError(
                f"Relationship entry at index {index} ({kind.value}) missing required field {req!r}."
            )

    src = _validate_strict_int(entry["src"], f"entry[{index}].src", minimum=0)
    dst = _validate_strict_int(entry["dst"], f"entry[{index}].dst", minimum=0)
    note = entry.get("note", "")
    if note is None:
        note = ""
    elif not isinstance(note, str):
        raise ValueError(f"entry[{index}].note must be a string, got {note!r}.")

    if kind == RelationshipKind.SPATIAL_LINK:
        disallowed = set(entry.keys()) - {
            "kind",
            "src",
            "dst",
            "direction",
            "displacement",
            "min_distance",
            "bidirectional",
            "note",
        }
        if disallowed:
            raise ValueError(
                f"Unexpected field(s) {sorted(disallowed)} for spatial_link at index {index}."
            )
        has_dir = "direction" in entry
        has_disp = "displacement" in entry
        if has_dir == has_disp:
            raise ValueError(
                f"spatial_link at index {index} must specify exactly one of 'direction' or 'displacement'."
            )
        raw_dir = entry["direction"] if has_dir else entry["displacement"]
        try:
            disp = parse_displacement(raw_dir)
        except ValueError as exc:
            raise ValueError(f"Invalid direction in spatial_link at index {index}: {exc}") from exc

        min_distance = entry.get("min_distance", 1)
        bidirectional = entry.get("bidirectional", True)
        return RoomRelationship(
            kind=kind,
            src=src,
            dst=dst,
            displacement=disp,
            min_distance=min_distance,
            bidirectional=bidirectional,
            note=note,
        )

    if kind == RelationshipKind.EXIT_SLOPE:
        disallowed = set(entry.keys()) - {
            "kind",
            "src",
            "dst",
            "slope",
            "direction",
            "displacement",
            "min_distance",
            "bidirectional",
            "note",
        }
        if disallowed:
            raise ValueError(
                f"Unexpected field(s) {sorted(disallowed)} for exit_slope at index {index}."
            )
        spec_fields = [f for f in ("slope", "direction", "displacement") if f in entry]
        if len(spec_fields) != 1:
            raise ValueError(
                f"exit_slope at index {index} must specify exactly one of 'slope', 'direction', or 'displacement'."
            )
        slope_z: int | None = None
        disp_opt: tuple[int, int, int] | None = None
        if "slope" in entry:
            try:
                slope_z = _parse_slope_z(entry["slope"])
            except ValueError as exc:
                raise ValueError(f"Invalid slope in exit_slope at index {index}: {exc}") from exc
        else:
            raw_dir = entry["direction"] if "direction" in entry else entry["displacement"]
            try:
                disp_opt = parse_displacement(raw_dir)
            except ValueError as exc:
                raise ValueError(f"Invalid direction in exit_slope at index {index}: {exc}") from exc

        min_distance = entry.get("min_distance", 1)
        bidirectional = entry.get("bidirectional", True)
        return RoomRelationship(
            kind=kind,
            src=src,
            dst=dst,
            displacement=disp_opt,
            slope_z=slope_z,
            min_distance=min_distance,
            bidirectional=bidirectional,
            note=note,
        )

    # AXIS_CONSTRAINT
    disallowed = set(entry.keys()) - {
        "kind",
        "src",
        "dst",
        "relation",
        "min_distance",
        "note",
    }
    if disallowed:
        raise ValueError(
            f"Unexpected field(s) {sorted(disallowed)} for axis_constraint at index {index}."
        )
    if "relation" not in entry:
        raise ValueError(
            f"axis_constraint at index {index} is missing required field 'relation'."
        )
    raw_rel = entry["relation"]
    if not isinstance(raw_rel, str):
        raise ValueError(
            f"entry[{index}].relation must be a string, got {raw_rel!r}."
        )
    try:
        relation = AxisRelation(raw_rel.strip().lower())
    except ValueError as exc:
        supported = ", ".join(r.value for r in AxisRelation)
        raise ValueError(
            f"Unknown axis relation {raw_rel!r} at index {index}. Supported: {supported}."
        ) from exc

    min_distance = entry.get("min_distance", 1)
    return RoomRelationship(
        kind=kind,
        src=src,
        dst=dst,
        relation=relation,
        min_distance=min_distance,
        note=note,
    )


def parse_relationships(payload: Any) -> tuple[RoomRelationship, ...]:
    """Parse externally specified room relationships from decoded JSON data."""
    if isinstance(payload, Mapping):
        if "relationships" not in payload:
            raise ValueError("Relationship JSON object must contain a 'relationships' list.")
        raw_items = payload["relationships"]
        if not isinstance(raw_items, list):
            raise ValueError("Field 'relationships' must be a JSON array.")
    elif isinstance(payload, list):
        raw_items = payload
    else:
        raise ValueError(
            f"Relationships payload must be a JSON array or object with 'relationships', got {type(payload).__name__}."
        )

    return tuple(
        _parse_relationship_entry(item, idx) for idx, item in enumerate(raw_items)
    )


def load_relationships(
    paths: Path | str | Sequence[Path | str],
) -> tuple[RoomRelationship, ...]:
    """Load and concatenate room relationships from one or more JSON files."""
    if isinstance(paths, (Path, str)):
        path_list: list[Path] = [Path(paths)]
    else:
        path_list = [Path(p) for p in paths]

    loaded: list[RoomRelationship] = []
    for path in path_list:
        text = path.read_text(encoding="utf-8")
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in relationship file {path}: {exc}") from exc
        loaded.extend(parse_relationships(payload))
    return tuple(loaded)


__all__ = [
    "AxisConstraint",
    "AxisRelation",
    "RelationshipKind",
    "RoomRelationship",
    "load_relationships",
    "parse_displacement",
    "parse_relationships",
]
