"""Command-line interface and entrypoints for ROMUtil."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

from romutil.layout import (
    ChainedSimplifier,
    HallwayCompactor,
    HierarchicalLayoutAssembler,
    HierarchicalLayoutSolver,
    HierarchicalTreeSolver,
    PipelineTreeBuilder,
    WarpSeverer,
)
from romutil.models import (
    AreaData,
    AreaDialect,
    AreaHeader,
    Room,
    TerrainType,
    merge_areas,
    parse_terrain_scales,
    resolve_dialect,
)
from romutil.parser import Parser, parse_circlemud_directory, parse_circlemud_zone_file
from romutil.relationships import RoomRelationship, load_relationships
from romutil.renderers import RENDERERS, get_renderer
from romutil.types import LayoutOptions, RenderOptions, WorldGraph

logging.basicConfig()
log = logging.getLogger("Mapper")


def _attach_sibling_circlemud_zone(area: AreaData, area_path: Path) -> AreaData:
    """Attach sibling .zon header/resets and per-room provenance for standalone .wld files."""
    if area_path.suffix.lower() != ".wld":
        return area

    header = area.header
    resets = area.resets
    if header is None:
        zon_candidates = (
            area_path.with_suffix(".zon"),
            area_path.parent.parent / "zon" / f"{area_path.stem}.zon",
        )
        for zon_path in zon_candidates:
            if zon_path.is_file():
                zon_header, zon_resets = parse_circlemud_zone_file(zon_path)
                header = zon_header
                if not resets:
                    resets = zon_resets
                break

    zone_name = header.name if header and header.name else None
    updated_rooms = tuple(
        Room(
            vnum=r.vnum,
            name=r.name,
            description=r.description,
            room_flags=r.room_flags,
            sector=r.sector,
            exits=r.exits,
            extras=r.extras,
            area_name=r.area_name or zone_name,
            area_file=r.area_file or area_path.name,
            terrain=r.terrain,
            area_min_level=r.area_min_level,
            area_max_level=r.area_max_level,
            area_level_label=r.area_level_label,
        )
        for r in area.rooms
    )
    return AreaData(
        header=header,
        rooms=updated_rooms,
        mobiles=area.mobiles,
        objects=area.objects,
        resets=resets,
        shops=area.shops,
        specials=area.specials,
        helps=area.helps,
        socials=area.socials,
        reset_message=area.reset_message,
        flag=area.flag,
        dialect=area.dialect,
    )


def main(
    area_files: Sequence[Any],
    outbase: str | None = None,
    split_levels: bool = False,
    fmt: str | Sequence[str] = "svg",
    circle_dir: Path | str | None = None,
    solver_timeout: int | None = None,
    debug_solve_dir: Path | str | None = None,
    dialect: AreaDialect | str | None = None,
    terrain_scales: Mapping[TerrainType, int] | str | None = None,
    relationships: Sequence[RoomRelationship] | Path | str | Sequence[Path | str] | None = None,
) -> WorldGraph:
    """Parse areas into a unified WorldGraph and optionally render without invoking the solver engine."""
    resolved_dialect = resolve_dialect(dialect) if dialect is not None else None
    resolved_scales = parse_terrain_scales(terrain_scales)
    resolved_relationships: tuple[RoomRelationship, ...]
    if relationships is None:
        resolved_relationships = ()
    elif isinstance(relationships, (str, Path)):
        resolved_relationships = load_relationships([relationships])
    elif all(isinstance(r, RoomRelationship) for r in relationships):
        resolved_relationships = tuple(r for r in relationships if isinstance(r, RoomRelationship))
    elif all(isinstance(r, (str, Path)) for r in relationships):
        resolved_relationships = load_relationships([r for r in relationships if isinstance(r, (str, Path))])
    else:
        raise TypeError("relationships must be a sequence of RoomRelationship or path strings/Paths.")
    if isinstance(fmt, str):
        format_list = [f.strip().lower() for f in fmt.split(",") if f.strip()]
    elif isinstance(fmt, (list, tuple, set)):
        format_list = [str(f).strip().lower() for f in fmt if str(f).strip()]
    else:
        raise TypeError(f"Expected format string or sequence of formats, got {type(fmt).__name__}")

    if not format_list:
        raise ValueError("No formats specified.")

    for f in format_list:
        if f not in RENDERERS:
            supported = ", ".join(sorted(RENDERERS.keys()))
            raise ValueError(f"Unsupported format '{f}'. Supported formats: {supported}")

    # Deduplicate preserving order
    seen: set[str] = set()
    formats: list[str] = []
    for f in format_list:
        if f not in seen:
            seen.add(f)
            formats.append(f)

    parsed_areas: list[AreaData] = []
    first_file_name = "area.are"

    if circle_dir is not None:
        first_file_name = str(circle_dir)
        area = (
            parse_circlemud_directory(circle_dir, dialect=resolved_dialect)
            if resolved_dialect is not None
            else parse_circlemud_directory(circle_dir)
        )
        if not isinstance(area, AreaData):
            raise TypeError(f"Expected AreaData from parser, got {type(area).__name__}")
        parsed_areas.append(area)

    for area_file in area_files:
        if isinstance(area_file, (str, Path)) and Path(area_file).is_dir():
            first_file_name = str(area_file)
            area = (
                parse_circlemud_directory(area_file, dialect=resolved_dialect)
                if resolved_dialect is not None
                else parse_circlemud_directory(area_file)
            )
            if not isinstance(area, AreaData):
                raise TypeError(f"Expected AreaData from parser, got {type(area).__name__}")
            parsed_areas.append(area)
            continue

        if hasattr(area_file, "read"):
            content = area_file.read()
            first_file_name = getattr(area_file, "name", "area.are")
        else:
            first_file_name = str(area_file)
            with open(area_file, "r", encoding="latin-1", errors="replace") as fp:
                content = fp.read()

        parser = Parser()
        try:
            area = parser.parse(content, dialect=resolved_dialect) if resolved_dialect is not None else parser.parse(content)
        except Exception as e:
            log.error(e)
            continue

        if not isinstance(area, AreaData):
            raise TypeError(f"Expected AreaData from parser, got {type(area).__name__}")
        if not hasattr(area_file, "read"):
            area = _attach_sibling_circlemud_zone(area, Path(area_file))
        parsed_areas.append(area)

    if not parsed_areas or not any(a.rooms for a in parsed_areas):
        log.error("No rooms to plot.")
        sys.exit(0)

    if len(parsed_areas) == 1:
        composite_area = parsed_areas[0]
    else:
        composite_area = merge_areas(parsed_areas)

    area_meta = composite_area.header
    if area_meta is None and composite_area.rooms:
        room_vnums = [r.vnum for r in composite_area.rooms]
        v_min = min(room_vnums)
        v_max = max(room_vnums)
        area_meta = AreaHeader(
            filename=Path(first_file_name).name,
            name=Path(first_file_name).stem,
            builder="",
            vnum_min=v_min,
            vnum_max=v_max,
        )
        composite_area = AreaData(
            header=area_meta,
            rooms=composite_area.rooms,
            mobiles=composite_area.mobiles,
            objects=composite_area.objects,
            resets=composite_area.resets,
            shops=composite_area.shops,
            specials=composite_area.specials,
            helps=composite_area.helps,
            socials=composite_area.socials,
            reset_message=composite_area.reset_message,
            flag=composite_area.flag,
            dialect=composite_area.dialect,
        )

    graph = WorldGraph.from_area_data(composite_area)
    log.info("Parsed %d rooms and %d exits into WorldGraph", len(graph.rooms), len(graph.exits))

    if outbase:
        clean_base = outbase
        for ext in ("_3d.html", ".html", ".svg", ".json"):
            if clean_base.lower().endswith(ext):
                clean_base = clean_base[:-len(ext)]
                break

        solver = HierarchicalLayoutSolver(
            simplifier=ChainedSimplifier([HallwayCompactor(), WarpSeverer()]),
            tree_builder=PipelineTreeBuilder(),
            tree_solver=HierarchicalTreeSolver(),
            assembler=HierarchicalLayoutAssembler(),
        )

        layout_opts = LayoutOptions(
            timeout_seconds=solver_timeout or 60,
            debug_solve_dir=Path(debug_solve_dir) if debug_solve_dir is not None else None,
            terrain_scales=resolved_scales,
            relationships=resolved_relationships,
        )
        layout = solver.solve(graph, layout_opts)

        render_opts = RenderOptions(split_levels=split_levels)
        for fmt_name in formats:
            renderer = get_renderer(fmt_name)
            if fmt_name == "webgl":
                if len(formats) == 1 and outbase.lower().endswith(".html"):
                    out_file = outbase
                else:
                    out_file = f"{clean_base}_3d.html"
            else:
                out_file = outbase if outbase.endswith(f".{fmt_name}") else f"{clean_base}.{fmt_name}"
            renderer.render(graph, layout, out_file, options=render_opts)
            log.info("Exported %s to %s", fmt_name.upper(), out_file)

    sys.exit(0)


def cli() -> None:
    """CLI argument parser entrypoint."""
    parser = argparse.ArgumentParser(description="ROM MUD Area Parser and Topology Builder")
    parser.add_argument("areas", nargs="*", type=Path, help=".ARE files or directories for parsing")
    parser.add_argument(
        "--circle-dir",
        type=Path,
        default=None,
        help="CircleMUD split world directory containing .wld and .zon files",
    )
    parser.add_argument("-outbase", help="output base name")
    parser.add_argument(
        "--split-levels",
        action="store_true",
        help="Output separate SVGs for each distinct elevation plane",
    )
    parser.add_argument("-d", "--debug", action="store_true", help="Show debug info")
    parser.add_argument(
        "-f",
        "--format",
        default="svg",
        help="Output format(s), comma-separated: svg (default), json, html, webgl",
    )
    parser.add_argument(
        "--solver-timeout",
        type=int,
        default=None,
        help="Solver timeout limit in seconds",
    )
    parser.add_argument(
        "--debug-solve",
        action="store_true",
        help="Export debug SVG visualizations of individual cluster MILP solves",
    )
    parser.add_argument(
        "--debug-solve-dir",
        type=Path,
        default=None,
        help="Directory to save cluster MILP solve debug SVG visualizations (defaults to 'debug_solves' when --debug-solve is set)",
    )
    parser.add_argument(
        "--dialect",
        choices=[d.value for d in AreaDialect],
        default=None,
        help="Override auto-detected MUD area dialect for terrain normalization (default: auto-detect)",
    )
    parser.add_argument(
        "--terrain-scales",
        type=str,
        default=None,
        help="Terrain footprint scale ratio '<indoor>:<city>:<wilderness>' (default: 1:1:1, e.g. 1:1:2)",
    )
    parser.add_argument(
        "--relationships",
        action="append",
        type=Path,
        default=None,
        help="External room relationships JSON file(s) supplementing map topology (repeatable)",
    )
    args = parser.parse_args()

    if not args.areas and not args.circle_dir:
        parser.error("At least one area file or --circle-dir must be provided.")

    try:
        resolved_scales = parse_terrain_scales(args.terrain_scales)
    except ValueError as exc:
        parser.error(str(exc))

    loaded_relationships: tuple[RoomRelationship, ...] = ()
    if args.relationships:
        try:
            loaded_relationships = load_relationships(args.relationships)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))

    raw_fmt = args.format
    format_list = [f.strip().lower() for f in raw_fmt.split(",") if f.strip()]
    if not format_list:
        parser.error("No format specified in --format argument.")
    for f in format_list:
        if f not in RENDERERS:
            supported = ", ".join(sorted(RENDERERS.keys()))
            parser.error(f"Unsupported format '{f}'. Supported formats: {supported}")

    if args.debug:
        log.setLevel(logging.DEBUG)

    outbase = args.outbase
    if not outbase:
        if args.areas:
            outbase = str(args.areas[0].with_suffix(""))
        elif args.circle_dir:
            outbase = str(args.circle_dir / args.circle_dir.name)

    debug_solve_dir: Path | None = args.debug_solve_dir
    if args.debug_solve and debug_solve_dir is None:
        debug_solve_dir = Path("debug_solves")

    main(
        args.areas,
        outbase,
        split_levels=args.split_levels,
        fmt=format_list,
        circle_dir=args.circle_dir,
        solver_timeout=args.solver_timeout,
        debug_solve_dir=debug_solve_dir,
        dialect=args.dialect,
        terrain_scales=resolved_scales,
        relationships=loaded_relationships,
    )


if __name__ == "__main__":
    cli()
