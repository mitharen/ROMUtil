"""Standalone interactive WebGL2 3D map viewer renderer."""

from __future__ import annotations

import importlib.resources
import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

from romutil.renderers.base import BaseRenderer
from romutil.renderers.json import build_area_json
from romutil.types import RenderOptions, SolvedLayout, WorldGraph


def _load_webgl_template() -> str:
    """Load the standalone WebGL2 3D HTML viewer template asset."""
    try:
        return (
            importlib.resources.files("romutil.templates")
            .joinpath("viewer_3d.html")
            .read_text(encoding="utf-8")
        )
    except Exception:
        fallback_path = Path(__file__).resolve().parent.parent / "templates" / "viewer_3d.html"
        if fallback_path.is_file():
            return fallback_path.read_text(encoding="utf-8")
        raise


WEBGL_TEMPLATE: str = _load_webgl_template()


def generate_webgl_viewer(data: Dict[str, Any], title: Optional[str] = None) -> str:
    """
    Generates a single, self-contained HTML/JS WebGL2 3D map viewer that renders
    solved 3D room layouts with instanced boxes, GPU-interpolated elevation edges,
    one-way arrow cones, orbit/pan/zoom camera controls, Z-scale exaggeration,
    floor slicing, ray-AABB picking, synced 2D LOD labels, and the full inspector
    sidebar without requiring external network access, CDNs, or Node.js.
    """
    area_name = data.get("area", {}).get("name") or "ROM MUD Area"
    area_file = data.get("area", {}).get("file") or "area.are"
    doc_title = title or f"{area_name} ({area_file}) - ROMUtil 3D Map Viewer"

    bounds = data.get("bounds", {})
    room_count = len(data.get("rooms", []))
    max_x = bounds.get("max_x", 0)
    max_y = bounds.get("max_y", 0)
    min_z = bounds.get("min_z", 0)
    max_z = bounds.get("max_z", 0)

    # Escape JSON safely for embedding in HTML script tag
    safe_json = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")

    content = WEBGL_TEMPLATE
    content = content.replace("__TITLE__", doc_title)
    content = content.replace("__AREA_NAME__", area_name)
    content = content.replace("__AREA_FILE__", area_file)
    content = content.replace("__ROOM_COUNT__", str(room_count))
    content = content.replace("__MAX_X__", str(max_x))
    content = content.replace("__MAX_Y__", str(max_y))
    content = content.replace("__MIN_Z__", str(min_z))
    content = content.replace("__MAX_Z__", str(max_z))
    content = content.replace("__JSON_DATA__", safe_json)
    return content


def export_webgl(
    data: Dict[str, Any],
    filepath: Union[str, Path],
    title: Optional[str] = None,
) -> Path:
    """Generates and saves the standalone WebGL2 3D HTML map viewer to disk."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = generate_webgl_viewer(data, title=title)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path


class WebGLRenderer:
    """Renderer generating standalone interactive WebGL2 3D map viewers conforming to BaseRenderer."""

    def render(
        self,
        graph: WorldGraph,
        layout: SolvedLayout,
        output_path: Path | str,
        options: RenderOptions | None = None,
        *,
        title: Optional[str] = None,
        bounds: Optional[Dict[str, int]] = None,
        **extra_options: Any,
    ) -> Path:
        """Render a standalone interactive WebGL2 3D viewer for a WorldGraph and SolvedLayout."""
        if not isinstance(graph, WorldGraph):
            raise TypeError(f"Expected WorldGraph as first argument, got {type(graph).__name__}")
        if not isinstance(layout, SolvedLayout):
            raise TypeError(f"Expected SolvedLayout as second argument, got {type(layout).__name__}")
        if output_path is None:
            raise TypeError("output_path must be specified")
        actual_output_path = Path(output_path)
        actual_title = title or extra_options.get("title")
        actual_bounds = bounds or extra_options.get("bounds")
        data = build_area_json(graph, layout, options, bounds=actual_bounds)
        return export_webgl(data, actual_output_path, title=actual_title)


__all__ = [
    "WebGLRenderer",
    "generate_webgl_viewer",
    "export_webgl",
    "WEBGL_TEMPLATE",
]
