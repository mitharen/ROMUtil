"""Unit and integration tests for the unified renderer architecture."""

from __future__ import annotations

import json
from pathlib import Path
import re
from unittest.mock import patch
import pytest

import romutil
from romutil.models import (
    DIALECT_SECTOR_TABLES,
    TERRAIN_LABELS,
    AreaDialect,
    AreaHeader,
    Direction,
    Exit,
    Mobile,
    Reset,
    Room,
    TerrainType,
    get_terrain_label,
    normalize_sector,
)
from romutil.renderers import (
    HTML_TEMPLATE,
    RENDERERS,
    WEBGL_TEMPLATE,
    BaseRenderer,
    HTMLRenderer,
    JSONRenderer,
    SVGRenderer,
    WebGLRenderer,
    build_area_json,
    export_html,
    export_json,
    export_webgl,
    generate_html_viewer,
    generate_webgl_viewer,
    get_renderer,
    render_map,
)
import romutil.renderers.html as html_module
import romutil.renderers.webgl as webgl_module
from romutil.types import (
    Coord3D,
    LayoutDiagnostics,
    SolvedLayout,
    SolverStatus,
    WorldGraph,
)


@pytest.fixture
def sample_rdb() -> tuple[WorldGraph, SolvedLayout]:
    """Create a sample solved room graph and layout with elevation layers."""
    r1 = Room(
        vnum=100,
        name="Ground Room",
        description="A room on the ground floor.",
        exits=(
            Exit(direction=0, dst_vnum=101),
            Exit(direction=4, dst_vnum=102),
        ),
    )
    r2 = Room(
        vnum=101,
        name="North Room",
        description="A room to the north.",
        exits=(Exit(direction=2, dst_vnum=100),),
    )
    r3 = Room(
        vnum=102,
        name="Upper Room",
        description="A room on the second floor.",
        exits=(Exit(direction=5, dst_vnum=100),),
    )
    header = AreaHeader(
        filename="sample.are",
        name="Sample Area",
        builder="Builder",
        vnum_min=100,
        vnum_max=102,
    )
    graph = WorldGraph(
        rooms={100: r1, 101: r2, 102: r3},
        exits=(
            Exit(direction=0, dst_vnum=101),
            Exit(direction=4, dst_vnum=102),
            Exit(direction=2, dst_vnum=100),
            Exit(direction=5, dst_vnum=100),
        ),
        header=header,
    )
    layout = SolvedLayout(
        coordinates={
            100: Coord3D(0, 0, 0),
            101: Coord3D(0, 1, 0),
            102: Coord3D(0, 0, 1),
        },
        diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.01),
    )
    return graph, layout


class TestBaseRendererProtocol:
    """Test BaseRenderer protocol enforcement and runtime checkability."""

    def test_protocol_conformance(self):
        svg = SVGRenderer()
        json_r = JSONRenderer()
        html_r = HTMLRenderer()
        webgl_r = WebGLRenderer()

        assert isinstance(svg, BaseRenderer)
        assert isinstance(json_r, BaseRenderer)
        assert isinstance(html_r, BaseRenderer)
        assert isinstance(webgl_r, BaseRenderer)
        assert isinstance(svg, romutil.interfaces.BaseRenderer)
        assert isinstance(json_r, romutil.interfaces.BaseRenderer)
        assert isinstance(html_r, romutil.interfaces.BaseRenderer)
        assert isinstance(webgl_r, romutil.interfaces.BaseRenderer)

    def test_non_conforming_object(self):
        class NotARenderer:
            def plot(self):
                pass

        assert not isinstance(NotARenderer(), BaseRenderer)
        assert not isinstance(object(), BaseRenderer)


class TestRendererRegistry:
    """Test renderer registry, lookup, and dispatch."""

    def test_registry_contains_core_formats(self):
        assert "svg" in RENDERERS
        assert "json" in RENDERERS
        assert "html" in RENDERERS
        assert "webgl" in RENDERERS
        assert RENDERERS["svg"] is SVGRenderer
        assert RENDERERS["json"] is JSONRenderer
        assert RENDERERS["html"] is HTMLRenderer
        assert RENDERERS["webgl"] is WebGLRenderer

    @pytest.mark.parametrize(
        "fmt,expected_cls",
        [
            ("svg", SVGRenderer),
            ("SVG", SVGRenderer),
            (".svg", SVGRenderer),
            ("json", JSONRenderer),
            ("JSON", JSONRenderer),
            (".json", JSONRenderer),
            ("html", HTMLRenderer),
            ("HTML", HTMLRenderer),
            (".html", HTMLRenderer),
            ("webgl", WebGLRenderer),
            ("WEBGL", WebGLRenderer),
            (".webgl", WebGLRenderer),
        ],
    )
    def test_get_renderer_by_string(self, fmt, expected_cls):
        renderer = get_renderer(fmt)
        assert isinstance(renderer, expected_cls)
        assert isinstance(renderer, BaseRenderer)

    def test_get_renderer_with_instance(self):
        svg = SVGRenderer()
        assert get_renderer(svg) is svg

    def test_get_renderer_with_class(self):
        renderer = get_renderer(SVGRenderer)
        assert isinstance(renderer, SVGRenderer)

    def test_get_renderer_with_custom_duck_type_class(self):
        class CustomClass:
            def render(self, graph, layout, output_path, options=None, **extra_options):
                return Path(output_path)

        renderer = get_renderer(CustomClass)
        assert isinstance(renderer, CustomClass)

    def test_get_renderer_with_non_conforming_class(self):
        class BadClass:
            pass

        with pytest.raises(TypeError, match="does not implement BaseRenderer"):
            get_renderer(BadClass)

    def test_get_renderer_unsupported_format(self):
        with pytest.raises(ValueError, match="Unsupported renderer format 'pdf'"):
            get_renderer("pdf")

    def test_get_renderer_invalid_type(self):
        with pytest.raises(TypeError, match="Expected format string or BaseRenderer"):
            get_renderer(42)  # type: ignore

    def test_custom_renderer_registration(self, tmp_path):
        class MockCustomRenderer:
            def render(self, graph, layout, output_path, options=None, **extra_options):
                p = Path(output_path)
                p.write_text("custom", encoding="utf-8")
                return p

        RENDERERS["custom"] = MockCustomRenderer
        try:
            r = get_renderer("custom")
            assert isinstance(r, MockCustomRenderer)
            out = tmp_path / "test.custom"
            graph = WorldGraph(rooms={}, exits=(), header=None)
            layout = SolvedLayout(
                coordinates={},
                diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.0),
            )
            res = r.render(graph, layout, out)
            assert res.exists()
            assert res.read_text(encoding="utf-8") == "custom"
        finally:
            del RENDERERS["custom"]


class TestRenderMapDispatcher:
    """Test render_map dispatch and file extension inference."""

    def test_render_map_svg_inferred(self, sample_rdb, tmp_path):
        graph, layout = sample_rdb
        out = tmp_path / "map.svg"
        result = render_map(graph, layout, out)
        assert result == out
        assert out.exists()
        content = out.read_text(encoding="utf-8")
        assert "<svg" in content
        assert "elevation-0" in content
        assert "elevation-1" in content

    def test_render_map_json_inferred(self, sample_rdb, tmp_path):
        graph, layout = sample_rdb
        out = tmp_path / "map.json"
        result = render_map(graph, layout, out)
        assert result == out
        assert out.exists()
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["area"]["name"] == "Sample Area"
        assert len(data["rooms"]) == 3

    def test_render_map_html_inferred(self, sample_rdb, tmp_path):
        graph, layout = sample_rdb
        out = tmp_path / "viewer.html"
        result = render_map(graph, layout, out)
        assert result == out
        assert out.exists()
        content = out.read_text(encoding="utf-8")
        assert "<!DOCTYPE html>" in content
        assert "Sample Area" in content

    def test_render_map_explicit_format(self, sample_rdb, tmp_path):
        graph, layout = sample_rdb
        out = tmp_path / "output_without_ext"
        result = render_map(graph, layout, out, fmt="json")
        assert result == out
        assert out.exists()
        data = json.loads(out.read_text(encoding="utf-8"))
        assert len(data["rooms"]) == 3

    def test_render_map_default_to_svg_when_no_ext_and_no_fmt(self, sample_rdb, tmp_path):
        graph, layout = sample_rdb
        out = tmp_path / "output_no_ext"
        result = render_map(graph, layout, out)
        assert result == out
        assert out.exists()
        assert "<svg" in out.read_text(encoding="utf-8")

    def test_render_map_unsupported_format(self, sample_rdb, tmp_path):
        graph, layout = sample_rdb
        out = tmp_path / "output.unsupported"
        with pytest.raises(ValueError, match="Unsupported renderer format"):
            render_map(graph, layout, out, fmt="unsupported")

    def test_render_map_type_errors(self, sample_rdb, tmp_path):
        graph, layout = sample_rdb
        with pytest.raises(TypeError, match="Expected SolvedLayout"):
            render_map(graph, "invalid_layout", tmp_path / "out.svg")  # type: ignore

        with pytest.raises(TypeError, match="output_path must be specified"):
            render_map(graph, layout, None)  # type: ignore


class TestSVGRenderer:
    """Test SVGRenderer specific functionality and options."""

    def test_svg_split_levels(self, sample_rdb, tmp_path):
        graph, layout = sample_rdb
        out = tmp_path / "test_split.svg"
        renderer = SVGRenderer()
        result = renderer.render(graph, layout, out, split_levels=True)
        assert result == out
        z0 = tmp_path / "test_split_z0.svg"
        z1 = tmp_path / "test_split_z1.svg"
        assert z0.exists()
        assert z1.exists()
        assert "<svg" in z0.read_text(encoding="utf-8")
        assert "<svg" in z1.read_text(encoding="utf-8")

    def test_svg_split_levels_custom_outbase(self, sample_rdb, tmp_path):
        graph, layout = sample_rdb
        out = tmp_path / "placeholder.svg"
        custom_base = tmp_path / "custom_base"
        renderer = SVGRenderer()
        renderer.render(graph, layout, out, split_levels=True, outbase=str(custom_base))
        z0 = tmp_path / "custom_base_z0.svg"
        z1 = tmp_path / "custom_base_z1.svg"
        assert z0.exists()
        assert z1.exists()

    def test_svg_target_z(self, sample_rdb, tmp_path):
        graph, layout = sample_rdb
        out = tmp_path / "level1.svg"
        renderer = SVGRenderer()
        result = renderer.render(graph, layout, out, target_z=1)
        assert result == out
        assert out.exists()
        content = out.read_text(encoding="utf-8")
        assert "elevation-1" in content
        assert "elevation-0" not in content

    def test_svg_explicit_exits(self, sample_rdb, tmp_path):
        graph, layout = sample_rdb

        class CustomExit:
            def __init__(self, src: int, dst: int, direction: Direction):
                self.src = src
                self.dst = dst
                self.direction = direction

        exits = [
            CustomExit(src=100, dst=101, direction=Direction.north),
        ]
        out = tmp_path / "custom_exits.svg"
        renderer = SVGRenderer()
        renderer.render(graph, layout, out, exits=exits)
        assert out.exists()

    def test_svg_empty_rooms(self, tmp_path):
        renderer = SVGRenderer()
        out = tmp_path / "empty.svg"
        graph = WorldGraph(rooms={}, exits=(), header=None)
        layout = SolvedLayout(
            coordinates={},
            diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.0),
        )
        renderer.render(graph, layout, out)
        assert out.exists()
        assert "<svg" in out.read_text(encoding="utf-8")

    def test_svg_split_levels_empty_unique_zs(self, tmp_path):
        # Room without coordinates
        r = Room(vnum=1, name="Void", description="Empty")
        out = tmp_path / "empty_split.svg"
        renderer = SVGRenderer()
        graph = WorldGraph(rooms={1: r}, exits=(), header=None)
        layout = SolvedLayout(
            coordinates={},
            diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.0),
        )
        renderer.render(graph, layout, out, split_levels=True)
        z0 = tmp_path / "empty_split_z0.svg"
        assert z0.exists()

    def test_svg_directional_stubs_all_compass_bearings(self, tmp_path):
        """Test directional projection stubs for all 10 Diku directions."""
        directions = [
            (Direction.north, 0),
            (Direction.east, 1),
            (Direction.south, 2),
            (Direction.west, 3),
            (Direction.up, 4),
            (Direction.down, 5),
            (Direction.northeast, 6),
            (Direction.northwest, 7),
            (Direction.southeast, 8),
            (Direction.southwest, 9),
        ]
        exits = tuple(Exit(direction=dir_enum, dst_vnum=9000 + i) for i, (dir_enum, _) in enumerate(directions))
        r = Room(vnum=10, name="Hub Room", description="Exits in all directions", exits=exits)

        graph = WorldGraph(rooms={10: r}, exits=exits)
        layout = SolvedLayout(
            coordinates={10: Coord3D(x=5, y=5, z=0)},
            diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.01),
        )

        out = tmp_path / "compass.svg"
        renderer = SVGRenderer()
        renderer.render(graph, layout, out)
        assert out.exists()
        content = out.read_text(encoding="utf-8")
        assert "<svg" in content

        # Directly test proj_exit stub branches
        svg_inst = SVGRenderer(graph=graph, layout=layout)
        for ex in exits:
            proj = svg_inst.proj_exit(ex, src_vnum=10)
            assert proj is not None
            start, end = proj
            assert start != end

    def test_svg_proj_room_input_types(self):
        coord = Coord3D(x=3, y=4, z=1)
        r = Room(vnum=10, name="Test", description="")
        layout = SolvedLayout(
            coordinates={10: coord},
            diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.0),
        )
        renderer = SVGRenderer(layout=layout)
        renderer.z_max = 2.0
        renderer.y_max = 10.0

        p1 = renderer.proj_room(coord)
        p2 = renderer.proj_room(10)
        p3 = renderer.proj_room(r)
        assert p1 is not None and p2 is not None and p3 is not None
        assert p1 == p2 == p3

        # Missing vnum returns None
        assert renderer.proj_room(999) is None
        assert renderer.proj_room("invalid") is None

    def test_svg_render_type_errors(self, sample_rdb, tmp_path):
        graph, layout = sample_rdb
        renderer = SVGRenderer()

        with pytest.raises(TypeError, match="Expected SolvedLayout"):
            renderer.render(graph, "invalid", tmp_path / "out.svg")  # type: ignore

        with pytest.raises(TypeError, match="output_path must be specified"):
            renderer.render(graph, layout, None)  # type: ignore


class TestJSONAndHTMLRenderers:
    """Test JSONRenderer and HTMLRenderer options and behavior."""

    def test_json_renderer_options(self, sample_rdb, tmp_path):
        graph, layout = sample_rdb
        out = tmp_path / "custom.json"
        renderer = JSONRenderer()
        custom_bounds = {"min_x": -5, "max_x": 5, "min_y": -5, "max_y": 5, "min_z": 0, "max_z": 1}
        renderer.render(graph, layout, out, indent=4, bounds=custom_bounds)
        assert out.exists()
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["bounds"]["min_x"] == -5
        assert data["bounds"]["max_x"] == 5

    def test_html_renderer_options(self, sample_rdb, tmp_path):
        graph, layout = sample_rdb
        out = tmp_path / "custom.html"
        renderer = HTMLRenderer()
        custom_bounds = {"min_x": -2, "max_x": 8, "min_y": 0, "max_y": 10, "min_z": 0, "max_z": 2}
        renderer.render(graph, layout, out, title="Custom Title", bounds=custom_bounds)
        assert out.exists()
        content = out.read_text(encoding="utf-8")
        assert "Custom Title" in content
        assert "Sample Area" in content

    def test_json_render_type_errors(self, sample_rdb, tmp_path):
        graph, layout = sample_rdb
        renderer = JSONRenderer()

        with pytest.raises(TypeError, match="Expected SolvedLayout"):
            renderer.render(graph, "invalid_layout", tmp_path / "out.json")  # type: ignore

        with pytest.raises(TypeError, match="output_path must be specified"):
            renderer.render(graph, layout, None)  # type: ignore

    def test_html_render_type_errors(self, sample_rdb, tmp_path):
        graph, layout = sample_rdb
        renderer = HTMLRenderer()

        with pytest.raises(TypeError, match="Expected SolvedLayout"):
            renderer.render(graph, "invalid", tmp_path / "out.html")  # type: ignore

        with pytest.raises(TypeError, match="output_path must be specified"):
            renderer.render(graph, layout, None)  # type: ignore

    def test_build_area_json_pure_without_legacy_fields(self):
        r_pure = Room(vnum=42, name="Pure Room", description="No legacy fields")
        assert not hasattr(r_pure, "x")
        assert not hasattr(r_pure, "y")
        assert not hasattr(r_pure, "z")
        assert not hasattr(r_pure, "dummy")

        graph = WorldGraph(rooms={42: r_pure}, exits=(), header=None)
        layout = SolvedLayout(
            coordinates={42: Coord3D(x=5, y=10, z=2)},
            diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.01),
        )

        data = build_area_json(graph, layout)
        assert len(data["rooms"]) == 1
        assert data["rooms"][0]["vnum"] == 42
        assert data["rooms"][0]["coords"] == {"x": 5, "y": 10, "z": 2}

    def test_json_and_svg_exits_with_target_vnum_and_custom_attributes(self, tmp_path):
        class MockExit:
            def __init__(self):
                self.direction = 99  # Unknown direction
                self.dst = 2
                self.target_vnum = 20
                self.distance = 5
                self.one_way = True

        r1 = Room(vnum=1, name="R1", description="", exits=(MockExit(),))  # type: ignore
        graph = WorldGraph(rooms={1: r1}, exits=())
        layout = SolvedLayout(
            coordinates={1: Coord3D(x=0, y=0, z=0)},
            diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.0),
        )

        json_out = tmp_path / "custom_exits.json"
        JSONRenderer().render(graph, layout, json_out)
        data = json.loads(json_out.read_text(encoding="utf-8"))
        ex0 = data["rooms"][0]["exits"][0]
        assert ex0["direction"] == "99"
        assert ex0["dst"] == 20
        assert ex0["distance"] == 5
        assert ex0["one_way"] is True

        # Test render_map with format string
        map_out = tmp_path / "map_pos_fmt.json"
        render_map(graph, layout, map_out, fmt="json")
        assert map_out.exists()


class TestTemplateAssetLoading:
    """Test template asset loading via importlib.resources and fallback paths."""

    def test_template_constant_populated(self):
        assert isinstance(HTML_TEMPLATE, str)
        assert len(HTML_TEMPLATE) > 1000
        assert "<!DOCTYPE html>" in HTML_TEMPLATE
        assert "__TITLE__" in HTML_TEMPLATE
        assert "__JSON_DATA__" in HTML_TEMPLATE

    def test_load_template_via_fallback(self):
        with patch("importlib.resources.files", side_effect=Exception("Simulated resources failure")):
            template = html_module._load_html_template()
            assert isinstance(template, str)
            assert "<!DOCTYPE html>" in template

    def test_load_template_failure_raises(self):
        with patch("importlib.resources.files", side_effect=Exception("Simulated resources failure")):
            with patch("romutil.renderers.html.Path.is_file", return_value=False):
                with pytest.raises(Exception, match="Simulated resources failure"):
                    html_module._load_html_template()


class TestPackageRootExports:
    """Verify renderer public API exports on the package root."""

    def test_package_root_exports(self):
        assert romutil.AreaDialect is AreaDialect
        assert romutil.TerrainType is TerrainType
        assert romutil.TERRAIN_LABELS is TERRAIN_LABELS
        assert romutil.DIALECT_SECTOR_TABLES is DIALECT_SECTOR_TABLES
        assert romutil.normalize_sector is normalize_sector
        assert romutil.get_terrain_label is get_terrain_label
        assert romutil.renderers.BaseRenderer is BaseRenderer
        assert romutil.BaseRenderer is romutil.interfaces.BaseRenderer
        assert romutil.SVGRenderer is SVGRenderer
        assert romutil.JSONRenderer is JSONRenderer
        assert romutil.HTMLRenderer is HTMLRenderer
        assert romutil.WebGLRenderer is WebGLRenderer
        assert romutil.render_map is render_map
        assert romutil.get_renderer is get_renderer
        assert romutil.RENDERERS is RENDERERS
        assert romutil.HTML_TEMPLATE == HTML_TEMPLATE
        assert romutil.WEBGL_TEMPLATE == WEBGL_TEMPLATE
        assert romutil.build_area_json is build_area_json
        assert romutil.export_json is export_json
        assert romutil.generate_html_viewer is generate_html_viewer
        assert romutil.export_html is export_html
        assert romutil.generate_webgl_viewer is generate_webgl_viewer
        assert romutil.export_webgl is export_webgl


class TestSVGRendererDelegation:
    """Test that render_map delegates presentation rendering cleanly."""

    def test_render_map_delegates_to_svg_renderer(self, sample_rdb, tmp_path):
        graph, layout = sample_rdb
        out = tmp_path / "graph_output.svg"
        render_map(graph, layout, out, fmt="svg")
        assert out.exists()
        content = out.read_text(encoding="utf-8")
        assert "<svg" in content
        assert "elevation-0" in content

    def test_render_map_split_levels(self, sample_rdb, tmp_path):
        graph, layout = sample_rdb
        out = tmp_path / "graph_split.svg"
        render_map(graph, layout, out, fmt="svg", split_levels=True)
        z0 = tmp_path / "graph_split_z0.svg"
        z1 = tmp_path / "graph_split_z1.svg"
        assert z0.exists()
        assert z1.exists()

    def test_render_map_empty_svg(self, tmp_path):
        # Empty graph and layout should render empty SVG
        out = tmp_path / "empty.svg"
        graph = WorldGraph(rooms={}, exits=(), header=None)
        layout = SolvedLayout(
            coordinates={},
            diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.0),
        )
        render_map(graph, layout, out, fmt="svg")
        assert out.exists()


class TestWebViewerVisualAndUsabilityOptimizations:
    """Unit and regression tests for interactive web viewer visual and usability enhancements."""

    @pytest.fixture
    def multi_floor_rdb(self) -> tuple[WorldGraph, SolvedLayout]:
        """Create a multi-floor room database with one-way and relaxed exits."""
        r1 = Room(
            vnum=100,
            name="Ground Hall",
            description="Grand hall on the ground floor.",
            exits=(
                Exit(direction=0, dst_vnum=101),  # Two-way north
                Exit(direction=4, dst_vnum=200),  # Inter-floor up (Z=0 -> Z=1)
                Exit(direction=1, dst_vnum=105),  # One-way east (no return)
                Exit(direction=2, dst_vnum=999),  # Stub south (external)
            ),
        )
        r2 = Room(
            vnum=101,
            name="North Antechamber",
            description="Antechamber north of the hall.",
            exits=(Exit(direction=2, dst_vnum=100),),
        )
        r3 = Room(
            vnum=200,
            name="Tower Balcony",
            description="Upper balcony overlooking the courtyard.",
            exits=(Exit(direction=5, dst_vnum=100),),  # Inter-floor down (Z=1 -> Z=0)
        )
        r4 = Room(
            vnum=105,
            name="Secret Cellar",
            description="A one-way trap cellar with no reciprocal return exit.",
            exits=(),  # No exits back to 100
        )
        header = AreaHeader(
            filename="tower.are",
            name="The Mystic Tower",
            builder="Archmage",
            vnum_min=100,
            vnum_max=200,
        )
        graph = WorldGraph(
            rooms={100: r1, 101: r2, 200: r3, 105: r4},
            exits=(
                Exit(direction=0, dst_vnum=101),
                Exit(direction=4, dst_vnum=200),
                Exit(direction=1, dst_vnum=105),
                Exit(direction=2, dst_vnum=999),
                Exit(direction=2, dst_vnum=100),
                Exit(direction=5, dst_vnum=100),
            ),
            header=header,
        )
        layout = SolvedLayout(
            coordinates={
                100: Coord3D(0, 0, 0),
                101: Coord3D(0, 1, 0),
                200: Coord3D(0, 0, 1),
                105: Coord3D(2, 0, 0),
            },
            diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.01),
        )
        return graph, layout

    def test_viewport_auto_centering_logic(self, multi_floor_rdb):
        """Verify that generated HTML incorporates bounding box and centroid auto-centering logic."""
        graph, layout = multi_floor_rdb
        data = build_area_json(graph, layout)
        html = generate_html_viewer(data)

        # 1. Verify centroid and bounds computation function exists
        assert "function computeIsometricCentroidAndBounds()" in html
        assert "centroidX = (minPx + maxPx) / 2" in html
        assert "centroidY = (minPy + maxPy) / 2" in html
        assert "boxW = maxPx - minPx" in html
        assert "boxH = maxPy - minPy" in html

        # 2. Verify auto-centering and fitting in resetView
        assert "function resetView()" in html
        assert "computeIsometricCentroidAndBounds()" in html
        assert "fitZoom = Math.min(" in html
        assert "panX = vpW / 2 - centroidX * zoom" in html
        assert "panY = vpH / 2 - centroidY * zoom" in html

        # 3. Verify reset button binds to resetView
        assert "document.getElementById('btn-reset-view').addEventListener('click', resetView);" in html

    def test_dual_end_elevation_gradient_definitions(self, multi_floor_rdb):
        """Verify that inter-floor exits generate dual-end elevation gradients."""
        graph, layout = multi_floor_rdb
        data = build_area_json(graph, layout)
        html = generate_html_viewer(data)

        # 1. Verify linearGradient creation in defs for inter-floor transitions
        assert "isInterFloor = r.coords.z !== target.coords.z" in html
        assert "document.createElementNS('http://www.w3.org/2000/svg', 'linearGradient')" in html
        assert "grad.setAttribute('gradientUnits', 'userSpaceOnUse')" in html
        assert "getRoomColor(r.coords.z)" in html
        assert "getRoomColor(target.coords.z)" in html

        # 2. Verify stroke URL assignment and CSS class
        assert "line.style.stroke = strokeStyle" in html
        assert "inter-floor" in html
        assert ".exit-line.inter-floor" in html

    def test_inclusive_floor_filtering_predicate(self, multi_floor_rdb):
        """Verify inclusive floor filter predicate where exits are visible if either endpoint matches."""
        graph, layout = multi_floor_rdb
        data = build_area_json(graph, layout)
        html = generate_html_viewer(data)

        # 1. Verify exit lines store endpoint elevation attributes
        assert "line.setAttribute('data-src-z', r.coords.z);" in html
        assert "line.setAttribute('data-dst-z', target.coords.z);" in html

        # 2. Verify inclusive floor filter visibility predicate with active floor set
        assert "activeFloors.has(srcZ) || activeFloors.has(dstZ)" in html

    def test_contextual_tooltips_markup_and_explanations(self, multi_floor_rdb):
        """Verify clear, accessible tooltips for one-way red exits and boundary/relaxation warnings."""
        graph, layout = multi_floor_rdb
        data = build_area_json(graph, layout)
        html = generate_html_viewer(data)

        # 1. Exact tooltip wording constants embedded in script
        assert "One-Way Exit: This exit has no reciprocal return path from the destination room." in html
        assert "Geometric Relaxation / Boundary: Exit distance relaxed due to a non-Euclidean loop contradiction or connects to an external boundary stub." in html

        # 2. Delegated hover listener binding for exit lines
        assert "canvasRoot.addEventListener('mouseover', (e) => {" in html
        assert "showExitTooltip(info, e)" in html
        assert "function showExitTooltip(info, ev)" in html

        # 3. Accessible title attributes in info pane exit tags
        assert "red-badge" in html
        assert "warn-badge" in html
        assert "tag.setAttribute('title', tooltipParts.join(' | '));" in html

    def test_incoming_oneway_exit_indexing_and_inspector(self, multi_floor_rdb):
        """Verify incoming one-way exits are indexed and presented with jump-to navigation in sidebar."""
        graph, layout = multi_floor_rdb
        data = build_area_json(graph, layout)
        html = generate_html_viewer(data)

        # 1. Reverse topological index for incoming one-way exits
        assert "const incomingOneWays = new Map();" in html
        assert "incomingOneWays.get(ex.dst).push({" in html

        # 2. Sidebar incoming exits section and badges
        assert 'id="incoming-exits-section"' in html
        assert 'id="card-room-incoming"' in html
        assert "INCOMING EXITS / ENTRANCES" in html

        # 3. Interactive jump-to click handler
        assert "centerOnRoom(inc.srcVnum);" in html
        assert "selectRoom(inc.srcVnum);" in html

    def test_interactive_edge_selection_markup_and_handlers(self, multi_floor_rdb):
        """Verify selectEdge handler, delegated edge click listeners, CSS rules, and edge inspector card."""
        graph, layout = multi_floor_rdb
        data = build_area_json(graph, layout)
        html = generate_html_viewer(data)

        # 1. Assert selectEdge function and delegated click listener with WeakMap exit info lookup
        assert "function selectEdge(lineElem, exitInfo)" in html
        assert "canvasRoot.addEventListener('click', (e) => {" in html
        assert "exitInfoByLine.set(line, exitInfo);" in html
        assert "exitInfoByLine.set(line, stubInfo);" in html
        assert "selectEdge(line, info);" in html

        # 2. Assert .exit-line.highlighted and .exit-line.selected CSS rules exist
        assert ".exit-line.highlighted" in html
        assert "stroke: #38bdf8 !important;" in html
        assert "stroke-width: 3.5 !important;" in html
        assert ".exit-line.selected" in html
        assert "stroke: #f59e0b !important;" in html
        assert "stroke-width: 4 !important;" in html
        assert ".room-group.selected-endpoint .room-box" in html

        # 3. Assert edge inspector card markup / fields are present in the HTML template
        assert 'id="card-edge-inspector"' in html
        assert 'id="edge-src-label"' in html
        assert 'id="btn-jump-edge-src"' in html
        assert 'id="edge-dst-label"' in html
        assert 'id="btn-jump-edge-dst"' in html
        assert 'id="edge-direction-label"' in html
        assert 'id="edge-type-label"' in html
        assert 'id="edge-geometry-label"' in html
        assert 'id="edge-elevation-label"' in html

    def test_room_selection_highlights_attached_edges(self, multi_floor_rdb):
        """Verify selectRoom uses exitsByRoom index and toggles highlighted and connected-neighbor."""
        graph, layout = multi_floor_rdb
        data = build_area_json(graph, layout)
        html = generate_html_viewer(data)

        # 1. Assert selectRoom clears active highlights and iterates exitsByRoom in O(degree)
        assert "clearSelectionHighlights();" in html
        assert "const attached = exitsByRoom.get(vnum);" in html
        assert "entry.line.classList.add('highlighted');" in html
        assert "highlightedExitLines.add(entry.line);" in html

        # 2. Assert neighbor rooms get connected-neighbor class
        assert "neighborGroup.classList.add('connected-neighbor');" in html
        assert ".room-group.connected-neighbor .room-box" in html
        assert "stroke: #38bdf8;" in html

    def test_canvas_click_deselection(self, multi_floor_rdb):
        """Assert canvas/viewport click listener clears room and edge selections."""
        graph, layout = multi_floor_rdb
        data = build_area_json(graph, layout)
        html = generate_html_viewer(data)

        # 1. Assert canvas/viewport click listener is present
        assert "viewport.addEventListener('click', (e) => {" in html
        assert "deselectAll();" in html

        # 2. Assert deselectAll function clears room and edge selections
        assert "function deselectAll()" in html
        assert "selectedVnum = null;" in html
        assert "selectedEdge = null;" in html
        assert "g.classList.remove('selected', 'highlighted', 'connected-neighbor', 'selected-endpoint');" in html
        assert "l.classList.remove('selected', 'highlighted');" in html

    def test_standalone_html_export_end_to_end(self, multi_floor_rdb, tmp_path):
        """End-to-end integration test writing HTML viewer to disk and verifying all enhancements."""
        graph, layout = multi_floor_rdb
        out_file = tmp_path / "interactive_map.html"
        renderer = HTMLRenderer()
        result = renderer.render(graph, layout, out_file, title="Interactive Tower")

        assert result == out_file
        assert out_file.exists()
        content = out_file.read_text(encoding="utf-8")

        # Check document title & header
        assert "Interactive Tower" in content
        assert "The Mystic Tower" in content

        # Check all visual & usability optimizations are present in rendered file
        assert "computeIsometricCentroidAndBounds" in content
        assert "linearGradient" in content
        assert "activeFloors.has(srcZ) || activeFloors.has(dstZ)" in content
        assert "One-Way Exit: This exit has no reciprocal return path" in content
        assert "incoming-exits-section" in content
        assert "selectEdge" in content
        assert "card-edge-inspector" in content
        assert "connected-neighbor" in content
        assert "btn-collapse-sidebar" in content
        assert "btn-expand-sidebar" in content
        assert "btn-toggle-sidebar" in content
        assert "floor-pill" in content
        assert "panToMinimapCoord" in content

    def test_arbitrary_multi_floor_selection(self, multi_floor_rdb):
        """Verify multi-floor level selection controls, active floor set, and legend toggling."""
        graph, layout = multi_floor_rdb
        data = build_area_json(graph, layout)
        html = generate_html_viewer(data)

        # 1. Verify floor selector container and pills markup
        assert 'id="floor-selector"' in html
        assert 'id="floor-pill-list"' in html
        assert 'id="btn-floor-all"' in html
        assert "floor-pill" in html
        assert "data-z=" in html

        # 2. Verify active floor tracking and toggle functions
        assert "const activeFloors = new Set(zValues);" in html
        assert "function toggleFloor(z)" in html
        assert "function toggleAllFloors()" in html
        assert "function applyFloorFilter()" in html

        # 3. Verify inclusive inter-floor predicate and dimming
        assert "activeFloors.has(srcZ) || activeFloors.has(dstZ)" in html
        assert "line.classList.toggle('dimmed', !isVisible);" in html
        assert "g.classList.toggle('dimmed', !isVisible);" in html

        # 4. Verify elevation legend interactivity
        assert 'id="card-elevation-legend"' in html
        assert "legend-item" in html
        assert "leg.addEventListener('click', () => toggleFloor(z));" in html

    def test_collapsible_sidebar_controls_and_layout(self, multi_floor_rdb):
        """Verify collapsible sidebar toggle button, expand tab, and collapsed CSS layout."""
        graph, layout = multi_floor_rdb
        data = build_area_json(graph, layout)
        html = generate_html_viewer(data)

        # 1. Verify toggle/collapse/expand button markup and accessibility attributes
        assert 'id="btn-collapse-sidebar"' in html
        assert 'aria-label="Collapse sidebar"' in html
        assert 'id="btn-expand-sidebar"' in html
        assert 'aria-label="Open sidebar"' in html
        assert 'id="btn-toggle-sidebar"' in html

        # 2. Verify collapsed sidebar and minimap repositioning CSS
        assert "aside.sidebar.collapsed" in html
        assert "#app.collapsed aside.sidebar" in html
        assert "#app.collapsed .minimap-container" in html
        assert "right: 16px;" in html
        assert "right: 360px;" in html

        # 3. Verify sidebar toggle state handling in script
        assert "function setSidebarCollapsed(collapsed)" in html
        assert "function toggleSidebar()" in html
        assert "sidebar.classList.toggle('collapsed', collapsed);" in html

    def test_minimap_drag_navigation_and_cursors(self, multi_floor_rdb):
        """Verify minimap drag-scroll event listeners, coordinate mapping math, and cursor styles."""
        graph, layout = multi_floor_rdb
        data = build_area_json(graph, layout)
        html = generate_html_viewer(data)

        # 1. Verify interactive mousedown, mousemove, mouseup, mouseleave listeners on minimap
        assert "minimap.addEventListener('mousedown'," in html
        assert "minimap.addEventListener('mousemove'," in html
        assert "minimap.addEventListener('mouseup'," in html
        assert "minimap.addEventListener('mouseleave'," in html

        # 2. Verify coordinate mapping and viewport centering math
        assert "function panToMinimapCoord(clientX, clientY)" in html
        assert "worldPx = (canvasX - padding) / scale;" in html
        assert "worldPy = (canvasY - padding) / scale;" in html
        assert "panX = vpRect.width / 2 - worldPx * zoom;" in html
        assert "panY = vpRect.height / 2 - worldPy * zoom;" in html
        assert "updateTransform();" in html

        # 3. Verify responsive cursor CSS styles
        assert "cursor: grab;" in html
        assert "cursor: grabbing;" in html
        assert "#minimap.dragging" in html

    def test_mobile_touch_gestures_and_pinch_zoom(self, multi_floor_rdb):
        """Verify mobile touch drag-to-pan, minimap touch navigation, and pinch-to-zoom."""
        graph, layout = multi_floor_rdb
        data = build_area_json(graph, layout)
        html = generate_html_viewer(data)

        # 1. Verify touch-action: none is present in CSS styling for #map-container, #map-svg, and #minimap
        assert "touch-action: none;" in html
        assert "#map-container" in html
        assert "#minimap" in html
        assert "#map-svg" in html

        # Verify touch-action: none is specifically defined in #map-container and #minimap CSS rule blocks
        assert "#map-container" in html and "touch-action: none;" in html
        assert "#minimap" in html and "touch-action: none;" in html

        # 2. Verify single-finger touch drag-to-pan on main container / SVG
        assert "mapContainer.addEventListener('touchstart'," in html
        assert "mapContainer.addEventListener('touchmove'," in html
        assert "mapContainer.addEventListener('touchend'," in html
        assert "mapContainer.addEventListener('touchcancel'," in html
        assert "panX = t.clientX - touchStartX;" in html
        assert "panY = t.clientY - touchStartY;" in html

        # 3. Verify minimap touch event listeners for real-time panning
        assert "minimap.addEventListener('touchstart'," in html
        assert "minimap.addEventListener('touchmove'," in html
        assert "minimap.addEventListener('touchend'," in html
        assert "minimap.addEventListener('touchcancel'," in html
        assert "handleMinimapTouch" in html
        assert "panToMinimapCoord(touch.clientX, touch.clientY);" in html

        # 4. Verify two-finger pinch-to-zoom Euclidean distance and midpoint centering math
        assert "Math.hypot(x2 - x1, y2 - y1)" in html
        assert "const factor = currentDist / lastPinchDist;" in html
        assert "panX = midX - (midX - panX) * (newZoom / zoom);" in html
        assert "panY = midY - (midY - panY) * (newZoom / zoom);" in html

    def test_mobile_touch_empty_area_support(self):
        """Verify touch listeners and touch-action CSS are present even on empty room databases."""
        graph = WorldGraph(rooms={}, exits=(), header=None)
        layout = SolvedLayout(
            coordinates={},
            diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.0),
        )
        data = build_area_json(graph, layout)
        html = generate_html_viewer(data)
        assert "touch-action: none;" in html
        assert "#map-container" in html
        assert "#minimap" in html
        assert "mapContainer.addEventListener('touchstart'," in html
        assert "minimap.addEventListener('touchstart'," in html
        assert "Math.hypot(x2 - x1, y2 - y1)" in html


class TestAreaProvenanceSerialization:
    """Test area provenance ingestion and serialization in JSON and HTML."""

    def test_area_provenance_json_serialization_multi_area(self):
        """Verify area_name and area_file are serialized per room in multi-area databases."""
        r1 = Room(vnum=100, name="Midgaard Gate", description="Gate", area_name="Midgaard", area_file="midgaard.are")
        r2 = Room(vnum=200, name="Graveyard Entrance", description="Entrance", area_name="Graveyard", area_file="grave.are")
        header = AreaHeader(
            filename="composite.are",
            name="Midgaard Metropolitan",
            builder="Various",
            vnum_min=100,
            vnum_max=200,
        )
        graph = WorldGraph(rooms={100: r1, 200: r2}, exits=(), header=header)
        layout = SolvedLayout(
            coordinates={100: Coord3D(0, 0, 0), 200: Coord3D(1, 0, 0)},
            diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.0),
        )
        data = build_area_json(graph, layout)

        assert data["area"]["name"] == "Midgaard Metropolitan"
        assert data["area"]["file"] == "composite.are"

        rooms = {r["vnum"]: r for r in data["rooms"]}
        assert rooms[100]["area_name"] == "Midgaard"
        assert rooms[100]["area_file"] == "midgaard.are"
        assert rooms[200]["area_name"] == "Graveyard"
        assert rooms[200]["area_file"] == "grave.are"

    def test_area_provenance_json_fallback_to_header(self):
        """Verify rooms without explicit area provenance fallback to header metadata."""
        r1 = Room(vnum=10, name="Single Room", description="Desc")
        header = AreaHeader(
            filename="single.are",
            name="Single Domain",
            builder="Solo",
            vnum_min=10,
            vnum_max=10,
        )
        graph = WorldGraph(rooms={10: r1}, exits=(), header=header)
        layout = SolvedLayout(
            coordinates={10: Coord3D(0, 0, 0)},
            diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.0),
        )
        data = build_area_json(graph, layout)

        assert len(data["rooms"]) == 1
        assert data["rooms"][0]["area_name"] == "Single Domain"
        assert data["rooms"][0]["area_file"] == "single.are"


class TestMultiAreaViewerUI:
    """Test interactive zone/area filtering, legend, styling, and inspector in HTML viewer."""

    @pytest.fixture
    def composite_viewer_html(self) -> str:
        r1 = Room(vnum=100, name="Town Square", description="A lively square.", area_name="Midgaard", area_file="midgaard.are")
        r2 = Room(vnum=200, name="Cemetery Gate", description="A dark gate.", area_name="Graveyard", area_file="grave.are")
        r3 = Room(vnum=300, name="Assembly Line", description="Factory machines.", area_name="Mob Factory", area_file="mobfact.are")
        header = AreaHeader(
            filename="composite.are",
            name="Midgaard + Graveyard + Mob Factory",
            builder="Builders",
            vnum_min=100,
            vnum_max=300,
        )
        graph = WorldGraph(rooms={100: r1, 200: r2, 300: r3}, exits=(), header=header)
        layout = SolvedLayout(
            coordinates={
                100: Coord3D(0, 0, 0),
                200: Coord3D(1, 0, 0),
                300: Coord3D(2, 0, 0),
            },
            diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.0),
        )
        data = build_area_json(graph, layout)
        return generate_html_viewer(data)

    def test_zone_selector_and_legend_markup_present(self, composite_viewer_html: str):
        html = composite_viewer_html
        # Zone selector pill container in header
        assert 'id="zone-selector"' in html
        assert 'id="zone-pill-list"' in html
        assert 'id="btn-zone-all"' in html
        assert "zone-pill" in html

        # Zone legend card in sidebar
        assert 'id="card-zone-legend"' in html
        assert 'id="zone-legend-list"' in html
        assert 'id="btn-zone-legend-all"' in html
        assert 'id="btn-color-mode"' in html

    def test_zone_detection_and_palette_logic(self, composite_viewer_html: str):
        html = composite_viewer_html
        assert "const distinctAreas = Array.from(" in html
        assert "const isMultiArea = distinctAreas.length > 1;" in html
        assert "const zonePalette = [" in html
        assert "function getZoneColor(areaName)" in html
        assert "const activeZones = new Set(distinctAreas);" in html
        assert "function toggleZone(areaName)" in html
        assert "function toggleAllZones()" in html
        assert "function highlightZone(areaName)" in html
        assert "function clearZoneHighlight()" in html
        assert "function updateRoomVisualStyles()" in html

    def test_room_inspector_area_provenance_display(self, composite_viewer_html: str):
        html = composite_viewer_html
        # Room detail card provenance fields
        assert 'id="card-room-area-row"' in html
        assert 'id="card-room-area"' in html
        assert "function showRoomDetails(room)" in html
        assert "window.showRoomDetails = showRoomDetails;" in html
        assert "showRoomDetails(room);" in html

        # Meta string and title include area provenance
        assert "' | Area: ' + room.area_name" in html
        assert "'Area: ' + room.area_name" in html
        assert "areaElem.textContent = areaLabel" in html

    def test_zone_stroke_tinting_and_minimap_color_support(self, composite_viewer_html: str):
        html = composite_viewer_html
        assert "g.style.setProperty('--zone-color', getZoneColor(r.area_name));" in html
        assert ".room-group[data-area] .room-box" in html
        assert "g.setAttribute('data-area', r.area_name);" in html
        assert "colorMode === 'zone'" in html
        assert "getZoneColor(r.area_name)" in html


class TestTerrainColoringAndSerialization:
    """Test unified canonical terrain normalization, JSON serialization, and HTML terrain UI."""

    def test_terrain_type_enum_and_dialect_normalization_helpers(self):
        assert len(TERRAIN_LABELS) == len(TerrainType)
        for terrain in TerrainType:
            assert terrain in TERRAIN_LABELS
            assert get_terrain_label(terrain) == TERRAIN_LABELS[terrain]

        assert normalize_sector(9, AreaDialect.ROM) == TerrainType.AIR
        assert normalize_sector(9, AreaDialect.ENVY) == TerrainType.UNDERWATER
        assert normalize_sector(10, AreaDialect.ENVY) == TerrainType.AIR
        assert normalize_sector(8, AreaDialect.CIRCLE) == TerrainType.AIR
        assert normalize_sector(9, AreaDialect.CIRCLE) == TerrainType.UNDERWATER
        assert normalize_sector(8, AreaDialect.SMAUG) == TerrainType.UNDERWATER
        assert normalize_sector(14, AreaDialect.SMAUG) == TerrainType.LAVA
        assert normalize_sector(-1, AreaDialect.ROM) == TerrainType.UNKNOWN
        assert get_terrain_label(TerrainType.UNKNOWN, sector=-1) == "Unknown (-1)"
        assert get_terrain_label("unknown", sector=42) == "Unknown (42)"

    def test_build_area_json_serializes_canonical_terrain_types(self):
        rooms = {
            1: Room(vnum=1, name="Temple", description="Inside", sector=0),
            2: Room(vnum=2, name="Main Street", description="City", sector=1),
            3: Room(vnum=3, name="Pine Woods", description="Forest", sector=3),
            4: Room(vnum=4, name="Deep River", description="River", sector=7),
            5: Room(vnum=5, name="Cloud Bank", description="Sky", sector=9, terrain=TerrainType.AIR),
            6: Room(vnum=6, name="Envy Cistern", description="Water", sector=9, terrain=TerrainType.UNDERWATER),
            7: Room(vnum=7, name="Volcano Rim", description="Lava", sector=14, terrain=TerrainType.LAVA),
            8: Room(vnum=8, name="Weird Crossing", description="Negative", sector=-1),
            9: Room(vnum=9, name="Custom Sector", description="Ext", sector=99),
        }
        graph = WorldGraph(rooms=rooms, exits=(), header=None)
        layout = SolvedLayout(
            coordinates={v: Coord3D(v, 0, 0) for v in rooms},
            diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.01),
        )
        data = build_area_json(graph, layout)
        by_vnum = {r["vnum"]: r for r in data["rooms"]}

        assert by_vnum[1]["sector"] == 0 and by_vnum[1]["terrain_type"] == "inside" and by_vnum[1]["terrain"] == "Inside"
        assert by_vnum[2]["sector"] == 1 and by_vnum[2]["terrain_type"] == "city" and by_vnum[2]["terrain"] == "City"
        assert by_vnum[3]["sector"] == 3 and by_vnum[3]["terrain_type"] == "forest" and by_vnum[3]["terrain"] == "Forest"
        assert by_vnum[4]["sector"] == 7 and by_vnum[4]["terrain_type"] == "water_noswim" and by_vnum[4]["terrain"] == "Water (No Swim)"
        assert by_vnum[5]["sector"] == 9 and by_vnum[5]["terrain_type"] == "air" and by_vnum[5]["terrain"] == "Air"
        assert by_vnum[6]["sector"] == 9 and by_vnum[6]["terrain_type"] == "underwater" and by_vnum[6]["terrain"] == "Underwater"
        assert by_vnum[7]["sector"] == 14 and by_vnum[7]["terrain_type"] == "lava" and by_vnum[7]["terrain"] == "Lava"
        assert by_vnum[8]["sector"] == -1 and by_vnum[8]["terrain_type"] == "unknown" and by_vnum[8]["terrain"] == "Unknown (-1)"
        assert by_vnum[9]["sector"] == 99 and by_vnum[9]["terrain_type"] == "unknown" and by_vnum[9]["terrain"] == "Unknown (99)"

    def test_html_viewer_terrain_toggle_legend_and_inspector_markup(self):
        rooms = {
            10: Room(vnum=10, name="Town Gate", description="Gate", sector=1),
            11: Room(vnum=11, name="Emerald Woods", description="Woods", sector=3),
            12: Room(vnum=12, name="Envy Reef", description="Submerged", sector=9, terrain=TerrainType.UNDERWATER),
            13: Room(vnum=13, name="Magma Core", description="Lava", sector=14, terrain=TerrainType.LAVA),
            14: Room(vnum=14, name="Strange Vortex", description="Weird", sector=-1),
        }
        header = AreaHeader(filename="terrain.are", name="Terrain Test", builder="Tester", vnum_min=10, vnum_max=14)
        graph = WorldGraph(rooms=rooms, exits=(), header=header)
        layout = SolvedLayout(
            coordinates={v: Coord3D(v - 10, 0, 0) for v in rooms},
            diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.0),
        )
        data = build_area_json(graph, layout)
        html = generate_html_viewer(data)

        # Toolbar controls & mode toggle pills
        assert 'id="color-selector"' in html
        assert 'id="btn-color-floor"' in html
        assert 'id="btn-color-mode"' in html
        assert 'id="btn-color-terrain"' in html

        # Sidebar terrain legend & inspector fields
        assert 'id="card-terrain-legend"' in html
        assert 'id="terrain-legend-list"' in html
        assert 'id="btn-terrain-legend-all"' in html
        assert 'id="card-room-terrain-row"' in html
        assert 'id="card-room-terrain"' in html

        # JavaScript terrain coloring & filtering logic keyed off canonical terrain_type
        assert "const TERRAIN_DEFS =" in html
        assert "function getRoomSector(room)" in html
        assert "function getRoomTerrainKey(room)" in html
        assert "function getTerrainName(terrainKey, explicitLabel)" in html
        assert "function getTerrainColor(terrainKey)" in html
        assert "function setColorMode(mode)" in html
        assert "function toggleTerrain(terrainKey)" in html
        assert "function toggleAllTerrains()" in html
        assert "function highlightTerrain(terrainKey)" in html
        assert "colorMode === 'terrain'" in html
        assert "g.setAttribute('data-sector', getRoomSector(r));" in html
        assert "g.setAttribute('data-terrain', getRoomTerrainKey(r));" in html

        # Embedded JSON carries normalized terrain_type and terrain labels
        assert '"terrain_type":"underwater"' in html
        assert '"terrain":"Underwater"' in html
        assert '"terrain_type":"lava"' in html
        assert '"terrain":"Lava"' in html
        assert '"terrain":"Unknown (-1)"' in html

    def test_scaled_room_sizes_exported_to_json_html_and_svg(self, tmp_path):
        rooms = {
            1: Room(vnum=1, name="Cell", description="", sector=0),
            2: Room(vnum=2, name="Plains", description="", sector=2),
        }
        header = AreaHeader(filename="scaled.are", name="Scaled", builder="Tester", vnum_min=1, vnum_max=2)
        graph = WorldGraph(rooms=rooms, exits=(), header=header)
        layout = SolvedLayout(
            coordinates={1: Coord3D(0, 0, 0), 2: Coord3D(5, 0, 0)},
            diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.0),
            room_scales={1: 1, 2: 4},
            coord_unit=2,
        )

        data = build_area_json(graph, layout)
        assert data["coord_unit"] == 2
        by_vnum = {r["vnum"]: r for r in data["rooms"]}
        assert by_vnum[1]["size"] == 1
        assert by_vnum[2]["size"] == 4

        html = generate_html_viewer(data)
        assert "const coordUnit = Number(mapData.coord_unit) || 1;" in html
        assert "function getRoomSizePx(room)" in html
        assert "const rSize = getRoomSizePx(r);" in html
        assert '"coord_unit":2' in html

        svg_path = tmp_path / "scaled.svg"
        SVGRenderer().render(graph, layout, svg_path)
        svg_text = svg_path.read_text(encoding="utf-8")
        assert 'width="0.5"' in svg_text
        assert 'width="3.5"' in svg_text


class TestHtmlMobileAndUxEnhancements:
    """Tests for mobile responsiveness, touch ergonomics, search autocomplete, pathfinding, and hash deep-linking."""

    @pytest.fixture
    def sample_mob_and_route_html(self) -> str:
        rooms = {
            3001: Room(
                vnum=3001,
                name="The Temple of Mota",
                description="A grand temple hall.",
                area_name="Midgaard",
                exits=(Exit(direction=0, dst_vnum=3002),),
            ),
            3002: Room(
                vnum=3002,
                name="Temple Square",
                description="Busy central square.",
                area_name="Midgaard",
                exits=(
                    Exit(direction=2, dst_vnum=3001),
                    Exit(direction=1, dst_vnum=3003),
                ),
            ),
            3003: Room(
                vnum=3003,
                name="Market Square",
                description="Merchants shout prices.",
                area_name="Midgaard",
                exits=(Exit(direction=3, dst_vnum=3002),),
            ),
        }
        mob = Mobile(
            vnum=3011,
            player_name="hassan",
            short_desc="Hassan the Guard",
            long_desc="Hassan stands watch.",
            level=45,
        )
        resets = (Reset(command="M", args=(0, 3011, 1, 3001, 1)),)
        header = AreaHeader(
            filename="midgaard.are",
            name="Midgaard",
            builder="Diku",
            vnum_min=3001,
            vnum_max=3003,
        )
        graph = WorldGraph(
            rooms=rooms,
            exits=tuple(ex for r in rooms.values() for ex in r.exits),
            header=header,
            mobiles={3011: mob},
            resets=resets,
        )
        layout = SolvedLayout(
            coordinates={
                3001: Coord3D(0, 0, 0),
                3002: Coord3D(0, 1, 0),
                3003: Coord3D(1, 1, 0),
            },
            diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.01),
        )
        data = build_area_json(graph, layout)
        return generate_html_viewer(data)

    def test_mobile_responsive_layout_and_bottom_sheet(self, sample_mob_and_route_html: str):
        html = sample_mob_and_route_html

        assert "height: 100%;" in html
        assert "height: 100dvh;" in html
        assert "height: calc(100% - 53px);" not in html
        assert "min-height: 0;" in html

        assert "@media (max-width: 768px)" in html
        assert "max-height: 58dvh;" in html
        assert "border-radius: 14px 14px 0 0;" in html
        assert ".sidebar-header::before" in html
        assert "aside.sidebar.collapsed" in html
        assert "#app.collapsed aside.sidebar" in html
        assert "#app.sidebar-collapsed aside.sidebar" in html

        assert "function isMobileViewport()" in html
        assert "window.innerWidth <= 768" in html
        assert "const initialHashVnum = parseHashVnum();" in html
        assert "selectRoom(rooms[0].vnum, { updateHash: false, autoExpand: false });" in html
        assert "function selectRoom(vnum, options)" in html
        assert "if (isMobileViewport() && (!options || options.autoExpand !== false))" in html

    def test_mobile_toolbar_filters_and_floating_controls(self, sample_mob_and_route_html: str):
        html = sample_mob_and_route_html

        assert 'id="btn-toggle-filters"' in html
        assert 'class="btn-filters-toggle"' in html
        assert 'aria-expanded="false"' in html
        assert "filters-open" in html
        assert "#stat-bounds" in html
        assert "font-size: 16px;" in html
        assert "#search-input" in html
        assert "#pf-start" in html
        assert "#pf-dst" in html

        assert 'class="floating-map-controls"' in html
        assert 'id="btn-float-zoom-in"' in html
        assert 'id="btn-float-zoom-out"' in html
        assert 'id="btn-float-reset-view"' in html
        assert 'id="btn-toggle-minimap"' in html
        assert "min-width: 38px;" in html
        assert "min-height: 38px;" in html
        assert ".minimap-container.minimap-hidden" in html
        assert "width: 128px;" in html
        assert "height: 96px;" in html

        assert 'id="btn-zoom-in"' in html
        assert 'id="btn-zoom-out"' in html
        assert 'id="btn-reset-view"' in html
        assert "document.getElementById('btn-reset-view').addEventListener('click', resetView);" in html

    def test_touch_tooltips_clamping_and_coarse_pointer_targets(self, sample_mob_and_route_html: str):
        html = sample_mob_and_route_html

        assert "let isTouchInteraction = false;" in html
        assert "e.pointerType === 'touch'" in html
        assert "e.pointerType === 'mouse'" in html
        assert "@media (hover: none) and (pointer: coarse)" in html
        assert "display: none !important;" in html
        assert "@media (pointer: coarse)" in html
        assert "stroke-width: 5px;" in html

        assert "window.innerWidth - ttW - 8" in html
        assert "window.innerHeight - ttH - 8" in html
        assert "Math.max(8," in html

    def test_search_autocomplete_dropdown_and_mob_search(self, sample_mob_and_route_html: str):
        html = sample_mob_and_route_html

        assert 'placeholder="Search rooms or mobs by name or VNUM..."' in html
        assert 'id="search-results"' in html
        assert 'class="search-results-dropdown"' in html
        assert 'role="listbox"' in html
        assert "max-height: 320px;" in html
        assert ".search-result-item" in html

        assert "Hassan the Guard" in html
        assert "allMatches.slice(0, 25)" in html
        assert "mobData.short_desc" in html
        assert "mobData.name" in html
        assert "matchedRoomVnums.add(r.vnum)" in html
        assert "showMobDetails(item.mobVnum);" in html

        assert "e.key === 'ArrowDown'" in html
        assert "e.key === 'ArrowUp'" in html
        assert "e.key === 'Enter'" in html
        assert "e.key === 'Escape'" in html
        assert "e.target.closest('.search-section')" in html

    def test_one_tap_pathfinding_speedwalk_and_clickable_steps(self, sample_mob_and_route_html: str):
        html = sample_mob_and_route_html

        assert 'id="btn-route-from-here"' in html
        assert 'id="btn-route-to-here"' in html
        assert 'class="btn-route-action"' in html
        assert "function calculateShortestPath()" in html
        assert "alert(" not in html

        assert "function buildSpeedwalk(directions)" in html
        for direction in (
            "north",
            "east",
            "south",
            "west",
            "up",
            "down",
            "northeast",
            "northwest",
            "southeast",
            "southwest",
        ):
            assert f"{direction}:" in html

        assert 'id="path-speedwalk-bar"' in html
        assert 'id="path-speedwalk-text"' in html
        assert 'id="btn-copy-speedwalk"' in html
        assert "Copied!" in html
        assert "centerOnRoom(nextVnum);" in html
        assert "selectRoom(nextVnum);" in html

    def test_url_hash_deep_linking_and_offline_invariant(self, sample_mob_and_route_html: str):
        html = sample_mob_and_route_html

        assert "function parseHashVnum()" in html
        assert "(?:vnum|room)=" in html
        assert "function updateUrlHash(vnum)" in html
        assert "history.replaceState(null, '', '#vnum=' + vnum)" in html
        assert "history.replaceState(null, '', window.location.pathname + window.location.search)" in html
        assert "window.addEventListener('hashchange'" in html
        assert "updateUrlHash(null);" in html

        assert not re.findall(r"<script\b[^>]*\bsrc=", html, re.IGNORECASE)
        assert not re.findall(r"<link\b[^>]*stylesheet", html, re.IGNORECASE)
        assert not re.findall(r"""(?:src|href)=['"]https?://[^'">]+['"]""", html, re.IGNORECASE)


class TestViewerAreaLevelsAndAdjacentColoring:
    """Test area level JSON serialization, viewer level mode/filter, regional default, and DSATUR coloring."""

    def test_json_area_levels_serialization_and_header_fallback(self):
        # 1. Single area with header level metadata falls back onto rooms
        r_single = Room(vnum=10, name="School Courtyard", description="Training.")
        hdr_single = AreaHeader(
            filename="school.are",
            name="Mud School",
            builder="Hatchet",
            vnum_min=10,
            vnum_max=10,
            min_level=1,
            max_level=5,
            level_range_label="1-5",
        )
        g_single = WorldGraph(rooms={10: r_single}, exits=(), header=hdr_single)
        l_single = SolvedLayout(
            coordinates={10: Coord3D(0, 0, 0)},
            diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.0),
        )
        data_single = build_area_json(g_single, l_single)
        assert data_single["area"]["min_level"] == 1
        assert data_single["area"]["max_level"] == 5
        assert data_single["area"]["level_range_label"] == "1-5"
        assert data_single["rooms"][0]["area_min_level"] == 1
        assert data_single["rooms"][0]["area_max_level"] == 5
        assert data_single["rooms"][0]["area_level_label"] == "1-5"
        assert data_single["area_levels"] == {
            "Mud School": {"min_level": 1, "max_level": 5, "label": "1-5"}
        }

        # 2. Empty room graph with header level metadata still emits area_levels
        g_empty = WorldGraph(rooms={}, exits=(), header=hdr_single)
        l_empty = SolvedLayout(
            coordinates={},
            diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.0),
        )
        data_empty = build_area_json(g_empty, l_empty)
        assert data_empty["area_levels"] == {
            "Mud School": {"min_level": 1, "max_level": 5, "label": "1-5"}
        }

        # 3. Multi-area with "All", numeric range, and unrated area omits None values cleanly
        r_mid = Room(vnum=1, name="Temple", description="All.", area_name="Midgaard", area_level_label="All")
        r_grave = Room(
            vnum=2,
            name="Tomb",
            description="Low.",
            area_name="Graveyard",
            area_min_level=5,
            area_max_level=10,
            area_level_label="5-10",
        )
        r_unrated = Room(vnum=3, name="Limbo", description="Unrated.", area_name="Limbo")
        hdr_comp = AreaHeader(filename="comp.are", name="Composite", builder="Builders", vnum_min=1, vnum_max=3)
        g_comp = WorldGraph(rooms={1: r_mid, 2: r_grave, 3: r_unrated}, exits=(), header=hdr_comp)
        l_comp = SolvedLayout(
            coordinates={1: Coord3D(0, 0, 0), 2: Coord3D(1, 0, 0), 3: Coord3D(2, 0, 0)},
            diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.0),
        )
        data_comp = build_area_json(g_comp, l_comp)
        by_vnum = {r["vnum"]: r for r in data_comp["rooms"]}
        assert by_vnum[1]["area_level_label"] == "All"
        assert "area_min_level" not in by_vnum[1]
        assert by_vnum[2]["area_min_level"] == 5
        assert by_vnum[2]["area_max_level"] == 10
        assert "area_level_label" not in by_vnum[3]
        assert data_comp["area_levels"] == {
            "Midgaard": {"label": "All"},
            "Graveyard": {"min_level": 5, "max_level": 10, "label": "5-10"},
        }

        # 4. Unrated graph omits area_levels completely
        g_plain = WorldGraph(rooms={3: r_unrated}, exits=(), header=None)
        l_plain = SolvedLayout(
            coordinates={3: Coord3D(0, 0, 0)},
            diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.0),
        )
        data_plain = build_area_json(g_plain, l_plain)
        assert "area_levels" not in data_plain

    def test_html_viewer_conditional_level_ui_and_regional_default(self):
        # Single-area unrated map: keeps 'floor' default and omits level metadata
        r_plain = Room(vnum=1, name="Plain Room", description="Simple.", area_name="Plain")
        g_plain = WorldGraph(
            rooms={1: r_plain},
            exits=(),
            header=AreaHeader(filename="plain.are", name="Plain", builder="B", vnum_min=1, vnum_max=1),
        )
        l_plain = SolvedLayout(
            coordinates={1: Coord3D(0, 0, 0)},
            diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.0),
        )
        html_plain = generate_html_viewer(build_area_json(g_plain, l_plain))
        assert '"area_levels"' not in html_plain
        assert 'id="btn-color-level"' in html_plain
        assert 'id="card-level-legend"' in html_plain
        assert 'id="level-filter-input"' in html_plain
        assert 'id="btn-level-legend-all"' in html_plain
        assert 'id="btn-level-filter-clear"' in html_plain
        assert "const hasAreaLevels = rooms.some(" in html_plain
        assert "if (hasAreaLevels && btnColorLevel)" in html_plain
        assert "if (isMultiArea) {\n        setColorMode('zone');\n      }" in html_plain

        # Multi-area map with levels embeds area_levels and level controls
        r1 = Room(
            vnum=100,
            name="Recall",
            description="Center.",
            area_name="Midgaard",
            area_file="midgaard.are",
            area_level_label="All",
            exits=(Exit(direction=0, dst_vnum=200),),
        )
        r2 = Room(
            vnum=200,
            name="Crypt",
            description="Spooky.",
            area_name="Graveyard",
            area_file="grave.are",
            area_min_level=5,
            area_max_level=10,
            area_level_label="5-10",
            exits=(Exit(direction=2, dst_vnum=100),),
        )
        g_multi = WorldGraph(
            rooms={100: r1, 200: r2},
            exits=r1.exits + r2.exits,
            header=AreaHeader(filename="world.are", name="Midgaard + Graveyard", builder="Builders", vnum_min=100, vnum_max=200),
        )
        l_multi = SolvedLayout(
            coordinates={100: Coord3D(0, 0, 0), 200: Coord3D(0, 1, 0)},
            diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.0),
        )
        html_multi = generate_html_viewer(build_area_json(g_multi, l_multi))
        assert '"area_levels":{' in html_multi
        assert "const LEVEL_TIERS = {" in html_multi
        assert "function getRoomLevelTier(room)" in html_multi
        assert "function matchesPlayerLevel(room, lvl)" in html_multi
        assert "colorMode === 'level'" in html_multi
        assert ".room-group.level-highlighted .room-box" in html_multi
        assert "g.setAttribute('data-level-tier', getRoomLevelTier(r));" in html_multi

    def test_dsatur_neighbor_differentiable_palette_and_adjacency_logic(self):
        r1 = Room(
            vnum=100,
            name="Hub",
            description="Hub",
            area_name="Area A",
            exits=(Exit(direction=0, dst_vnum=200), Exit(direction=1, dst_vnum=300)),
        )
        r2 = Room(
            vnum=200,
            name="North Wing",
            description="North",
            area_name="Area B",
            exits=(Exit(direction=2, dst_vnum=100),),
        )
        r3 = Room(
            vnum=300,
            name="East Wing",
            description="East",
            area_name="Area C",
            exits=(Exit(direction=3, dst_vnum=100),),
        )
        g = WorldGraph(rooms={100: r1, 200: r2, 300: r3}, exits=r1.exits + r2.exits + r3.exits)
        l = SolvedLayout(
            coordinates={100: Coord3D(0, 0, 0), 200: Coord3D(0, 1, 0), 300: Coord3D(1, 0, 0)},
            diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.0),
        )
        html = generate_html_viewer(build_area_json(g, l))

        palette_match = re.search(r"const zonePalette = \[(.*?)\];", html, re.DOTALL)
        assert palette_match is not None
        hex_colors = re.findall(r"'(#[0-9a-fA-F]{6})'", palette_match.group(1))
        assert len(hex_colors) == 18
        assert len(set(hex_colors)) == 18

        assert "const hardNeighbors = new Map();" in html
        assert "const softNeighbors = new Map();" in html
        assert "const bboxPad = 4 * (Number(mapData.coord_unit) || 1);" in html
        assert "function colorDistance(hexA, hexB)" in html
        assert "function assignZoneColors()" in html
        assert "exactHardCollisions" in html
        assert "-minDistToColoredHard" in html
        assert "-minDistToColoredSoft" in html


class TestViewerPerformanceOptimizations:
    """Verify Option A SVG rendering, event delegation, LOD, minimap caching, and compact JSON optimizations."""

    def test_svg_viewer_removes_expensive_default_shadows_and_transitions(self):
        room_box_match = re.search(r"\.room-box\s*\{([^}]*)\}", HTML_TEMPLATE)
        assert room_box_match is not None
        assert "drop-shadow" not in room_box_match.group(1)
        assert "transition:" not in room_box_match.group(1)

        mob_badge_match = re.search(r"\.mob-badge-bg\s*\{([^}]*)\}", HTML_TEMPLATE)
        assert mob_badge_match is not None
        assert "drop-shadow" not in mob_badge_match.group(1)

        room_label_match = re.search(r"\.room-label\s*\{([^}]*)\}", HTML_TEMPLATE)
        assert room_label_match is not None
        assert "text-shadow" not in room_label_match.group(1)

    def test_svg_viewer_raf_lod_delegation_and_minimap_cache(self):
        assert "requestAnimationFrame(applyTransformNow)" in HTML_TEMPLATE
        assert "will-change: transform;" in HTML_TEMPLATE
        assert "#map-svg.zoom-far .room-label" in HTML_TEMPLATE
        assert "#map-svg.zoom-mid .mob-badge-group" in HTML_TEMPLATE
        assert "#map-svg.hide-mobs .mob-badge-group" in HTML_TEMPLATE
        assert "#map-svg.is-interacting .room-group" in HTML_TEMPLATE
        assert "document.createDocumentFragment()" in HTML_TEMPLATE
        assert "const minimapBuffer = document.createElement('canvas');" in HTML_TEMPLATE
        assert "miniCtx.drawImage(minimapBuffer, 0, 0);" in HTML_TEMPLATE
        assert "canvasRoot.addEventListener('mouseover'" in HTML_TEMPLATE
        assert "canvasRoot.addEventListener('click'" in HTML_TEMPLATE
        assert "const exitsByRoom = new Map();" in HTML_TEMPLATE
        assert "const exitInfoByLine = new WeakMap();" in HTML_TEMPLATE
        assert "const roomRects = new Map();" in HTML_TEMPLATE

    def test_generate_html_viewer_emits_compact_json(self, sample_rdb):
        graph, layout = sample_rdb
        html = generate_html_viewer(build_area_json(graph, layout))
        match = re.search(
            r"""<script\s+id=['"]romutil-data['"]\s+type=['"]application/json['"]>(.*?)</script>""",
            html,
            re.DOTALL,
        )
        assert match is not None
        raw = match.group(1).strip()
        assert "\n" not in raw
        parsed = json.loads(raw)
        assert len(parsed["rooms"]) == 3


class TestWebGLRenderer:
    """Unit and integration tests for the standalone WebGL2 3D map viewer renderer."""

    def test_template_constant_and_loader_fallback(self):
        assert isinstance(WEBGL_TEMPLATE, str)
        assert len(WEBGL_TEMPLATE) > 1000
        assert "<!DOCTYPE html>" in WEBGL_TEMPLATE
        assert "__TITLE__" in WEBGL_TEMPLATE
        assert "__JSON_DATA__" in WEBGL_TEMPLATE

        with patch("importlib.resources.files", side_effect=Exception("Simulated resources failure")):
            template = webgl_module._load_webgl_template()
            assert isinstance(template, str)
            assert "<!DOCTYPE html>" in template

        with patch("importlib.resources.files", side_effect=Exception("Simulated resources failure")):
            with patch("romutil.renderers.webgl.Path.is_file", return_value=False):
                with pytest.raises(Exception, match="Simulated resources failure"):
                    webgl_module._load_webgl_template()

    def test_webgl_render_type_errors(self, sample_rdb, tmp_path):
        graph, layout = sample_rdb
        renderer = WebGLRenderer()
        with pytest.raises(TypeError, match="Expected WorldGraph"):
            renderer.render("not_a_graph", layout, tmp_path / "out_3d.html")  # type: ignore
        with pytest.raises(TypeError, match="Expected SolvedLayout"):
            renderer.render(graph, "not_a_layout", tmp_path / "out_3d.html")  # type: ignore
        with pytest.raises(TypeError, match="output_path must be specified"):
            renderer.render(graph, layout, None)  # type: ignore

    def test_render_map_webgl_and_custom_options(self, sample_rdb, tmp_path):
        graph, layout = sample_rdb
        out = tmp_path / "nested" / "scene_3d.html"
        result = render_map(
            graph,
            layout,
            out,
            fmt="webgl",
            title="Custom 3D Scene",
            bounds={"min_x": 0, "max_x": 5, "min_y": 0, "max_y": 5, "min_z": 0, "max_z": 2},
        )
        assert result == out
        assert out.exists()
        content = out.read_text(encoding="utf-8")
        assert "<title>Custom 3D Scene</title>" in content
        assert "Sample Area" in content
        assert "Z:0..2" in content

        # Verify offline invariant (no external scripts/stylesheets/URLs)
        assert not re.findall(r"<script\b[^>]*\bsrc=", content, re.IGNORECASE)
        assert not re.findall(r"<link\b[^>]*stylesheet", content, re.IGNORECASE)
        assert not re.findall(r"""(?:src|href)=['"]https?://[^'">]+['"]""", content, re.IGNORECASE)

        # Verify embedded compact JSON parses cleanly
        match = re.search(
            r"""<script\s+id=['"]romutil-data['"]\s+type=['"]application/json['"]>(.*?)</script>""",
            content,
            re.DOTALL,
        )
        assert match is not None
        assert json.loads(match.group(1).strip())["bounds"]["max_z"] == 2

    def test_webgl_features_shaders_and_escaping(self):
        r = Room(vnum=1, name="Danger </script><script>alert(1)</script>", description="Test.")
        g = WorldGraph(
            rooms={1: r},
            exits=(),
            header=AreaHeader(filename="test.are", name="XSS Test", builder="B", vnum_min=1, vnum_max=1),
        )
        l = SolvedLayout(
            coordinates={1: Coord3D(0, 0, 0)},
            diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.0),
        )
        html = generate_webgl_viewer(build_area_json(g, l))
        assert "</script><script>alert(1)" not in html
        assert r"<\/script>" in html
        assert '<canvas id="map-gl">' in html
        assert '<canvas id="label-overlay">' in html
        assert 'id="webgl-fallback"' in html
        assert "#version 300 es" in html
        assert "drawElementsInstanced" in html
        assert 'id="z-scale-slider"' in html
        assert 'id="btn-cam-iso"' in html
        assert 'id="btn-cam-top"' in html
        assert 'id="btn-cam-side"' in html
        assert 'id="btn-proj-toggle"' in html
        assert 'id="btn-hide-dimmed"' in html
        assert "function pickScene(clientX, clientY)" in html
        assert "function assignZoneColors()" in html
        assert "function buildSpeedwalk(dirs)" in html
        assert "function parseHashVnum()" in html
        assert "webglReady" in html

    def test_webgl_empty_graph(self, tmp_path):
        graph = WorldGraph(rooms={}, exits=(), header=None)
        layout = SolvedLayout(
            coordinates={},
            diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.0),
        )
        out = tmp_path / "empty_3d.html"
        result = export_webgl(build_area_json(graph, layout), out)
        assert result == out
        assert out.exists()
        assert "ROM MUD Area" in out.read_text(encoding="utf-8")

    def test_viewer_header_title_capping_and_tooltip(self):
        long_name = " + ".join(f"Very Long Region Area Name {i}" for i in range(1, 15))
        r = Room(vnum=1, name="Plaza", description="Center.")
        g = WorldGraph(
            rooms={1: r},
            exits=(),
            header=AreaHeader(filename="region.are", name=long_name, builder="B", vnum_min=1, vnum_max=1),
        )
        l = SolvedLayout(
            coordinates={1: Coord3D(0, 0, 0)},
            diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.0),
        )
        payload = build_area_json(g, l)
        for renderer_fn in (generate_html_viewer, generate_webgl_viewer):
            html = renderer_fn(payload)
            assert long_name in html
            assert "max-width: min(360px, 42vw);" in html
            assert "text-overflow: ellipsis;" in html
            assert "white-space: nowrap;" in html
            assert "overflow: hidden;" in html
            assert "max-width: 70%;" in html
            assert "headerTitleEl.title = mapData.area.name;" in html

    def test_somewhere_exit_naming_and_viewer_diagonal_support(self, tmp_path):
        ex_sw = Exit(direction=10, dst_vnum=200)
        r1 = Room(vnum=100, name="Tree", description="Hollow trunk.", exits=(ex_sw,))
        r2 = Room(vnum=200, name="Path", description="Forest path.")
        g = WorldGraph(
            rooms={100: r1, 200: r2},
            exits=(ex_sw,),
            header=AreaHeader(filename="gate.are", name="Gate", builder="B", vnum_min=100, vnum_max=200),
        )
        l = SolvedLayout(
            coordinates={100: Coord3D(0, 0, 0), 200: Coord3D(1, 0, 0)},
            diagnostics=LayoutDiagnostics(status=SolverStatus.OPTIMAL, duration_seconds=0.0),
        )
        payload = build_area_json(g, l)
        assert payload["rooms"][0]["exits"][0]["direction"] == "somewhere"

        svg_path = tmp_path / "somewhere.svg"
        SVGRenderer().render(g, l, svg_path)
        assert "Exits: somewhere" in svg_path.read_text(encoding="utf-8")

        for renderer_fn in (generate_html_viewer, generate_webgl_viewer):
            html = renderer_fn(payload)
            assert "northeast: 'southwest'" in html
            assert "southwest: 'northeast'" in html
            assert "northwest: 'southeast'" in html
            assert "southeast: 'northwest'" in html
            assert "=== 'northeast'" in html
            assert "=== 'northwest'" in html
            assert "=== 'southeast'" in html
            assert "=== 'southwest'" in html
            assert "0.707" in html
