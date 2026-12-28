import json
from pathlib import Path
import re
import subprocess
import sys
from unittest.mock import patch
import xml.etree.ElementTree as ET
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Validation Helper Functions
# ---------------------------------------------------------------------------

def validate_svg_file(svg_path: Path) -> ET.Element:
    """Parses an SVG file, verifies root tag and basic attributes, returns root element."""
    if not svg_path.exists():
        raise FileNotFoundError(f"SVG file not found: {svg_path}")
    tree = ET.parse(svg_path)
    root = tree.getroot()
    tag_clean = root.tag.split("}")[-1] if "}" in root.tag else root.tag
    if tag_clean.lower() != "svg":
        raise ValueError(f"Root element is <{root.tag}>, expected <svg>")
    return root


def validate_svg_content(content: str) -> ET.Element:
    """Parses an SVG string and verifies root tag, returns root element."""
    root = ET.fromstring(content)
    tag_clean = root.tag.split("}")[-1] if "}" in root.tag else root.tag
    if tag_clean.lower() != "svg":
        raise ValueError(f"Root element is <{root.tag}>, expected <svg>")
    return root


def validate_html_viewer_file(html_path: Path) -> dict:
    """Validates structure and zero-dependency invariant of an HTML viewer file."""
    if not html_path.exists():
        raise FileNotFoundError(f"HTML file not found: {html_path}")
    content = html_path.read_text(encoding="utf-8")
    return validate_html_viewer_content(content)


def validate_html_viewer_content(content: str) -> dict:
    """Validates structure and zero-dependency invariant of HTML viewer content.

    Returns the parsed embedded room database JSON dictionary.
    """
    if "<!DOCTYPE html>" not in content and "<!doctype html>" not in content:
        raise ValueError("Missing <!DOCTYPE html> declaration")
    if "<html" not in content or "</html>" not in content:
        raise ValueError("Malformed HTML: missing <html> tags")

    # Security / Offline Invariant: Zero external scripts or stylesheets
    for tag in re.findall(r"<script\b[^>]*>", content, re.IGNORECASE):
        if "src=" in tag.lower():
            raise ValueError(f"Forbidden external script tag: {tag}")

    for tag in re.findall(r"<link\b[^>]*>", content, re.IGNORECASE):
        if "stylesheet" in tag.lower():
            raise ValueError(f"Forbidden external stylesheet tag: {tag}")

    external_urls = re.findall(r"""(?:src|href)=['"]https?://[^'">]+['"]""", content, re.IGNORECASE)
    if external_urls:
        raise ValueError(f"Forbidden external resource URLs found: {external_urls}")

    if not re.search(r"""<svg\b[^>]*id=['"]map-svg['"]""", content) and "<svg" not in content:
        raise ValueError("Missing SVG map element in HTML viewer")
    if not re.search(r"""<canvas\b[^>]*id=['"]minimap['"]""", content):
        raise ValueError("Missing minimap canvas element in HTML viewer")

    # Extract and parse embedded JSON data
    match = re.search(
        r"""<script\s+id=['"]romutil-data['"]\s+type=['"]application/json['"]>(.*?)</script>""",
        content,
        re.DOTALL,
    )
    if not match:
        raise ValueError("Missing embedded romutil-data JSON script tag")

    raw_json = match.group(1).strip()
    data = json.loads(raw_json)
    if not isinstance(data, dict):
        raise ValueError("Embedded JSON payload is not a dictionary")
    for key in ("area", "bounds", "rooms"):
        if key not in data:
            raise ValueError(f"Missing required key '{key}' in embedded JSON payload")

    return data


def validate_webgl_viewer_file(html_path: Path) -> dict:
    """Validates structure and zero-dependency invariant of a WebGL2 3D viewer file."""
    if not html_path.exists():
        raise FileNotFoundError(f"WebGL viewer file not found: {html_path}")
    return validate_webgl_viewer_content(html_path.read_text(encoding="utf-8"))


def validate_webgl_viewer_content(content: str) -> dict:
    """Validates structure and zero-dependency invariant of WebGL2 3D HTML viewer content."""
    if "<!DOCTYPE html>" not in content and "<!doctype html>" not in content:
        raise ValueError("Missing <!DOCTYPE html> declaration")
    if "<html" not in content or "</html>" not in content:
        raise ValueError("Malformed HTML: missing <html> tags")

    for tag in re.findall(r"<script\b[^>]*>", content, re.IGNORECASE):
        if "src=" in tag.lower():
            raise ValueError(f"Forbidden external script tag: {tag}")

    for tag in re.findall(r"<link\b[^>]*>", content, re.IGNORECASE):
        if "stylesheet" in tag.lower():
            raise ValueError(f"Forbidden external stylesheet tag: {tag}")

    external_urls = re.findall(r"""(?:src|href)=['"]https?://[^'">]+['"]""", content, re.IGNORECASE)
    if external_urls:
        raise ValueError(f"Forbidden external resource URLs found: {external_urls}")

    if not re.search(r"""<canvas\b[^>]*id=['"]map-gl['"]""", content):
        raise ValueError("Missing WebGL2 canvas element (#map-gl) in 3D viewer")
    if not re.search(r"""<canvas\b[^>]*id=['"]label-overlay['"]""", content):
        raise ValueError("Missing label overlay canvas (#label-overlay) in 3D viewer")

    match = re.search(
        r"""<script\s+id=['"]romutil-data['"]\s+type=['"]application/json['"]>(.*?)</script>""",
        content,
        re.DOTALL,
    )
    if not match:
        raise ValueError("Missing embedded romutil-data JSON script tag")

    data = json.loads(match.group(1).strip())
    if not isinstance(data, dict):
        raise ValueError("Embedded JSON payload is not a dictionary")
    for key in ("area", "bounds", "rooms"):
        if key not in data:
            raise ValueError(f"Missing required key '{key}' in embedded JSON payload")

    return data


# ---------------------------------------------------------------------------
# Test Suites
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sample_gallery_artifacts(tmp_path_factory):
    """Dynamically generates sample SVG maps and HTML viewer into an ephemeral directory."""
    out_dir = tmp_path_factory.mktemp("gallery")
    fixture_area = REPO_ROOT / "tests" / "fixtures" / "areas" / "smurf.are"
    outbase = out_dir / "smurf"

    # Generate split-level SVGs
    subprocess.run(
        [sys.executable, "-m", "romutil.cli", str(fixture_area), "-outbase", str(outbase), "--split-levels"],
        check=True,
        capture_output=True,
        cwd=str(REPO_ROOT),
    )
    # Generate standalone HTML viewer
    subprocess.run(
        [sys.executable, "-m", "romutil.cli", str(fixture_area), "-outbase", str(outbase), "--format", "html"],
        check=True,
        capture_output=True,
        cwd=str(REPO_ROOT),
    )
    return out_dir


@pytest.mark.slow
@pytest.mark.integration
class TestGalleryAssetsGeneration:
    """Verifies that map and viewer artifacts are dynamically generated with correct outputs."""

    def test_dynamic_generation_creates_expected_files(self, sample_gallery_artifacts):
        assert (sample_gallery_artifacts / "smurf_z0.svg").exists()
        assert (sample_gallery_artifacts / "smurf.html").exists()

    def test_pages_builder_discovery_and_index_generation(self, tmp_path):
        from scripts.build_pages import (
            SHOWCASE_AREAS,
            SMAUG_SHOWCASE_AREAS,
            _CAMELOT_FILES,
            _DARKHAVEN_REGION_FILES,
            _DETTA_REGION_FILES,
            _KAAN_CONTINENT_FILES,
            _MIDGAARD_REGION_FILES,
            _SANCTUS_FILES,
            _TBAMUD_MIDGAARD_REGION_FILES,
            generate_index_html,
            resolve_candidate_areas,
        )
        from tests.conftest import require_showcase_area_dir

        quickmud_dir = require_showcase_area_dir(
            "quickmud", (*SHOWCASE_AREAS, *_MIDGAARD_REGION_FILES)
        )
        smaug_dir = require_showcase_area_dir(
            "smaugfuss", (*SMAUG_SHOWCASE_AREAS, *_DARKHAVEN_REGION_FILES)
        )

        tbamud_dir = require_showcase_area_dir(
            "tbamud",
            (
                *_TBAMUD_MIDGAARD_REGION_FILES,
                *_KAAN_CONTINENT_FILES,
                *_CAMELOT_FILES,
                *_DETTA_REGION_FILES,
                *_SANCTUS_FILES,
            ),
        )

        candidates = resolve_candidate_areas()
        assert len(candidates) == 17
        tba_comp = [c for c in candidates if c[0] == "tbaMUD / Composite"]
        assert {c[1] for c in tba_comp} == {
            "tbamud_midgaard_region",
            "kaan_continent",
            "camelot",
            "detta_region",
            "sanctus",
        }
        assert len(_TBAMUD_MIDGAARD_REGION_FILES) == 36
        for required_zone in (
            "50.wld",
            "51.wld",
            "52.wld",
            "53.wld",
            "120.wld",
            "70.wld",
            "71.wld",
            "72.wld",
            "73.wld",
            "186.wld",
        ):
            assert required_zone in _TBAMUD_MIDGAARD_REGION_FILES
        for c in tba_comp:
            assert isinstance(c[2], list) and all(p.parent == tbamud_dir and p.is_file() for p in c[2])
            if c[1] == "tbamud_midgaard_region":
                tba_mid_names = {p.name for p in c[2]}
                assert len(tba_mid_names) == 36
                assert {
                    "50.wld",
                    "51.wld",
                    "52.wld",
                    "53.wld",
                    "120.wld",
                    "70.wld",
                    "71.wld",
                    "72.wld",
                    "73.wld",
                    "186.wld",
                }.issubset(tba_mid_names)
        candidate_names = {c[1] for c in candidates}
        assert candidate_names == {
            "tbamud_midgaard_region",
            "kaan_continent",
            "camelot",
            "detta_region",
            "sanctus",
            "astral",
            "darkhaven_region",
            "darkhaven_region_hints",
            "galaxy",
            "gallery",
            "midgaard_region",
            "midgaard_region_hints",
            "midgaard_region_scaled",
            "newgate",
            "nirvana",
            "school",
            "unholy",
        }

        expected_region_files = [
            "midgaard.are",
            "hood.are",
            "grave.are",
            "mobfact.are",
            "moria.are",
            "midennir.are",
            "haon.are",
            "shire.are",
            "sewer.are",
            "plains.are",
            "ofcol.are",
            "ofcol2.are",
            "valley.are",
            "olympus.are",
            "dwarven.are",
            "daycare.are",
            "catacomb.are",
            "arachnos.are",
            "marsh.are",
            "trollden.are",
            "newthalos.are",
            "chapel.are",
            "tohell.are",
            "smurf.are",
            "gnome.are",
            "grove.are",
            "thalos.are",
            "canyon.are",
            "wyvern.are",
            "drow.are",
            "mahntor.are",
            "eastern.are",
            "mega1.are",
            "pyramid.are",
            "redferne.are",
            "dylan.are",
            "air.are",
            "hitower.are",
            "draconia.are",
        ]

        # Verify individual showcase zones exclude areas covered by midgaard_region
        single_candidates = [c for c in candidates if c[0] == "ROM 2.4 / QuickMUD"]
        assert len(single_candidates) == 4
        assert {c[2].name for c in single_candidates}.isdisjoint(expected_region_files)
        for cat, name, path, is_dir in single_candidates:
            assert isinstance(path, Path)
            assert path.parent == quickmud_dir and path.is_file()
            assert not is_dir

        # Verify SmaugFUSS standalone and composite showcase entries resolve strictly from the SmaugFUSS source dir
        expected_smaug_files = [
            "newdark.are",
            "midennir.are",
            "haon.are",
            "grave.are",
            "pixie.are",
            "sewer.are",
            "chapel.are",
            "dwarven.are",
            "daycare.are",
            "grove.are",
            "redferne.are",
            "srefuge.are",
            "manor.are",
            "newacad.are",
            "export.are",
        ]
        smaug_single = [c for c in candidates if c[0] == "SmaugFUSS"]
        assert len(smaug_single) == 3
        assert {c[1] for c in smaug_single} == {"gallery", "newgate", "unholy"}
        assert {c[2].name for c in smaug_single}.isdisjoint(expected_smaug_files)
        for cat, name, path, is_dir in smaug_single:
            assert isinstance(path, Path)
            assert path.parent == smaug_dir and path.is_file()
            assert not is_dir

        smaug_comp = [c for c in candidates if c[0] == "SmaugFUSS / Composite"]
        assert len(smaug_comp) == 2
        smaug_by_name = {c[1]: c for c in smaug_comp}
        for excluded in ("astral.are", "gallery.are", "unholy.are", "newgate.are", "plains.are", "limbo.are"):
            assert excluded not in expected_smaug_files
        for slug, expected_rels in (
            ("darkhaven_region", ()),
            (
                "darkhaven_region_hints",
                (REPO_ROOT / "examples/relationships/darkhaven_region.json",),
            ),
        ):
            entry = smaug_by_name[slug]
            assert isinstance(entry[2], list)
            assert [p.name for p in entry[2]] == expected_smaug_files
            assert all(p.parent == smaug_dir and p.is_file() for p in entry[2])
            assert not entry[3]
            assert entry.relationships == expected_rels
            assert all(p.is_file() for p in entry.relationships)

        # Verify composite showcase clusters
        comp_candidates = [c for c in candidates if c[0] == "ROM 2.4 / Composite"]
        assert len(comp_candidates) == 3
        comp_by_name = {c[1]: c for c in comp_candidates}
        assert "midgaard_region" in comp_by_name
        assert "midgaard_region_hints" in comp_by_name
        assert "midgaard_region_scaled" in comp_by_name
        for slug, expected_scales, expected_rels in (
            ("midgaard_region", None, ()),
            (
                "midgaard_region_hints",
                None,
                (REPO_ROOT / "examples/relationships/midgaard_region.json",),
            ),
            ("midgaard_region_scaled", "1:1:2", ()),
        ):
            cat, name, paths, is_dir = comp_by_name[slug][:4]
            assert isinstance(paths, list)
            assert len(paths) == 39
            discovered_names = [p.name for p in paths]
            assert "mirror.are" not in discovered_names
            assert "dream.are" not in discovered_names
            assert "nirvana.are" not in discovered_names
            assert "astral.are" not in discovered_names
            assert "galaxy.are" not in discovered_names
            assert discovered_names == expected_region_files
            for wing_file in (
                "plains.are",
                "ofcol2.are",
                "valley.are",
                "olympus.are",
                "dwarven.are",
                "catacomb.are",
                "arachnos.are",
                "marsh.are",
                "trollden.are",
                "newthalos.are",
                "chapel.are",
                "tohell.are",
                "smurf.are",
                "gnome.are",
                "grove.are",
                "thalos.are",
                "canyon.are",
                "wyvern.are",
                "drow.are",
                "mahntor.are",
                "eastern.are",
                "mega1.are",
                "pyramid.are",
                "redferne.are",
                "dylan.are",
                "air.are",
                "hitower.are",
                "draconia.are",
            ):
                assert wing_file in discovered_names
            assert all(p.is_file() for p in paths)
            assert not is_dir
            assert comp_by_name[slug].solver_timeout is None
            assert comp_by_name[slug].terrain_scales == expected_scales
            assert comp_by_name[slug].relationships == expected_rels
            assert all(p.is_file() for p in comp_by_name[slug].relationships)

        dummy_rendered = [
            ("ROM 2.4 / QuickMUD", "smurf", 1.23),
            ("ROM 2.4 / Composite", "midgaard_region", 45.67),
        ]

        # Case 1: Asset files do not exist -> verify 'N/A' fallback is emitted
        generate_index_html(dummy_rendered, tmp_path)
        index_file = tmp_path / "index.html"
        assert index_file.exists()
        content_missing = index_file.read_text(encoding="utf-8")
        assert "ROMUtil Map Directory" in content_missing
        assert "<th>Solve Time</th>" in content_missing
        assert "ROM 2.4 / QuickMUD" in content_missing
        assert "ROM 2.4 / Composite" in content_missing
        assert "smurf" in content_missing
        assert "midgaard_region" in content_missing
        assert "<td><code>1.23s</code></td>" in content_missing
        assert "<td><code>45.67s</code></td>" in content_missing
        assert "N/A" in content_missing
        assert '<a href="smurf.html">' not in content_missing
        assert '<a href="midgaard_region.html">' not in content_missing

        # Case 2: Asset files exist -> verify valid <a href= links, solve times, and 'N/A' is absent
        (tmp_path / "smurf.html").write_text("<!DOCTYPE html><html><body>viewer</body></html>", encoding="utf-8")
        (tmp_path / "smurf_3d.html").write_text("<!DOCTYPE html><html><body>3d</body></html>", encoding="utf-8")
        (tmp_path / "smurf0.svg").write_text("<svg></svg>", encoding="utf-8")
        (tmp_path / "midgaard_region.html").write_text("<!DOCTYPE html><html><body>viewer</body></html>", encoding="utf-8")
        (tmp_path / "midgaard_region_3d.html").write_text("<!DOCTYPE html><html><body>3d</body></html>", encoding="utf-8")
        (tmp_path / "midgaard_region0.svg").write_text("<svg></svg>", encoding="utf-8")
        generate_index_html(dummy_rendered, tmp_path)
        content_present = index_file.read_text(encoding="utf-8")
        assert "<th>Solve Time</th>" in content_present
        assert "<th>3D Viewer</th>" in content_present
        assert "<td><code>1.23s</code></td>" in content_present
        assert "<td><code>45.67s</code></td>" in content_present
        assert '<a href="smurf.html">Interactive Viewer</a>' in content_present
        assert '<a href="smurf_3d.html">3D Viewer</a>' in content_present
        assert '<a href="smurf0.svg">SVG Map</a>' in content_present
        assert '<a href="midgaard_region.html">Interactive Viewer</a>' in content_present
        assert '<a href="midgaard_region_3d.html">3D Viewer</a>' in content_present
        assert '<a href="midgaard_region0.svg">SVG Map</a>' in content_present
        assert "N/A" not in content_present

        # Case 2b: Fallback to <name>.svg when <name>0.svg is not present
        (tmp_path / "smurf0.svg").unlink()
        (tmp_path / "smurf.svg").write_text("<svg></svg>", encoding="utf-8")
        generate_index_html(dummy_rendered, tmp_path)
        content_single_svg = index_file.read_text(encoding="utf-8")
        assert '<a href="smurf.svg">SVG Map</a>' in content_single_svg
        assert "N/A" not in content_single_svg

        # Case 3: Missing solve time emits 'N/A' in timing column
        dummy_no_time = [("ROM 2.4 / QuickMUD", "smurf")]
        generate_index_html(dummy_no_time, tmp_path)
        content_no_time = index_file.read_text(encoding="utf-8")
        assert "<td>N/A</td>" in content_no_time

    def test_showcase_area_discovery_retires_dialect_fixtures(self):
        from scripts.build_pages import resolve_candidate_areas
        candidates = resolve_candidate_areas()
        discovered_names = {c[1] for c in candidates}
        retired_fixtures = {"ackmud", "anatolia", "circlemud", "circle_world", "envy20", "merc22", "rom24", "smaug"}
        assert discovered_names.isdisjoint(retired_fixtures)
        for cat, name, path, is_dir in candidates:
            assert cat in (
                "ROM 2.4 / QuickMUD",
                "ROM 2.4 / Composite",
                "SmaugFUSS",
                "SmaugFUSS / Composite",
                "tbaMUD / Composite",
            )
            if isinstance(path, list):
                assert all(p.is_file() for p in path)
            else:
                assert path.is_file()
            assert not is_dir

    def test_curated_showcase_areas_parsing_and_integrity(self):
        from romutil.parser import parse_file
        areas_dir = REPO_ROOT / "tests" / "fixtures" / "areas"
        expected_counts = {
            "arachnos.are": 56,
            "chapel.are": 67,
            "midgaard.are": 143,
            "newthalos.are": 257,
            "school.are": 59,
            "shire.are": 58,
            "smurf.are": 29,
        }
        for filename, min_rooms in expected_counts.items():
            area_path = areas_dir / filename
            assert area_path.is_file(), f"Missing bundled showcase area: {filename}"
            area = parse_file(str(area_path))
            assert len(area.rooms) >= min_rooms, f"{filename} has {len(area.rooms)} rooms, expected >={min_rooms}"

    def test_quickmud_env_override(self, tmp_path, monkeypatch):
        from scripts.build_pages import resolve_candidate_areas
        custom_dir = tmp_path / "custom_qm"
        custom_dir.mkdir()
        school_src = REPO_ROOT / "tests" / "fixtures" / "areas" / "school.are"
        (custom_dir / "school.are").write_text(school_src.read_text(encoding="utf-8"), encoding="utf-8")

        monkeypatch.setenv("QUICKMUD_AREA_DIR", str(custom_dir))
        candidates = resolve_candidate_areas()
        assert any(c[1] == "school" and c[2].parent == custom_dir for c in candidates)

    def test_render_area_success(self, tmp_path):
        from scripts.build_pages import render_area
        fixture_path = REPO_ROOT / "tests" / "fixtures" / "areas" / "smurf.are"
        elapsed = render_area("smurf", fixture_path, is_dir=False, outdir=tmp_path)
        assert isinstance(elapsed, float)
        assert elapsed >= 0.0
        assert (tmp_path / "smurf.html").exists()
        assert (tmp_path / "smurf_3d.html").exists()
        assert (tmp_path / "smurf.svg").exists()
        validate_html_viewer_file(tmp_path / "smurf.html")
        validate_webgl_viewer_file(tmp_path / "smurf_3d.html")
        validate_svg_file(tmp_path / "smurf.svg")

    def test_render_area_failure_raises(self, tmp_path):
        from scripts.build_pages import render_area
        nonexistent = tmp_path / "nonexistent.are"
        with pytest.raises(RuntimeError, match="Failed to render"):
            render_area("nonexistent", nonexistent, is_dir=False, outdir=tmp_path)

        nonexistent_dir = tmp_path / "nonexistent_dir"
        with pytest.raises(RuntimeError, match="Failed to render"):
            render_area("nonexistent_dir", nonexistent_dir, is_dir=True, outdir=tmp_path)

        # Test failure during rendering execution
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = subprocess.CompletedProcess(
                args=[], returncode=1, stdout="", stderr="Simulated generation failure"
            )
            with pytest.raises(RuntimeError, match="Failed to render"):
                render_area("mock_area", tmp_path / "mock.are", is_dir=False, outdir=tmp_path)

    def test_render_area_invokes_cli_default_dynamic_timeout(self, tmp_path):
        from scripts.build_pages import render_area
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
            elapsed = render_area("test_area", tmp_path / "test.are", is_dir=False, outdir=tmp_path)
            assert isinstance(elapsed, float)

            mock_run.assert_called_once()
            cmd = mock_run.call_args[0][0]
            assert "--format" in cmd
            fmt_idx = cmd.index("--format")
            assert cmd[fmt_idx + 1] == "html,svg,webgl"
            # Default solver_timeout is None, omitting --solver-timeout to allow CLI dynamic scaling
            assert "--solver-timeout" not in cmd

    def test_render_area_invokes_cli_explicit_timeout(self, tmp_path):
        from scripts.build_pages import render_area
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
            elapsed = render_area("test_area", tmp_path / "test.are", is_dir=False, outdir=tmp_path, solver_timeout=180)
            assert isinstance(elapsed, float)

            mock_run.assert_called_once()
            cmd = mock_run.call_args[0][0]
            assert "--solver-timeout" in cmd
            timeout_idx = cmd.index("--solver-timeout")
            assert cmd[timeout_idx + 1] == "180"

    def test_render_area_circle_dir_invokes_cli_with_timeout(self, tmp_path):
        from scripts.build_pages import render_area
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
            render_area("circle_area", tmp_path / "circle_dir", is_dir=True, outdir=tmp_path, solver_timeout=42)

            mock_run.assert_called_once()
            cmd = mock_run.call_args[0][0]
            assert "--circle-dir" in cmd
            assert "--format" in cmd
            fmt_idx = cmd.index("--format")
            assert cmd[fmt_idx + 1] == "html,svg,webgl"
            assert "--solver-timeout" in cmd
            timeout_idx = cmd.index("--solver-timeout")
            assert cmd[timeout_idx + 1] == "42"

    def test_render_area_multiple_source_files_invokes_cli(self, tmp_path):
        from scripts.build_pages import render_area
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
            source_paths = [
                tmp_path / "midgaard.are",
                tmp_path / "hood.are",
                tmp_path / "grave.are",
                tmp_path / "mobfact.are",
                tmp_path / "school.are",
            ]
            render_area(
                "midgaard_metropolitan",
                source_paths,
                is_dir=False,
                outdir=tmp_path,
                solver_timeout=90,
            )

            mock_run.assert_called_once()
            cmd = mock_run.call_args[0][0]
            for p in source_paths:
                assert str(p) in cmd
            p_indices = [cmd.index(str(p)) for p in source_paths]
            assert p_indices == sorted(p_indices)
            assert "-outbase" in cmd
            assert "--format" in cmd
            fmt_idx = cmd.index("--format")
            assert cmd[fmt_idx + 1] == "html,svg,webgl"
            assert "--solver-timeout" in cmd
            timeout_idx = cmd.index("--solver-timeout")
            assert cmd[timeout_idx + 1] == "90"

    def test_render_area_multiple_source_files_execution(self, tmp_path):
        from scripts.build_pages import render_area
        grave_path = REPO_ROOT / "tests" / "fixtures" / "areas" / "grave.are"
        mobfact_path = REPO_ROOT / "tests" / "fixtures" / "areas" / "mobfact.are"
        render_area("test_composite", [grave_path, mobfact_path], is_dir=False, outdir=tmp_path, solver_timeout=15)
        assert (tmp_path / "test_composite.html").exists()
        assert (tmp_path / "test_composite_3d.html").exists()
        assert (tmp_path / "test_composite.svg").exists()
        html_data = validate_html_viewer_file(tmp_path / "test_composite.html")
        webgl_data = validate_webgl_viewer_file(tmp_path / "test_composite_3d.html")
        validate_svg_file(tmp_path / "test_composite.svg")
        room_vnums = {r["vnum"] for r in html_data["rooms"]}
        assert any(3600 <= v <= 3699 for v in room_vnums), "Graveyard rooms missing"
        assert any(9400 <= v <= 9499 for v in room_vnums), "Mob Factory rooms missing"
        assert {r["vnum"] for r in webgl_data["rooms"]} == room_vnums

    def test_composite_viewer_multi_area_provenance_and_inspector(self, tmp_path):
        """Verify multi-area provenance serialization, zone controls, and inspector attribution."""
        from scripts.build_pages import render_area

        grave_path = REPO_ROOT / "tests" / "fixtures" / "areas" / "grave.are"
        mobfact_path = REPO_ROOT / "tests" / "fixtures" / "areas" / "mobfact.are"
        render_area("test_prov", [grave_path, mobfact_path], is_dir=False, outdir=tmp_path, solver_timeout=15)

        html_path = tmp_path / "test_prov.html"
        assert html_path.exists()
        html_content = html_path.read_text(encoding="utf-8")
        html_data = validate_html_viewer_content(html_content)

        # 1. Verify JSON data contains area_name and area_file provenance for every room
        rooms = html_data["rooms"]
        assert len(rooms) > 0
        area_names = {r.get("area_name") for r in rooms}
        area_files = {r.get("area_file") for r in rooms}
        assert "Graveyard" in area_names
        assert "Mob Factory" in area_names
        assert "grave.are" in area_files
        assert "mobfact.are" in area_files

        # 2. Verify UI elements for zone filtering & legend
        assert 'id="zone-selector"' in html_content
        assert 'id="card-zone-legend"' in html_content
        assert 'id="btn-color-mode"' in html_content
        assert 'id="card-room-area-row"' in html_content
        assert 'id="card-room-area"' in html_content
        assert "function showRoomDetails(room)" in html_content
        assert "getZoneColor" in html_content
        assert "toggleZone" in html_content

    def test_viewer_terrain_coloring_data_and_controls_e2e(self, tmp_path):
        """Verify real-area HTML output embeds terrain metadata and interactive terrain toggle controls."""
        from scripts.build_pages import render_area

        midgaard_path = REPO_ROOT / "tests" / "fixtures" / "areas" / "midgaard.are"
        render_area("test_terrain_midgaard", midgaard_path, is_dir=False, outdir=tmp_path, solver_timeout=15)

        html_path = tmp_path / "test_terrain_midgaard.html"
        assert html_path.exists()
        html_content = html_path.read_text(encoding="utf-8")
        html_data = validate_html_viewer_content(html_content)

        rooms = html_data["rooms"]
        assert len(rooms) > 0
        terrains = {r.get("terrain") for r in rooms}
        sectors = {r.get("sector") for r in rooms}
        assert {"Inside", "City", "Field", "Forest", "Water (Swim)", "Water (No Swim)", "Air"}.issubset(terrains)
        assert {0, 1, 2, 3, 6, 7, 9}.issubset(sectors)

        assert 'id="color-selector"' in html_content
        assert 'id="btn-color-terrain"' in html_content
        assert 'id="card-terrain-legend"' in html_content
        assert 'id="card-room-terrain-row"' in html_content
        assert "getTerrainColor" in html_content
        assert "setColorMode" in html_content

    def test_build_pages_composite_area_e2e(self, tmp_path):
        from scripts.build_pages import main

        grave_path = REPO_ROOT / "tests" / "fixtures" / "areas" / "grave.are"
        mobfact_path = REPO_ROOT / "tests" / "fixtures" / "areas" / "mobfact.are"
        mock_candidates = [
            ("ROM 2.4 / Composite", "test_composite", [grave_path, mobfact_path], False)
        ]

        with patch("scripts.build_pages.resolve_candidate_areas", return_value=mock_candidates):
            with patch("sys.argv", ["build_pages.py", "--outdir", str(tmp_path), "--solver-timeout", "15"]):
                main()

        index_file = tmp_path / "index.html"
        assert index_file.exists()
        content = index_file.read_text(encoding="utf-8")
        assert "ROMUtil Map Directory" in content
        assert "ROM 2.4 / Composite" in content
        assert "test_composite" in content
        assert "<th>Solve Time</th>" in content
        assert re.search(r"<td><code>\d+\.\d{2}s</code></td>", content)
        assert '<a href="test_composite.html">Interactive Viewer</a>' in content
        assert '<a href="test_composite.svg">SVG Map</a>' in content
        assert "N/A" not in content

        assert (tmp_path / "test_composite.html").exists()
        assert (tmp_path / "test_composite.svg").exists()
        html_data = validate_html_viewer_file(tmp_path / "test_composite.html")
        validate_svg_file(tmp_path / "test_composite.svg")
        assert len(html_data["rooms"]) > 0


    def test_composite_showcase_cluster_metadata(self):
        """Assert constituent filenames and terrain scale presets for midgaard_region showcase clusters."""
        from scripts.build_pages import COMPOSITE_SHOWCASE_AREAS, _MIDGAARD_REGION_FILES, resolve_candidate_areas
        from tests.conftest import require_showcase_area_dir

        expected_filenames = (
            "midgaard.are",
            "hood.are",
            "grave.are",
            "mobfact.are",
            "moria.are",
            "midennir.are",
            "haon.are",
            "shire.are",
            "sewer.are",
            "plains.are",
            "ofcol.are",
            "ofcol2.are",
            "valley.are",
            "olympus.are",
            "dwarven.are",
            "daycare.are",
            "catacomb.are",
            "arachnos.are",
            "marsh.are",
            "trollden.are",
            "newthalos.are",
            "chapel.are",
            "tohell.are",
            "smurf.are",
            "gnome.are",
            "grove.are",
            "thalos.are",
            "canyon.are",
            "wyvern.are",
            "drow.are",
            "mahntor.are",
            "eastern.are",
            "mega1.are",
            "pyramid.are",
            "redferne.are",
            "dylan.are",
            "air.are",
            "hitower.are",
            "draconia.are",
        )
        for slug, expected_scales, expected_rels in (
            ("midgaard_region", None, None),
            ("midgaard_region_hints", None, ("examples/relationships/midgaard_region.json",)),
            ("midgaard_region_scaled", "1:1:2", None),
        ):
            cluster_entry = next((item for item in COMPOSITE_SHOWCASE_AREAS if item[1] == slug), None)
            assert cluster_entry is not None
            cat, name, filenames = cluster_entry[:3]
            assert len(filenames) == 39
            assert "mirror.are" not in filenames
            assert "dream.are" not in filenames
            assert "nirvana.are" not in filenames
            assert "astral.are" not in filenames
            assert "galaxy.are" not in filenames
            assert "moria.are" in filenames
            assert "haon.are" in filenames
            assert "midennir.are" in filenames
            assert "sewer.are" in filenames
            for wing_file in (
                "plains.are",
                "ofcol2.are",
                "valley.are",
                "olympus.are",
                "dwarven.are",
                "catacomb.are",
                "arachnos.are",
                "marsh.are",
                "trollden.are",
                "newthalos.are",
                "chapel.are",
                "tohell.are",
                "smurf.are",
                "gnome.are",
                "grove.are",
                "thalos.are",
                "canyon.are",
                "wyvern.are",
                "drow.are",
                "mahntor.are",
                "eastern.are",
                "mega1.are",
                "pyramid.are",
                "redferne.are",
                "dylan.are",
                "air.are",
                "hitower.are",
                "draconia.are",
            ):
                assert wing_file in filenames
            assert filenames == expected_filenames
            assert (cluster_entry[4] if len(cluster_entry) > 4 else None) == expected_scales
            assert (cluster_entry[5] if len(cluster_entry) > 5 else None) == expected_rels

        require_showcase_area_dir("quickmud", _MIDGAARD_REGION_FILES)
        candidates = resolve_candidate_areas()

        for slug, expected_scales, expected_rels in (
            ("midgaard_region", None, None),
            ("midgaard_region_hints", None, ("examples/relationships/midgaard_region.json",)),
            ("midgaard_region_scaled", "1:1:2", None),
        ):
            comp_candidate = next((c for c in candidates if c[1] == slug), None)
            assert comp_candidate is not None
            assert comp_candidate.terrain_scales == expected_scales
            expected_resolved_rels = tuple(REPO_ROOT / p for p in expected_rels) if expected_rels else ()
            assert comp_candidate.relationships == expected_resolved_rels
            source_paths = comp_candidate.source_path
            assert isinstance(source_paths, list)
            assert len(source_paths) == 39
            source_filenames = [p.name for p in source_paths]
            assert "mirror.are" not in source_filenames
            assert "dream.are" not in source_filenames
            assert "nirvana.are" not in source_filenames
            assert "astral.are" not in source_filenames
            assert "galaxy.are" not in source_filenames
            assert "moria.are" in source_filenames
            for wing_file in (
                "plains.are",
                "ofcol2.are",
                "valley.are",
                "olympus.are",
                "dwarven.are",
                "catacomb.are",
                "arachnos.are",
                "marsh.are",
                "trollden.are",
                "newthalos.are",
                "chapel.are",
                "tohell.are",
                "smurf.are",
                "gnome.are",
                "grove.are",
                "thalos.are",
                "canyon.are",
                "wyvern.are",
                "drow.are",
                "mahntor.are",
                "eastern.are",
                "mega1.are",
                "pyramid.are",
                "redferne.are",
                "dylan.are",
                "air.are",
                "hitower.are",
                "draconia.are",
            ):
                assert wing_file in source_filenames
            assert source_filenames == list(expected_filenames)

    def test_render_area_and_main_forward_terrain_scales(self, tmp_path):
        """Verify render_area appends --terrain-scales and main() forwards CandidateArea.terrain_scales."""
        from unittest.mock import MagicMock
        from scripts.build_pages import CandidateArea, main, render_area

        with patch("scripts.build_pages.subprocess.run", return_value=MagicMock(returncode=0, stderr="")) as mock_run:
            render_area("scaled_area", Path("a.are"), False, tmp_path, terrain_scales="1:1:2")
            cmd_with_scales = mock_run.call_args.args[0]
            assert "--terrain-scales" in cmd_with_scales
            idx = cmd_with_scales.index("--terrain-scales")
            assert cmd_with_scales[idx + 1] == "1:1:2"

            render_area("default_area", Path("b.are"), False, tmp_path)
            cmd_without_scales = mock_run.call_args.args[0]
            assert "--terrain-scales" not in cmd_without_scales

        cand_default = CandidateArea("ROM 2.4 / Composite", "midgaard_region", [Path("a.are")], False)
        cand_scaled = CandidateArea(
            "ROM 2.4 / Composite",
            "midgaard_region_scaled",
            [Path("a.are")],
            False,
            terrain_scales="1:1:2",
        )
        with patch("scripts.build_pages.resolve_candidate_areas", return_value=[cand_default, cand_scaled]):
            with patch("scripts.build_pages.render_area", return_value=1.0) as mock_render:
                with patch("scripts.build_pages.generate_index_html"):
                    with patch("sys.argv", ["build_pages.py", "--outdir", str(tmp_path)]):
                        main()

        assert mock_render.call_count == 2
        assert "terrain_scales" not in mock_render.call_args_list[0].kwargs
        assert mock_render.call_args_list[1].kwargs["terrain_scales"] == "1:1:2"

    def test_render_area_and_main_forward_relationships(self, tmp_path):
        """Verify render_area appends --relationships flags and main() forwards non-empty CandidateArea.relationships."""
        from unittest.mock import MagicMock
        from scripts.build_pages import CandidateArea, main, render_area

        with patch("scripts.build_pages.subprocess.run", return_value=MagicMock(returncode=0, stderr="")) as mock_run:
            render_area(
                "hinted_area",
                Path("a.are"),
                False,
                tmp_path,
                relationships=[Path("a.json"), Path("b.json")],
            )
            cmd_with_rels = mock_run.call_args.args[0]
            rel_flags = [
                cmd_with_rels[i + 1]
                for i, tok in enumerate(cmd_with_rels)
                if tok == "--relationships"
            ]
            assert rel_flags == ["a.json", "b.json"]

            render_area("default_area", Path("b.are"), False, tmp_path)
            cmd_without_rels = mock_run.call_args.args[0]
            assert "--relationships" not in cmd_without_rels

        cand_default = CandidateArea("ROM 2.4 / Composite", "midgaard_region", [Path("a.are")], False)
        cand_hinted = CandidateArea(
            "ROM 2.4 / Composite",
            "midgaard_region_hints",
            [Path("a.are")],
            False,
            relationships=(Path("examples/relationships/midgaard_region.json"),),
        )
        with patch("scripts.build_pages.resolve_candidate_areas", return_value=[cand_default, cand_hinted]):
            with patch("scripts.build_pages.render_area", return_value=1.0) as mock_render:
                with patch("scripts.build_pages.generate_index_html"):
                    with patch("sys.argv", ["build_pages.py", "--outdir", str(tmp_path)]):
                        main()

        assert mock_render.call_count == 2
        assert "relationships" not in mock_render.call_args_list[0].kwargs
        assert mock_render.call_args_list[1].kwargs["relationships"] == (
            Path("examples/relationships/midgaard_region.json"),
        )

    def test_render_composite_area_generates_artifacts_and_resolves_cross_exits(self, tmp_path):
        """Verify rendering composite area generates artifacts and resolves cross-area exit 3700<->3001 as internal exit."""
        from scripts.build_pages import render_area
        from romutil.parser import Parser
        from romutil.models import merge_areas

        midgaard_path = REPO_ROOT / "tests" / "fixtures" / "areas" / "midgaard.are"
        school_path = REPO_ROOT / "tests" / "fixtures" / "areas" / "school.are"

        render_area(
            "test_composite_school",
            [midgaard_path, school_path],
            is_dir=False,
            outdir=tmp_path,
            solver_timeout=15,
        )

        html_file = tmp_path / "test_composite_school.html"
        svg_file = tmp_path / "test_composite_school.svg"
        assert html_file.exists()
        assert svg_file.exists()

        html_data = validate_html_viewer_file(html_file)
        validate_svg_file(svg_file)

        # Assert rooms in range(3700, 3761) are included in the generated rooms
        rooms = html_data["rooms"]
        room_vnums = {r["vnum"] for r in rooms}
        school_vnums = {v for v in room_vnums if v in range(3700, 3761)}
        assert len(school_vnums) == 59
        assert 3700 in room_vnums
        assert 3001 in room_vnums

        # Verify exit from 3700 to 3001 is present as an internal exit rather than a dummy stub
        r3700 = next(r for r in rooms if r["vnum"] == 3700)
        assert r3700.get("dummy", False) is False
        exit_to_3001 = next(
            (e for e in r3700.get("exits", []) if e.get("dst") == 3001 or e.get("target_vnum") == 3001),
            None,
        )
        assert exit_to_3001 is not None
        assert exit_to_3001["dst"] == 3001
        assert exit_to_3001["direction"] == "down"

        # Verify reciprocal exit from 3001 to 3700 is present as an internal exit
        r3001 = next(r for r in rooms if r["vnum"] == 3001)
        assert r3001.get("dummy", False) is False
        exit_to_3700 = next(
            (e for e in r3001.get("exits", []) if e.get("dst") == 3700 or e.get("target_vnum") == 3700),
            None,
        )
        assert exit_to_3700 is not None
        assert exit_to_3700["dst"] == 3700
        assert exit_to_3700["direction"] == "up"

        # Composite verification across all 5 constituents in the metropolitan cluster
        fixtures_dir = REPO_ROOT / "tests" / "fixtures" / "areas"
        areas = [
            Parser().parse((fixtures_dir / fname).read_text("latin-1"))
            for fname in ("midgaard.are", "hood.are", "grave.are", "mobfact.are", "school.are")
        ]
        composite_all = merge_areas(areas)
        composite_rooms = {r.vnum: r for r in composite_all.rooms}
        assert 3700 in composite_rooms
        assert 3001 in composite_rooms
        ex_down = next(e for e in composite_rooms[3700].exits if e.dst_vnum == 3001)
        ex_up = next(e for e in composite_rooms[3001].exits if e.dst_vnum == 3700)
        assert ex_down.dst_vnum == 3001
        assert ex_up.dst_vnum == 3700

    def test_composite_showcase_constituents_parsing_and_integrity(self):
        from romutil.parser import parse_file
        areas_dir = REPO_ROOT / "tests" / "fixtures" / "areas"
        expected_counts = {
            "midgaard.are": 143,
            "hood.are": 70,
            "grave.are": 30,
            "mobfact.are": 25,
            "school.are": 59,
        }
        for filename, min_rooms in expected_counts.items():
            area_path = areas_dir / filename
            assert area_path.is_file(), f"Missing bundled composite constituent: {filename}"
            area = parse_file(str(area_path))
            assert len(area.rooms) >= min_rooms, f"{filename} has {len(area.rooms)} rooms, expected >={min_rooms}"

    def test_midgaard_region_39_constituents_parse_and_merge(self):
        from scripts.build_pages import _MIDGAARD_REGION_FILES
        from romutil.models import merge_areas
        from romutil.parser import parse_file
        from romutil.types import WorldGraph
        from tests.conftest import require_showcase_area_dir

        areas_dir = require_showcase_area_dir("quickmud", _MIDGAARD_REGION_FILES)
        expected_room_counts = {
            "midgaard.are": 143,
            "hood.are": 70,
            "grave.are": 33,
            "mobfact.are": 25,
            "moria.are": 121,
            "midennir.are": 52,
            "haon.are": 71,
            "shire.are": 58,
            "sewer.are": 177,
            "plains.are": 44,
            "ofcol.are": 8,
            "ofcol2.are": 100,
            "valley.are": 84,
            "olympus.are": 50,
            "dwarven.are": 51,
            "daycare.are": 19,
            "catacomb.are": 69,
            "arachnos.are": 56,
            "marsh.are": 18,
            "trollden.are": 5,
            "newthalos.are": 257,
            "chapel.are": 67,
            "tohell.are": 141,
            "smurf.are": 29,
            "gnome.are": 89,
            "grove.are": 22,
            "thalos.are": 81,
            "canyon.are": 55,
            "wyvern.are": 61,
            "drow.are": 51,
            "mahntor.are": 100,
            "eastern.are": 47,
            "mega1.are": 28,
            "pyramid.are": 60,
            "redferne.are": 17,
            "dylan.are": 88,
            "air.are": 40,
            "hitower.are": 183,
            "draconia.are": 44,
        }
        assert "mirror.are" not in _MIDGAARD_REGION_FILES
        assert "dream.are" not in _MIDGAARD_REGION_FILES
        assert "nirvana.are" not in _MIDGAARD_REGION_FILES
        assert "astral.are" not in _MIDGAARD_REGION_FILES
        assert "galaxy.are" not in _MIDGAARD_REGION_FILES
        assert len(_MIDGAARD_REGION_FILES) == 39
        assert set(_MIDGAARD_REGION_FILES) == set(expected_room_counts)

        parsed_areas = []
        for filename in _MIDGAARD_REGION_FILES:
            area_path = areas_dir / filename
            assert area_path.is_file(), f"Missing bundled midgaard_region constituent: {filename}"
            area = parse_file(str(area_path))
            expected_rooms = expected_room_counts[filename]
            assert len(area.rooms) == expected_rooms, (
                f"{filename} has {len(area.rooms)} rooms, expected {expected_rooms}"
            )
            parsed_areas.append(area)

        merged = merge_areas(parsed_areas, title="midgaard_region")
        graph = WorldGraph.from_area_data(merged)
        assert len(graph.rooms) == 2714

    def test_build_pages_main_e2e(self, tmp_path):
        from scripts.build_pages import main

        fixture_area = REPO_ROOT / "tests" / "fixtures" / "areas" / "smurf.are"
        mock_candidates = [("ROM 2.4 / QuickMUD", "smurf", fixture_area, False)]

        with patch("scripts.build_pages.resolve_candidate_areas", return_value=mock_candidates):
            with patch("sys.argv", ["build_pages.py", "--outdir", str(tmp_path)]):
                main()

        index_file = tmp_path / "index.html"
        assert index_file.exists()
        content = index_file.read_text(encoding="utf-8")
        assert "ROMUtil Map Directory" in content
        assert "ROM 2.4 / QuickMUD" in content
        assert "smurf" in content
        assert "<th>Solve Time</th>" in content
        assert re.search(r"<td><code>\d+\.\d{2}s</code></td>", content)
        assert '<a href="smurf.html">Interactive Viewer</a>' in content
        assert '<a href="smurf.svg">SVG Map</a>' in content
        assert "N/A" not in content
        assert (tmp_path / "smurf.html").exists()
        assert (tmp_path / "smurf.svg").exists()



    def test_candidate_area_tuple_compatibility_and_timeout(self):
        from scripts.build_pages import CandidateArea
        cand = CandidateArea("ROM 2.4 / Composite", "test_slug", [Path("a.are")], False, solver_timeout=300)
        assert len(cand) == 4
        cat, name, paths, is_dir = cand
        assert cat == "ROM 2.4 / Composite"
        assert name == "test_slug"
        assert paths == [Path("a.are")]
        assert is_dir is False
        assert cand.solver_timeout == 300

    def test_build_pages_cli_timeout_and_composite_timeout(self, tmp_path):
        from scripts.build_pages import main, CandidateArea

        cand_single = CandidateArea("ROM 2.4 / QuickMUD", "smurf", Path("smurf.are"), False)
        cand_comp = CandidateArea("ROM 2.4 / Composite", "midgaard_metropolitan", [Path("m.are"), Path("h.are")], False)
        cand_custom = CandidateArea("ROM 2.4 / Composite", "custom_cluster", [Path("c.are")], False, solver_timeout=250)

        mock_candidates = [cand_single, cand_comp, cand_custom]

        # Case 1: CLI with --composite-solver-timeout overrides composite timeouts
        with patch("scripts.build_pages.resolve_candidate_areas", return_value=mock_candidates):
            with patch("scripts.build_pages.render_area", return_value=1.5) as mock_render:
                with patch("scripts.build_pages.generate_index_html") as mock_gen_idx:
                    with patch("sys.argv", [
                        "build_pages.py",
                        "--outdir", str(tmp_path),
                        "--solver-timeout", "120",
                        "--composite-solver-timeout", "240",
                    ]):
                        main()

                    assert mock_render.call_count == 3
                    # single area uses --solver-timeout (120)
                    assert mock_render.call_args_list[0].kwargs["solver_timeout"] == 120
                    # composite area uses --composite-solver-timeout (240)
                    assert mock_render.call_args_list[1].kwargs["solver_timeout"] == 240
                    # custom cluster composite also overridden by CLI --composite-solver-timeout (240)
                    assert mock_render.call_args_list[2].kwargs["solver_timeout"] == 240

                    # Verify timing information passed to generate_index_html
                    mock_gen_idx.assert_called_once()
                    rendered_list = mock_gen_idx.call_args[0][0]
                    assert all(len(item) == 3 and item[2] == 1.5 for item in rendered_list)

        # Case 2: Without --composite-solver-timeout, candidate custom timeout is respected
        with patch("scripts.build_pages.resolve_candidate_areas", return_value=mock_candidates):
            with patch("scripts.build_pages.render_area", return_value=2.0) as mock_render:
                with patch("scripts.build_pages.generate_index_html"):
                    with patch("sys.argv", [
                        "build_pages.py",
                        "--outdir", str(tmp_path),
                    ]):
                        main()

                    assert mock_render.call_count == 3
                    # single area defaults to None (automatic dynamic scaling)
                    assert mock_render.call_args_list[0].kwargs["solver_timeout"] is None
                    # composite area without candidate timeout defaults to None (automatic dynamic scaling)
                    assert mock_render.call_args_list[1].kwargs["solver_timeout"] is None
                    # custom cluster uses its candidate-level timeout (250)
                    assert mock_render.call_args_list[2].kwargs["solver_timeout"] == 250

    def test_build_pages_5tuple_candidate_timeout(self, tmp_path):
        from scripts.build_pages import main
        cand_5tuple = ("ROM 2.4 / Composite", "five_tuple_comp", [Path("a.are")], False, 210)
        with patch("scripts.build_pages.resolve_candidate_areas", return_value=[cand_5tuple]):
            with patch("scripts.build_pages.render_area", return_value=3.14) as mock_render:
                with patch("scripts.build_pages.generate_index_html"):
                    with patch("sys.argv", ["build_pages.py", "--outdir", str(tmp_path)]):
                        main()
                    assert mock_render.call_args_list[0].kwargs["solver_timeout"] == 210

    def test_index_html_dark_theme_responsive_and_live_filter(self, tmp_path):
        from html.parser import HTMLParser
        from scripts.build_pages import generate_index_html

        (tmp_path / "midgaard.html").write_text("<!DOCTYPE html><html><body>viewer</body></html>", encoding="utf-8")
        (tmp_path / "midgaard_3d.html").write_text("<!DOCTYPE html><html><body>3d</body></html>", encoding="utf-8")
        (tmp_path / "midgaard.svg").write_text("<svg></svg>", encoding="utf-8")
        (tmp_path / "school.html").write_text("<!DOCTYPE html><html><body>viewer</body></html>", encoding="utf-8")
        (tmp_path / "school_3d.html").write_text("<!DOCTYPE html><html><body>3d</body></html>", encoding="utf-8")
        (tmp_path / "school0.svg").write_text("<svg></svg>", encoding="utf-8")

        rendered = [
            ("ROM 2.4 / QuickMUD", "midgaard", 1.25),
            ("ROM 2.4 / QuickMUD", "school", 0.75),
        ]
        generate_index_html(rendered, tmp_path)

        content = (tmp_path / "index.html").read_text(encoding="utf-8")
        assert "N/A" not in content
        assert '<a href="midgaard_3d.html">3D Viewer</a>' in content
        assert '<a href="school_3d.html">3D Viewer</a>' in content

        # Dark slate theme palette matching viewer.html
        for hex_color in ("#0f172a", "#1e293b", "#334155", "#f8fafc", "#94a3b8", "#38bdf8", "#475569"):
            assert hex_color in content

        # Responsive wrapper, mobile media query, and live search filter
        assert '<div class="table-responsive">' in content
        assert "overflow-x: auto;" in content
        assert "@media (max-width: 640px)" in content
        assert "font-size: 16px;" in content
        assert 'type="search"' in content
        assert 'id="index-search"' in content
        assert "searchInput.addEventListener('input'" in content

        # Zero external dependencies
        assert not re.findall(r"<script\b[^>]*\bsrc=", content, re.IGNORECASE)
        assert not re.findall(r"<link\b[^>]*stylesheet", content, re.IGNORECASE)
        assert not re.findall(r"""(?:src|href)=['"]https?://[^'">]+['"]""", content, re.IGNORECASE)

        # Balanced HTML tags
        class _BalancedTagParser(HTMLParser):
            def __init__(self) -> None:
                super().__init__()
                self.stack: list[str] = []
                self.void_tags = {"meta", "link", "input", "br", "hr", "img"}

            def handle_starttag(self, tag: str, attrs) -> None:
                if tag.lower() not in self.void_tags:
                    self.stack.append(tag.lower())

            def handle_endtag(self, tag: str) -> None:
                assert self.stack and self.stack[-1] == tag.lower()
                self.stack.pop()

        parser = _BalancedTagParser()
        parser.feed(content)
        assert not parser.stack


@pytest.mark.slow
@pytest.mark.integration
class TestSvgAssetIntegrity:
    """Verifies XML well-formedness, root elements, and visual shapes in SVG outputs."""

    def test_generated_svgs_parseable_xml(self, sample_gallery_artifacts):
        svg_files = list(sample_gallery_artifacts.glob("*.svg"))
        assert len(svg_files) >= 1
        for svg_file in svg_files:
            root = validate_svg_file(svg_file)
            tag_clean = root.tag.split("}")[-1] if "}" in root.tag else root.tag
            assert tag_clean == "svg", f"Root tag of {svg_file.name} is {root.tag}"

    def test_map_svg_contains_visual_elements(self, sample_gallery_artifacts):
        for svg_file in sample_gallery_artifacts.glob("*.svg"):
            root = validate_svg_file(svg_file)
            elements = list(root.iter())
            tag_names = {el.tag.split("}")[-1] for el in elements}
            assert any(t in tag_names for t in ("polygon", "rect", "path", "g", "line")), (
                f"{svg_file.name} contains no graphical layout elements"
            )


@pytest.mark.slow
@pytest.mark.integration
class TestHtmlAssetIntegrity:
    """Verifies standalone HTML application requirements and zero external dependencies."""

    def test_generated_html_viewers_valid_structure(self, sample_gallery_artifacts):
        html_files = list(sample_gallery_artifacts.glob("*.html"))
        assert len(html_files) >= 1
        for html_path in html_files:
            data = validate_html_viewer_file(html_path)
            assert "rooms" in data
            assert isinstance(data["rooms"], list)
            assert len(data["rooms"]) > 0

    def test_html_zero_external_dependencies(self, sample_gallery_artifacts):
        for html_file in sample_gallery_artifacts.glob("*.html"):
            validate_html_viewer_file(html_file)

    def test_html_viewer_interactive_ux_enhancements(self, sample_gallery_artifacts):
        """Verify multi-floor controls, collapsible sidebar, and minimap drag navigation."""
        html_files = list(sample_gallery_artifacts.glob("*.html"))
        assert len(html_files) >= 1
        for html_file in html_files:
            content = html_file.read_text(encoding="utf-8")

            # 1. Multi-floor selection controls
            assert 'id="floor-selector"' in content
            assert 'id="floor-pill-list"' in content
            assert 'id="btn-floor-all"' in content
            assert "floor-pill" in content
            assert "toggleFloor" in content
            assert "toggleAllFloors" in content
            assert "activeFloors.has(srcZ) || activeFloors.has(dstZ)" in content

            # 2. Collapsible sidebar
            assert 'id="btn-collapse-sidebar"' in content
            assert 'id="btn-expand-sidebar"' in content
            assert 'id="btn-toggle-sidebar"' in content
            assert "aside.sidebar.collapsed" in content
            assert "#app.collapsed aside.sidebar" in content
            assert "#app.collapsed .minimap-container" in content
            assert "setSidebarCollapsed" in content

            # 3. Minimap drag navigation
            assert "panToMinimapCoord" in content
            assert "minimap.addEventListener('mousedown'" in content
            assert "minimap.addEventListener('mousemove'" in content
            assert "minimap.addEventListener('mouseup'" in content
            assert "minimap.addEventListener('mouseleave'" in content
            assert "cursor: grab;" in content
            assert "cursor: grabbing;" in content

            # 4. Mobile touch navigation & pinch-to-zoom
            assert "touch-action: none;" in content
            assert "#map-container" in content
            assert "mapContainer.addEventListener('touchstart'" in content
            assert "minimap.addEventListener('touchstart'" in content
            assert "Math.hypot(x2 - x1, y2 - y1)" in content

    def test_html_viewer_mobile_ux_and_offline_invariants(self, sample_gallery_artifacts):
        """Verify responsive bottom sheet, floating controls, search dropdown, speedwalk, and hash deep-linking."""
        html_files = list(sample_gallery_artifacts.glob("*.html"))
        assert len(html_files) >= 1
        for html_file in html_files:
            validate_html_viewer_file(html_file)
            content = html_file.read_text(encoding="utf-8")

            assert "height: 100dvh;" in content
            assert "min-height: 0;" in content
            assert "@media (max-width: 768px)" in content
            assert "function isMobileViewport()" in content
            assert 'id="btn-toggle-filters"' in content
            assert 'class="floating-map-controls"' in content
            assert 'id="btn-toggle-minimap"' in content
            assert "@media (hover: none) and (pointer: coarse)" in content
            assert "@media (pointer: coarse)" in content
            assert 'id="search-results"' in content
            assert 'id="btn-route-from-here"' in content
            assert 'id="btn-route-to-here"' in content
            assert "function buildSpeedwalk(directions)" in content
            assert 'id="path-speedwalk-bar"' in content
            assert "function parseHashVnum()" in content
            assert "function updateUrlHash(vnum)" in content


class TestNegativeAndBoundaryCases:
    """Negative tests for asset validation, corruption detection, and broken link handling."""

    def test_corrupt_svg_raises_parse_error(self):
        corrupt_xml = "<svg><polygon points='1,2 3,4'><invalid"
        with pytest.raises(ET.ParseError):
            validate_svg_content(corrupt_xml)

    def test_svg_missing_svg_root_tag_rejected(self):
        non_svg_xml = "<root><child value='1'/></root>"
        with pytest.raises(ValueError, match="expected <svg>"):
            validate_svg_content(non_svg_xml)

    def test_html_missing_doctype_rejected(self):
        bad_html = "<html><body><svg id='map-svg'></svg><canvas id='minimap'></canvas></body></html>"
        with pytest.raises(ValueError, match="Missing <!DOCTYPE html>"):
            validate_html_viewer_content(bad_html)

    def test_html_missing_map_svg_rejected(self):
        bad_html = "<!DOCTYPE html><html><body><canvas id='minimap'></canvas></body></html>"
        with pytest.raises(ValueError, match="Missing SVG map element"):
            validate_html_viewer_content(bad_html)

    def test_html_missing_minimap_canvas_rejected(self):
        bad_html = "<!DOCTYPE html><html><body><svg id='map-svg'></svg></body></html>"
        with pytest.raises(ValueError, match="Missing minimap canvas element"):
            validate_html_viewer_content(bad_html)

    def test_html_missing_json_payload_rejected(self):
        bad_html = (
            "<!DOCTYPE html><html><body>"
            "<svg id='map-svg'></svg><canvas id='minimap'></canvas>"
            "</body></html>"
        )
        with pytest.raises(ValueError, match="Missing embedded romutil-data"):
            validate_html_viewer_content(bad_html)

    def test_html_corrupt_json_payload_rejected(self):
        bad_html = (
            "<!DOCTYPE html><html><body>"
            "<svg id='map-svg'></svg><canvas id='minimap'></canvas>"
            '<script id="romutil-data" type="application/json">{invalid json}</script>'
            "</body></html>"
        )
        with pytest.raises(json.JSONDecodeError):
            validate_html_viewer_content(bad_html)

    def test_html_with_forbidden_external_script_detected(self):
        bad_html = (
            "<!DOCTYPE html><html><head>"
            '<script src="https://cdn.example.com/malicious.js"></script>'
            "</head><body><svg id='map-svg'></svg><canvas id='minimap'></canvas>"
            '<script id="romutil-data" type="application/json">{"area":{},"bounds":{},"rooms":[]}</script>'
            "</body></html>"
        )
        with pytest.raises(ValueError, match="Forbidden external script"):
            validate_html_viewer_content(bad_html)

    def test_html_with_forbidden_external_stylesheet_detected(self):
        bad_html = (
            "<!DOCTYPE html><html><head>"
            '<link rel="stylesheet" href="https://fonts.example.com/roboto.css">'
            "</head><body><svg id='map-svg'></svg><canvas id='minimap'></canvas>"
            '<script id="romutil-data" type="application/json">{"area":{},"bounds":{},"rooms":[]}</script>'
            "</body></html>"
        )
        with pytest.raises(ValueError, match="Forbidden external stylesheet"):
            validate_html_viewer_content(bad_html)

    def test_nonexistent_file_path_raises_file_not_found(self, tmp_path):
        nonexistent = tmp_path / "phantom.svg"
        with pytest.raises(FileNotFoundError):
            validate_svg_file(nonexistent)

        with pytest.raises(FileNotFoundError):
            validate_html_viewer_file(tmp_path / "phantom.html")


@pytest.mark.slow
@pytest.mark.integration
class TestSmaugFussShowcaseIntegration:
    """Integration verification for bundled SmaugFUSS fixtures and viewers."""

    def test_smaugfuss_fixtures_merge_and_newdark_solve_and_render(self, tmp_path):
        from romutil.layout import HierarchicalLayoutSolver
        from romutil.models import AreaDialect, merge_areas
        from romutil.parser import parse_file
        from romutil.renderers import render_map
        from romutil.types import LayoutOptions, WorldGraph
        from scripts.build_pages import SMAUG_SHOWCASE_AREAS, _DARKHAVEN_REGION_FILES
        from tests.conftest import require_showcase_area_dir

        smaug_dir = require_showcase_area_dir(
            "smaugfuss", (*_DARKHAVEN_REGION_FILES, *SMAUG_SHOWCASE_AREAS)
        )
        expected_region_counts = {
            "newdark.are": 257,
            "midennir.are": 91,
            "haon.are": 74,
            "grave.are": 33,
            "pixie.are": 30,
            "sewer.are": 180,
            "chapel.are": 69,
            "dwarven.are": 50,
            "daycare.are": 43,
            "grove.are": 31,
            "redferne.are": 17,
            "srefuge.are": 100,
            "manor.are": 100,
            "newacad.are": 131,
            "export.are": 90,
        }
        assert len(_DARKHAVEN_REGION_FILES) == 15
        assert set(_DARKHAVEN_REGION_FILES) == set(expected_region_counts)

        parsed = []
        for fname in _DARKHAVEN_REGION_FILES:
            area_path = smaug_dir / fname
            assert area_path.is_file(), f"Missing bundled SmaugFUSS fixture: {fname}"
            area = parse_file(str(area_path))
            assert area.dialect == AreaDialect.SMAUG
            assert len(area.rooms) == expected_region_counts[fname], (
                f"{fname} has {len(area.rooms)} rooms, expected {expected_region_counts[fname]}"
            )
            parsed.append(area)

        merged = merge_areas(parsed, title="darkhaven_region")
        assert len(merged.rooms) == 1296

        expected_standalone_counts = {
            "gallery.are": 89,
            "unholy.are": 72,
            "newgate.are": 25,
        }
        assert set(SMAUG_SHOWCASE_AREAS) == set(expected_standalone_counts)
        parsed_standalone = {}
        for fname in SMAUG_SHOWCASE_AREAS:
            area_path = smaug_dir / fname
            assert area_path.is_file(), f"Missing bundled SmaugFUSS standalone fixture: {fname}"
            area = parse_file(str(area_path))
            assert area.dialect == AreaDialect.SMAUG
            assert len(area.rooms) == expected_standalone_counts[fname], (
                f"{fname} has {len(area.rooms)} rooms, expected {expected_standalone_counts[fname]}"
            )
            parsed_standalone[fname] = area

        newdark_graph = WorldGraph.from_area_data(parsed[0])
        assert len(newdark_graph.rooms) == 257

        solver = HierarchicalLayoutSolver.production()
        layout = solver.solve(newdark_graph, LayoutOptions(timeout_seconds=30))
        assert len(layout.coordinates) == 257
        coords = list(layout.coordinates.values())
        assert len(set(coords)) == len(coords)

        diag_vectors = {
            6: (1, 1),
            7: (-1, 1),
            8: (1, -1),
            9: (-1, -1),
        }
        for room in newdark_graph.rooms.values():
            c1 = layout.coordinates[room.vnum]
            for ex in room.exits:
                if ex.direction in diag_vectors and ex.dst_vnum in layout.coordinates:
                    c2 = layout.coordinates[ex.dst_vnum]
                    sx, sy = diag_vectors[ex.direction]
                    assert (c2.x - c1.x) * sx > 0
                    assert (c2.y - c1.y) * sy > 0
                    assert c2.z == c1.z

        html_out = tmp_path / "newdark.html"
        webgl_out = tmp_path / "newdark_3d.html"
        svg_out = tmp_path / "newdark.svg"
        render_map(newdark_graph, layout, html_out, fmt="html")
        render_map(newdark_graph, layout, webgl_out, fmt="webgl")
        render_map(newdark_graph, layout, svg_out, fmt="svg")
        validate_html_viewer_file(html_out)
        validate_webgl_viewer_file(webgl_out)
        validate_svg_file(svg_out)

        newgate_graph = WorldGraph.from_area_data(parsed_standalone["newgate.are"])
        newgate_layout = solver.solve(newgate_graph, LayoutOptions(timeout_seconds=15))
        assert len(newgate_layout.coordinates) == 25
        ng_coords = list(newgate_layout.coordinates.values())
        assert len(set(ng_coords)) == len(ng_coords)
        ng_html = tmp_path / "newgate.html"
        ng_webgl = tmp_path / "newgate_3d.html"
        ng_svg = tmp_path / "newgate.svg"
        render_map(newgate_graph, newgate_layout, ng_html, fmt="html")
        render_map(newgate_graph, newgate_layout, ng_webgl, fmt="webgl")
        render_map(newgate_graph, newgate_layout, ng_svg, fmt="svg")
        validate_html_viewer_file(ng_html)
        validate_webgl_viewer_file(ng_webgl)
        validate_svg_file(ng_svg)


class TestBuildTimeShowcaseCheckout:
    """Fast offline unit tests for pinned showcase fetching, discovery, and CI gating."""

    def test_get_showcase_repo_entry_and_unknown_key_rejected(self):
        from scripts.build_pages import (
            get_cached_repo_area_dir,
            get_showcase_repo_entry,
            resolve_showcase_source_dirs,
        )

        qm = get_showcase_repo_entry("quickmud")
        sf = get_showcase_repo_entry("smaugfuss")
        assert qm.name == "QuickMUD"
        assert sf.name == "SmaugFUSS"
        assert get_cached_repo_area_dir("quickmud", Path("/tmp/cache")) == (
            Path("/tmp/cache") / qm.slug.replace("/", "_") / qm.area_path
        )
        assert get_cached_repo_area_dir("smaugfuss", Path("/tmp/cache")) == (
            Path("/tmp/cache") / sf.slug.replace("/", "_") / sf.area_path
        )

        with pytest.raises(ValueError, match="Unknown showcase source key"):
            get_showcase_repo_entry("nonexistent")
        with pytest.raises(ValueError, match="Unknown showcase source key"):
            resolve_showcase_source_dirs("nonexistent")

    def test_fetch_showcase_areas_clones_pinned_repos(self, tmp_path, monkeypatch):
        from scripts.build_pages import fetch_showcase_areas, get_showcase_repo_entry

        monkeypatch.delenv("QUICKMUD_AREA_DIR", raising=False)
        monkeypatch.delenv("SMAUGFUSS_AREA_DIR", raising=False)
        monkeypatch.delenv("TBAMUD_AREA_DIR", raising=False)

        qm_entry = get_showcase_repo_entry("quickmud")
        sf_entry = get_showcase_repo_entry("smaugfuss")
        tba_entry = get_showcase_repo_entry("tbamud")
        assert tba_entry.name == "tbaMUD"

        def fake_clone(entry, cache_dir, verbose=False):
            repo_dir = cache_dir / entry.slug.replace("/", "_")
            (repo_dir / entry.area_path).mkdir(parents=True, exist_ok=True)
            return repo_dir

        with patch("scripts.build_pages.clone_or_checkout_repo", side_effect=fake_clone) as mock_clone:
            fetched = fetch_showcase_areas(cache_dir=tmp_path)

        assert mock_clone.call_count == 3
        assert [call.args[0] for call in mock_clone.call_args_list] == [qm_entry, sf_entry, tba_entry]
        assert fetched["tbamud"] == tmp_path / tba_entry.slug.replace("/", "_") / tba_entry.area_path
        assert all(call.args[1] == tmp_path for call in mock_clone.call_args_list)
        assert fetched["quickmud"] == tmp_path / qm_entry.slug.replace("/", "_") / qm_entry.area_path
        assert fetched["smaugfuss"] == tmp_path / sf_entry.slug.replace("/", "_") / sf_entry.area_path

    def test_fetch_showcase_areas_respects_env_overrides(self, tmp_path, monkeypatch):
        from scripts.build_pages import fetch_showcase_areas

        qm_override = tmp_path / "custom_qm"
        sf_override = tmp_path / "custom_sf"
        qm_override.mkdir()
        sf_override.mkdir()
        monkeypatch.setenv("QUICKMUD_AREA_DIR", str(qm_override))
        monkeypatch.setenv("SMAUGFUSS_AREA_DIR", str(sf_override))
        tba_override = tmp_path / "custom_tba"
        tba_override.mkdir()
        monkeypatch.setenv("TBAMUD_AREA_DIR", str(tba_override))

        with patch("scripts.build_pages.clone_or_checkout_repo") as mock_clone:
            fetched = fetch_showcase_areas(cache_dir=tmp_path)

        mock_clone.assert_not_called()
        assert fetched == {"quickmud": qm_override, "smaugfuss": sf_override, "tbamud": tba_override}

    def test_fetch_showcase_areas_missing_area_path_raises(self, tmp_path, monkeypatch):
        from scripts.build_pages import fetch_showcase_areas

        monkeypatch.delenv("QUICKMUD_AREA_DIR", raising=False)
        empty_repo = tmp_path / "empty_repo"
        empty_repo.mkdir()

        with patch("scripts.build_pages.clone_or_checkout_repo", return_value=empty_repo):
            with pytest.raises(RuntimeError, match="does not exist"):
                fetch_showcase_areas(cache_dir=tmp_path, sources=("quickmud",))

        with pytest.raises(ValueError, match="Unknown showcase source key"):
            fetch_showcase_areas(cache_dir=tmp_path, sources=("unknown",))

    def test_resolve_candidate_areas_from_mock_cache_and_fetch_flag(self, tmp_path, monkeypatch):
        from scripts.build_pages import (
            SHOWCASE_AREAS,
            SMAUG_SHOWCASE_AREAS,
            _CAMELOT_FILES,
            _DARKHAVEN_REGION_FILES,
            _DETTA_REGION_FILES,
            _KAAN_CONTINENT_FILES,
            _MIDGAARD_REGION_FILES,
            _SANCTUS_FILES,
            _TBAMUD_MIDGAARD_REGION_FILES,
            get_cached_repo_area_dir,
            resolve_candidate_areas,
        )

        monkeypatch.delenv("QUICKMUD_AREA_DIR", raising=False)
        monkeypatch.delenv("SMAUGFUSS_AREA_DIR", raising=False)
        monkeypatch.delenv("TBAMUD_AREA_DIR", raising=False)
        tba_dir = get_cached_repo_area_dir("tbamud", tmp_path)
        tba_dir.mkdir(parents=True)
        for fname in (
            *_TBAMUD_MIDGAARD_REGION_FILES,
            *_KAAN_CONTINENT_FILES,
            *_CAMELOT_FILES,
            *_DETTA_REGION_FILES,
            *_SANCTUS_FILES,
        ):
            (tba_dir / fname).write_text("", encoding="utf-8")

        qm_dir = get_cached_repo_area_dir("quickmud", tmp_path)
        sf_dir = get_cached_repo_area_dir("smaugfuss", tmp_path)
        qm_dir.mkdir(parents=True)
        sf_dir.mkdir(parents=True)

        for fname in (*SHOWCASE_AREAS, *_MIDGAARD_REGION_FILES):
            (qm_dir / fname).write_text("", encoding="utf-8")
        for fname in (*SMAUG_SHOWCASE_AREAS, *_DARKHAVEN_REGION_FILES):
            (sf_dir / fname).write_text("", encoding="utf-8")

        with patch("scripts.build_pages.fetch_showcase_areas") as mock_fetch:
            candidates = resolve_candidate_areas(cache_dir=tmp_path, fetch=False)
            mock_fetch.assert_not_called()

        assert len(candidates) == 17
        for cand in candidates:
            if cand.category.startswith("SmaugFUSS"):
                expected_dir = sf_dir
            elif cand.category.startswith("tbaMUD"):
                expected_dir = tba_dir
            else:
                expected_dir = qm_dir
            if isinstance(cand.source_path, list):
                assert all(p.parent == expected_dir for p in cand.source_path)
            else:
                assert cand.source_path.parent == expected_dir

        with patch("scripts.build_pages.fetch_showcase_areas") as mock_fetch:
            resolve_candidate_areas(cache_dir=tmp_path, fetch=True)
            mock_fetch.assert_called_once_with(cache_dir=tmp_path)

    def test_main_fetch_only_and_no_fetch_flags(self, tmp_path):
        from scripts.build_pages import main

        with patch("scripts.build_pages.fetch_showcase_areas", return_value={"quickmud": tmp_path}) as mock_fetch:
            with patch("scripts.build_pages.resolve_candidate_areas") as mock_resolve:
                with patch("scripts.build_pages.render_area") as mock_render:
                    with patch(
                        "sys.argv",
                        ["build_pages.py", "--fetch-only", "--cache-dir", str(tmp_path)],
                    ):
                        main()
        mock_fetch.assert_called_once_with(cache_dir=tmp_path)
        mock_resolve.assert_not_called()
        mock_render.assert_not_called()

        with patch("scripts.build_pages.resolve_candidate_areas", return_value=[]) as mock_resolve:
            with patch("scripts.build_pages.generate_index_html"):
                with patch(
                    "sys.argv",
                    ["build_pages.py", "--outdir", str(tmp_path), "--no-fetch", "--cache-dir", str(tmp_path)],
                ):
                    main()
        mock_resolve.assert_called_once_with(cache_dir=tmp_path, fetch=False)

    def test_require_showcase_area_dir_present_skip_and_ci_fail(self, tmp_path, monkeypatch):
        from tests.conftest import require_showcase_area_dir

        monkeypatch.delenv("CI", raising=False)
        monkeypatch.delenv("ROMUTIL_REQUIRE_SHOWCASE", raising=False)

        with patch("scripts.build_pages.find_showcase_area_dir", return_value=tmp_path):
            assert require_showcase_area_dir("quickmud", ("midgaard.are",)) == tmp_path

        with patch("scripts.build_pages.find_showcase_area_dir", return_value=None):
            with pytest.raises(pytest.skip.Exception, match="not fetched"):
                require_showcase_area_dir("quickmud", ("midgaard.are",))

        monkeypatch.setenv("CI", "true")
        with patch("scripts.build_pages.find_showcase_area_dir", return_value=None):
            with pytest.raises(pytest.fail.Exception, match="not fetched"):
                require_showcase_area_dir("quickmud", ("midgaard.are",))

        monkeypatch.delenv("CI", raising=False)
        monkeypatch.setenv("ROMUTIL_REQUIRE_SHOWCASE", "1")
        with patch("scripts.build_pages.find_showcase_area_dir", return_value=None):
            with pytest.raises(pytest.fail.Exception, match="not fetched"):
                require_showcase_area_dir("smaugfuss", ("newdark.are",))


@pytest.mark.slow
@pytest.mark.integration
class TestTbaMudShowcaseIntegration:
    """Integration verification for tbaMUD split-world showcase clusters."""

    def test_tbamud_clusters_parse_with_zone_provenance(self):
        from romutil.cli import _attach_sibling_circlemud_zone
        from romutil.models import AreaDialect, TerrainType
        from romutil.parser import parse_file
        from scripts.build_pages import (
            _CAMELOT_FILES,
            _DETTA_REGION_FILES,
            _KAAN_CONTINENT_FILES,
            _SANCTUS_FILES,
            _TBAMUD_MIDGAARD_REGION_FILES,
        )
        from tests.conftest import require_showcase_area_dir

        files = tuple(
            dict.fromkeys(
                (
                    *_TBAMUD_MIDGAARD_REGION_FILES,
                    *_KAAN_CONTINENT_FILES,
                    *_CAMELOT_FILES,
                    *_DETTA_REGION_FILES,
                    *_SANCTUS_FILES,
                )
            )
        )
        wld_dir = require_showcase_area_dir("tbamud", files)
        terrains = set()
        for fname in files:
            area = _attach_sibling_circlemud_zone(parse_file(str(wld_dir / fname)), wld_dir / fname)
            assert area.dialect == AreaDialect.CIRCLE
            assert area.rooms
            assert area.header is not None and area.header.name
            for room in area.rooms:
                assert room.area_name == area.header.name
                assert room.area_file == fname
                assert all(ex.dst_vnum >= 0 for ex in room.exits)
                terrains.add(room.terrain)
        assert terrains - {TerrainType.INSIDE}

    def test_sanctus_merge_solve_and_render(self, tmp_path):
        from romutil.cli import _attach_sibling_circlemud_zone
        from romutil.layout import HierarchicalLayoutSolver
        from romutil.models import merge_areas
        from romutil.parser import parse_file
        from romutil.renderers import render_map
        from romutil.types import LayoutOptions, WorldGraph
        from scripts.build_pages import _SANCTUS_FILES
        from tests.conftest import require_showcase_area_dir

        wld_dir = require_showcase_area_dir("tbamud", _SANCTUS_FILES)
        areas = [
            _attach_sibling_circlemud_zone(parse_file(str(wld_dir / f)), wld_dir / f)
            for f in _SANCTUS_FILES
        ]
        merged = merge_areas(areas, title="sanctus")
        assert len(merged.rooms) == 270
        assert {r.area_name for r in merged.rooms} == {"Sanctus", "Sanctus II", "Sanctus III"}
        graph = WorldGraph.from_area_data(merged)
        layout = HierarchicalLayoutSolver.production().solve(graph, LayoutOptions(timeout_seconds=30))
        coords = list(layout.coordinates.values())
        assert len(coords) == 270 and len(set(coords)) == 270
        html_out = tmp_path / "sanctus.html"
        webgl_out = tmp_path / "sanctus_3d.html"
        svg_out = tmp_path / "sanctus.svg"
        render_map(graph, layout, html_out, fmt="html")
        render_map(graph, layout, webgl_out, fmt="webgl")
        render_map(graph, layout, svg_out, fmt="svg")
        validate_html_viewer_file(html_out)
        validate_webgl_viewer_file(webgl_out)
        validate_svg_file(svg_out)
