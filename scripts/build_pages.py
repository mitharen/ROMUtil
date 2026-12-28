#!/usr/bin/env python3
"""
build_pages.py - Compiles standalone interactive map viewers and generates
a static site index for GitHub Pages deployment.
"""

import argparse
from collections.abc import Sequence
import logging
import os
from pathlib import Path
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.validate_corpus import (
    REPOSITORY_REGISTRY,
    RepoEntry,
    clone_or_checkout_repo,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("build_pages")

DEFAULT_CACHE_DIR = REPO_ROOT / ".corpus_cache"
SHOWCASE_REPOS: dict[str, str] = {
    "quickmud": "QuickMUD",
    "smaugfuss": "SmaugFUSS",
    "tbamud": "tbaMUD",
}
SHOWCASE_ENV_VARS: dict[str, str] = {
    "quickmud": "QUICKMUD_AREA_DIR",
    "smaugfuss": "SMAUGFUSS_AREA_DIR",
    "tbamud": "TBAMUD_AREA_DIR",
}

# Curated showcase areas sourced from pinned upstream QuickMUD checkout (or local fallback)
SHOWCASE_AREAS = (
    "astral.are",
    "galaxy.are",
    "nirvana.are",
    "school.are",
)

_MIDGAARD_REGION_FILES = (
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

# Curated composite showcase clusters (category, name/slug, constituent filenames, [optional timeout], [optional terrain_scales], [optional relationships])
COMPOSITE_SHOWCASE_AREAS = (
    (
        "ROM 2.4 / Composite",
        "midgaard_region",
        _MIDGAARD_REGION_FILES,
    ),
    (
        "ROM 2.4 / Composite",
        "midgaard_region_hints",
        _MIDGAARD_REGION_FILES,
        None,
        None,
        ("examples/relationships/midgaard_region.json",),
    ),
    (
        "ROM 2.4 / Composite",
        "midgaard_region_scaled",
        _MIDGAARD_REGION_FILES,
        None,
        "1:1:2",
    ),
)

_DARKHAVEN_REGION_FILES = (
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
)

SMAUG_SHOWCASE_AREAS = (
    "gallery.are",
    "unholy.are",
    "newgate.are",
)

SMAUG_COMPOSITE_SHOWCASE_AREAS = (
    (
        "SmaugFUSS / Composite",
        "darkhaven_region",
        _DARKHAVEN_REGION_FILES,
    ),
    (
        "SmaugFUSS / Composite",
        "darkhaven_region_hints",
        _DARKHAVEN_REGION_FILES,
        None,
        None,
        ("examples/relationships/darkhaven_region.json",),
    ),
)

_TBAMUD_MIDGAARD_REGION_FILES = (
    "30.wld", "9.wld", "12.wld", "15.wld", "25.wld", "26.wld", "31.wld", "32.wld",
    "33.wld", "35.wld", "36.wld", "40.wld", "41.wld", "50.wld", "51.wld", "52.wld",
    "53.wld", "54.wld", "55.wld", "56.wld", "60.wld", "61.wld", "62.wld", "63.wld",
    "64.wld", "65.wld", "70.wld", "71.wld", "72.wld", "73.wld", "79.wld", "120.wld",
    "150.wld", "186.wld", "343.wld", "346.wld",
)

_KAAN_CONTINENT_FILES = (
    "257.wld", "252.wld", "253.wld", "255.wld", "256.wld", "258.wld", "259.wld",
    "260.wld", "261.wld", "263.wld", "264.wld", "265.wld", "266.wld", "282.wld",
    "289.wld", "299.wld", "315.wld", "316.wld", "317.wld", "318.wld", "319.wld",
    "320.wld", "321.wld", "322.wld", "324.wld", "326.wld",
)

_CAMELOT_FILES = ("7.wld", "16.wld", "17.wld", "22.wld")

_DETTA_REGION_FILES = ("11.wld", "19.wld", "27.wld", "118.wld")

_SANCTUS_FILES = ("1.wld", "2.wld", "3.wld")

TBAMUD_COMPOSITE_SHOWCASE_AREAS = (
    ("tbaMUD / Composite", "tbamud_midgaard_region", _TBAMUD_MIDGAARD_REGION_FILES),
    ("tbaMUD / Composite", "kaan_continent", _KAAN_CONTINENT_FILES),
    ("tbaMUD / Composite", "camelot", _CAMELOT_FILES),
    ("tbaMUD / Composite", "detta_region", _DETTA_REGION_FILES),
    ("tbaMUD / Composite", "sanctus", _SANCTUS_FILES),
)


class CandidateArea(tuple):
    """Represents a discovered candidate area or composite cluster for gallery page generation.

    Inherits from tuple as (category, name, source_path, is_dir) to maintain
    unpacking compatibility with 4-element tuples while optionally carrying
    custom solver_timeout, terrain_scales, and relationships attributes.
    """

    category: str
    name: str
    source_path: Path | list[Path]
    is_dir: bool
    solver_timeout: int | None
    terrain_scales: str | None
    relationships: tuple[Path, ...]

    def __new__(
        cls,
        category: str,
        name: str,
        source_path: Path | list[Path],
        is_dir: bool,
        solver_timeout: int | None = None,
        terrain_scales: str | None = None,
        relationships: tuple[Path, ...] = (),
    ):
        inst = super().__new__(cls, (category, name, source_path, is_dir))
        inst.category = category
        inst.name = name
        inst.source_path = source_path
        inst.is_dir = is_dir
        inst.solver_timeout = solver_timeout
        inst.terrain_scales = terrain_scales
        inst.relationships = tuple(relationships)
        return inst


def get_showcase_repo_entry(source_key: str) -> RepoEntry:
    """Resolve a showcase source key to its pinned RepoEntry from validate_corpus."""
    if source_key not in SHOWCASE_REPOS:
        supported = ", ".join(sorted(SHOWCASE_REPOS))
        raise ValueError(f"Unknown showcase source key {source_key!r}. Supported: {supported}")
    repo_name = SHOWCASE_REPOS[source_key]
    for entry in REPOSITORY_REGISTRY:
        if entry.name == repo_name:
            return entry
    raise ValueError(f"Repository {repo_name!r} not found in REPOSITORY_REGISTRY")


def get_cached_repo_area_dir(source_key: str, cache_dir: Path | None = None) -> Path:
    """Return the expected cached area directory path for a showcase source."""
    entry = get_showcase_repo_entry(source_key)
    target_cache = cache_dir if cache_dir is not None else DEFAULT_CACHE_DIR
    safe_name = entry.slug.replace("/", "_")
    return target_cache / safe_name / entry.area_path


def fetch_showcase_areas(
    cache_dir: Path | None = None,
    sources: Sequence[str] | None = None,
    verbose: bool = False,
) -> dict[str, Path]:
    """Ensure pinned upstream showcase repositories are checked out into cache_dir.

    Respects QUICKMUD_AREA_DIR / SMAUGFUSS_AREA_DIR / TBAMUD_AREA_DIR environment overrides when they
    point to an existing directory, skipping network checkout for that source.
    """
    target_cache = cache_dir if cache_dir is not None else DEFAULT_CACHE_DIR
    selected_sources = tuple(sources) if sources is not None else tuple(SHOWCASE_REPOS.keys())
    resolved_dirs: dict[str, Path] = {}

    for source_key in selected_sources:
        entry = get_showcase_repo_entry(source_key)
        env_var = SHOWCASE_ENV_VARS[source_key]
        env_val = os.environ.get(env_var, "").strip()
        if env_val:
            env_path = Path(env_val)
            if env_path.is_dir():
                log.info(f"[{entry.name}] Using {env_var} override: {env_path}")
                resolved_dirs[source_key] = env_path
                continue

        repo_dir = clone_or_checkout_repo(entry, target_cache, verbose=verbose)
        area_dir = repo_dir / entry.area_path
        if not area_dir.is_dir():
            raise RuntimeError(
                f"Configured area directory '{entry.area_path}' does not exist in checked-out "
                f"showcase repository {entry.name} ({repo_dir})"
            )
        resolved_dirs[source_key] = area_dir

    return resolved_dirs


def resolve_showcase_source_dirs(source_key: str, cache_dir: Path | None = None) -> list[Path]:
    """Build priority-ordered candidate area directories for a showcase source."""
    if source_key not in SHOWCASE_REPOS:
        supported = ", ".join(sorted(SHOWCASE_REPOS))
        raise ValueError(f"Unknown showcase source key {source_key!r}. Supported: {supported}")

    dirs: list[Path] = []
    env_var = SHOWCASE_ENV_VARS[source_key]
    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        dirs.append(Path(env_val))

    dirs.append(get_cached_repo_area_dir(source_key, cache_dir))
    if source_key == "tbamud":
        dirs.append(REPO_ROOT.parent / "tbamud" / "lib" / "world" / "wld")
    else:
        sibling_name = "QuickMUD" if source_key == "quickmud" else "SmaugFUSS"
        dirs.append(REPO_ROOT.parent / sibling_name / "area")
        fixture_subdir = "areas" if source_key == "quickmud" else "smaug"
        dirs.append(REPO_ROOT / "tests" / "fixtures" / fixture_subdir)
    return dirs


def find_showcase_area_dir(
    source_key: str,
    required_files: Sequence[str],
    cache_dir: Path | None = None,
) -> Path | None:
    """Return the first candidate directory containing all required_files for source_key."""
    for candidate_dir in resolve_showcase_source_dirs(source_key, cache_dir):
        if candidate_dir.is_dir() and all((candidate_dir / fname).is_file() for fname in required_files):
            return candidate_dir
    return None


def _resolve_single_area_file(filename: str, source_dirs: Sequence[Path]) -> Path | None:
    """Return the first matching file path across priority-ordered source directories."""
    for sdir in source_dirs:
        if sdir.is_dir():
            candidate_file = sdir / filename
            if candidate_file.is_file():
                return candidate_file
    return None


def _resolve_composite_files(filenames: Sequence[str], source_dirs: Sequence[Path]) -> list[Path] | None:
    """Resolve composite area files, preferring a single complete directory before per-file fallback."""
    for sdir in source_dirs:
        if sdir.is_dir():
            paths = [sdir / fname for fname in filenames]
            if all(p.is_file() for p in paths):
                return paths

    resolved_files: list[Path] = []
    for fname in filenames:
        candidate_file = _resolve_single_area_file(fname, source_dirs)
        if candidate_file is not None:
            resolved_files.append(candidate_file)
    if len(resolved_files) == len(filenames):
        return resolved_files
    return None


def _discover_source_candidates(
    source_key: str,
    single_category: str,
    single_areas: Sequence[str],
    composite_areas: Sequence[tuple],
    cache_dir: Path | None = None,
) -> list[CandidateArea]:
    """Discover standalone and composite showcase entries strictly within one source family."""
    source_dirs = resolve_showcase_source_dirs(source_key, cache_dir)
    candidates: list[CandidateArea] = []

    for name in single_areas:
        area_file = _resolve_single_area_file(name, source_dirs)
        if area_file is not None:
            candidates.append(CandidateArea(single_category, area_file.stem, area_file, False))

    for item in composite_areas:
        cat = item[0]
        comp_name = item[1]
        filenames = item[2]
        comp_timeout = item[3] if len(item) > 3 else None
        comp_scales = item[4] if len(item) > 4 else None
        comp_rels = item[5] if len(item) > 5 else None
        resolved_rels = tuple(REPO_ROOT / p for p in comp_rels) if comp_rels else ()

        resolved_paths = _resolve_composite_files(filenames, source_dirs)
        if resolved_paths is not None:
            candidates.append(
                CandidateArea(
                    cat,
                    comp_name,
                    resolved_paths,
                    False,
                    solver_timeout=comp_timeout,
                    terrain_scales=comp_scales,
                    relationships=resolved_rels,
                )
            )

    return candidates


def resolve_candidate_areas(
    cache_dir: Path | None = None,
    fetch: bool = False,
) -> list[CandidateArea]:
    """Discover curated showcase areas and composite clusters for page generation."""
    if fetch:
        fetch_showcase_areas(cache_dir=cache_dir)

    candidates: list[CandidateArea] = []
    candidates.extend(
        _discover_source_candidates(
            "quickmud",
            "ROM 2.4 / QuickMUD",
            SHOWCASE_AREAS,
            COMPOSITE_SHOWCASE_AREAS,
            cache_dir=cache_dir,
        )
    )
    # Discover SmaugFUSS standalone and composite showcase areas strictly from SmaugFUSS source dirs
    candidates.extend(
        _discover_source_candidates(
            "smaugfuss",
            "SmaugFUSS",
            SMAUG_SHOWCASE_AREAS,
            SMAUG_COMPOSITE_SHOWCASE_AREAS,
            cache_dir=cache_dir,
        )
    )

    # Discover tbaMUD split-world composite clusters (lib/world/wld with sibling zon/)
    candidates.extend(
        _discover_source_candidates(
            "tbamud",
            "tbaMUD",
            (),
            TBAMUD_COMPOSITE_SHOWCASE_AREAS,
            cache_dir=cache_dir,
        )
    )

    candidates.sort(key=lambda c: c[1])
    return candidates


def render_area(
    name: str,
    source_path: Path | Sequence[Path],
    is_dir: bool,
    outdir: Path,
    solver_timeout: int | None = None,
    terrain_scales: str | None = None,
    relationships: Sequence[Path | str] | None = None,
) -> float:
    """Invokes romutil to render HTML viewer and SVG vector map in a single pass.

    Returns the elapsed duration in seconds.
    """
    outbase = outdir / name

    cmd = [
        sys.executable, "-m", "romutil.cli",
    ]
    if is_dir:
        cmd.extend(["--circle-dir", str(source_path)])
    elif isinstance(source_path, Sequence) and not isinstance(source_path, (str, bytes, Path)):
        cmd.extend(str(p) for p in source_path)
    else:
        cmd.append(str(source_path))

    cmd.extend([
        "-outbase", str(outbase),
        "--format", "html,svg,webgl",
    ])
    if solver_timeout is not None:
        cmd.extend(["--solver-timeout", str(solver_timeout)])
    if terrain_scales is not None:
        cmd.extend(["--terrain-scales", str(terrain_scales)])
    if relationships:
        for rel_path in relationships:
            cmd.extend(["--relationships", str(rel_path)])

    if solver_timeout is not None:
        log.info(f"Rendering map artifacts for {name} (timeout={solver_timeout}s)...")
    else:
        log.info(f"Rendering map artifacts for {name} (automatic dynamic timeout)...")
    start_time = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    elapsed = time.perf_counter() - start_time
    if res.returncode != 0:
        log.error(f"Failed to render map artifacts for {name}: {res.stderr}")
        raise RuntimeError(f"Failed to render map artifacts for {name}: {res.stderr}")
    log.info(f"Rendered {name} in {elapsed:.2f}s")
    return elapsed


def generate_index_html(
    rendered_areas: Sequence[tuple[str, str] | tuple[str, str, float | str | None]],
    outdir: Path,
) -> None:
    """Generates a minimal, clinical index.html landing page."""
    rows = []
    for item in rendered_areas:
        category = item[0]
        name = item[1]
        solve_time = item[2] if len(item) > 2 else None

        html_file = f"{name}.html"
        webgl_file = f"{name}_3d.html"
        svg_file = f"{name}0.svg" if (outdir / f"{name}0.svg").exists() else f"{name}.svg"

        html_link = f'<a href="{html_file}">Interactive Viewer</a>' if (outdir / html_file).exists() else "N/A"
        webgl_link = f'<a href="{webgl_file}">3D Viewer</a>' if (outdir / webgl_file).exists() else "N/A"
        svg_link = f'<a href="{svg_file}">SVG Map</a>' if (outdir / svg_file).exists() else "N/A"

        if isinstance(solve_time, (int, float)):
            time_cell = f"<td><code>{solve_time:.2f}s</code></td>"
        elif solve_time is not None:
            time_cell = f"<td><code>{solve_time}</code></td>"
        else:
            time_cell = "<td>N/A</td>"

        rows.append(
            f"<tr><td><code>{name}</code></td><td>{category}</td>{time_cell}<td>{html_link}</td><td>{webgl_link}</td><td>{svg_link}</td></tr>"
        )

    rows_html = "\n".join(rows)

    index_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ROMUtil Maps</title>
  <style>
    :root {{
      --bg-primary: #0f172a;
      --bg-secondary: #1e293b;
      --bg-card: #334155;
      --text-main: #f8fafc;
      --text-muted: #94a3b8;
      --accent: #38bdf8;
      --border-color: #475569;
    }}
    * {{
      box-sizing: border-box;
    }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
      margin: 2rem auto;
      max-width: 920px;
      padding: 0 1rem;
      background-color: var(--bg-primary);
      color: var(--text-main);
      line-height: 1.5;
    }}
    h1 {{
      font-size: 1.5rem;
      margin-bottom: 0.4rem;
      color: var(--accent);
    }}
    p {{
      color: var(--text-muted);
      margin-top: 0;
      margin-bottom: 1.25rem;
    }}
    .index-controls {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 1rem;
      flex-wrap: wrap;
    }}
    #index-search {{
      flex: 1;
      min-width: 220px;
      max-width: 420px;
      padding: 8px 12px;
      background-color: var(--bg-secondary);
      color: var(--text-main);
      border: 1px solid var(--border-color);
      border-radius: 6px;
      font-size: 0.95rem;
      outline: none;
    }}
    #index-search:focus {{
      border-color: var(--accent);
      box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.2);
    }}
    .index-count {{
      font-size: 0.85rem;
      color: var(--text-muted);
    }}
    .table-responsive {{
      width: 100%;
      overflow-x: auto;
      -webkit-overflow-scrolling: touch;
      background-color: var(--bg-secondary);
      border: 1px solid var(--border-color);
      border-radius: 8px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
    }}
    th, td {{
      padding: 10px 14px;
      text-align: left;
      border-bottom: 1px solid var(--border-color);
      white-space: nowrap;
    }}
    th {{
      background-color: var(--bg-card);
      color: var(--text-main);
      font-weight: 600;
      font-size: 0.85rem;
    }}
    tbody tr:last-child td {{
      border-bottom: none;
    }}
    tbody tr:hover {{
      background-color: rgba(51, 65, 85, 0.55);
    }}
    a {{
      color: var(--accent);
      text-decoration: none;
      font-weight: 500;
    }}
    a:hover {{
      text-decoration: underline;
    }}
    code {{
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      font-size: 0.9em;
      background: var(--bg-primary);
      color: var(--text-main);
      border: 1px solid var(--border-color);
      padding: 2px 6px;
      border-radius: 4px;
    }}
    @media (max-width: 640px) {{
      body {{
        margin: 1rem auto;
        padding: 0 0.75rem;
      }}
      h1 {{
        font-size: 1.25rem;
      }}
      .index-controls {{
        flex-direction: column;
        align-items: stretch;
        gap: 8px;
      }}
      #index-search {{
        max-width: 100%;
        font-size: 16px;
      }}
      th, td {{
        padding: 8px 10px;
        font-size: 0.85rem;
      }}
    }}
  </style>
</head>
<body>
  <h1>ROMUtil Map Directory</h1>
  <p>Static map visualizer builds generated via Coin-OR CBC Mixed-Integer Linear Programming.</p>
  <div class="index-controls">
    <input type="search" id="index-search" placeholder="Filter maps by area name or source..." aria-label="Filter maps by area name or source" autocomplete="off">
    <span id="index-count" class="index-count"></span>
  </div>
  <div class="table-responsive">
    <table>
      <thead>
        <tr>
          <th>Area</th>
          <th>Source</th>
          <th>Solve Time</th>
          <th>Web Viewer</th>
          <th>3D Viewer</th>
          <th>Vector SVG</th>
        </tr>
      </thead>
      <tbody>
        {rows_html}
      </tbody>
    </table>
  </div>
  <script>
    (function() {{
      var searchInput = document.getElementById('index-search');
      var countEl = document.getElementById('index-count');
      var tbody = document.querySelector('table tbody');
      if (!searchInput || !tbody) return;
      var rows = Array.prototype.slice.call(tbody.querySelectorAll('tr'));
      function filterRows() {{
        var query = searchInput.value.trim().toLowerCase();
        var visible = 0;
        rows.forEach(function(row) {{
          var cells = row.querySelectorAll('td');
          var areaText = cells[0] ? cells[0].textContent.toLowerCase() : '';
          var sourceText = cells[1] ? cells[1].textContent.toLowerCase() : '';
          var matches = !query || areaText.indexOf(query) !== -1 || sourceText.indexOf(query) !== -1;
          row.style.display = matches ? '' : 'none';
          if (matches) visible += 1;
        }});
        if (countEl) {{
          countEl.textContent = visible + ' of ' + rows.length + ' maps';
        }}
      }}
      searchInput.addEventListener('input', filterRows);
      filterRows();
    }})();
  </script>
</body>
</html>
"""
    (outdir / "index.html").write_text(index_content, encoding="utf-8")
    log.info(f"Generated index.html with {len(rendered_areas)} area maps.")


def main():
    parser = argparse.ArgumentParser(description="Build GitHub Pages site with map viewers")
    parser.add_argument("--outdir", type=Path, default=REPO_ROOT / "_site", help="Output directory")
    parser.add_argument(
        "--solver-timeout",
        type=int,
        default=None,
        help="CBC solver timeout in seconds (default: automatic dynamic room/exit-scaled timeout)",
    )
    parser.add_argument(
        "--composite-solver-timeout",
        type=int,
        default=None,
        help="CBC solver timeout in seconds for composite clusters (overrides --solver-timeout)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Local cache directory for pinned upstream showcase repository checkouts (default: .corpus_cache).",
    )
    parser.add_argument(
        "--fetch-only",
        action="store_true",
        help="Fetch pinned upstream showcase repositories into --cache-dir and exit without building maps.",
    )
    parser.add_argument(
        "--no-fetch",
        action="store_true",
        help="Skip automatic fetching of pinned upstream showcase repositories before candidate discovery.",
    )
    args = parser.parse_args()

    if args.fetch_only:
        fetched = fetch_showcase_areas(cache_dir=args.cache_dir)
        log.info(f"Showcase repositories ready: {sorted(fetched.keys())}")
        return

    args.outdir.mkdir(parents=True, exist_ok=True)
    candidates = resolve_candidate_areas(cache_dir=args.cache_dir, fetch=not args.no_fetch)
    log.info(f"Found {len(candidates)} candidate areas for site generation.")

    rendered = []
    for cand in candidates:
        if len(cand) >= 5:
            category, name, source_path, is_dir, cand_timeout = cand[:5]
        else:
            category, name, source_path, is_dir = cand[:4]
            cand_timeout = getattr(cand, "solver_timeout", None)
        cand_scales = cand[5] if len(cand) >= 6 else getattr(cand, "terrain_scales", None)
        cand_relationships = cand[6] if len(cand) >= 7 else getattr(cand, "relationships", ())

        is_composite = isinstance(source_path, Sequence) and not isinstance(source_path, (str, bytes, Path))
        if is_composite and args.composite_solver_timeout is not None:
            timeout = args.composite_solver_timeout
        elif cand_timeout is not None:
            timeout = cand_timeout
        else:
            timeout = args.solver_timeout

        extra_kwargs: dict[str, str | tuple[Path, ...]] = {}
        if cand_scales is not None:
            extra_kwargs["terrain_scales"] = cand_scales
        if cand_relationships:
            extra_kwargs["relationships"] = cand_relationships
        elapsed = render_area(
            name,
            source_path,
            is_dir,
            args.outdir,
            solver_timeout=timeout,
            **extra_kwargs,  # type: ignore[arg-type]
        )
        rendered.append((category, name, elapsed))

    generate_index_html(rendered, args.outdir)
    log.info(f"Pages build complete in {args.outdir}")


if __name__ == "__main__":
    main()
