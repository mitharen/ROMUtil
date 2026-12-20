"""Historical area layout defect regression test suite.

Verifies end-to-end spatial layout invariants across authentic ROM area files:
- Sewer (sewer.are): parallel branch coordinate isolation and corridor non-penetration.
- Thalos (thalos.are): split-pair boundary port alignment, elevation, and exit shear.
- Midgaard (midgaard.are): Main Street collinearity, Clan Road elevation, zero collisions.
- Moria (moria.are): orthogonal bridge series elasticity, typed clearance, zero crossings.
- New Thalos (newthalos.are): East Gate and Sultan's Palace Garden axis alignment and clearance.
"""

from __future__ import annotations

from pathlib import Path
import pytest

from romutil.layout import HierarchicalLayoutSolver, LayoutGraph, Segment3D, segments_intersect_3d
from romutil.models import TERRAIN_SCALES_1_1_2, merge_areas
from romutil.parser import parse_file
from romutil.types import Coord3D, LayoutOptions, SolverStatus, WorldGraph
from tests.regressions.invariants import (
    assert_axis_aligned_exits,
    assert_corridor_non_penetration,
    assert_zero_coordinate_collisions,
)

pytestmark = [pytest.mark.regression]

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures" / "areas"


class TestSewerRegression:
    """Regression suite verifying spatial decomposition and branch isolation for sewer.are."""

    def test_sewer_branch_isolation_and_clearance(self) -> None:
        """Sewer solves with 177 distinct room coordinates and isolated parallel branches."""
        area = parse_file(FIXTURES_DIR / "sewer.are")
        graph = WorldGraph.from_area_data(area)
        assert len(graph.rooms) == 177

        solver = HierarchicalLayoutSolver.production()
        layout = solver.solve(graph, LayoutOptions(timeout_seconds=30))

        assert layout.diagnostics.status in (SolverStatus.FEASIBLE, SolverStatus.OPTIMAL)
        assert len(layout.coordinates) == 177

        # Invariant 1: Zero coordinate collisions across all 177 rooms
        assert_zero_coordinate_collisions(layout)

        # Invariant 2: Parallel cut branches do not overlap
        coords = layout.coordinates
        assert coords[7219] != coords[7231]
        assert coords[7217] != coords[7230]
        assert coords[7218] != coords[7229]

        # Invariant 3: Corridor between rooms 7011 and 7021 avoids interior room 7012
        assert_corridor_non_penetration(layout, graph)

        # Invariant 4: Eastern ledge rooms (7116-7120) are collinear along N-S axis
        ledge_coords = [coords[v] for v in [7116, 7117, 7118, 7119, 7120]]
        for i in range(len(ledge_coords) - 1):
            assert ledge_coords[i + 1].x == ledge_coords[i].x
            assert ledge_coords[i + 1].z == ledge_coords[i].z
            assert ledge_coords[i].y - ledge_coords[i + 1].y >= 1


class TestThalosRegression:
    """Regression suite verifying split-pair boundary port alignment for thalos.are."""

    def test_thalos_split_pair_boundary_alignment_and_elevation(self) -> None:
        """Thalos split-pair boundary ports solve on-axis with planar elevation and zero exit shear."""
        area = parse_file(FIXTURES_DIR / "thalos.are")
        graph = WorldGraph.from_area_data(area)

        solver = HierarchicalLayoutSolver.production()
        layout = solver.solve(graph, LayoutOptions(timeout_seconds=30))

        assert layout.diagnostics.status in (SolverStatus.FEASIBLE, SolverStatus.OPTIMAL)
        coords = layout.coordinates

        # Invariant 1: Zero coordinate collisions
        assert_zero_coordinate_collisions(layout)

        # Invariant 2: Split-pair boundary ports align on-axis and at planar elevation z=2
        assert 5243 in coords and 5241 in coords
        c5243 = coords[5243]
        c5241 = coords[5241]

        assert c5241.x - c5243.x >= 1
        assert c5241.y == c5243.y, f"Split-pair boundary ports differ in y: {c5243} vs {c5241}"
        assert c5243.z == 2 and c5241.z == 2, f"Expected elevation z=2, got {c5243.z} and {c5241.z}"

        # Invariant 3: Key cardinal exit corridors have zero perpendicular shear
        designated_exits = [
            (5243, 5241),
            (5201, 5239),
            (5239, 5240),
            (5240, 5241),
            (5214, 5211),
            (5211, 5210),
            (5210, 5209),
        ]
        assert_axis_aligned_exits(layout, graph, designated_exits)

        # Invariant 4: No corridor penetrations across Thalos
        assert_corridor_non_penetration(layout, graph)


class TestMidgaardRegression:
    """Regression suite verifying Main Street collinearity and Clan Road elevation in midgaard.are."""

    def test_midgaard_main_street_collinearity_and_clan_road_elevation(self) -> None:
        """Midgaard solves with Main Street collinear, Clan Road elevated north of Temple Square, and zero collisions."""
        area = parse_file(FIXTURES_DIR / "midgaard.are")
        graph = WorldGraph.from_area_data(area)
        assert len(graph.rooms) == 143

        solver = HierarchicalLayoutSolver.production()
        layout = solver.solve(graph, LayoutOptions(timeout_seconds=30))

        assert layout.diagnostics.status in (SolverStatus.FEASIBLE, SolverStatus.OPTIMAL)
        assert len(layout.coordinates) == 143
        coords = layout.coordinates

        # Invariant 1: Zero coordinate collisions across all 143 rooms
        assert_zero_coordinate_collisions(layout)

        # Invariant 2: Main Street collinearity at ground elevation z=0
        main_y = coords[3014].y
        main_street_vnums = [3053, 3012, 3013, 3014, 3015, 3016, 3040]
        for v in main_street_vnums:
            assert v in coords
            assert coords[v].y == main_y, f"Main Street room {v} at y={coords[v].y}, expected {main_y}"
            assert coords[v].z == 0, f"Main Street room {v} at z={coords[v].z}, expected 0"

        # Invariant 3: Main Street exit segments have zero perpendicular shear
        main_street_exits = [
            (3012, 3013),
            (3013, 3014),
            (3014, 3015),
            (3015, 3016),
        ]
        assert_axis_aligned_exits(layout, graph, main_street_exits)

        # Invariant 4: Clan Road routes north of Temple Square with collinear alignment at z=0
        assert coords[3315].y > coords[3005].y, "Clan Road must route north of Temple Square"
        clan_y = coords[3315].y
        for v in [3258, 3266, 3315, 3301, 3302, 3303]:
            assert v in coords
            assert coords[v].y == clan_y, f"Clan Road room {v} at y={coords[v].y}, expected {clan_y}"
        assert coords[3315].z == 0, "Clan Road must remain on ground elevation z=0"
        assert coords[3258].y != coords[3001].y, "Clan Road must not penetrate Cleric Inner Sanctum latitude"

        # Invariant 5: Key boundary port pairs do not collide
        assert coords[3009] != coords[3004]
        assert coords[3028] != coords[3049]
        assert coords[3029] != coords[3203]

        # Invariant 6: Strict corridor non-penetration across all Midgaard rooms
        assert_corridor_non_penetration(layout, graph)

        # Invariant 7: Park Entrance (3105) and Small Path (3108) align strictly on-axis
        assert coords[3105].x == coords[3108].x and coords[3108].y < coords[3105].y and coords[3105].z == coords[3108].z


class TestMoriaRegression:
    """Regression suite verifying orthogonal bridge elasticity and optimality for moria.are."""

    def test_moria_orthogonal_bridge_elasticity_and_optimality(self) -> None:
        """Moria solves to OPTIMAL status with 121 rooms, 0 collisions, and 0 corridor crossings."""
        area = parse_file(FIXTURES_DIR / "moria.are")
        graph = WorldGraph.from_area_data(area)
        assert len(graph.rooms) == 121

        solver = HierarchicalLayoutSolver.production()
        layout = solver.solve(graph, LayoutOptions(timeout_seconds=20))

        # Invariant 1: Solves to OPTIMAL status
        assert layout.diagnostics.status == SolverStatus.OPTIMAL
        assert len(layout.coordinates) == 121
        coords = layout.coordinates

        # Invariant 2: Zero coordinate collisions across all 121 rooms
        assert_zero_coordinate_collisions(layout)

        # Invariant 3: Strict corridor non-penetration
        assert_corridor_non_penetration(layout, graph)

        # Invariant 4: Zero corridor crossings across all active planar edges
        simplified = solver.simplifier.simplify(
            LayoutGraph.from_world_graph(graph), LayoutOptions(timeout_seconds=10)
        )
        segments: list[tuple[int, int, Segment3D]] = []
        for e in simplified.graph.edges:
            if e.cut or e.src not in coords or e.dst not in coords:
                continue
            segments.append((e.src, e.dst, Segment3D(coords[e.src], coords[e.dst])))

        crossings: list[tuple[tuple[int, int], tuple[int, int]]] = []
        for i in range(len(segments)):
            u1, v1, s1 = segments[i]
            for j in range(i + 1, len(segments)):
                u2, v2, s2 = segments[j]
                if len({u1, v1, u2, v2}) < 4:
                    continue
                if segments_intersect_3d(s1, s2):
                    crossings.append(((u1, v1), (u2, v2)))

        assert crossings == [], f"Found corridor crossings in Moria: {crossings}"

        # Invariant 5: Preserves all three vertical holes strictly along Z without planar shear
        for upper, lower in ((4020, 4064), (4021, 4115), (4074, 4171)):
            assert coords[lower].x == coords[upper].x
            assert coords[lower].y == coords[upper].y
            assert coords[lower].z < coords[upper].z


class TestMidgaardHaonShireCompositeRegression:
    """Regression suite verifying Shire-Midgaard boundary alignment in composite layout."""

    def test_shire_midgaard_boundary_axis_alignment(self) -> None:
        """Composite midgaard + haon + shire aligns (1149, 1150) on Y/Z with x(1150) > x(1149)."""
        area = merge_areas(
            [
                parse_file(FIXTURES_DIR / "midgaard.are"),
                parse_file(FIXTURES_DIR / "haon.are"),
                parse_file(FIXTURES_DIR / "shire.are"),
            ]
        )
        graph = WorldGraph.from_area_data(area)

        solver = HierarchicalLayoutSolver.production()
        layout = solver.solve(graph, LayoutOptions(timeout_seconds=30))

        assert layout.diagnostics.status in (SolverStatus.FEASIBLE, SolverStatus.OPTIMAL)
        assert_zero_coordinate_collisions(layout)

        coords = layout.coordinates
        assert 1149 in coords and 1150 in coords
        c1149 = coords[1149]
        c1150 = coords[1150]
        assert c1149.y == c1150.y, f"Expected y(1149) == y(1150), got {c1149} vs {c1150}"
        assert c1149.z == c1150.z, f"Expected z(1149) == z(1150), got {c1149} vs {c1150}"
        assert c1150.x > c1149.x, f"Expected x(1150) > x(1149), got {c1149} vs {c1150}"
        assert coords[3014].y == coords[3040].y


class TestNewThalosRegression:
    """Regression suite verifying gate alignment and corridor clearance for newthalos.are."""

    def test_newthalos_standalone_east_gate_alignment_and_clearance(self) -> None:
        """New Thalos solves with 257 rooms, axis-aligned East Gate and Palace Garden exits, and zero collisions."""
        area = parse_file(FIXTURES_DIR / "newthalos.are")
        graph = WorldGraph.from_area_data(area)
        assert len(graph.rooms) == 257

        solver = HierarchicalLayoutSolver.production()
        layout = solver.solve(graph, LayoutOptions(timeout_seconds=30))

        assert layout.diagnostics.status in (SolverStatus.FEASIBLE, SolverStatus.OPTIMAL)
        assert len(layout.coordinates) == 257
        coords = layout.coordinates

        # Invariant 1: Zero coordinate collisions across all 257 rooms
        assert_zero_coordinate_collisions(layout)

        # Invariant 2: Strict corridor non-penetration across all New Thalos rooms
        assert_corridor_non_penetration(layout, graph)

        # Invariant 3: East Gate (9531 <-> 9668) and Sultan's Palace Garden (9673 <-> 9678)
        # are strictly axis-aligned with zero perpendicular shear
        assert_axis_aligned_exits(layout, graph, [(9531, 9668), (9673, 9678)])
        assert coords[9668].x > coords[9531].x
        assert coords[9678].x < coords[9673].x

        # Invariant 4: Bridge Over Ishtar River (9512) crosses above Ishtar River (9585) along -Z
        # with continuous pure-East river (9586 -> 9585 -> 9584), pure-South Southern Gate approach
        # (9512 -> 9513 -> 9511), boat ramp alignment (9535 -> 9543 -> 9586), and 3D ramp (9510 -> 9512)
        assert_axis_aligned_exits(
            layout,
            graph,
            [(9586, 9585), (9585, 9584), (9535, 9543), (9543, 9586), (9512, 9513), (9513, 9511)],
        )
        assert coords[9584].x > coords[9585].x > coords[9586].x
        assert coords[9512].y > coords[9513].y > coords[9511].y
        assert coords[9585].x == coords[9512].x
        assert coords[9585].y == coords[9512].y
        assert coords[9585].z == coords[9512].z - 1
        assert coords[9512].x == coords[9510].x
        assert coords[9512].y < coords[9510].y
        assert coords[9512].z > coords[9510].z


class TestGnomeScaledRegression:
    """Regression suite verifying terrain-scaled clearance and non-penetration for gnome.are."""

    def test_gnome_scaled_1_1_2_clearance_and_non_penetration(self) -> None:
        """Gnome Village solves at 1:1:2 terrain scales with 89 rooms, zero collisions, and clean corridors."""
        area = parse_file(FIXTURES_DIR / "gnome.are")
        graph = WorldGraph.from_area_data(area)
        assert len(graph.rooms) == 89

        solver = HierarchicalLayoutSolver.production()
        layout = solver.solve(
            graph,
            LayoutOptions(timeout_seconds=30, terrain_scales=TERRAIN_SCALES_1_1_2),
        )

        assert layout.diagnostics.status in {SolverStatus.OPTIMAL, SolverStatus.FEASIBLE}
        assert len(layout.coordinates) == 89
        assert_zero_coordinate_collisions(layout)
        assert_corridor_non_penetration(layout, graph)


class TestDrowRegression:
    """Regression suite verifying coordinate uniqueness and branch separation for drow.are."""

    def test_drow_uniform_layout_separation_and_zero_collisions(self) -> None:
        """Drow City solves at uniform 1:1:1 scale with 51 distinct rooms and separated hallway branches."""
        area = parse_file(FIXTURES_DIR / "drow.are")
        graph = WorldGraph.from_area_data(area)
        assert len(graph.rooms) == 51

        solver = HierarchicalLayoutSolver.production()
        layout = solver.solve(graph, LayoutOptions(timeout_seconds=30))

        assert layout.diagnostics.status in {SolverStatus.OPTIMAL, SolverStatus.FEASIBLE}
        assert len(layout.coordinates) == 51
        assert_zero_coordinate_collisions(layout)
        assert layout.coordinates[5128] != layout.coordinates[5134]


class TestToHellRegression:
    """Regression suite verifying corridor clearance and axis-aligned exits for tohell.are."""

    def test_tohell_uniform_clearance_and_hallway_alignment(self) -> None:
        """Descent to Hell solves at uniform 1:1:1 scale with 141 rooms, zero collisions, and aligned hallway exits."""
        area = parse_file(FIXTURES_DIR / "tohell.are")
        graph = WorldGraph.from_area_data(area)
        assert len(graph.rooms) == 141

        solver = HierarchicalLayoutSolver.production()
        layout = solver.solve(graph, LayoutOptions(timeout_seconds=30))

        assert layout.diagnostics.status in {SolverStatus.OPTIMAL, SolverStatus.FEASIBLE}
        assert len(layout.coordinates) == 141
        assert_zero_coordinate_collisions(layout)
        assert_corridor_non_penetration(layout, graph)
        assert_axis_aligned_exits(layout, graph, [(10534, 10535)])


def _manhattan_distance(a: Coord3D, b: Coord3D) -> int:
    """Return the 3D Manhattan distance between two integer room coordinates."""
    return abs(a.x - b.x) + abs(a.y - b.y) + abs(a.z - b.z)


class TestEasternDesertWingRegression:
    """Regression suite verifying desert wing alignment and pyramid proximity."""

    def test_eastern_desert_wing_alignment_and_proximity(self) -> None:
        """Eastern desert + Mega-City One + Pyramid solves cleanly at 1:1:1 and 1:1:2."""
        area = merge_areas(
            [
                parse_file(FIXTURES_DIR / "eastern.are"),
                parse_file(FIXTURES_DIR / "mega1.are"),
                parse_file(FIXTURES_DIR / "pyramid.are"),
            ]
        )
        graph = WorldGraph.from_area_data(area)
        assert len(graph.rooms) == 135

        for terrain_scales in (None, TERRAIN_SCALES_1_1_2):
            solver = HierarchicalLayoutSolver.production()
            layout = solver.solve(
                graph,
                LayoutOptions(timeout_seconds=30, terrain_scales=terrain_scales),
            )

            assert layout.diagnostics.status in {SolverStatus.OPTIMAL, SolverStatus.FEASIBLE}
            assert len(layout.coordinates) == 135
            assert_zero_coordinate_collisions(layout)
            assert_axis_aligned_exits(layout, graph, [(5057, 8700), (5062, 8001)])
            assert _manhattan_distance(layout.coordinates[8717], layout.coordinates[8719]) <= 12


class TestMidgaardSkyChainRegression:
    """Regression suite verifying vertical stratification across Midgaard, Redferne, and Dylan."""

    def test_midgaard_sky_chain_alignment_and_elevation(self) -> None:
        """Midgaard + Redferne + Dylan solves with axis-aligned portals and elevated sky region."""
        dylan_area = parse_file(FIXTURES_DIR / "dylan.are")
        dylan_vnums = {r.vnum for r in dylan_area.rooms}
        area = merge_areas(
            [
                parse_file(FIXTURES_DIR / "midgaard.are"),
                parse_file(FIXTURES_DIR / "redferne.are"),
                dylan_area,
            ]
        )
        graph = WorldGraph.from_area_data(area)
        assert len(graph.rooms) == 248

        solver = HierarchicalLayoutSolver.production()
        layout = solver.solve(graph, LayoutOptions(timeout_seconds=30))

        assert layout.diagnostics.status in {SolverStatus.OPTIMAL, SolverStatus.FEASIBLE}
        assert len(layout.coordinates) == 248
        assert_zero_coordinate_collisions(layout)
        assert_axis_aligned_exits(layout, graph, [(3120, 7914), (7900, 9101)])
        assert layout.coordinates[9199].z >= layout.coordinates[3120].z
        assert min(layout.coordinates[v].z for v in dylan_vnums if v != 9199) > layout.coordinates[3120].z
        assert layout.coordinates[9101].z >= layout.coordinates[3120].z + 4
        assert layout.coordinates[9141].z >= layout.coordinates[3120].z + 5


class TestChapelToHellProximityRegression:
    """Regression suite verifying collision-free proximity across Chapel and Descent to Hell."""

    def test_chapel_to_hell_proximity_and_zero_collisions(self) -> None:
        """Chapel + Descent to Hell solves at 1:1:1 with 208 rooms and bounded transition proximity."""
        area = merge_areas(
            [
                parse_file(FIXTURES_DIR / "chapel.are"),
                parse_file(FIXTURES_DIR / "tohell.are"),
            ]
        )
        graph = WorldGraph.from_area_data(area)
        assert len(graph.rooms) == 208

        solver = HierarchicalLayoutSolver.production()
        layout = solver.solve(graph, LayoutOptions(timeout_seconds=30))

        assert layout.diagnostics.status in {SolverStatus.OPTIMAL, SolverStatus.FEASIBLE}
        assert len(layout.coordinates) == 208
        assert_zero_coordinate_collisions(layout)
        assert _manhattan_distance(layout.coordinates[3458], layout.coordinates[3472]) <= 12


class TestMidgaardUpperSkyAstralWingRegression:
    """Regression suite for Midgaard + Redferne + Dylan + Air + Astral at 1:1:1 and 1:1:2."""

    @pytest.mark.parametrize(
        ("scale_label", "terrain_scales"),
        [("1:1:1", None), ("1:1:2", TERRAIN_SCALES_1_1_2)],
    )
    def test_midgaard_upper_sky_and_astral_wing_alignment_and_elevation(
        self,
        scale_label: str,
        terrain_scales,
    ) -> None:
        """Wing A solves cleanly with axis-aligned portals and stratified Air/Astral elevations."""
        air_area = parse_file(FIXTURES_DIR / "air.are")
        astral_area = parse_file(FIXTURES_DIR / "astral.are")
        air_vnums = {r.vnum for r in air_area.rooms}
        astral_vnums = {r.vnum for r in astral_area.rooms}

        area = merge_areas(
            [
                parse_file(FIXTURES_DIR / "midgaard.are"),
                parse_file(FIXTURES_DIR / "redferne.are"),
                parse_file(FIXTURES_DIR / "dylan.are"),
                air_area,
                astral_area,
            ]
        )
        graph = WorldGraph.from_area_data(area)
        assert len(graph.rooms) == 368

        solver = HierarchicalLayoutSolver.production()
        layout = solver.solve(
            graph,
            LayoutOptions(timeout_seconds=60, terrain_scales=terrain_scales),
        )

        assert layout.diagnostics.status in {SolverStatus.OPTIMAL, SolverStatus.FEASIBLE}, scale_label
        assert len(layout.coordinates) == 368
        assert_zero_coordinate_collisions(layout)
        assert_axis_aligned_exits(
            layout,
            graph,
            [(3005, 3057), (3057, 1017), (1036, 7700), (3120, 7914), (7900, 9101)],
        )
        assert (
            min(layout.coordinates[v].z for v in air_vnums)
            > layout.coordinates[3057].z
            > layout.coordinates[3005].z
        )
        assert min(layout.coordinates[v].z for v in astral_vnums) > layout.coordinates[1036].z


class TestShadowGroveHighTowerWingRegression:
    """Regression suite for Haon + High Tower + Draconia + Galaxy at 1:1:1 and 1:1:2."""

    @pytest.mark.parametrize(
        ("scale_label", "terrain_scales"),
        [("1:1:1", None), ("1:1:2", TERRAIN_SCALES_1_1_2)],
    )
    def test_shadow_grove_high_tower_wing_alignment_and_clearance(
        self,
        scale_label: str,
        terrain_scales,
    ) -> None:
        """Wing B solves cleanly with zero collisions and axis-aligned cross-area portals."""
        area = merge_areas(
            [
                parse_file(FIXTURES_DIR / "haon.are"),
                parse_file(FIXTURES_DIR / "hitower.are"),
                parse_file(FIXTURES_DIR / "draconia.are"),
                parse_file(FIXTURES_DIR / "galaxy.are"),
            ]
        )
        graph = WorldGraph.from_area_data(area)
        assert len(graph.rooms) == 359

        solver = HierarchicalLayoutSolver.production()
        layout = solver.solve(
            graph,
            LayoutOptions(timeout_seconds=60, terrain_scales=terrain_scales),
        )

        assert layout.diagnostics.status in {SolverStatus.OPTIMAL, SolverStatus.FEASIBLE}, scale_label
        assert len(layout.coordinates) == 359
        assert_zero_coordinate_collisions(layout)
        assert_axis_aligned_exits(
            layout,
            graph,
            [
                (6137, 1300),
                (1304, 2201),
                (1306, 9301),
                (1311, 1312),
                (9301, 9302),
                (1390, 1392),
                (1480, 1482),
                (1482, 1483),
            ],
        )


class TestSurfaceSeparationRegression:
    """Regression suite verifying ground-surface XY separation across distinct Z levels."""

    def test_midgaard_sky_chain_dylan_surface_xy_disjoint_and_bridge_aligned(self) -> None:
        """Midgaard + Redferne + Dylan separates ground-surface rooms across Z in XY."""
        from romutil.models import is_surface_terrain

        midgaard_area = parse_file(FIXTURES_DIR / "midgaard.are")
        dylan_area = parse_file(FIXTURES_DIR / "dylan.are")
        midgaard_vnums = {r.vnum for r in midgaard_area.rooms}
        dylan_vnums = {r.vnum for r in dylan_area.rooms}
        area = merge_areas(
            [
                midgaard_area,
                parse_file(FIXTURES_DIR / "redferne.are"),
                dylan_area,
            ]
        )
        graph = WorldGraph.from_area_data(area)
        layout = HierarchicalLayoutSolver.production().solve(
            graph, LayoutOptions(timeout_seconds=30, surface_separation=True)
        )
        assert layout.diagnostics.status in {SolverStatus.OPTIMAL, SolverStatus.FEASIBLE}
        assert_zero_coordinate_collisions(layout)
        c = layout.coordinates

        # Vertical cliff/climb rooms in Dylan remain aligned across Z where directly linked.
        assert_axis_aligned_exits(layout, graph, [(3120, 7914), (7900, 9101)])

        # Zero XY overlap between Midgaard surface rooms and Dylan surface rooms at different Z.
        mg_surf_xy = {
            (c[v].x, c[v].y)
            for v in midgaard_vnums
            if is_surface_terrain(graph.rooms[v].terrain)
        }
        dylan_surf_xy = {
            (c[v].x, c[v].y)
            for v in dylan_vnums
            if is_surface_terrain(graph.rooms[v].terrain)
        }
        assert mg_surf_xy.isdisjoint(dylan_surf_xy)
