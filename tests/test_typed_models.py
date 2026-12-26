import dataclasses
import os
import pytest

from romutil.models import (
    DEFAULT_TERRAIN_SCALES,
    TERRAIN_SCALES_1_1_2,
    UNIFORM_TERRAIN_SCALES,
    AreaData,
    AreaHeader,
    Direction,
    Exit,
    ExtraDescr,
    Help,
    Mobile,
    Object,
    Reset,
    Room,
    Shop,
    Social,
    Special,
    TerrainType,
    build_terrain_scales,
    compute_room_footprints,
    get_terrain_scale,
    merge_areas,
    parse_terrain_scales,
)
from romutil.parser import Parser
import importlib
cli_module = importlib.import_module("romutil.cli")

from tests.conftest import SAMPLE_AREAS_DIR


class TestTypedDataClasses:
    """Positive and negative tests for strongly-typed AST dataclasses."""

    def test_area_header(self):
        header = AreaHeader(
            filename="test.are",
            name="Test Area",
            builder="TestBuilder",
            vnum_min=100,
            vnum_max=200,
        )
        assert header.filename == "test.are"
        assert header.name == "Test Area"
        assert header.builder == "TestBuilder"
        assert header.vnum_min == 100
        assert header.vnum_max == 200

        # Strict typing: subscripting is prohibited
        with pytest.raises(TypeError):
            _ = header[0]  # type: ignore

        # Frozen immutability
        with pytest.raises(dataclasses.FrozenInstanceError):
            header.name = "New Name"  # type: ignore

    def test_exit(self):
        e1 = Exit(
            direction=0,
            dst_vnum=101,
            description="North door",
            keyword="door",
            key_vnum=1000,
            flags=1,
        )
        assert e1.direction == 0
        assert e1.dst_vnum == 101
        assert e1.description == "North door"
        assert e1.keyword == "door"
        assert e1.key_vnum == 1000
        assert e1.flags == 1

        # Subscripting is prohibited
        with pytest.raises(TypeError):
            _ = e1[0]  # type: ignore

        # Equality with tuple is strictly False
        assert e1 != (0, 101)
        assert not (e1 == (0, 101))
        assert not (e1 == "not an exit")

        # Equality with another Exit
        e2 = Exit(direction=0, dst_vnum=101, description="North door", keyword="door", key_vnum=1000, flags=1)
        assert e1 == e2
        e3 = Exit(direction=1, dst_vnum=101)
        assert e1 != e3

        # Hashing
        s = {e1, e2, e3}
        assert len(s) == 2

        # Frozen
        with pytest.raises(dataclasses.FrozenInstanceError):
            e1.dst_vnum = 200  # type: ignore

    def test_extra_descr(self):
        ext = ExtraDescr(keyword="sign", description="A wooden sign.")
        assert ext.keyword == "sign"
        assert ext.description == "A wooden sign."
        with pytest.raises(TypeError):
            _ = ext[0]  # type: ignore

        with pytest.raises(dataclasses.FrozenInstanceError):
            ext.keyword = "other"  # type: ignore

    def test_room(self):
        e1 = Exit(direction=0, dst_vnum=101)
        ext = ExtraDescr(keyword="plaque", description="A gold plaque.")
        # Test passing lists to verify __post_init__ converts to tuples
        room = Room(
            vnum=100,
            name="Hall",
            description="A grand hall.",
            room_flags=4,
            sector=1,
            exits=[e1],  # type: ignore
            extras=[ext],  # type: ignore
        )
        assert room.vnum == 100
        assert room.name == "Hall"
        assert room.description == "A grand hall."
        assert room.room_flags == 4
        assert room.sector == 1
        assert isinstance(room.exits, tuple)
        assert isinstance(room.extras, tuple)
        assert room.exits[0] == e1
        assert room.extras[0] == ext

        with pytest.raises(TypeError):
            _ = room[0]  # type: ignore

        with pytest.raises(dataclasses.FrozenInstanceError):
            room.name = "Other"  # type: ignore

    def test_mobile(self):
        mob = Mobile(
            vnum=100,
            player_name="goblin scout",
            short_desc="a goblin scout",
            long_desc="A goblin scout sneaks around.",
            desc="He looks nasty.",
            race="goblin",
            level=5,
            wealth=50,
            optionals=["opt1"],  # type: ignore
        )
        assert mob.vnum == 100
        assert mob.player_name == "goblin scout"
        assert mob.level == 5
        assert isinstance(mob.optionals, tuple)
        with pytest.raises(TypeError):
            _ = mob[0]  # type: ignore

        with pytest.raises(dataclasses.FrozenInstanceError):
            mob.vnum = 200  # type: ignore

    def test_object(self):
        obj = Object(
            vnum=200,
            name="sword rusty",
            short_desc="a rusty sword",
            desc="A rusty sword lies here.",
            item_type="weapon",
            values=[1, 2, 3, 4, 5],  # type: ignore
            level=3,
            weight=10,
            cost=25,
            optionals=["opt"],  # type: ignore
        )
        assert obj.vnum == 200
        assert obj.name == "sword rusty"
        assert obj.item_type == "weapon"
        assert isinstance(obj.values, tuple)
        assert isinstance(obj.optionals, tuple)
        with pytest.raises(TypeError):
            _ = obj[0]  # type: ignore

        with pytest.raises(dataclasses.FrozenInstanceError):
            obj.cost = 50  # type: ignore

    def test_auxiliary_models(self):
        # Reset
        rst = Reset(command="M", args=(0, 100, 1, 100, 1), comment="* load mob")
        assert rst.command == "M"
        assert rst.args == (0, 100, 1, 100, 1)
        with pytest.raises(TypeError):
            _ = rst[0]  # type: ignore

        # Shop
        shop = Shop(keeper=100, buy_types=(1, 2, 3, 4, 5), profit_buy=120, profit_sell=80, open_hour=8, close_hour=20)
        assert shop.keeper == 100
        with pytest.raises(TypeError):
            _ = shop[0]  # type: ignore

        # Special
        spec = Special(command="M", vnum=100, spec_fun="spec_cast_mage", comment="* spec")
        assert spec.command == "M"
        assert spec.vnum == 100
        with pytest.raises(TypeError):
            _ = spec[0]  # type: ignore

        # Help
        help_entry = Help(level=1, keywords=["TEST", "HELP"], text="Help text")  # type: ignore
        assert isinstance(help_entry.keywords, tuple)
        assert help_entry.level == 1
        with pytest.raises(TypeError):
            _ = help_entry[0]  # type: ignore

        # Social
        soc = Social(name="dance", stages=["dance1", "dance2"])  # type: ignore
        assert isinstance(soc.stages, tuple)
        assert soc.name == "dance"
        with pytest.raises(TypeError):
            _ = soc[0]  # type: ignore

    def test_area_data(self):
        header = AreaHeader(filename="a.are", name="A", builder="B", vnum_min=1, vnum_max=10)
        r1 = Room(vnum=1, name="R1", description="D1")
        r2 = Room(vnum=2, name="R2", description="D2")
        area = AreaData(
            header=header,
            rooms=[r1, r2],  # type: ignore
        )
        assert area.header == header
        assert isinstance(area.rooms, tuple)
        assert len(area.rooms) == 2
        assert area.mobiles == ()
        assert area.objects == ()
        assert area.resets == ()
        assert area.shops == ()
        assert area.specials == ()
        assert area.helps == ()
        assert area.socials == ()
        assert area.reset_message is None
        assert area.flag is None

        # Verify legacy sequence/dict emulation methods are removed
        with pytest.raises(TypeError):
            _ = len(area)  # type: ignore
        with pytest.raises(TypeError):
            _ = area[0]  # type: ignore
        with pytest.raises(TypeError):
            _ = iter(area)  # type: ignore

    def test_direction_model_invariants(self):
        expected_dirs = [
            (0, Direction.north),
            (1, Direction.east),
            (2, Direction.south),
            (3, Direction.west),
            (4, Direction.up),
            (5, Direction.down),
            (6, Direction.northeast),
            (7, Direction.northwest),
            (8, Direction.southeast),
            (9, Direction.southwest),
        ]
        assert len(Direction) == 10
        for val, enum_member in expected_dirs:
            assert Direction(val) == enum_member
            assert enum_member.invert().invert() == enum_member

        assert Direction.north.invert() == Direction.south
        assert Direction.south.invert() == Direction.north
        assert Direction.east.invert() == Direction.west
        assert Direction.west.invert() == Direction.east
        assert Direction.up.invert() == Direction.down
        assert Direction.down.invert() == Direction.up
        assert Direction.northeast.invert() == Direction.southwest
        assert Direction.southwest.invert() == Direction.northeast
        assert Direction.northwest.invert() == Direction.southeast
        assert Direction.southeast.invert() == Direction.northwest

    def test_parser_returns_strongly_typed_ast(self):
        """Parser returns an AreaData instance with Room instances for all rooms."""
        parser = Parser()
        minimal_area = """#AREA
test_typed.are~
Typed Area~
{ 1 10 } Builder~
100 199

#ROOMS
#100
First Room~
Description one.~
0 0 0
D0
Door to 101~
~
0 0 101
S
#101
Second Room~
Description two.~
0 0 0
D2
Door to 100~
~
0 0 100
S
#0

#$
"""
        result = parser.parse(minimal_area)
        assert isinstance(result, AreaData)
        assert isinstance(result.header, AreaHeader)
        assert result.header.name == "Typed Area"
        assert len(result.rooms) == 2

        for r in result.rooms:
            assert isinstance(r, Room)
            assert not isinstance(r, tuple)
            for e in r.exits:
                assert isinstance(e, Exit)
                assert not isinstance(e, tuple)

    @pytest.mark.skipif(not os.path.isdir(SAMPLE_AREAS_DIR), reason="QuickMUD area files not available")
    def test_real_area_all_strongly_typed(self):
        filepath = os.path.join(SAMPLE_AREAS_DIR, "smurf.are")
        parser = Parser()
        with open(filepath, "r", encoding="latin-1") as f:
            result = parser.parse(f.read())

        assert isinstance(result, AreaData)
        assert isinstance(result.header, AreaHeader)
        assert len(result.rooms) > 0
        for r in result.rooms:
            assert isinstance(r, Room)
            assert not isinstance(r, tuple)
            for e in r.exits:
                assert isinstance(e, Exit)
                assert not isinstance(e, tuple)

        for m in result.mobiles:
            assert isinstance(m, Mobile)
            assert not isinstance(m, tuple)

        for o in result.objects:
            assert isinstance(o, Object)
            assert not isinstance(o, tuple)

        for rst in result.resets:
            assert isinstance(rst, Reset)
            assert not isinstance(rst, tuple)

    def test_cli_legacy_fallback(self, monkeypatch, tmp_path):
        """Covers cli.main fallback when parser returns raw section tuples instead of AreaData."""
        class LegacyParser:
            def parse(self, content):
                return [
                    ('#AREA', ('legacy.are', 'Legacy Area', 'Builder', (1, 10))),
                    ('#ROOMS', [(100, 'Room 100', 'Desc', [(1, 101)]), (101, 'Room 101', 'Desc', [(4, 100)])]),
                ]

        monkeypatch.setattr(cli_module, "Parser", LegacyParser)
        test_file = tmp_path / "legacy.are"
        test_file.write_text("dummy")

        with pytest.raises(TypeError, match="Expected AreaData"):
            cli_module.main([test_file], str(tmp_path / "out"))


class TestModelEdgeCases:
    """Targeted coverage tests for models.py methods."""

    def test_merge_areas_edge_cases(self):
        # Empty areas list
        empty_merged = merge_areas([])
        assert empty_merged.header is not None
        assert empty_merged.header.name == "Composite Area"
        assert len(empty_merged.rooms) == 0

        # Single area with custom title
        r1 = Room(vnum=1, name="R1", description="D")
        hdr = AreaHeader(filename="a.are", name="Orig", builder="B", vnum_min=1, vnum_max=1)
        area = AreaData(header=hdr, rooms=(r1,))

        merged = merge_areas([area], title="Super World")
        assert merged.header is not None
        assert merged.header.name == "Super World"

        # 2-3 areas keep ' + '-joined auto-title
        def _make_area(idx: int) -> AreaData:
            hdr_i = AreaHeader(filename=f"a{idx}.are", name=f"Area {idx}", builder="B", vnum_min=idx, vnum_max=idx)
            room_i = Room(vnum=idx, name=f"R{idx}", description="D")
            return AreaData(header=hdr_i, rooms=(room_i,))

        merged_two = merge_areas([_make_area(1), _make_area(2)])
        assert merged_two.header is not None
        assert merged_two.header.name == "Area 1 + Area 2"

        merged_three = merge_areas([_make_area(1), _make_area(2), _make_area(3)])
        assert merged_three.header is not None
        assert merged_three.header.name == "Area 1 + Area 2 + Area 3"

        # >3 areas shorten auto-title to avoid overflowing viewer toolbars
        merged_five = merge_areas([_make_area(i) for i in range(1, 6)])
        assert merged_five.header is not None
        assert merged_five.header.name == "Area 1 + 4 more areas"

        # Explicit title overrides auto-shortening even when >3 areas
        merged_five_custom = merge_areas([_make_area(i) for i in range(1, 6)], title="Custom Five-Area Region")
        assert merged_five_custom.header is not None
        assert merged_five_custom.header.name == "Custom Five-Area Region"


def test_indoor_flag_normalizes_terrain_to_inside():
    from romutil.models import Room, TerrainType

    out = Room(vnum=1, name="a", description="", room_flags=0, sector=3)
    inn = Room(vnum=2, name="b", description="", room_flags=8, sector=3)
    ascii_inn = Room(vnum=3, name="c", description="", room_flags="AD", sector=3)
    piped_inn = Room(vnum=4, name="d", description="", room_flags="8|16", sector=3)
    ascii_out = Room(vnum=5, name="e", description="", room_flags="AC", sector=3)
    assert out.terrain == TerrainType.FOREST
    assert inn.terrain == TerrainType.INSIDE
    assert ascii_inn.terrain == TerrainType.INSIDE
    assert piped_inn.terrain == TerrainType.INSIDE
    assert ascii_out.terrain == TerrainType.FOREST
    assert inn.sector == 3
    assert ascii_inn.sector == 3


class TestTerrainScalesAndFootprints:
    """Positive and negative tests for terrain scale builders, parsers, and default 1:1:1 footprints."""

    def test_build_terrain_scales_and_presets(self):
        import romutil
        from romutil.models import (
            DEFAULT_TERRAIN_SCALES,
            TERRAIN_SCALES_1_1_2,
            UNIFORM_TERRAIN_SCALES,
            TerrainType,
            build_terrain_scales,
        )

        assert romutil.TERRAIN_SCALES_1_1_2 == TERRAIN_SCALES_1_1_2
        assert romutil.build_terrain_scales is build_terrain_scales

        uniform = build_terrain_scales()
        assert uniform == UNIFORM_TERRAIN_SCALES
        assert set(uniform.keys()) == set(TerrainType)
        assert all(v == 1 for v in uniform.values())

        scaled_112 = build_terrain_scales(1, 1, 2)
        assert scaled_112 == TERRAIN_SCALES_1_1_2
        for t in (TerrainType.INSIDE, TerrainType.UNDERGROUND, TerrainType.UNUSED, TerrainType.UNKNOWN):
            assert scaled_112[t] == 1
        for t in (TerrainType.CITY, TerrainType.WATER_SWIM):
            assert scaled_112[t] == 1
        for t in (
            TerrainType.FIELD,
            TerrainType.FOREST,
            TerrainType.HILLS,
            TerrainType.MOUNTAIN,
            TerrainType.WATER_NOSWIM,
            TerrainType.UNDERWATER,
            TerrainType.OCEANFLOOR,
            TerrainType.AIR,
            TerrainType.DESERT,
            TerrainType.LAVA,
            TerrainType.SWAMP,
            TerrainType.ICE,
        ):
            assert scaled_112[t] == 2

        assert build_terrain_scales(1, 2, 4) == DEFAULT_TERRAIN_SCALES

    @pytest.mark.parametrize(
        "args",
        [
            (0, 1, 1),
            (1, 0, 1),
            (1, 1, 0),
            (-1, 1, 1),
            (True, 1, 1),
            (1, False, 1),
            (1, 1, True),
            (1.5, 1, 1),
            ("bad", 1, 1),
            (None, 1, 1),
        ],
    )
    def test_build_terrain_scales_rejects_invalid_values(self, args):
        from romutil.models import build_terrain_scales

        with pytest.raises(ValueError):
            build_terrain_scales(*args)

    def test_parse_terrain_scales_valid_inputs(self):
        import romutil
        from romutil.models import (
            DEFAULT_TERRAIN_SCALES,
            TERRAIN_SCALES_1_1_2,
            UNIFORM_TERRAIN_SCALES,
            TerrainType,
            parse_terrain_scales,
        )

        assert romutil.parse_terrain_scales is parse_terrain_scales
        assert parse_terrain_scales(None) is None
        assert parse_terrain_scales("1:1:1") == UNIFORM_TERRAIN_SCALES
        assert parse_terrain_scales("1:1:2") == TERRAIN_SCALES_1_1_2
        assert parse_terrain_scales(" 1 : 2 : 4 ") == DEFAULT_TERRAIN_SCALES
        assert parse_terrain_scales([1, 1, 2]) == TERRAIN_SCALES_1_1_2
        assert parse_terrain_scales((1, 2, 4)) == DEFAULT_TERRAIN_SCALES

        parsed_map = parse_terrain_scales({TerrainType.CITY: 2, "forest": 3})  # type: ignore[dict-item]
        assert parsed_map == {TerrainType.CITY: 2, TerrainType.FOREST: 3}

    @pytest.mark.parametrize(
        "bad_spec",
        [
            "",
            "1:1",
            "1:1:2:4",
            "1:1:",
            "0:1:2",
            "1:0:2",
            "1:1:-2",
            "1:a:2",
            "1:1.5:2",
            b"1:1:2",
            123,
            True,
            (1, 2),
            (1, 2, 3, 4),
            (True, 1, 2),
            (1, 0, 2),
            (1, 1.5, 2),
            ("1", "1", "2"),
            {"bogus": 2},
            {123: 2},
            {TerrainType.CITY: True},
            {TerrainType.CITY: 0},
            {TerrainType.CITY: 1.5},
        ],
    )
    def test_parse_terrain_scales_rejects_invalid_inputs(self, bad_spec):
        from romutil.models import parse_terrain_scales

        with pytest.raises(ValueError):
            parse_terrain_scales(bad_spec)  # type: ignore[arg-type]

    def test_default_footprints_use_uniform_1_1_1_scale(self):
        from romutil.models import (
            TERRAIN_SCALES_1_1_2,
            Room,
            TerrainType,
            compute_room_footprints,
            get_terrain_scale,
        )

        assert get_terrain_scale(None) == 1
        assert get_terrain_scale(TerrainType.INSIDE) == 1
        assert get_terrain_scale(TerrainType.CITY) == 1
        assert get_terrain_scale(TerrainType.FOREST) == 1
        assert get_terrain_scale("unknown_value") == 1

        assert get_terrain_scale(TerrainType.CITY, TERRAIN_SCALES_1_1_2) == 1
        assert get_terrain_scale(TerrainType.FOREST, TERRAIN_SCALES_1_1_2) == 2

        rooms = {
            1: Room(vnum=1, name="Inn", description="", sector=0),
            2: Room(vnum=2, name="Street", description="", sector=1),
            3: Room(vnum=3, name="Woods", description="", sector=3),
        }
        unit, scales, extents = compute_room_footprints(rooms)
        assert unit == 1
        assert scales == {1: 1, 2: 1, 3: 1}
        assert extents == {1: (0, 0), 2: (0, 0), 3: (0, 0)}

        unit_112, scales_112, extents_112 = compute_room_footprints(rooms, TERRAIN_SCALES_1_1_2)
        assert unit_112 == 2
        assert scales_112 == {1: 1, 2: 1, 3: 2}
        assert extents_112 == {1: (1, 0), 2: (1, 0), 3: (2, 1)}


class TestSurfaceTerrainTaxonomy:
    """Tests for SURFACE_TERRAINS, is_surface_terrain, and surface_separation option."""

    def test_surface_terrains_partition_all_enum_members(self):
        from romutil.models import SURFACE_TERRAINS, TerrainType, is_surface_terrain

        expected_surface = {
            TerrainType.CITY,
            TerrainType.FIELD,
            TerrainType.FOREST,
            TerrainType.HILLS,
            TerrainType.MOUNTAIN,
            TerrainType.WATER_SWIM,
            TerrainType.WATER_NOSWIM,
            TerrainType.DESERT,
            TerrainType.SWAMP,
            TerrainType.ICE,
        }
        assert SURFACE_TERRAINS == expected_surface
        for terrain in TerrainType:
            assert is_surface_terrain(terrain) is (terrain in expected_surface)

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("city", True),
            ("  FIELD  ", True),
            ("Water_NoSwim", True),
            ("inside", False),
            ("underground", False),
            ("air", False),
            ("lava", False),
            ("unknown_terrain", False),
            ("", False),
            (None, False),
        ],
    )
    def test_is_surface_terrain_strings_and_none(self, value, expected):
        from romutil.models import is_surface_terrain

        assert is_surface_terrain(value) is expected

    def test_room_indoors_flag_normalizes_to_non_surface(self):
        from romutil.models import (
            ROOM_INDOORS_FLAG,
            TerrainType,
            is_surface_terrain,
            normalize_room_terrain,
        )

        # Sector 1 (CITY) with ROOM_INDOORS flag normalizes to INSIDE (non-surface)
        normalized = normalize_room_terrain(sector=1, room_flags=ROOM_INDOORS_FLAG)
        assert normalized == TerrainType.INSIDE
        assert is_surface_terrain(normalized) is False

    def test_layout_options_surface_separation_default_and_override(self):
        from romutil.types import LayoutOptions

        assert LayoutOptions().surface_separation is True
        assert LayoutOptions(surface_separation=False).surface_separation is False

    @pytest.mark.parametrize(
        "flags,expected",
        [
            ("indoors", True),
            ("nomob indoors safe", True),
            ("INDOORS", True),
            ("dark nomob", False),
            ("4|8", True),
            ("AD", True),
            ("dark | safe", False),
            ("|", False),
            ("", False),
        ],
    )
    def test_has_indoors_flag_named_and_bitmask_variants(self, flags, expected):
        from romutil.models import has_indoors_flag

        assert has_indoors_flag(flags) is expected

    def test_normalize_room_terrain_preserves_underground_with_indoors_flag(self):
        from romutil.models import AreaDialect, TerrainType, normalize_room_terrain

        assert normalize_room_terrain(sector=1, room_flags="indoors", dialect=AreaDialect.SMAUG) == TerrainType.INSIDE
        assert (
            normalize_room_terrain(sector=13, room_flags="dark indoors", dialect=AreaDialect.SMAUG)
            == TerrainType.UNDERGROUND
        )
        assert (
            normalize_room_terrain(sector=13, room_flags="dark", dialect=AreaDialect.SMAUG)
            == TerrainType.UNDERGROUND
        )
        assert (
            normalize_room_terrain(sector=-1, room_flags="AD", dialect=AreaDialect.ROM)
            == TerrainType.INSIDE
        )
