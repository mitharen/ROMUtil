"""Comprehensive unit and integration tests for MUD dialect compatibility matrix.

Validates parsing and layout generation across:
- ROM 2.4 / QuickMUD
- Merc 2.1 / 2.2
- Envy 1.0 / 2.0
- DikuMUD III / CircleMUD
- DikuMUD Alfa / Gamma
"""

import os
from pathlib import Path
import pytest

from romutil.models import AreaData, AreaDialect, AreaHeader, Direction, Exit, Room, TerrainType, merge_areas
from romutil.parser import (
    Parser,
    detect_dialect,
    eval_flags,
    normalize_dialect_buffer,
    parse_circlemud_directory,
    parse_file,
    sanitize_ackmud_colour,
)
from romutil.cli import cli, main
from romutil.renderers import build_area_json, generate_html_viewer
from romutil.types import Coord3D, SolvedLayout, WorldGraph


FIXTURES_DIR = Path(__file__).parent / "fixtures" / "dialects"


class TestDialectParserPositive:
    """Positive test cases validating parsing of historical and modern MUD dialects."""

    def test_parse_rom24_fixture(self):
        """Validate standard ROM 2.4 baseline format parsing."""
        filepath = FIXTURES_DIR / "rom24.are"
        area = Parser().parse(filepath.read_text(encoding="utf-8"))

        assert isinstance(area, AreaData)
        assert isinstance(area.header, AreaHeader)
        assert area.header.name == "ROM 2.4 Bastion"
        assert area.header.builder == "{ 5 20 } Alander ROM Bastion"
        assert area.header.vnum_min == 100
        assert area.header.vnum_max == 199

        assert len(area.rooms) == 5
        vnum_map = {r.vnum: r for r in area.rooms}
        assert 100 in vnum_map
        assert 101 in vnum_map

        room_100 = vnum_map[100]
        assert room_100.name == "Bastion Courtyard"
        assert room_100.sector == 1
        assert len(room_100.exits) == 4

        north_exit = next(e for e in room_100.exits if e.direction == 0)
        assert north_exit.dst_vnum == 101
        assert north_exit.keyword == "iron gate"
        assert north_exit.flags == 1

        assert len(area.resets) == 2
        assert len(area.specials) == 0

    def test_parse_merc22_fixture(self):
        """Validate Merc 2.1/2.2 format: single-line header, 5-field doors, piped flags."""
        filepath = FIXTURES_DIR / "merc22.are"
        area = Parser().parse(filepath.read_text(encoding="utf-8"))

        assert isinstance(area, AreaData)
        assert isinstance(area.header, AreaHeader)
        assert area.header.name == "Merc Outpost"
        assert area.header.builder == "Kahn"

        assert len(area.rooms) == 4
        vnum_map = {r.vnum: r for r in area.rooms}
        assert 200 in vnum_map
        room_200 = vnum_map[200]
        assert room_200.name == "Outpost Entrance"

        # Piped bitmask flags 4|8|1024 should evaluate to composite bitmask 1036
        assert room_200.room_flags == 1036

        # Legacy 5-field door parameters parsed without error
        assert len(room_200.exits) == 2
        exit_north = next(e for e in room_200.exits if e.direction == 0)
        assert exit_north.dst_vnum == 201
        assert exit_north.key_vnum == 3005
        assert exit_north.flags == 1
        assert exit_north.keyword == "gate oak"

        # Comments inside resets and specials parsed gracefully
        assert len(area.resets) == 2

    def test_parse_smaug_fixture(self):
        """Validate SMAUG format: 10-direction exits (D0-D9), #ROOMDATA, #AUTHOR, #RANGES, #RESETMSG, #ECONOMY, #REPAIRS."""
        filepath = FIXTURES_DIR / "smaug.are"
        area = Parser().parse(filepath.read_text(encoding="utf-8"))

        assert isinstance(area, AreaData)
        assert isinstance(area.header, AreaHeader)
        assert area.header.name == "Astral Sanctum"
        assert area.header.builder == "Altrag"
        assert area.header.filename == "astral_sanctum.are"

        assert len(area.rooms) == 11
        vnum_map = {r.vnum: r for r in area.rooms}
        assert 500 in vnum_map
        nexus = vnum_map[500]
        assert nexus.name == "Central Nexus"
        assert len(nexus.exits) == 10

        # Check cardinal and vertical exits
        assert next(e for e in nexus.exits if e.direction == 0).dst_vnum == 501  # North
        assert next(e for e in nexus.exits if e.direction == 1).dst_vnum == 502  # East
        assert next(e for e in nexus.exits if e.direction == 2).dst_vnum == 503  # South
        assert next(e for e in nexus.exits if e.direction == 3).dst_vnum == 504  # West
        assert next(e for e in nexus.exits if e.direction == 4).dst_vnum == 505  # Up
        assert next(e for e in nexus.exits if e.direction == 5).dst_vnum == 506  # Down

        # Check diagonal exits
        assert next(e for e in nexus.exits if e.direction == 6).dst_vnum == 507  # Northeast
        assert next(e for e in nexus.exits if e.direction == 7).dst_vnum == 508  # Northwest
        assert next(e for e in nexus.exits if e.direction == 8).dst_vnum == 509  # Southeast
        assert next(e for e in nexus.exits if e.direction == 9).dst_vnum == 510  # Southwest

        # Check reciprocal diagonal exits
        assert next(e for e in vnum_map[507].exits if e.direction == 9).dst_vnum == 500  # SW -> 500
        assert next(e for e in vnum_map[508].exits if e.direction == 8).dst_vnum == 500  # SE -> 500
        assert next(e for e in vnum_map[509].exits if e.direction == 7).dst_vnum == 500  # NW -> 500
        assert next(e for e in vnum_map[510].exits if e.direction == 6).dst_vnum == 500  # NE -> 500

    def test_parse_envy20_fixture(self):
        """Validate Envy 1.0/2.0 format: #AREADATA block, #ROOMDATA, extended sectors, non-standard section skipping."""
        filepath = FIXTURES_DIR / "envy20.are"
        area = Parser().parse(filepath.read_text(encoding="utf-8"))

        assert isinstance(area, AreaData)
        assert isinstance(area.header, AreaHeader)
        assert area.header.name == "Envy Citadel"
        assert area.header.builder == "Kahn"
        assert area.header.vnum_min == 300
        assert area.header.vnum_max == 399

        assert len(area.rooms) == 4
        vnum_map = {r.vnum: r for r in area.rooms}
        assert 300 in vnum_map
        room_300 = vnum_map[300]
        assert room_300.name == "Citadel Water Chamber"
        # Extended Envy sector (9 = underwater, 10 = air)
        assert room_300.sector == 9
        assert vnum_map[301].sector == 10
        assert room_300.terrain == TerrainType.UNDERWATER
        assert vnum_map[301].terrain == TerrainType.AIR
        assert area.dialect == AreaDialect.ENVY

        assert len(room_300.exits) == 2
        assert room_300.exits[0].dst_vnum == 301
        assert room_300.exits[1].dst_vnum == 302

    def test_parse_circlemud_fixture(self):
        """Validate CircleMUD 3.x / DikuMUD III format: missing headers, 6-param room line, $~ EOF."""
        filepath = FIXTURES_DIR / "circlemud.are"
        area = Parser().parse(filepath.read_text(encoding="utf-8"))

        assert isinstance(area, AreaData)
        # CircleMUD .wld standalone room files do not contain an #AREA header block
        assert area.header is None

        assert len(area.rooms) == 4
        vnum_map = {r.vnum: r for r in area.rooms}
        assert 400 in vnum_map
        room_400 = vnum_map[400]
        assert room_400.name == "The Temple of Midgaard"
        assert room_400.room_flags == 156
        assert room_400.sector == 0

        assert len(room_400.exits) == 3
        exit_north = next(e for e in room_400.exits if e.direction == 0)
        assert exit_north.dst_vnum == 401
        assert exit_north.key_vnum == -1
        assert exit_north.flags == 1

    def test_parse_dikumud_alfa_fixture(self):
        """Validate DikuMUD Alfa / Gamma monolithic format: room 0 ('The Void'), Limbo, Temple, cross-zone exits."""
        filepath = FIXTURES_DIR / "dikumud_alfa.wld"
        area = Parser().parse(filepath.read_text(encoding="utf-8"))

        assert isinstance(area, AreaData)
        assert area.header is None

        assert len(area.rooms) == 5
        vnum_map = {r.vnum: r for r in area.rooms}

        # Room 0 (The Void) in Zone 0
        assert 0 in vnum_map
        room_0 = vnum_map[0]
        assert room_0.name == "The Void"
        assert room_0.sector == 1
        assert room_0.room_flags == 0
        assert len(room_0.exits) == 1
        exit_up = room_0.exits[0]
        assert exit_up.direction == 4  # Up
        assert exit_up.dst_vnum == 3001

        # Room 1 (Limbo) in Zone 0
        assert 1 in vnum_map
        room_1 = vnum_map[1]
        assert room_1.name == "Limbo"
        assert len(room_1.exits) == 1
        assert room_1.exits[0].direction == 4  # Up to 0
        assert room_1.exits[0].dst_vnum == 0

        # Room 3001 (Temple of Midgaard) in Zone 30
        assert 3001 in vnum_map
        room_3001 = vnum_map[3001]
        assert room_3001.name == "The Temple of Midgaard"
        assert room_3001.sector == 0
        assert len(room_3001.exits) == 3

        exit_down = next(e for e in room_3001.exits if e.direction == 5)
        assert exit_down.dst_vnum == 0

        exit_north = next(e for e in room_3001.exits if e.direction == 0)
        assert exit_north.dst_vnum == 3002

        exit_south = next(e for e in room_3001.exits if e.direction == 2)
        assert exit_south.dst_vnum == 3005

        # Room 3002 and 3005 in Zone 30
        assert 3002 in vnum_map
        assert 3005 in vnum_map


    def test_parse_ackmud_fixture(self):
        """Validate ACK!MUD 4.3 format: tagged #AREA header lines, @@ colour markup sanitization."""
        filepath = FIXTURES_DIR / "ackmud.are"
        area = Parser().parse(filepath.read_text(encoding="utf-8"))

        assert isinstance(area, AreaData)
        assert isinstance(area.header, AreaHeader)
        assert area.header.name == "The Citadel of Ack"
        assert area.header.builder == "Kline"
        assert area.header.vnum_min == 500
        assert area.header.vnum_max == 599

        assert len(area.rooms) == 5
        vnum_map = {r.vnum: r for r in area.rooms}
        assert 500 in vnum_map
        assert 501 in vnum_map
        assert 502 in vnum_map
        assert 503 in vnum_map
        assert 504 in vnum_map

        room_500 = vnum_map[500]
        # Colour tokens @@R and @@y sanitized from title
        assert room_500.name == "Grand Entrance"
        # Colour tokens sanitized from description while preserving text
        assert "towering gates of the Citadel of Ack" in room_500.description
        assert "shimmering portal flickers faintly" in room_500.description
        assert "@@" not in room_500.description

        # Exits parsed cleanly
        assert len(room_500.exits) == 4
        north_exit = next(e for e in room_500.exits if e.direction == 0)
        assert north_exit.dst_vnum == 501
        assert north_exit.keyword == "iron gate"
        assert north_exit.flags == 1

        east_exit = next(e for e in room_500.exits if e.direction == 1)
        assert east_exit.dst_vnum == 502

        south_exit = next(e for e in room_500.exits if e.direction == 2)
        assert south_exit.dst_vnum == 503

        west_exit = next(e for e in room_500.exits if e.direction == 3)
        assert west_exit.dst_vnum == 504

        # Reciprocal exits verified
        room_501 = vnum_map[501]
        assert room_501.name == "Central Courtyard"
        assert "Flags flutter in the mountain wind" in room_501.description
        assert "@@" not in room_501.description
        assert next(e for e in room_501.exits if e.direction == 2).dst_vnum == 500

        # Resets parsed
        assert len(area.resets) == 1

    def test_parse_anatolia_fixture(self):
        """Validate ANATOLIA 3.0 format: #RESETMESSAGE, #FLAG, custom sectors, and exits."""
        filepath = FIXTURES_DIR / "anatolia.are"
        area = Parser().parse(filepath.read_text(encoding="utf-8"))

        assert isinstance(area, AreaData)
        assert isinstance(area.header, AreaHeader)
        assert area.header.filename == "anatolia.are"
        assert area.header.name == "Anatolia Citadel"
        assert area.header.builder == "{ 1 90 } Ilya Anatolia Citadel"
        assert area.header.vnum_min == 100
        assert area.header.vnum_max == 199

        # Custom ANATOLIA 3.0 top-level attributes
        assert area.reset_message == "The cold wind howls across the Anatolian plains."
        assert area.flag == "reset_before arena"

        # Rooms and exits
        assert len(area.rooms) == 5
        vnum_map = {r.vnum: r for r in area.rooms}
        assert 100 in vnum_map
        assert 101 in vnum_map
        assert 102 in vnum_map
        assert 103 in vnum_map
        assert 104 in vnum_map

        room_100 = vnum_map[100]
        assert room_100.name == "Citadel Gates"
        assert len(room_100.exits) == 4

        north_exit = next(e for e in room_100.exits if e.direction == 0)
        assert north_exit.dst_vnum == 101
        assert north_exit.keyword == "ironwood gate"
        assert north_exit.flags == 1

        # Resets
        assert len(area.resets) == 2




class TestDialectHelperFunctions:
    """Unit tests for dialect normalization and flag evaluation helpers."""

    def test_eval_flags_int(self):
        assert eval_flags(0) == 0
        assert eval_flags(1024) == 1024

    def test_eval_flags_empty_or_none(self):
        assert eval_flags("") == 0
        assert eval_flags("   ") == 0
        assert eval_flags(None) is None

    def test_eval_flags_piped_numeric(self):
        assert eval_flags("4|8|1024") == 1036
        assert eval_flags("1|2") == 3
        assert eval_flags("0|1") == 1

    def test_eval_flags_alpha_and_mixed(self):
        assert eval_flags("ABCD") == "ABCD"
        assert eval_flags("A|B") == "A|B"

    def test_normalize_empty_input(self):
        assert normalize_dialect_buffer("") == ""
        assert normalize_dialect_buffer("   ") == "   "

    def test_normalize_areadata_with_filename(self):
        raw = """#AREADATA
FileName custom.are~
Name Custom Envy~
Author Tester~
VNUMs 100 200
End
#ROOMDATA
#100
Room~
Desc~
0 0 0
S
#0
#$
"""
        normalized = normalize_dialect_buffer(raw)
        assert "custom.are~" in normalized
        assert "Custom Envy~" in normalized
        assert "Tester~" in normalized
        assert "100 200" in normalized


class TestDialectParserNegative:
    """Negative test cases validating error handling and resiliency."""

    def test_corrupted_missing_end_marker(self):
        """Truncated dialect file without #$, $~, or $ must raise syntax error."""
        truncated = """#AREA
test.are~
Test~
Builder~
100 199

#ROOMS
#100
Room 100~
Desc 100~
0 0 0
S
#0
"""
        parser = Parser()
        with pytest.raises(Exception):
            parser.parse(truncated)

    def test_invalid_syntax_in_room_params(self):
        """Room definition with malformed parameters raises exception."""
        invalid_room = """#AREA
test.are~
Test~
Builder~
100 199

#ROOMS
#100
Room 100~
Desc 100~
INVALID_PARAMS
S
#0
#$
"""
        parser = Parser()
        with pytest.raises(Exception):
            parser.parse(invalid_room)

    def test_door_with_invalid_direction(self):
        """Door definition with invalid non-numeric direction raises exception."""
        invalid_door = """#AREA
test.are~
Test~
Builder~
100 199

#ROOMS
#100
Room 100~
Desc 100~
0 0 0
DINVALID
North door~
door~
1 0 101
S
#0
#$
"""
        parser = Parser()
        with pytest.raises(Exception):
            parser.parse(invalid_door)


class TestDikuMudAlfaFeatures:
    """Comprehensive tests for DikuMUD Alfa monolithic format, sentinels, VNUM 0 node, and CLI integration."""

    @pytest.mark.parametrize("sentinel", [
        "#99999\n$~",
        "#0\n$~",
        "#99999\n$",
        "#99999",
        "$~",
        "$",
    ])
    def test_dikumud_sentinel_variations(self, sentinel):
        """Validate parsing across all documented DikuMUD termination sentinels."""
        raw_wld = f"""#0
The Void~
Swirling mist.~
0 0 1
D4
Up to temple.~
~
0 -1 3001
S
#3001
The Temple~
Marble sanctuary.~
30 0 0
D5
Down to void.~
~
0 -1 0
S
{sentinel}
"""
        area = Parser().parse(raw_wld)
        assert len(area.rooms) == 2
        vnums = [r.vnum for r in area.rooms]
        assert vnums == [0, 3001]

    def test_room_zero_domain_models_and_graph(self):
        """Validate Room and Exit models with room 0."""
        r0_def = Room(vnum=0, name="The Void", description="Mist", sector=1, exits=(Exit(direction=4, dst_vnum=3001),))
        r3001_def = Room(vnum=3001, name="Temple", description="Pillars", sector=0, exits=(Exit(direction=5, dst_vnum=0),))

        assert r0_def.vnum == 0
        assert r0_def.exits[0].dst_vnum == 3001
        assert r0_def.exits[0].direction == 4
        assert Direction(r0_def.exits[0].direction) == Direction.up

        assert r3001_def.vnum == 3001
        assert r3001_def.exits[0].dst_vnum == 0
        assert r3001_def.exits[0].direction == 5
        assert Direction(r3001_def.exits[0].direction) == Direction.down

    def test_cli_invocation_with_wld_file(self, tmp_path, monkeypatch):
        """Validate CLI execution passing monolithic .wld file."""
        wld_content = (FIXTURES_DIR / "dikumud_alfa.wld").read_text(encoding="utf-8")
        test_file = tmp_path / "tinyworld.wld"
        test_file.write_text(wld_content, encoding="utf-8")

        outbase = str(tmp_path / "alfa_out")
        monkeypatch.setattr("sys.argv", ["romutil", str(test_file), "-outbase", outbase, "-f", "json"])

        with pytest.raises(SystemExit) as exc:
            cli()
        assert exc.value.code == 0

    def test_diku_room_zero_with_leading_comments(self):
        """Validate parsing when comments precede room 0 and between rooms."""
        commented_wld = """* Tinyworld zone 0
* The Void and Limbo
#0
The Void~
You float in nothingness.~
0 0 1
D4
Up exit.~
~
0 -1 3001
S
* Temple zone 30
#3001
The Temple~
Temple.~
30 0 0
D5
Down exit.~
~
0 -1 0
S
#99999
$~
"""
        area = Parser().parse(commented_wld)
        assert len(area.rooms) == 2
        assert area.rooms[0].vnum == 0
        assert area.rooms[0].name == "The Void"
        assert area.rooms[1].vnum == 3001
        assert area.rooms[1].name == "The Temple"

    def test_negative_malformed_room_zero_params(self):
        """Malformed room flags/sector in room 0 raises syntax error."""
        corrupt_params = """#0
The Void~
Desc~
NON_NUMERIC_PARAMS
S
#99999
$~
"""
        with pytest.raises(Exception):
            Parser().parse(corrupt_params)

    def test_negative_truncated_room_zero_missing_s(self):
        """Room 0 without terminating S delimiter raises syntax error."""
        truncated = """#0
The Void~
Desc~
0 0 1
D4
Up~
~
0 -1 3001
#3001
Temple~
Desc~
30 0 0
S
#99999
$~
"""
        with pytest.raises(Exception):
            Parser().parse(truncated)


class TestAckMudCompatibility:
    """Comprehensive unit and regression tests for ACK!MUD / AckFUSS compatibility."""

    def test_colour_sanitization_tokens(self):
        """Verify all standard ACK!MUD @@<char> colour tokens are cleanly stripped."""
        raw = "@@RRed @@yYellow @@bBlue @@gGreen @@cCyan @@mMagenta @@wWhite @@kBlack @@pPurple @@NReset"
        assert sanitize_ackmud_colour(raw) == "Red Yellow Blue Green Cyan Magenta White Black Purple Reset"

    def test_colour_sanitization_escaped_at(self):
        """Verify @@@ expands into a single literal @ and does not strip following text."""
        raw = "Contact @@Wadmin@@@ackmud.org@@N for support."
        assert sanitize_ackmud_colour(raw) == "Contact admin@ackmud.org for support."

    def test_colour_sanitization_ascii_layout_preservation(self):
        """Verify ASCII map grids, indentation, and alignment are preserved after colour stripping."""
        raw = (
            "  @@y+-----+@@N      @@b+-----+@@N\n"
            "  @@y|  N  |@@N ---- @@b|  S  |@@N\n"
            "  @@y+-----+@@N      @@b+-----+@@N\n"
        )
        expected = (
            "  +-----+      +-----+\n"
            "  |  N  | ---- |  S  |\n"
            "  +-----+      +-----+\n"
        )
        assert sanitize_ackmud_colour(raw) == expected

    def test_colour_sanitization_edge_cases(self):
        """Verify edge cases: empty strings, strings without @@, trailing @@, and punctuation."""
        assert sanitize_ackmud_colour("") == ""
        assert sanitize_ackmud_colour("No colours here") == "No colours here"
        assert sanitize_ackmud_colour("@@") == ""
        assert sanitize_ackmud_colour("Trailing @@\nNext line") == "Trailing \nNext line"
        assert sanitize_ackmud_colour("@@!Blinking @@2Dim @@iInverse@@N") == "Blinking Dim Inverse"
        assert sanitize_ackmud_colour("@@@") == "@"
        assert sanitize_ackmud_colour("@@@@") == "@@"
        assert sanitize_ackmud_colour(None) is None  # type: ignore

    def test_tagged_area_header_minimal(self):
        """Verify minimal ACK!MUD header with K and V tags parses into typed AreaHeader."""
        text = """#AREA
K Minimal Ack Zone~
V 1000 1050

#ROOMS
#1000
Start~
Desc~
0 0 1
S
#0
#$
"""
        area = Parser().parse(text)
        assert isinstance(area.header, AreaHeader)
        assert area.header.name == "Minimal Ack Zone"
        assert area.header.vnum_min == 1000
        assert area.header.vnum_max == 1050
        assert area.header.builder == "Unknown"
        assert area.header.filename == "minimal_ack_zone.are"

    def test_tagged_area_header_with_owner(self):
        """Verify tagged header with O tag extracts builder name."""
        text = """#AREA
Q 2
K Dragon Keep~
O Stephen~
V 6000 6099

#ROOMS
#6000
Keep Entry~
Desc~
0 0 1
S
#0
#$
"""
        area = Parser().parse(text)
        assert area.header.name == "Dragon Keep"
        assert area.header.builder == "Stephen"
        assert area.header.vnum_min == 6000
        assert area.header.vnum_max == 6099

    def test_tagged_area_header_level_fallback(self):
        """Verify tagged header without O tag falls back to L (levels) tag for builder."""
        text = """#AREA
Q 1
K Goblin Cave~
L { 5 15 } Caves~
V 7000 7050

#ROOMS
#7000
Cave Mouth~
Desc~
0 0 1
S
#0
#$
"""
        area = Parser().parse(text)
        assert area.header.name == "Goblin Cave"
        assert area.header.builder == "{ 5 15 } Caves"
        assert area.header.vnum_min == 7000
        assert area.header.vnum_max == 7050

    def test_tagged_area_header_inline_and_standalone_filename(self):
        """Verify inline filename and standalone filename under #AREA."""
        text_inline = """#AREA custom_ack.are~
Q 1
K Custom Realm~
V 8000 8050
O Kline~

#ROOMS
#8000
Start~
Desc~
0 0 1
S
#0
#$
"""
        area_inline = Parser().parse(text_inline)
        assert area_inline.header.filename == "custom_ack.are"
        assert area_inline.header.name == "Custom Realm"

        text_standalone = """#AREA
standalone_ack.are~
Q 1
K Standalone Realm~
V 8100 8150
O Kline~

#ROOMS
#8100
Start~
Desc~
0 0 1
S
#0
#$
"""
        area_standalone = Parser().parse(text_standalone)
        assert area_standalone.header.filename == "standalone_ack.are"
        assert area_standalone.header.name == "Standalone Realm"

    def test_tagged_area_header_with_end_delimiter_and_comments(self):
        """Verify tagged header containing End sentinel and comments parses cleanly."""
        text = """#AREA
* Authentic ACK!MUD area header comment
Q 5
K Dark Forest~
* Another comment
O Alander~
V 9000 9099
End

#ROOMS
#9000
Forest Edge~
Desc~
0 0 1
S
#0
#$
"""
        area = Parser().parse(text)
        assert area.header.name == "Dark Forest"
        assert area.header.builder == "Alander"
        assert area.header.vnum_min == 9000
        assert area.header.vnum_max == 9099


    def test_tagged_area_header_edge_cases(self):
        """Verify edge cases: A tag, single VNUM, missing name derived from filename, and non-ACK single tag."""
        # 1. 'A' tag for filename, single VNUM, and missing name (derived from filename stem)
        text_a = """#AREA
A lost_valley.are~
Q 1
V 500
O Mystic~

#ROOMS
#500
Start~
Desc~
0 0 1
S
#0
#$
"""
        area_a = Parser().parse(text_a)
        assert area_a.header.filename == "lost_valley.are"
        assert area_a.header.name == "Lost Valley"
        assert area_a.header.vnum_min == 500
        assert area_a.header.vnum_max == 0
        assert area_a.header.builder == "Mystic"

        # 2. Header with only a single non-KVQ ACK tag should not match ACK header
        text_non_ack = """#AREA
M none~
#ROOMS
"""
        norm = normalize_dialect_buffer(text_non_ack)
        assert "M none~" in norm

class TestAnatoliaDialectFeatures:
    """Comprehensive test suite for ANATOLIA 3.0 section tolerance, layout, and rendering."""


    def test_standalone_resetmessage_variations(self):
        """Test inline, multiline, and whitespace-padded #RESETMESSAGE variations."""
        # 1. Inline single-line
        text_inline = """#AREA
inline.are~
Inline~
Author~
10 20

#RESETMESSAGE You hear a hawk screeching in the distance.~

#ROOMS
#10
Room 10~
Desc~
0 0 1
S
#0
#$
"""
        area1 = Parser().parse(text_inline)
        assert area1.reset_message == "You hear a hawk screeching in the distance."
        assert area1.flag is None

        # 2. Multiline message with internal formatting
        text_multiline = """#AREA
multi.are~
Multi~
Author~
10 20

#RESETMESSAGE
The wind sweeps across the steppes,
bringing the sharp chill of winter.~

#ROOMS
#10
Room 10~
Desc~
0 0 1
S
#0
#$
"""
        area2 = Parser().parse(text_multiline)
        assert area2.reset_message == "The wind sweeps across the steppes,\nbringing the sharp chill of winter."

    def test_standalone_flag_variations(self):
        """Test alphanumeric, numeric bitvector, and piped flag variations."""
        # 1. Alphanumeric flag words
        text_alpha = """#AREA
flags.are~
Flags~
Author~
10 20

#FLAG reset_before arena battle_arena

#ROOMS
#10
Room 10~
Desc~
0 0 1
S
#0
#$
"""
        area_alpha = Parser().parse(text_alpha)
        assert area_alpha.flag == "reset_before arena battle_arena"

        # 2. Numeric bitvector
        text_num = """#AREA
num.are~
Num~
Author~
10 20

#FLAG 2048

#ROOMS
#10
Room 10~
Desc~
0 0 1
S
#0
#$
"""
        area_num = Parser().parse(text_num)
        assert area_num.flag == "2048"

        # 3. Piped bitmasks normalized by preprocessor
        text_piped = """#AREA
piped.are~
Piped~
Author~
10 20

#FLAG 4|8|1024

#ROOMS
#10
Room 10~
Desc~
0 0 1
S
#0
#$
"""
        area_piped = Parser().parse(text_piped)
        assert area_piped.flag == "1036"

        # 4. Empty flag section
        text_empty = """#AREA
empty.are~
Empty~
Author~
10 20

#FLAG

#ROOMS
#10
Room 10~
Desc~
0 0 1
S
#0
#$
"""
        area_empty = Parser().parse(text_empty)
        assert area_empty.flag is None

    def test_section_ordering_and_areadata_mapping(self):
        """Verify arbitrary section ordering resilience and AreaData dict/iteration behavior."""
        text_reordered = """#AREA
order.are~
Reordered~
Author~
10 20

#FLAG arena

#RESETMESSAGE An ominous thunder rumbles.~

#ROOMS
#10
Room 10~
Desc~
0 0 1
S
#0

#$
"""
        area = Parser().parse(text_reordered)
        assert area.flag == "arena"
        assert area.reset_message == "An ominous thunder rumbles."

    def test_anatolia_negative_malformed_sections(self):
        """Verify that malformed sections or missing terminations raise exceptions."""
        # Truncated reset message without tilde delimiter
        bad_text = """#AREA
bad.are~
Bad~
Author~
10 20

#RESETMESSAGE Missing tilde terminator here

#ROOMS
#10
Room 10~
Desc~
0 0 1
S
#0
#$
"""
        with pytest.raises(Exception):
            Parser().parse(bad_text)


class TestSmaugCompatibility:
    """Comprehensive test suite for SMAUG and SmaugFUSS 10-direction compatibility."""

    def test_smaug_fixture_parsing(self):
        """Verify parsing of authentic SMAUG fixture with all 10 exit directions."""
        filepath = FIXTURES_DIR / "smaug.are"
        area = Parser().parse(filepath.read_text(encoding="utf-8"))
        assert len(area.rooms) == 11
        nexus = next(r for r in area.rooms if r.vnum == 500)
        assert len(nexus.exits) == 10

        dirs = {e.direction for e in nexus.exits}
        assert dirs == set(range(10))

    def test_smaug_direction_model_and_inversions(self):
        """Verify 10-direction Direction enum values, inversions, and matrix mapping."""
        # Value assertions
        assert Direction.north == 0
        assert Direction.east == 1
        assert Direction.south == 2
        assert Direction.west == 3
        assert Direction.up == 4
        assert Direction.down == 5
        assert Direction.northeast == 6
        assert Direction.northwest == 7
        assert Direction.southeast == 8
        assert Direction.southwest == 9

        # Inversion assertions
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

        # Double inversion invariance for all 10 directions
        for d in Direction:
            assert d.invert().invert() == d

        # Direction enum values and integer mapping for all 10 directions
        assert len(Direction) == 10
        assert Direction(0) == Direction.north
        assert Direction(1) == Direction.east
        assert Direction(2) == Direction.south
        assert Direction(3) == Direction.west
        assert Direction(4) == Direction.up
        assert Direction(5) == Direction.down
        assert Direction(6) == Direction.northeast
        assert Direction(7) == Direction.northwest
        assert Direction(8) == Direction.southeast
        assert Direction(9) == Direction.southwest

        # Exit mapping with raw integer 6-9
        exit_def_6 = Exit(direction=6, dst_vnum=507)
        assert exit_def_6.direction == 6
        assert Direction(exit_def_6.direction) == Direction.northeast
        exit_def_7 = Exit(direction=7, dst_vnum=508)
        assert Direction(exit_def_7.direction) == Direction.northwest


    def test_smaug_fussarea_normalization(self):
        """Verify SmaugFUSS #FUSSAREA header normalization and parsing."""
        fuss_text = """#FUSSAREA
#AREADATA
Version      2
Name         FUSS Astral~
Author       SmaugDev~
Vnums        600 699
Ranges       0 65 0 65
Economy      0 12500000
ResetMsg     The fabric of space shivers.~
ResetFreq    15
Flags        0
End

#ROOMDATA
#600
Fuss Sanctum~
The crystalline walls pulse with arcane energy.~
0 0 1
D6
A diagonal trail leads northeast.~
~
0 0 601
S
#601
Northeast Alcove~
A quiet alcove on the northeastern perimeter.~
0 0 1
D9
The trail leads southwest back to the sanctum.~
~
0 0 600
S
#0
#$
"""
        area = Parser().parse(fuss_text)
        assert area.header is not None
        assert area.header.name == "FUSS Astral"
        assert area.header.builder == "SmaugDev"
        assert area.header.vnum_min == 600
        assert area.header.vnum_max == 699
        assert len(area.rooms) == 2

    def test_smaug_standalone_fussarea_block(self):
        """Verify #FUSSAREA as a standalone key-value block without preceding #AREADATA."""
        fuss_standalone = """#FUSSAREA
Name Standalone FUSS~
Author Kline~
Vnums 700 799
End

#ROOMS
#700
Standalone Chamber~
A simple test room.~
0 0 1
S
#0
#$
"""
        area = Parser().parse(fuss_standalone)
        assert area.header is not None
        assert area.header.name == "Standalone FUSS"
        assert area.header.builder == "Kline"
        assert area.header.vnum_min == 700
        assert len(area.rooms) == 1

    def test_smaug_non_spatial_section_stripping(self):
        """Verify SMAUG non-spatial sections (#AUTHOR, #RANGES, #RESETMSG, #FLAGS, #ECONOMY, #REPAIRS) are stripped."""
        text = """#AREA SMAUG Strip Test~
#AUTHOR Derek~
#RANGES 1 50 1 50
#RESETMSG A sudden tremor shakes the ground.~
#FLAGS 12
#ECONOMY 100 500000
#REPAIRS
0
#ROOMDATA
#800
Sanctuary~
A peaceful sanctuary.~
0 0 1
S
#0
#$
"""
        area = Parser().parse(text)
        assert area.header is not None
        assert area.header.name == "SMAUG Strip Test"
        assert area.header.builder == "Derek"
        assert len(area.rooms) == 1
        assert area.rooms[0].vnum == 800


    def test_smaug_roomdata_normalization_and_termination(self):
        """Verify #ROOMDATA normalization to #ROOMS and automatic #0 termination if missing."""
        # Missing #0 terminator
        raw_text = """#AREA AutoTerm~
#ROOMDATA
#1100
Lone Room~
A solitary chamber.~
0 0 1
S
#$
"""
        area = Parser().parse(raw_text)
        assert len(area.rooms) == 1
        assert area.rooms[0].vnum == 1100


class TestImportTimeTerrainNormalization:
    """Validate automatic dialect detection and import-time canonical terrain normalization."""

    @pytest.mark.parametrize(
        "fixture_path,expected_dialect",
        [
            (FIXTURES_DIR / "rom24.are", AreaDialect.ROM),
            (FIXTURES_DIR / "merc22.are", AreaDialect.MERC),
            (FIXTURES_DIR / "envy20.are", AreaDialect.ENVY),
            (FIXTURES_DIR / "circlemud.are", AreaDialect.CIRCLE),
            (FIXTURES_DIR / "circle_world" / "30.wld", AreaDialect.CIRCLE),
            (FIXTURES_DIR / "dikumud_alfa.wld", AreaDialect.DIKU),
            (FIXTURES_DIR / "smaug.are", AreaDialect.SMAUG),
            (FIXTURES_DIR / "anatolia.are", AreaDialect.ANATOLIA),
            (FIXTURES_DIR / "ackmud.are", AreaDialect.ACK),
            (Path(__file__).parent / "fixtures" / "areas" / "midgaard.are", AreaDialect.ROM),
            (Path(__file__).parent / "fixtures" / "areas" / "social.are", AreaDialect.ROM),
        ],
    )
    def test_detect_dialect_on_fixtures(self, fixture_path: Path, expected_dialect: AreaDialect):
        content = fixture_path.read_text(encoding="latin-1")
        assert detect_dialect(content) == expected_dialect

    def test_circlemud_and_tbamud_terrain_normalization(self, tmp_path: Path):
        wld_text = """#400
Sunken Vault~
Deep underwater beneath the temple.~
4 0 0 0 0 9
S
#401
Sky Perch~
High above the clouds.~
4 0 0 0 0 8
S
#99999
$~
"""
        area = Parser().parse(wld_text)
        assert area.dialect == AreaDialect.CIRCLE
        rooms = {r.vnum: r for r in area.rooms}
        assert rooms[400].sector == 9 and rooms[400].terrain == TerrainType.UNDERWATER
        assert rooms[401].sector == 8 and rooms[401].terrain == TerrainType.AIR

        wld_file = tmp_path / "4.wld"
        wld_file.write_text(wld_text, encoding="utf-8")
        dir_area = parse_circlemud_directory(tmp_path)
        dir_rooms = {r.vnum: r for r in dir_area.rooms}
        assert dir_area.dialect == AreaDialect.CIRCLE
        assert dir_rooms[400].sector == 9 and dir_rooms[400].terrain == TerrainType.UNDERWATER
        assert dir_rooms[401].sector == 8 and dir_rooms[401].terrain == TerrainType.AIR

    def test_circle_wld_with_escaped_email_and_section_words_detected_as_circle(self):
        text = """#100
Builder Room~
Mail me at user@@example.org or see
#SPECIALS (in merc format)
#ROOMS
~
1 0 0 0 0 1
S
$~
"""
        assert detect_dialect(text) == AreaDialect.CIRCLE
        area = Parser().parse(text)
        assert area.dialect == AreaDialect.CIRCLE
        assert "user@@example.org" in area.rooms[0].description

    def test_ack_colour_still_sanitized_and_detected(self):
        content = (FIXTURES_DIR / "ackmud.are").read_text(encoding="latin-1")
        assert detect_dialect(content) == AreaDialect.ACK
        area = Parser().parse(content)
        assert all("@@" not in r.name for r in area.rooms)
        assert "@@" in normalize_dialect_buffer("x@@y", dialect=AreaDialect.CIRCLE)
        assert "@@" not in normalize_dialect_buffer("x@@y", dialect=AreaDialect.ACK)

    def test_tbamud_triggers_stripped_and_nowhere_exits_omitted(self):
        text = """#100
Room~
Desc.
T 12345 is only prose here
~
1 0 0 0 0 0
D0
~
~
0 -1 -1
D1
~
~
0 -1 101
S
T 500
T 501
#101
Next~
Desc.~
1 0 0 0 0 0
S
$~
"""
        area = Parser().parse(text)
        assert area.dialect == AreaDialect.CIRCLE
        rooms = {r.vnum: r for r in area.rooms}
        assert "T 12345 is only prose here" in rooms[100].description
        assert [(e.direction, e.dst_vnum) for e in rooms[100].exits] == [(1, 101)]
        assert not rooms[101].exits

    def test_standalone_wld_without_terminator_parses(self):
        text = "#100\nRoom~\nSee #MOBILES here.\n~\n1 0 0 0 0 0\nS\n$~\n"
        area = Parser().parse(text, dialect="circle")
        assert [r.vnum for r in area.rooms] == [100]

    def test_smaug_extended_sector_normalization(self):
        smaug_text = """#AREA Smaug Biomes~
#AUTHOR Derek~
#ROOMDATA
#600
Coral Grotto~
Beneath the waves.~
0 0 8
S
#601
Abyssal Trench~
Deep sea floor.~
0 0 12
S
#602
Dwarven Cavern~
Subterranean gallery.~
0 0 13
S
#603
Caldera Rim~
Molten rock.~
0 0 14
S
#604
Mire~
Murky bog.~
0 0 15
S
#605
Glacier~
Frozen spires.~
0 0 16
S
#606
Limbo Sector~
Unknown zone.~
0 0 11
S
#0
#$
"""
        area = Parser().parse(smaug_text)
        assert area.dialect == AreaDialect.SMAUG
        rooms = {r.vnum: r for r in area.rooms}
        assert rooms[600].sector == 8 and rooms[600].terrain == TerrainType.UNDERWATER
        assert rooms[601].sector == 12 and rooms[601].terrain == TerrainType.OCEANFLOOR
        assert rooms[602].sector == 13 and rooms[602].terrain == TerrainType.UNDERGROUND
        assert rooms[603].sector == 14 and rooms[603].terrain == TerrainType.LAVA
        assert rooms[604].sector == 15 and rooms[604].terrain == TerrainType.SWAMP
        assert rooms[605].sector == 16 and rooms[605].terrain == TerrainType.ICE
        assert rooms[606].sector == 11 and rooms[606].terrain == TerrainType.UNKNOWN

    def test_explicit_dialect_override_and_parse_file(self, tmp_path: Path):
        ambiguous = """#AREA
ambig.are~
Ambiguous Skies~
{ 1 50 } Builder~
900 901

#ROOMS
#900
Room A~
Sector 9 room.~
0 0 9
S
#0
#$
"""
        rom_area = Parser().parse(ambiguous)
        assert rom_area.rooms[0].terrain == TerrainType.AIR

        envy_area = Parser().parse(ambiguous, dialect="envy")
        assert envy_area.dialect == AreaDialect.ENVY
        assert envy_area.rooms[0].sector == 9
        assert envy_area.rooms[0].terrain == TerrainType.UNDERWATER

        tmp_are = tmp_path / "ambig.are"
        tmp_are.write_text(ambiguous, encoding="utf-8")
        file_envy = parse_file(tmp_are, dialect=AreaDialect.ENVY)
        assert file_envy.rooms[0].terrain == TerrainType.UNDERWATER

        with pytest.raises(ValueError, match="Unsupported area dialect"):
            Parser().parse(ambiguous, dialect="invalid_dialect")

    def test_multi_dialect_merge_preserves_normalized_terrains_end_to_end(self):
        rom_text = """#AREA
rom_sky.are~
ROM Sky~
{ 1 50 } Alander~
100 100

#ROOMS
#100
Midgaard Clouds~
Drifting high above.~
0 0 9
S
#0
#$
"""
        envy_area = Parser().parse((FIXTURES_DIR / "envy20.are").read_text(encoding="utf-8"))
        rom_area = Parser().parse(rom_text)
        smaug_text = """#AREA Magma Keep~
#AUTHOR Derek~
#ROOMDATA
#700
Volcano Heart~
Bubbling lava.~
0 0 14
S
#0
#$
"""
        smaug_area = Parser().parse(smaug_text)
        merged = merge_areas([rom_area, envy_area, smaug_area], title="Multi-Dialect World")
        graph = WorldGraph.from_area_data(merged)
        layout = SolvedLayout(coordinates={v: Coord3D(i, 0, 0) for i, v in enumerate(sorted(graph.rooms))})

        assert graph.rooms[100].sector == 9 and graph.rooms[100].terrain == TerrainType.AIR
        assert graph.rooms[300].sector == 9 and graph.rooms[300].terrain == TerrainType.UNDERWATER
        assert graph.rooms[700].sector == 14 and graph.rooms[700].terrain == TerrainType.LAVA

        payload = build_area_json(graph, layout)
        by_vnum = {r["vnum"]: r for r in payload["rooms"]}
        assert by_vnum[100]["terrain_type"] == "air" and by_vnum[100]["terrain"] == "Air"
        assert by_vnum[300]["terrain_type"] == "underwater" and by_vnum[300]["terrain"] == "Underwater"
        assert by_vnum[700]["terrain_type"] == "lava" and by_vnum[700]["terrain"] == "Lava"

        html = generate_html_viewer(payload)
        assert '"terrain_type":"air"' in html
        assert '"terrain_type":"underwater"' in html
        assert '"terrain_type":"lava"' in html


class TestAreaLevelRangeExtraction:
    """Validate multi-dialect area level range parsing, propagation, and merge preservation."""

    @pytest.mark.parametrize(
        "raw_text,expected",
        [
            ("{ 5 20} Mahatma Arachnos", (5, 20, "5-20")),
            ("{ 1  5} Hatchet Mud School", (1, 5, "1-5")),
            ("{ 5-50} Generic Olympus", (5, 50, "5-50")),
            ("{ 5 - 50 } Generic Olympus", (5, 50, "5-50")),
            ("{10..30} Explorer", (10, 30, "10-30")),
            ("{ 30 10 } Reversed", (10, 30, "10-30")),
            ("{ 0 10 } Newbie", (0, 10, "0-10")),
            ("{ 50 } High Keep", (50, 50, "50")),
            ("{ All } Diku Midgaard", (None, None, "All")),
            ("{all} Common", (None, None, "All")),
            ("@@W{ 10 30 } Kline Citadel of Ack@@N", (10, 30, "10-30")),
            ("{None } Immortals", (None, None, None)),
            ("{}", (None, None, None)),
            ("{ -5 10 }", (None, None, None)),
            ("{ abc }", (None, None, None)),
            ("No braces 5 20", (None, None, None)),
            ("", (None, None, None)),
            (None, (None, None, None)),
        ],
    )
    def test_parse_area_level_range_variants(self, raw_text, expected):
        from romutil.models import parse_area_level_range
        from romutil.parser import _extract_dialect_area_level_range

        assert parse_area_level_range(raw_text) == expected
        assert _extract_dialect_area_level_range("") == (None, None, None)

    def test_dialect_parsers_extract_area_level_ranges_without_altering_builder(self):
        # 1. ROM 2.4 baseline fixture
        rom_area = Parser().parse((FIXTURES_DIR / "rom24.are").read_text(encoding="utf-8"))
        assert rom_area.header is not None
        assert rom_area.header.builder == "{ 5 20 } Alander ROM Bastion"
        assert rom_area.header.min_level == 5
        assert rom_area.header.max_level == 20
        assert rom_area.header.level_range_label == "5-20"
        assert all(
            r.area_min_level == 5 and r.area_max_level == 20 and r.area_level_label == "5-20"
            for r in rom_area.rooms
        )

        # 2. QuickMUD real areas: { All }, { 1  5}, { 5 50}
        areas_dir = Path(__file__).parent / "fixtures" / "areas"
        midgaard = Parser().parse((areas_dir / "midgaard.are").read_text(encoding="latin-1"))
        assert midgaard.header is not None
        assert midgaard.header.min_level is None
        assert midgaard.header.max_level is None
        assert midgaard.header.level_range_label == "All"
        assert all(
            r.area_min_level is None and r.area_max_level is None and r.area_level_label == "All"
            for r in midgaard.rooms
        )

        school = Parser().parse((areas_dir / "school.are").read_text(encoding="latin-1"))
        assert school.header is not None
        assert (school.header.min_level, school.header.max_level, school.header.level_range_label) == (1, 5, "1-5")

        # 3. Merc 2.1/2.2 inline and single-line #AREA headers
        merc_area = Parser().parse((FIXTURES_DIR / "merc22.are").read_text(encoding="utf-8"))
        assert merc_area.header is not None
        assert merc_area.header.builder == "Kahn"
        assert (merc_area.header.min_level, merc_area.header.max_level, merc_area.header.level_range_label) == (1, 15, "1-15")

        merc_single_line = """#AREA
{ 10-25 } Author Single Line~
#ROOMS
#10
Gate~
Desc~
0 0 1
S
#0
#$
"""
        merc_sl_area = Parser().parse(merc_single_line)
        assert merc_sl_area.header is not None
        assert merc_sl_area.header.builder == "Author"
        assert (merc_sl_area.header.min_level, merc_sl_area.header.max_level, merc_sl_area.header.level_range_label) == (10, 25, "10-25")

        # 4. SMAUG #RANGES and SmaugFUSS Ranges
        smaug_area = Parser().parse((FIXTURES_DIR / "smaug.are").read_text(encoding="utf-8"))
        assert smaug_area.header is not None
        assert smaug_area.header.builder == "Altrag"
        assert (smaug_area.header.min_level, smaug_area.header.max_level, smaug_area.header.level_range_label) == (1, 50, "1-50")

        smaug_unset_ranges = """#AREA Unset Ranges~
#AUTHOR Altrag~
#RANGES 0 0 0 0
#ROOMDATA
#50
Hall~
Desc~
0 0 0
S
#0
#$
"""
        smaug_unset = Parser().parse(smaug_unset_ranges)
        assert smaug_unset.header is not None
        assert (smaug_unset.header.min_level, smaug_unset.header.max_level, smaug_unset.header.level_range_label) == (None, None, None)

        # 5. Envy #AREADATA with Credits and Ranges
        envy_credits = """#AREADATA
Name Envy Credits~
Author Kahn~
Credits { 12 24 } Kahn~
VNUMs 300 305
End
#ROOMDATA
#300
Chamber~
Desc~
0 0 1
S
#0
#$
"""
        envy_c_area = Parser().parse(envy_credits)
        assert envy_c_area.header is not None
        assert (envy_c_area.header.min_level, envy_c_area.header.max_level, envy_c_area.header.level_range_label) == (12, 24, "12-24")

        envy_ranges = """#AREADATA
Name Envy Ranges~
Author Kahn~
VNUMs 300 305
Ranges 15 30
End
#ROOMDATA
#300
Chamber~
Desc~
0 0 1
S
#0
#$
"""
        envy_r_area = Parser().parse(envy_ranges)
        assert envy_r_area.header is not None
        assert (envy_r_area.header.min_level, envy_r_area.header.max_level, envy_r_area.header.level_range_label) == (15, 30, "15-30")

        # 6. ACK!MUD I tag and L fallback with @@ colour tokens
        ack_area = Parser().parse((FIXTURES_DIR / "ackmud.are").read_text(encoding="utf-8"))
        assert ack_area.header is not None
        assert ack_area.header.builder == "Kline"
        assert (ack_area.header.min_level, ack_area.header.max_level, ack_area.header.level_range_label) == (10, 30, "10-30")

        ack_l_fallback = """#AREA
Q 1
K Goblin Cave~
L @@W{ 5 15 } Caves@@N~
I 0 0
V 7000 7050
#ROOMS
#7000
Cave Mouth~
Desc~
0 0 1
S
#0
#$
"""
        ack_l_area = Parser().parse(ack_l_fallback)
        assert ack_l_area.header is not None
        assert ack_l_area.header.builder == "{ 5 15 } Caves"
        assert (ack_l_area.header.min_level, ack_l_area.header.max_level, ack_l_area.header.level_range_label) == (5, 15, "5-15")

        # 7. ROM {None } leaves level range None
        rom_none = """#AREA
none.are~
Immortal Zone~
{None } Admin Immortal Zone~
1 5
#ROOMS
#1
Sanctum~
Desc~
0 0 0
S
#0
#$
"""
        none_area = Parser().parse(rom_none)
        assert none_area.header is not None
        assert (none_area.header.min_level, none_area.header.max_level, none_area.header.level_range_label) == (None, None, None)

    def test_merge_areas_and_world_graph_preserve_area_levels(self):
        areas_dir = Path(__file__).parent / "fixtures" / "areas"
        midgaard = Parser().parse((areas_dir / "midgaard.are").read_text(encoding="latin-1"))
        rom_area = Parser().parse((FIXTURES_DIR / "rom24.are").read_text(encoding="utf-8"))
        envy_unrated = Parser().parse((FIXTURES_DIR / "envy20.are").read_text(encoding="utf-8"))

        # Manual AreaData whose Room lacks explicit level fields inherits from AreaHeader in merge_areas
        manual_hdr = AreaHeader(
            filename="manual.are",
            name="Manual Keep",
            builder="Tester",
            vnum_min=990,
            vnum_max=990,
            min_level=35,
            max_level=50,
            level_range_label="35-50",
        )
        manual_area = AreaData(
            header=manual_hdr,
            rooms=(Room(vnum=990, name="Keep Gate", description="Gate"),),
        )

        merged = merge_areas([midgaard, rom_area, envy_unrated, manual_area], title="Composite Realms")
        graph = WorldGraph.from_area_data(merged)

        # Midgaard keeps "All" without borrowing numeric bounds from other areas
        assert graph.rooms[3001].area_min_level is None
        assert graph.rooms[3001].area_max_level is None
        assert graph.rooms[3001].area_level_label == "All"

        # ROM keeps 5-20
        assert graph.rooms[100].area_min_level == 5
        assert graph.rooms[100].area_max_level == 20
        assert graph.rooms[100].area_level_label == "5-20"

        # Unrated Envy keeps None
        assert graph.rooms[300].area_min_level is None
        assert graph.rooms[300].area_max_level is None
        assert graph.rooms[300].area_level_label is None

        # Manual area inherits from its AreaHeader
        assert graph.rooms[990].area_min_level == 35
        assert graph.rooms[990].area_max_level == 50
        assert graph.rooms[990].area_level_label == "35-50"


class TestSmaugFussAreaParser:
    """Comprehensive positive and negative tests for SmaugFUSS #FUSSAREA/#ENDAREA parsing."""

    def test_is_fussarea_buffer_positive_and_negative(self):
        from romutil.fuss_parser import is_fussarea_buffer

        assert is_fussarea_buffer("") is False
        assert is_fussarea_buffer("#FUSSAREA\nName Old~\nEnd\n#ROOMS\n#0\n#$\n") is False
        assert is_fussarea_buffer("#FUSSAREA\n#AREADATA\nName X~\n#ENDAREADATA\n#ENDAREA\n") is True
        assert is_fussarea_buffer("#FUSSAREA\n#ROOM\nVnum 1\n#ENDROOM\n#ENDAREA\n") is True
        assert is_fussarea_buffer("#FUSSAREA\n#ENDAREA\n") is True

    def test_full_fussarea_document_parsing(self):
        from romutil.parser import _extract_dialect_area_level_range

        fuss_doc = """#FUSSAREA
#AREADATA
Version      1
Name         Darkhaven Test~
Author       Rennard~
FileName     darkhaven_test.are~
Vnums        21000 21010
Ranges       5 35 0 60
Economy      0 100000
ResetMsg     Bells toll.~
Flags        nopkill~
UnknownKey   ignored value
#ENDAREADATA

#MOBILE
Vnum       21001
Keywords   healer priestess~
Short      the priestess~
Long       A priestess stands here.
~
Desc       Serene and calm.
~
Race       human~
Class      cleric~
Position   standing~
DefPos     standing~
Gender     female~
Actflags   npc sentinel~
Affected   sanctuary~
Stats1     1000 50 1 2 500 900
Stats2     10 20 30
Stats3     4 5 6
Speaks     common~
Speaking   common~
Bodyparts  head arms~
Immune     magic~
Resist     fire~
Suscept    cold~
Attacks    punch~
Defenses   parry~
Specfun    spec_cast_adept~
ShopData   1 2 3 4 5 120 80 0 23
UnknownMob skip
#MUDPROG
Progtype   greet_prog~
Arglist    100~
Comlist    say Welcome!
#ENDROOM
~
UnknownProg 1
#ENDPROG
#ENDMOBILE

#OBJECT
Vnum       21002
Keywords   potion violet~
Type       potion~
Short      a violet potion~
Long       A violet potion lies here.~
Action     You drink it.~
Flags      glow magic~
WFlags     take~
Values     25 -1 spellword 0
Stats      2 6100 100
UnknownObj skip
#EXDESC
ExDescKey  violet~
ExDesc     Swirling mist.~
UnknownEd  skip
#ENDEXDESC
#MUDPROG
Progtype   use_prog~
Arglist    100~
Comlist    echo glow
~
#ENDPROG
#ENDOBJECT

#ROOM
Vnum     21000
Name     City Hall~
Sector   city~
Flags    nomob indoors safe~
Desc     Marble pillars flank this hall.
Light streams from above.
~
Stats    0 0 0 0
UnknownRoom skip
#EXIT
Direction north~
ToRoom    21003
Desc      Hallway north.~
Keywords  oak door~
Key       21009
Flags     isdoor closed locked pickproof nopassdoor secret~
UnknownExit skip
#ENDEXIT
#EXIT
Direction 6~
ToRoom    21004
Flags     2~
#ENDEXIT
#EXIT
Direction somewhere~
ToRoom    21005
Flags     ~
#ENDEXIT
#EXDESC
ExDescKey  pillar~
ExDesc     Carved marble.~
#ENDEXDESC
#MUDPROG
Progtype   entry_prog~
Arglist    100~
Comlist    echo chime
~
#ENDPROG
Reset M 0 21001 1 21000
  Reset E 0 21002 0 16
  Reset G 1 21002 1
Reset O 0 21002 1 21000
#ENDROOM

#ROOM
Vnum     21003
Name     Sewer Underpass~
Sector   underground~
Flags    dark indoors~
Desc     A damp tunnel.~
#ENDROOM

#ROOM
Vnum     21004
Name     Fallback Sector~
Sector   13~
Desc     Numeric sector.~
#ENDROOM

#ROOM
Vnum     21005
Name     Unknown Sector~
Sector   bogus_sector~
Desc     Falls back to inside.~
#ENDROOM

#ENDAREA
"""
        assert _extract_dialect_area_level_range(fuss_doc) == (5, 35, "5-35")
        area = Parser().parse(fuss_doc)
        assert area.dialect == AreaDialect.SMAUG
        assert area.header is not None
        assert area.header.name == "Darkhaven Test"
        assert area.header.builder == "Rennard"
        assert area.header.filename == "darkhaven_test.are"
        assert (area.header.vnum_min, area.header.vnum_max) == (21000, 21010)
        assert (area.header.min_level, area.header.max_level, area.header.level_range_label) == (5, 35, "5-35")
        assert area.reset_message == "Bells toll."
        assert area.flag == "nopkill"

        assert len(area.mobiles) == 1
        mob = area.mobiles[0]
        assert mob.vnum == 21001
        assert mob.player_name == "healer priestess"
        assert mob.short_desc == "the priestess"
        assert mob.alignment == 1000
        assert mob.level == 50
        assert mob.hitroll == 1
        assert mob.ac_pierce == 2
        assert mob.wealth == 500
        assert mob.hit == (10, 20, 30)
        assert mob.damage == (4, 5, 6)
        assert mob.imm_flags == "magic"
        assert mob.res_flags == "fire"
        assert mob.vuln_flags == "cold"

        assert len(area.specials) == 1
        assert area.specials[0].vnum == 21001
        assert area.specials[0].spec_fun == "spec_cast_adept"

        assert len(area.shops) == 1
        shop = area.shops[0]
        assert shop.keeper == 21001
        assert shop.buy_types == (1, 2, 3, 4, 5)
        assert (shop.profit_buy, shop.profit_sell, shop.open_hour, shop.close_hour) == (120, 80, 0, 23)

        assert len(area.objects) == 1
        obj = area.objects[0]
        assert obj.vnum == 21002
        assert obj.item_type == "potion"
        assert obj.values == (25, -1, "spellword", 0)
        assert (obj.weight, obj.cost) == (2, 6100)

        assert len(area.rooms) == 4
        by_vnum = {r.vnum: r for r in area.rooms}
        hall = by_vnum[21000]
        assert hall.terrain == TerrainType.INSIDE
        assert hall.area_name == "Darkhaven Test"
        assert hall.area_file == "darkhaven_test.are"
        assert hall.area_level_label == "5-35"
        assert len(hall.extras) == 1
        assert hall.extras[0].keyword == "pillar"
        assert len(hall.exits) == 3
        ex_n, ex_ne, ex_sw = hall.exits
        assert ex_n.direction == 0 and ex_n.dst_vnum == 21003 and ex_n.key_vnum == 21009
        assert ex_n.flags == (1 | 2 | 4 | 8 | 16 | 32)
        assert ex_ne.direction == 6 and ex_ne.flags == 2
        assert ex_sw.direction == 10 and ex_sw.flags == 0

        # Underground room with indoors flag preserves UNDERGROUND terrain
        assert by_vnum[21003].sector == 13
        assert by_vnum[21003].terrain == TerrainType.UNDERGROUND
        assert by_vnum[21004].sector == 13
        assert by_vnum[21004].terrain == TerrainType.UNDERGROUND
        assert by_vnum[21005].sector == 0
        assert by_vnum[21005].terrain == TerrainType.INSIDE

        assert len(area.resets) == 4
        assert area.resets[0].command == "M" and area.resets[0].args == (0, 21001, 1, 21000)
        assert area.resets[1].command == "E" and area.resets[1].args == (0, 21002, 0, 16)
        assert area.resets[2].command == "G" and area.resets[2].args == (1, 21002, 1)
        assert area.resets[3].command == "O" and area.resets[3].args == (0, 21002, 1, 21000)

    def test_fussarea_credits_fallback_and_derived_vnum_bounds(self):
        doc = """#FUSSAREA
#AREADATA
Name Credits Zone~
Author Test~
Credits { 10 20 } Test~
#ENDAREADATA
#ROOM
Vnum 42
Name Room A~
Sector field~
Desc Field.~
#ENDROOM
#ROOM
Vnum 99
Name Room B~
Sector forest~
Desc Forest.~
#ENDROOM
#ENDAREA
"""
        area = Parser().parse(doc)
        assert area.header is not None
        assert (area.header.vnum_min, area.header.vnum_max) == (42, 99)
        assert (area.header.min_level, area.header.max_level, area.header.level_range_label) == (10, 20, "10-20")
        assert area.header.filename == "credits_zone.are"

    @pytest.mark.parametrize(
        "bad_doc,match",
        [
            ("#FUSSAREA\n#AREADATA\nName X~\n#ENDAREADATA\n", "Missing #ENDAREA"),
            ("#FUSSAREA\n#MOBILE\nVnum 1\n#ENDAREA\n", "Unclosed #MOBILE"),
            ("#FUSSAREA\n#OBJECT\nVnum 1\n#ENDAREA\n", "Unclosed #OBJECT"),
            ("#FUSSAREA\n#ROOM\nVnum 1\n#ENDAREA\n", "Unclosed #ROOM"),
            ("#FUSSAREA\n#ROOM\nVnum 1\n#EXIT\nDirection north~\n#ENDROOM\n#ENDAREA\n", "Unclosed #EXIT"),
            ("#FUSSAREA\n#ROOM\nVnum 1\n#EXDESC\nExDescKey k~\n#ENDROOM\n#ENDAREA\n", "Unclosed #EXDESC"),
            ("#FUSSAREA\n#ROOM\nVnum 1\n#MUDPROG\nProgtype entry~\n#ENDROOM\n#ENDAREA\n", "Unclosed #MUDPROG"),
            ("#FUSSAREA\n#ROOM\nVnum 1\nName Unterminated\n#ENDROOM\n#ENDAREA\n", "Unterminated tilde string"),
            ("#FUSSAREA\n#MOBILE\nShort x~\n#ENDMOBILE\n#ENDAREA\n", "#MOBILE block is missing Vnum"),
            ("#FUSSAREA\n#OBJECT\nShort x~\n#ENDOBJECT\n#ENDAREA\n", "#OBJECT block is missing Vnum"),
            ("#FUSSAREA\n#ROOM\nName x~\n#ENDROOM\n#ENDAREA\n", "#ROOM block is missing Vnum"),
            ("#FUSSAREA\n#ROOM\nVnum abc\n#ENDROOM\n#ENDAREA\n", "Invalid integer for 'ROOM.Vnum'"),
            ("#FUSSAREA\n#ROOM\nVnum 1\n#EXIT\nToRoom 2\n#ENDEXIT\n#ENDROOM\n#ENDAREA\n", "missing Direction"),
            ("#FUSSAREA\n#ROOM\nVnum 1\n#EXIT\nDirection north~\n#ENDEXIT\n#ENDROOM\n#ENDAREA\n", "missing ToRoom"),
            ("#FUSSAREA\n#ROOM\nVnum 1\n#EXIT\nDirection north~\nToRoom\n#ENDEXIT\n#ENDROOM\n#ENDAREA\n", "ToRoom is missing integer"),
            ("#FUSSAREA\n#ROOM\nVnum 1\n#EXIT\nDirection north~\nToRoom xyz\n#ENDEXIT\n#ENDROOM\n#ENDAREA\n", "Invalid integer for 'EXIT.ToRoom'"),
            ("#FUSSAREA\n#ROOM\nVnum 1\n#EXIT\nDirection sideways~\nToRoom 2\n#ENDEXIT\n#ENDROOM\n#ENDAREA\n", "Invalid SmaugFUSS exit Direction"),
        ],
    )
    def test_fussarea_negative_validation_errors(self, bad_doc: str, match: str):
        with pytest.raises(ValueError, match=match):
            Parser().parse(bad_doc)

    def test_fussarea_unclosed_areadata_direct(self):
        from romutil.fuss_parser import parse_fussarea

        with pytest.raises(ValueError, match="Unclosed #AREADATA"):
            parse_fussarea("#FUSSAREA\n#AREADATA\nName X~\n")
