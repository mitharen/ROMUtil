"""Parser for SmaugFUSS #FUSSAREA key-value area files."""

from __future__ import annotations

import re
from typing import Any

from romutil.models import (
    AreaData,
    AreaDialect,
    AreaHeader,
    Exit,
    ExtraDescr,
    Mobile,
    Object,
    Reset,
    Room,
    Shop,
    Special,
    normalize_room_terrain,
    parse_area_level_range,
)

SMAUG_SECTOR_NAME_TO_ID: dict[str, int] = {
    "inside": 0,
    "city": 1,
    "field": 2,
    "forest": 3,
    "hills": 4,
    "mountain": 5,
    "water_swim": 6,
    "water_noswim": 7,
    "underwater": 8,
    "air": 9,
    "desert": 10,
    "dunno": 11,
    "unknown": 11,
    "oceanfloor": 12,
    "underground": 13,
    "lava": 14,
    "swamp": 15,
    "ice": 16,
}

SMAUG_DIRECTION_NAME_TO_ID: dict[str, int] = {
    "north": 0,
    "n": 0,
    "east": 1,
    "e": 1,
    "south": 2,
    "s": 2,
    "west": 3,
    "w": 3,
    "up": 4,
    "u": 4,
    "down": 5,
    "d": 5,
    "northeast": 6,
    "ne": 6,
    "northwest": 7,
    "nw": 7,
    "southeast": 8,
    "se": 8,
    "southwest": 9,
    "sw": 9,
    "somewhere": 10,
}

SMAUG_EXIT_FLAG_BITS: dict[str, int] = {
    "isdoor": 1,
    "closed": 2,
    "locked": 4,
    "pickproof": 8,
    "nopassdoor": 16,
    "secret": 32,
}

_FUSS_MARKER_RE = re.compile(r"(?m)^#FUSSAREA\b")
_FUSS_END_RE = re.compile(r"(?m)^#(?:ENDAREADATA|ENDROOM|ENDAREA)\b")


def is_fussarea_buffer(buffer: str) -> bool:
    """Return True if raw buffer uses the SmaugFUSS #FUSSAREA/#ENDAREA key-value format."""
    if not buffer:
        return False
    return bool(_FUSS_MARKER_RE.search(buffer) and _FUSS_END_RE.search(buffer))


def _sanitize_text(text: str) -> str:
    from romutil.parser import sanitize_ackmud_colour

    return sanitize_ackmud_colour(text)


def _split_key_rest(line: str) -> tuple[str, str]:
    stripped = line.strip()
    parts = stripped.split(None, 1)
    if len(parts) == 1:
        return parts[0], ""
    return parts[0], parts[1]


def _read_tilde_string(lines: list[str], idx: int, initial_rest: str, field_name: str) -> tuple[str, int]:
    """Read a tilde-terminated string starting at initial_rest on line idx."""
    chunks: list[str] = []
    cur = initial_rest
    cur_idx = idx
    while True:
        tilde_pos = cur.find("~")
        if tilde_pos != -1:
            chunks.append(cur[:tilde_pos])
            raw = "\n".join(chunks).strip()
            return _sanitize_text(raw), cur_idx + 1
        chunks.append(cur)
        cur_idx += 1
        if cur_idx >= len(lines):
            raise ValueError(f"Unterminated tilde string for field '{field_name}' at EOF")
        cur = lines[cur_idx]


def _parse_int(token: str, field_name: str) -> int:
    try:
        return int(token.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid integer for '{field_name}': {token!r}") from exc


def _parse_int_tokens(rest: str) -> list[int]:
    values: list[int] = []
    for tok in rest.split():
        try:
            values.append(int(tok))
        except ValueError:
            break
    return values


def _parse_typed_token(tok: str) -> Any:
    if tok.lstrip("+-").isdigit():
        return int(tok)
    return tok


def _parse_exit_flags(raw_flags: str) -> int:
    s = raw_flags.strip()
    if not s:
        return 0
    if s.lstrip("+-").isdigit():
        return int(s)
    mask = 0
    for tok in s.split():
        mask |= SMAUG_EXIT_FLAG_BITS.get(tok.lower(), 0)
    return mask


def _parse_direction(raw_dir: str) -> int:
    token = raw_dir.strip().lower()
    if token in SMAUG_DIRECTION_NAME_TO_ID:
        return SMAUG_DIRECTION_NAME_TO_ID[token]
    if token.isdigit():
        val = int(token)
        if 0 <= val <= 10:
            return val
    raise ValueError(f"Invalid SmaugFUSS exit Direction: {raw_dir!r}")


def _parse_sector(raw_sector: str) -> int:
    token = raw_sector.strip().lower()
    if token in SMAUG_SECTOR_NAME_TO_ID:
        return SMAUG_SECTOR_NAME_TO_ID[token]
    if token.lstrip("+-").isdigit():
        return int(token)
    return 0


def _consume_exdesc(lines: list[str], start_idx: int) -> tuple[ExtraDescr, int]:
    idx = start_idx
    keyword = ""
    description = ""
    while idx < len(lines):
        line = lines[idx].strip()
        if not line:
            idx += 1
            continue
        if line == "#ENDEXDESC":
            return ExtraDescr(keyword=keyword, description=description), idx + 1
        key, rest = _split_key_rest(line)
        if key == "ExDescKey":
            keyword, idx = _read_tilde_string(lines, idx, rest, "ExDescKey")
        elif key == "ExDesc":
            description, idx = _read_tilde_string(lines, idx, rest, "ExDesc")
        else:
            idx += 1
    raise ValueError("Unclosed #EXDESC block at EOF")


def _consume_mudprog(lines: list[str], start_idx: int) -> int:
    idx = start_idx
    while idx < len(lines):
        line = lines[idx].strip()
        if not line:
            idx += 1
            continue
        if line == "#ENDPROG":
            return idx + 1
        key, rest = _split_key_rest(line)
        if key in ("Progtype", "Arglist", "Comlist"):
            _, idx = _read_tilde_string(lines, idx, rest, key)
        else:
            idx += 1
    raise ValueError("Unclosed #MUDPROG block at EOF")


def _parse_areadata(lines: list[str], start_idx: int) -> tuple[dict[str, Any], int]:
    idx = start_idx
    data: dict[str, Any] = {}
    tilde_keys = {"Name", "Author", "FileName", "Credits", "ResetMsg", "Flags"}
    while idx < len(lines):
        line = lines[idx].strip()
        if not line:
            idx += 1
            continue
        if line == "#ENDAREADATA":
            return data, idx + 1
        key, rest = _split_key_rest(line)
        if key in tilde_keys:
            val, idx = _read_tilde_string(lines, idx, rest, key)
            data[key] = val
        elif key == "Ranges":
            data["Ranges"] = _parse_int_tokens(rest)
            idx += 1
        elif key in ("Vnums", "VNUMs"):
            data["Vnums"] = _parse_int_tokens(rest)
            idx += 1
        else:
            idx += 1
    raise ValueError("Unclosed #AREADATA block at EOF")


def _parse_mobile(
    lines: list[str],
    start_idx: int,
) -> tuple[Mobile, Special | None, Shop | None, int]:
    idx = start_idx
    tilde_map = {
        "Keywords": "player_name",
        "Short": "short_desc",
        "Long": "long_desc",
        "Desc": "desc",
        "Race": "race",
        "Position": "start_pos",
        "DefPos": "default_pos",
        "Gender": "sex",
        "Actflags": "act_flags",
        "Affected": "affected_by",
        "Immune": "imm_flags",
        "Resist": "res_flags",
        "Suscept": "vuln_flags",
        "Bodyparts": "parts",
    }
    skip_tilde_keys = {"Class", "Speaks", "Speaking", "Attacks", "Defenses"}
    fields: dict[str, Any] = {}
    vnum: int | None = None
    alignment = 0
    level = 0
    hitroll = 0
    ac = 0
    wealth = 0
    hit: tuple[int, int, int] | None = None
    damage: tuple[int, int, int] | None = None
    specfun: str | None = None
    shop_vals: list[int] | None = None

    while idx < len(lines):
        line = lines[idx].strip()
        if not line:
            idx += 1
            continue
        if line == "#ENDMOBILE":
            if vnum is None:
                raise ValueError("#MOBILE block is missing Vnum")
            mobile = Mobile(
                vnum=vnum,
                player_name=fields.get("player_name", ""),
                short_desc=fields.get("short_desc", ""),
                long_desc=fields.get("long_desc", ""),
                desc=fields.get("desc", ""),
                race=fields.get("race", ""),
                act_flags=fields.get("act_flags"),
                affected_by=fields.get("affected_by"),
                alignment=alignment,
                level=level,
                hitroll=hitroll,
                hit=hit,
                damage=damage,
                ac_pierce=ac,
                ac_bash=ac,
                ac_slash=ac,
                ac_exotic=ac,
                imm_flags=fields.get("imm_flags"),
                res_flags=fields.get("res_flags"),
                vuln_flags=fields.get("vuln_flags"),
                start_pos=fields.get("start_pos", ""),
                default_pos=fields.get("default_pos", ""),
                sex=fields.get("sex", ""),
                wealth=wealth,
                parts=fields.get("parts"),
            )
            special = (
                Special(command="M", vnum=vnum, spec_fun=specfun)
                if specfun
                else None
            )
            shop = None
            if shop_vals and len(shop_vals) >= 9:
                shop = Shop(
                    keeper=vnum,
                    buy_types=tuple(shop_vals[:5]),
                    profit_buy=shop_vals[5],
                    profit_sell=shop_vals[6],
                    open_hour=shop_vals[7],
                    close_hour=shop_vals[8],
                )
            return mobile, special, shop, idx + 1
        if line == "#MUDPROG":
            idx = _consume_mudprog(lines, idx + 1)
            continue
        key, rest = _split_key_rest(line)
        if key == "Vnum":
            vnum = _parse_int(rest.split()[0], "MOBILE.Vnum") if rest else None
            idx += 1
        elif key in tilde_map:
            val, idx = _read_tilde_string(lines, idx, rest, key)
            fields[tilde_map[key]] = val
        elif key == "Specfun":
            specfun, idx = _read_tilde_string(lines, idx, rest, key)
        elif key in skip_tilde_keys:
            _, idx = _read_tilde_string(lines, idx, rest, key)
        elif key == "Stats1":
            nums = _parse_int_tokens(rest)
            if len(nums) >= 1:
                alignment = nums[0]
            if len(nums) >= 2:
                level = nums[1]
            if len(nums) >= 3:
                hitroll = nums[2]
            if len(nums) >= 4:
                ac = nums[3]
            if len(nums) >= 5:
                wealth = nums[4]
            idx += 1
        elif key == "Stats2":
            nums = _parse_int_tokens(rest)
            if len(nums) >= 3:
                hit = (nums[0], nums[1], nums[2])
            idx += 1
        elif key == "Stats3":
            nums = _parse_int_tokens(rest)
            if len(nums) >= 3:
                damage = (nums[0], nums[1], nums[2])
            idx += 1
        elif key == "ShopData":
            shop_vals = _parse_int_tokens(rest)
            idx += 1
        else:
            idx += 1
    raise ValueError("Unclosed #MOBILE block at EOF")


def _parse_object(lines: list[str], start_idx: int) -> tuple[Object, int]:
    idx = start_idx
    tilde_map = {
        "Keywords": "name",
        "Short": "short_desc",
        "Long": "desc",
        "Type": "item_type",
        "Flags": "extra_flags",
        "WFlags": "wear_flags",
    }
    fields: dict[str, Any] = {}
    vnum: int | None = None
    values: tuple[Any, ...] = ()
    weight = 0
    cost = 0

    while idx < len(lines):
        line = lines[idx].strip()
        if not line:
            idx += 1
            continue
        if line == "#ENDOBJECT":
            if vnum is None:
                raise ValueError("#OBJECT block is missing Vnum")
            obj = Object(
                vnum=vnum,
                name=fields.get("name", ""),
                short_desc=fields.get("short_desc", ""),
                desc=fields.get("desc", ""),
                item_type=fields.get("item_type", ""),
                extra_flags=fields.get("extra_flags"),
                wear_flags=fields.get("wear_flags"),
                values=values,
                weight=weight,
                cost=cost,
            )
            return obj, idx + 1
        if line == "#EXDESC":
            _, idx = _consume_exdesc(lines, idx + 1)
            continue
        if line == "#MUDPROG":
            idx = _consume_mudprog(lines, idx + 1)
            continue
        key, rest = _split_key_rest(line)
        if key == "Vnum":
            vnum = _parse_int(rest.split()[0], "OBJECT.Vnum") if rest else None
            idx += 1
        elif key in tilde_map:
            val, idx = _read_tilde_string(lines, idx, rest, key)
            fields[tilde_map[key]] = val
        elif key == "Action":
            _, idx = _read_tilde_string(lines, idx, rest, key)
        elif key == "Values":
            values = tuple(_parse_typed_token(tok) for tok in rest.split())
            idx += 1
        elif key == "Stats":
            nums = _parse_int_tokens(rest)
            if len(nums) >= 1:
                weight = nums[0]
            if len(nums) >= 2:
                cost = nums[1]
            idx += 1
        else:
            idx += 1
    raise ValueError("Unclosed #OBJECT block at EOF")


def _parse_exit(lines: list[str], start_idx: int) -> tuple[Exit, int]:
    idx = start_idx
    direction: int | None = None
    dst_vnum: int | None = None
    description = ""
    keyword = ""
    key_vnum = 0
    flags = 0

    while idx < len(lines):
        line = lines[idx].strip()
        if not line:
            idx += 1
            continue
        if line == "#ENDEXIT":
            if direction is None:
                raise ValueError("#EXIT block is missing Direction")
            if dst_vnum is None:
                raise ValueError("#EXIT block is missing ToRoom")
            return (
                Exit(
                    direction=direction,
                    dst_vnum=dst_vnum,
                    description=description,
                    keyword=keyword,
                    key_vnum=key_vnum,
                    flags=flags,
                ),
                idx + 1,
            )
        key, rest = _split_key_rest(line)
        if key == "Direction":
            raw_dir, idx = _read_tilde_string(lines, idx, rest, "Direction")
            direction = _parse_direction(raw_dir)
        elif key == "ToRoom":
            if not rest:
                raise ValueError("#EXIT ToRoom is missing integer value")
            dst_vnum = _parse_int(rest.split()[0], "EXIT.ToRoom")
            idx += 1
        elif key == "Desc":
            description, idx = _read_tilde_string(lines, idx, rest, "Desc")
        elif key == "Keywords":
            keyword, idx = _read_tilde_string(lines, idx, rest, "Keywords")
        elif key == "Key":
            if rest:
                key_vnum = _parse_int(rest.split()[0], "EXIT.Key")
            idx += 1
        elif key == "Flags":
            raw_flags, idx = _read_tilde_string(lines, idx, rest, "Flags")
            flags = _parse_exit_flags(raw_flags)
        else:
            idx += 1
    raise ValueError("Unclosed #EXIT block at EOF")


def _parse_room(
    lines: list[str],
    start_idx: int,
    dialect: AreaDialect,
) -> tuple[Room, list[Reset], int]:
    idx = start_idx
    vnum: int | None = None
    name = ""
    description = ""
    sector_id = 0
    room_flags = ""
    exits: list[Exit] = []
    extras: list[ExtraDescr] = []
    resets: list[Reset] = []

    while idx < len(lines):
        line = lines[idx].strip()
        if not line:
            idx += 1
            continue
        if line == "#ENDROOM":
            if vnum is None:
                raise ValueError("#ROOM block is missing Vnum")
            terrain = normalize_room_terrain(sector_id, room_flags, dialect)
            room = Room(
                vnum=vnum,
                name=name,
                description=description,
                room_flags=room_flags,
                sector=sector_id,
                exits=tuple(exits),
                extras=tuple(extras),
                terrain=terrain,
            )
            return room, resets, idx + 1
        if line == "#EXIT":
            exit_obj, idx = _parse_exit(lines, idx + 1)
            exits.append(exit_obj)
            continue
        if line == "#EXDESC":
            exdesc, idx = _consume_exdesc(lines, idx + 1)
            extras.append(exdesc)
            continue
        if line == "#MUDPROG":
            idx = _consume_mudprog(lines, idx + 1)
            continue
        key, rest = _split_key_rest(line)
        if key == "Vnum":
            vnum = _parse_int(rest.split()[0], "ROOM.Vnum") if rest else None
            idx += 1
        elif key == "Name":
            name, idx = _read_tilde_string(lines, idx, rest, "Name")
        elif key == "Desc":
            description, idx = _read_tilde_string(lines, idx, rest, "Desc")
        elif key == "Sector":
            raw_sector, idx = _read_tilde_string(lines, idx, rest, "Sector")
            sector_id = _parse_sector(raw_sector)
        elif key == "Flags":
            room_flags, idx = _read_tilde_string(lines, idx, rest, "Flags")
        elif key == "Reset":
            tokens = rest.split()
            if tokens:
                cmd = tokens[0].upper()
                args = tuple(_parse_typed_token(tok) for tok in tokens[1:])
                resets.append(Reset(command=cmd, args=args))
            idx += 1
        else:
            idx += 1
    raise ValueError("Unclosed #ROOM block at EOF")


def parse_fussarea(buffer: str, dialect: AreaDialect = AreaDialect.SMAUG) -> AreaData:
    """Parse a SmaugFUSS #FUSSAREA/#ENDAREA area file into an AreaData model."""
    normalized = buffer.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")

    areadata: dict[str, Any] = {}
    mobiles: list[Mobile] = []
    objects: list[Object] = []
    rooms: list[Room] = []
    resets: list[Reset] = []
    shops: list[Shop] = []
    specials: list[Special] = []
    saw_endarea = False

    idx = 0
    while idx < len(lines):
        line = lines[idx].strip()
        if not line:
            idx += 1
            continue
        if line == "#FUSSAREA":
            idx += 1
            continue
        if line == "#AREADATA":
            areadata, idx = _parse_areadata(lines, idx + 1)
            continue
        if line == "#MOBILE":
            mob, spec, shop, idx = _parse_mobile(lines, idx + 1)
            mobiles.append(mob)
            if spec is not None:
                specials.append(spec)
            if shop is not None:
                shops.append(shop)
            continue
        if line == "#OBJECT":
            obj, idx = _parse_object(lines, idx + 1)
            objects.append(obj)
            continue
        if line == "#ROOM":
            room, room_resets, idx = _parse_room(lines, idx + 1, dialect)
            rooms.append(room)
            resets.extend(room_resets)
            continue
        if line == "#ENDAREA":
            saw_endarea = True
            break
        idx += 1

    if not saw_endarea:
        raise ValueError("Missing #ENDAREA terminator in SmaugFUSS area file")

    name = areadata.get("Name", "Area")
    builder = areadata.get("Author", "Unknown")
    filename = areadata.get("FileName") or (name.lower().replace(" ", "_") + ".are")

    vnums_list = areadata.get("Vnums", [])
    if len(vnums_list) >= 2:
        vnum_min, vnum_max = vnums_list[0], vnums_list[1]
    elif rooms:
        room_vnums = [r.vnum for r in rooms]
        vnum_min, vnum_max = min(room_vnums), max(room_vnums)
    else:
        vnum_min, vnum_max = 0, 0

    min_level: int | None = None
    max_level: int | None = None
    level_range_label: str | None = None
    ranges_list = areadata.get("Ranges", [])
    if len(ranges_list) >= 2:
        lo, hi = ranges_list[0], ranges_list[1]
        if 0 <= lo <= hi and hi > 0:
            min_level, max_level, level_range_label = lo, hi, f"{lo}-{hi}"
    elif "Credits" in areadata:
        min_level, max_level, level_range_label = parse_area_level_range(areadata["Credits"])

    header = AreaHeader(
        filename=filename,
        name=name,
        builder=builder,
        vnum_min=vnum_min,
        vnum_max=vnum_max,
        min_level=min_level,
        max_level=max_level,
        level_range_label=level_range_label,
    )

    stamped_rooms = tuple(
        Room(
            vnum=r.vnum,
            name=r.name,
            description=r.description,
            room_flags=r.room_flags,
            sector=r.sector,
            exits=r.exits,
            extras=r.extras,
            area_name=header.name,
            area_file=header.filename,
            terrain=r.terrain,
            area_min_level=header.min_level,
            area_max_level=header.max_level,
            area_level_label=header.level_range_label,
        )
        for r in rooms
    )

    return AreaData(
        header=header,
        rooms=stamped_rooms,
        mobiles=tuple(mobiles),
        objects=tuple(objects),
        resets=tuple(resets),
        shops=tuple(shops),
        specials=tuple(specials),
        reset_message=areadata.get("ResetMsg"),
        flag=areadata.get("Flags"),
        dialect=dialect,
    )
