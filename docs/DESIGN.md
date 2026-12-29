# ROMUtil Architecture & Design Guide

**ROMUtil** is an automated pipeline that parses text-based area files (`.are`, `.wld`) from **ROM (Rivers of MUD / DikuMUD)** codebases and related dialects, calculates consistent 3D geometric coordinates `(x, y, z)` for rooms through hierarchical decomposition and Mixed-Integer Linear Programming (MILP), resolves non-Euclidean contradictions and spatial collisions, and generates interactive isometric SVG map visualizations, structured JSON databases, and standalone web applications.

---

## 1. Problem Space & Challenges

In text-based MUDs, areas were authored manually by human builders over decades. Unlike tile-based maps, MUD areas are arbitrary directed graphs with cardinal and elevation exits:
- **Non-Euclidean Topologies**: Moving East and then West does not guarantee returning to the same room. Loops frequently possess unequal opposing path lengths (e.g., 3 rooms North, 2 rooms East, 2 rooms South, 2 rooms West).
- **Corridors & Mazes**: Long straight hallways cause high solver complexity, while mazes contain deliberate cycles and one-way drops.
- **Verticality (Z-Axis)**: Areas feature multiple elevation levels interconnected by `Up` and `Down` exits.
- **Zone Boundaries**: Exits often point to rooms outside the file (`VNUM`s not in the area) or unresolved destinations (`dst == -1`).
- **Combinatorial Scale**: Flat mathematical optimization across hundreds of interconnected rooms and cycles leads to exponential branch-and-bound search spaces.

ROMUtil resolves these challenges by decoupling the architecture into three discrete subsystems:
1. **Parsing & Ingestion**: Resilient lexing and parsing producing immutable AST records and a unified `WorldGraph`.
2. **Hierarchical Solving Engine**: A 5-stage decomposition pipeline (`HierarchicalLayoutSolver`) that simplifies topologies, constructs hierarchical SPQR/block-cut decomposition trees, executes localized MILP subproblem placements, and reassembles global 3D coordinates.
3. **Decoupled Rendering**: Stateless format renderers conforming to `BaseRenderer` that project `(WorldGraph, SolvedLayout)` pairs into visual vector graphics (SVG), structured data (JSON), or standalone web applications (HTML).

---

## 2. System Architecture & Pipeline

The pipeline is organized around unidirectional dataflow across the three primary subsystems:

```mermaid
flowchart TD
    subgraph Subsystem1["Subsystem 1: Parsing & Ingestion"]
        A[".are / .wld Area File(s)"] --> B["Parser / parse_circlemud_directory"]
        B --> C["AreaData (Strongly-Typed AST Records)"]
        C --> D["WorldGraph (Immutable Graph & Header)"]
    end

    subgraph Subsystem2["Subsystem 2: Hierarchical Solving Engine"]
        D --> S1["Stage 1: Ingestion (LayoutGraph)"]
        S1 --> S2["Stage 2: Simplification (HallwayCompactor & WarpSeverer)"]
        S2 --> S3["Stage 3: Tree Decomposition (PipelineTreeBuilder)"]
        S3 --> S4["Stage 4: Mathematical Optimization (HierarchicalTreeSolver / MILP)"]
        S4 --> S5["Stage 5: Coordinate Assembly (HierarchicalLayoutAssembler)"]
        S5 --> L["SolvedLayout (3D Coordinates & Diagnostics)"]
    end

    subgraph Subsystem3["Subsystem 3: Decoupled Rendering"]
        D --> R["render_map / get_renderer"]
        L --> R
        R --> SVG["SVGRenderer (.svg)"]
        R --> HTML["HTMLRenderer (.html)"]
        R --> JSON["JSONRenderer (.json)"]
        SVG --> OutSVG[".svg Isometric Vector Map"]
        HTML --> OutHTML[".html Interactive Web Viewer"]
        JSON --> OutJSON[".json Room Database"]
    end

    subgraph CLIEntry["CLI Entry Point"]
        CLI["romutil CLI (uv run romutil)"] --> B
        CLI -.-> S1
        CLI -.-> R
    end
```

### The Three Decoupled Subsystems

1. **Parsing & Ingestion Subsystem**:
   - Ingests raw `.are` files, `.wld` files, and CircleMUD directory structures across diverse dialect grammars.
   - Evaluates piped bitmasks, sanitizes colour markup, and extracts room topology and exits into immutable AST records (`AreaData`).
   - Converts `AreaData` into a canonical, immutable `WorldGraph` containing `Room` records, `Exit` records, and optional `AreaHeader` metadata.
2. **Hierarchical Solving Engine**:
   - Ingests the `WorldGraph` into an internal `LayoutGraph`.
   - Simplifies degree-2 straight corridors (`HallwayCompactor`) and cuts non-Euclidean cycle chords (`WarpSeverer`).
   - Recursively decomposes the biconnected and triconnected structure into a hierarchical tree via the transformation pipeline (`PipelineTreeBuilder`).
   - Solves leaf clusters and parent containers via Mixed-Integer Linear Programming (`HierarchicalClusterSolver`, `HierarchicalTreeSolver`).
   - Assembles coordinates top-down, decompresses collapsed corridors, and normalizes coordinates (`HierarchicalLayoutAssembler`) into a `SolvedLayout`.
3. **Decoupled Rendering Subsystem**:
   - Accepts `(WorldGraph, SolvedLayout)` pairs via the `BaseRenderer` protocol.
   - Operates statelessly without mutating graph models or room records.
   - Dispatches output generation to [`SVGRenderer`](../romutil/renderers/svg.py), [`HTMLRenderer`](../romutil/renderers/html.py), and [`JSONRenderer`](../romutil/renderers/json.py).

---

## 3. Package & Module Structure

```text
ROMUtil/
├── docs/                        # Architectural guides & format documentation
│   ├── DESIGN.md                # Evergreen system architecture and design guide
│   └── MUD_REPOSITORIES.md      # Public MUD area repository catalog & dialect specs
├── romutil/                     # Core Python package
│   ├── __init__.py              # Package public API exports
│   ├── cli.py                   # Unified CLI entry point & multi-format pipeline runner
│   ├── interfaces.py            # Formal abstract protocols (BaseParser, BaseLayoutSolver, BaseRenderer)
│   ├── layout/                  # Hierarchical 5-stage layout solving engine
│   │   ├── __init__.py          # Layout subsystem exports and production factory
│   │   ├── assembly/            # Stage 5 coordinate accumulation & corridor decompression
│   │   │   └── hierarchical.py  # HierarchicalLayoutAssembler implementation
│   │   ├── engine.py            # HierarchicalLayoutSolver pipeline runner & production factory
│   │   ├── geometry/            # 3D spatial geometry, bounding boxes, and collision primitives
│   │   │   ├── intersections.py # 3D segment-segment and segment-box intersection tests
│   │   │   └── primitives.py    # Coord3D, Segment3D, BoundingBox3D data structures
│   │   ├── hierarchy/           # Stage 3 tree decomposition (0-cut, 1-cut, 2-cut)
│   │   │   ├── block_cut.py     # BlockCutDecompositionPass & BlockCutTreeBuilder (connected & biconnected components)
│   │   │   ├── pipeline.py      # PipelineTreeBuilder (unified hierarchical transformation pipeline)
│   │   │   ├── spqr.py          # SpqrDecompositionPass & build_block_spqr_tree (triconnected SPQR decomposition)
│   │   │   └── transforms.py    # TreeTransformationPass pipeline (anchor stripping, S-node transverse split, orthogonal bridge promotion)
│   │   ├── ir.py                # Intermediate representations (LayoutGraph, SolveTree, NodeSolution)
│   │   ├── milp/                # Stage 4 mathematical optimization solvers
│   │   │   ├── clearance.py     # Stage 3: Disjunctive Big-M clearance & non-penetration constraints
│   │   │   ├── cluster.py       # Cluster-level MILP solver orchestrator & HierarchicalClusterSolver
│   │   │   ├── constraints.py   # Generic 3D disjunctive box separation helper
│   │   │   ├── debug.py         # Debug visualization tools for individual MILP cluster layout solves
│   │   │   ├── formulation.py   # Stage 2: Basic MILP Pyomo model formulation & displacement equations
│   │   │   ├── inventory.py     # Stage 1: Room, child, boundary port, & active edge inventory
│   │   │   ├── normalization.py # Stage 5: Origin coordinate normalization & NodeSolution packaging
│   │   │   ├── reactive_split.py# Class-2 reactive directional cut-set splitting & 3D deformation diagnostics
│   │   │   ├── solver.py        # Stage 4: Pyomo solver execution, variable extraction, & sub-box decomposition
│   │   │   └── tree.py          # Bottom-up tree traversal & HierarchicalTreeSolver
│   │   ├── positional_dag.py    # Layer-neutral 1D positional constraint DAG & bound propagation
│   │   ├── protocols.py         # Stage interfaces (GraphSimplifier, TreeBuilder, TreeSolver, LayoutAssembler)
│   │   └── simplification/      # Stage 2 graph reduction routines
│   │       ├── hallways.py      # HallwayCompactor (degree-2 corridor compression)
│   │       └── warps.py         # WarpSeverer (non-Euclidean cycle chord identification)
│   ├── fuss_parser.py               # SmaugFUSS #FUSSAREA/#ENDAREA key-value parser
│   ├── models.py                # Direction, Room, Exit, and AST domain models
│   ├── parser.py                # PLY Lexer & LALR Parser with resilient dialect normalization
│   ├── relationships.py         # External room relationship schemas & JSON loader
│   ├── renderers/               # Decoupled map rendering subsystem
│   │   ├── __init__.py          # RENDERERS registry, get_renderer, and render_map dispatcher
│   │   ├── base.py              # BaseRenderer formal protocol
│   │   ├── html.py              # Standalone interactive HTML/JS map viewer renderer
│   │   ├── json.py              # Structured JSON map data renderer & serializer
│   │   ├── svg.py               # Oblique isometric SVG vector map renderer
│   │   └── webgl.py             # Standalone interactive WebGL2 3D map viewer renderer
│   ├── templates/               # Embedded web application assets
│   │   ├── __init__.py
│   │   ├── viewer.html          # Standalone HTML/JS map viewer template
│   │   └── viewer_3d.html       # Standalone WebGL2 3D map viewer template
│   └── types.py                 # Core immutable data contracts (WorldGraph, SolvedLayout, Coord3D)
├── examples/                    # Reference inputs and supplemental relationship definitions
│   └── relationships/           # Sample external relationship JSON specs (e.g. midgaard.json, moria.json, midgaard_region.json, darkhaven_region.json)
├── pyproject.toml               # PEP 621 package metadata & configuration
├── uv.lock                      # Pinned dependency lockfile managed by uv
└── tests/                       # Comprehensive unit and integration test suite
```

---

## 4. Subsystem Specifications

### 4.1. Subsystem 1: Parsing & Ingestion Engine — [`romutil/parser.py`](../romutil/parser.py)

The ingestion subsystem processes text-based area files into strongly-typed AST structures and constructs an immutable `WorldGraph`. It implements [`BaseParser`](../romutil/interfaces.py) and supports legacy and modern MUD dialects: ROM 2.4, Merc 2.1/2.2, Envy 1.0/2.0, CircleMUD / DikuMUD III, DikuMUD Alfa / Gamma, ACK!MUD / AckFUSS, and ANATOLIA 3.0.

- **Data Contracts**:
  - `Room`: Immutable room definition containing `vnum`, `name`, `description`, `room_flags`, raw `sector` integer, normalized canonical `terrain` (`TerrainType`), and `exits` tuple.
  - `Exit`: Immutable directional exit definition containing `direction` integer, `dst_vnum` integer, `description`, `keyword`, `key_vnum`, and `flags`.
  - `AreaData`: Immutable container holding top-level AST sections (`header`, `rooms`, `mobiles`, `objects`, `resets`, `shops`, `specials`, `helps`, `socials`, `reset_message`, `flag`, `dialect`).
  - `WorldGraph`: Primary immutable graph representation holding `rooms` (`Mapping[int, Room]`), `exits` (`Sequence[Exit]`), and optional `header` (`AreaHeader`). Constructed via `WorldGraph.from_area_data(area)`.

- **DikuMUD Alfa / Gamma Monolithic Ingestion & VNUM 0 ("The Void") Architecture**:
  - Ingests monolithic `.wld` files (such as `tinyworld.wld`) containing unpartitioned room definitions across multiple zones without `#AREA` metadata headers or `#ROOMS` section boundaries.
  - Accommodates Diku Alfa's 3-parameter room definition lines (`<zone_number> <room_flags> <sector_type>`) and normalizes trailing EOF sentinels (`#99999\n$~`, `#0\n$~`, `$~`, `$\n`).
  - Resolves semantic overloading of VNUM `0` ("The Void"): in DikuMUD Alfa, room `#0` is a valid, traversable room with cardinal exits, while in ROM/Merc derivations `#0` functions as a section terminator sentinel. The lexer utilizes contextual lookahead in `t_NULL`: when `#0` is immediately followed by a tilde-terminated room title string, it emits `VNUM(0)` to enter `p_room`; when followed by section boundaries or EOF, it emits `NULL` to close `p_sections` without LALR(1) shift/reduce conflicts.
  - Generates synthesized `AreaHeader` metadata when standalone or monolithic `.wld` files are processed by the CLI or plotting pipelines, determining bounding intervals $[V_{\min}, V_{\max}]$ from parsed rooms and deriving human-readable area names from filename stems.
  - Domain abstractions (`Room`, `Exit`) and MILP solver formulations treat node `0` and edges to destination `0` symmetrically with non-zero nodes, supporting full vertical layering and reciprocal one-way exit resolution.

- **ACK!MUD / AckFUSS Tagged Headers & Colour Markup Sanitization**:
  - Ingests ACK!MUD 4.3 and AckFUSS area definitions featuring single-character tagged line headers (`Q`, `K`, `L`, `N`, `I`, `V`, `X`, `F`, `U`, `O`, `R`, `W`, `M`) under `#AREA` or `#AREADATA`.
  - Normalizes tagged `#AREA` records into canonical 4-line metadata blocks (`filename`, `name`, `builder`, `vnum_min vnum_max`), extracting area titles (`K <name>~`), VNUM bounding intervals (`V <min> <max>`), and authors/builders (`O <builder>~` with fallback to `L <levels>~`).
  - Preprocesses text buffers via `sanitize_ackmud_colour` to strip ACK!MUD ANSI colour escape sequences (`@@<char>`, e.g. `@@y`, `@@b`, `@@R`, `@@N`, `@@W`, `@@d`) while expanding escaped `@` sequences (`@@@` $\to$ `@`).
  - Preserves monospace spacing, line breaks, and ASCII art room layouts across titles and multiline room descriptions, yielding clean plain-text strings for rendering in SVG, HTML, and JSON without visual artifacts or markup leakage.

- **ANATOLIA 3.0 Custom Section Tolerance (`#RESETMESSAGE`, `#FLAG`)**:
  - Ingests ANATOLIA 3.0 top-level area file sections, including tilde-terminated `#RESETMESSAGE <text>~` (and multiline `#RESETMESSAGE\n<text>~`) and area flag declarations (`#FLAG <flags>` or `#FLAG\n<flags>`) containing alphanumeric identifiers, words, or numeric bitvectors.
  - Normalizes section boundaries within `normalize_dialect_buffer` to enforce canonical delimiter spacing without interfering with subsequent room blocks (`#ROOMS`) or resets (`#RESETS`).
  - PLY reductions in `Parser` map `#RESETMESSAGE` and `#FLAG` AST nodes into canonical `reset_message` and `flag` attributes on the `AreaData` domain model while maintaining full backward compatibility with standard ROM 2.4 and Merc-derived formats.

- **SmaugFUSS `#FUSSAREA` Key-Value Ingestion — [`romutil/fuss_parser.py`](../romutil/fuss_parser.py)**:
  - Dispatches SmaugFUSS `#FUSSAREA` / `#ENDAREA` documents (identified by `is_fussarea_buffer` via `#ENDAREADATA`, `#ENDROOM`, or `#ENDAREA` markers) to `parse_fussarea`, scanning line-by-line with strict validation for unclosed blocks, missing `#ENDAREA`, unterminated tilde strings, missing `Vnum`, and invalid exit fields.
  - Parses `#AREADATA`, `#MOBILE` (`Stats1`–`Stats3`, `Specfun`, `ShopData`), `#OBJECT` (`Values`, `Stats`), `#ROOM`, nested `#EXIT` and `#EXDESC`, and skips nested `#MUDPROG ... #ENDPROG` blocks while collecting room-embedded and indented `Reset` entries into `AreaData.resets`.
  - Maps named sectors and space-separated exit/room flags onto canonical `TerrainType` and exit lock bitmasks; `has_indoors_flag` recognizes numeric bitmasks, single-token ROM ASCII flag `D`, and named `indoors` tokens, while `normalize_room_terrain` overrides surface and `UNUSED`/`UNKNOWN` sectors to `TerrainType.INSIDE` so distinct non-surface sectors such as `TerrainType.UNDERGROUND` retain their subterranean classification.
  - Decodes cardinal, intercardinal (`northeast`, `northwest`, `southeast`, `southwest`), and non-spatial `somewhere` (direction `10`) exits, preserving `somewhere` exits on `WorldGraph` and exporting their label in SVG and JSON outputs while excluding non-spatial directions from geometric layout edges.

- **Dialect Normalization Layer (`detect_dialect`, `normalize_dialect_buffer`, `normalize_sector`)**:
  - Detects the area dialect (`AreaDialect`) from raw file markers prior to syntax normalization (or accepts an explicit override via `--dialect` / `dialect=...`).
  - Normalizes dialect-specific numeric room sectors into canonical `TerrainType` values during import using `DIALECT_SECTOR_TABLES`, ensuring downstream graph merging, JSON serialization, and HTML visualization operate on a uniform terrain taxonomy even across mixed-dialect composite worlds while preserving raw `Room.sector` values. Open ground-surface terrains (`CITY`, `FIELD`, `FOREST`, `HILLS`, `MOUNTAIN`, `WATER_SWIM`, `WATER_NOSWIM`, `DESERT`, `SWAMP`, `ICE`) are partitioned as `SURFACE_TERRAINS` and queried via `is_surface_terrain` (excluding `INSIDE`, `UNDERGROUND`, `AIR`, `LAVA`, `UNUSED`, and `UNKNOWN`).
  - Preprocesses input text buffers prior to lexical analysis to ensure deterministic state transitions in PLY's LALR(1) state machine without lookahead ambiguity.
  - Converts Envy `#AREADATA ... End` key-value blocks, ACK!MUD tagged `#AREA` blocks, and Merc single-line `#AREA { ... } ...~` headers into canonical 4-line `#AREA` metadata.
  - Evaluates piped bitmask expressions (e.g. `4|8|1024` evaluates to composite integer `1036`) while preserving alpha string flags.
  - Strips unsupported dialect-specific sections (`#GAMES`, `#CLANS`, `#ECONOMY`, `#OLC`).
  - Standardizes CircleMUD / DikuMUD EOF delimiters (`$~` and `$`) into standard `#$` markers.

- **Split-World Directory Loader (`parse_circlemud_directory`)**:
  - Ingests split-file CircleMUD 3.x and tbaMUD world hierarchies where rooms and zones are decoupled across dedicated files (`*.wld` room records, `*.zon` reset and zone headers).
  - Directory resolution supports flat folder structures (`30.wld`, `30.zon`), canonical hierarchical `lib/world/` layouts (`wld/` and `zon/` subdirectories), and explicit `index` manifest files listing active zone numbers.
  - Zone metadata parsing (`parse_circlemud_zone_file`) decodes `.zon` headers (zone virtual number, zone name, author/builder, top and bottom room boundaries, lifespan, and reset modes) as well as reset commands (`M`, `O`, `G`, `E`, `P`, `D`, `R`, `V`).
  - Zone binding matches rooms to zone headers by filename stem correspondence, falling back to dynamic VNUM interval containment ($V_{\min} \le \text{vnum}(r) \le V_{\max}$). When zone files are omitted, fallback headers are synthesized from room bounds.
  - Merges parsed rooms across all `.wld` files and zone resets into a unified `AreaData` domain model for downstream layout solving.

---

### 4.2. Subsystem 2: Hierarchical Solving Engine — [`romutil/layout/`](../romutil/layout/)

The solving engine calculates 3D coordinates `(x, y, z)` for every room in a `WorldGraph`, returning a `SolvedLayout`. The engine implements [`BaseLayoutSolver`](../romutil/interfaces.py) through `HierarchicalLayoutSolver` using a 5-stage decoupled pipeline:

```mermaid
flowchart LR
    WG["WorldGraph"] --> Stage1["Stage 1: Ingestion<br/>LayoutGraph.from_world_graph"]
    Stage1 --> Stage2["Stage 2: Simplification<br/>HallwayCompactor + WarpSeverer"]
    Stage2 --> Stage3["Stage 3: Tree Decomposition<br/>PipelineTreeBuilder"]
    Stage3 --> Stage4["Stage 4: Mathematical Optimization<br/>HierarchicalTreeSolver / MILP"]
    Stage4 --> Stage5["Stage 5: Coordinate Assembly<br/>HierarchicalLayoutAssembler"]
    Stage5 --> SL["SolvedLayout"]
```

#### Stage 1: Ingestion (`LayoutGraph`)
- Ingests immutable `WorldGraph` records into internal `LayoutGraph`.
- Extracts topological edges `LayoutEdge(src, dst, direction, weight=1, cut=False, displacement=None)` while filtering out negative sentinel destinations (`dst_vnum < 0`, such as ROM `-1` look-only description stubs) and non-spatial exit directions (such as SMAUG direction `10` `somewhere`, where `direction_to_displacement` raises `ValueError`), preserving non-negative spatial destinations (including DikuMUD Alfa VNUM `0`); raw `Exit` tuples on `WorldGraph` remain untouched for rendering and export.
- Synthesizes unit indoor (`TerrainType.INSIDE`) virtual anchor rooms in `LayoutGraph.virtual_rooms` for unloaded non-negative external destinations referenced by $\ge 2$ distinct rooms along $\ge 2$ distinct directions, coupling disconnected wings around shared external landmarks while leaving single-source and purely parallel single-direction external stubs unpromoted.
- Applies optional external `RoomRelationship` specifications (`LayoutOptions.relationships`, defined in [`romutil/relationships.py`](../romutil/relationships.py)) whose endpoints resolve within loaded or synthesized `LayoutGraph.rooms` (ignoring unloaded external endpoints cleanly):
  - `spatial_link`: Inserts layout-only non-traversable `LayoutEdge`s (`metadata["traversable"] = False`, `metadata["external_relationship"] = True`) linking rooms without direct exits (such as bridges crossing over unconnected river cells), using custom 3D `displacement` vectors when spanning multiple axes.
  - `exit_slope`: Overrides 3D displacement (`LayoutEdge.displacement`) and optional minimum step separation on matching existing exits—supporting vertical slopes on horizontal passages (`slope: "up" | "down"`) or explicit compound/3D directions.
  - `axis_constraint`: Lowers single-axis relative alignment or inequality rules (`same_x`, `same_y`, `same_z`, `east_of`, `west_of`, `north_of`, `south_of`, `above`, `below`) into `LayoutGraph.axis_constraints` while leaving orthogonal axes unconstrained.

#### Stage 2: Simplification (`GraphSimplifier`)
Simplifies graph complexity while preserving topological invariants, outputting a `SimplifiedGraph`:
- **`HallwayCompactor` (Degree-2 Compression)**:
  - Identifies maximal paths of rooms with degree 2 having reciprocal collinear strictly 1-axis cardinal exits (e.g. East-West or North-South; multi-axis diagonal chains remain uncompacted so clearance constraints apply to every room) whose intermediate terrain scale does not exceed either endpoint scale, excluding virtual anchor rooms, `external_relationship` / custom-displacement edges, and endpoints participating in `axis_constraints` from compaction.
  - Compresses paths into single virtual edges representing `CorridorSegment` chains with terrain-aware minimum step lengths and transverse footprint extents.
  - Retains intermediate room sequences and per-room ground-surface flags (`intermediate_surface`) in corridor metadata for monotonic cumulative linear decompression during assembly and surface-layer clearance provenance.
  - Reduces the combinatorial decision vertex count prior to tree decomposition and MILP solving while preserving scale boundaries as explicit transition vertices.
- **`WarpSeverer` (Cycle Relaxation & Non-Euclidean Chord Cuts)**:
  - Resolves non-Euclidean self-loops, antiparallel 2-cycles, and 2-node parallel multi-edge axis contradictions up front, then processes each biconnected component ($\ge 3$ vertices) independently and incrementally via a biconnected worklist: whenever a cut splits a biconnected block, sub-blocks of size $\ge 3$ continue independently without recomputing unrelated regions.
  - Within each biconnected component, extracts a deterministic canonical cycle basis (rooted at the component's minimum vertex ID over canonically sorted nodes and edges) and evaluates directional vector sums $\sum_{e \in \text{cycle}} \Delta \mathbf{p}(e)$ using effective 3D edge displacements (`get_edge_displacement`) to detect spatial warp cycles without cross-block perturbation, expanding multi-axis external (`displacement is not None`) steps into independent axial basis components for Euclidean satisfiability (`_expand_cycle_vectors`).
  - Cycles with non-zero vector sums (or sign contradictions preventing positive integer closure $\sum L_e \mathbf{d}_e = \mathbf{0}$) represent non-Euclidean contradictions.
  - Once a biconnected component's canonical cycle basis is clean, runs per-axis (X, Y, Z) Tarjan strongly connected component (SCC) verification within that component over a directed ordering graph where zero-step edges contribute bidirectional weak arcs and non-zero steps contribute strict forward arcs. When a strict edge's endpoints share an SCC, intra-SCC BFS extracts a minimal contradictory cycle: single-pair parallel multi-edge contradictions sever only the lowest-priority edge to preserve connectivity, while multi-pair contradictions delegate to the stratified chord selector until all three axes are consistent.
  - Severing protects `external_relationship` edges ahead of structural exits in chord selection, 2-cycles, SCC cycles, and imbalanced one-way portal filtering, and applies a stratified priority across remaining candidates:
    1. *External relationship rank*: Purely structural exits are severed before externally specified relationships.
    2. *Reciprocity rank*: One-way / non-reciprocal exits (e.g. teleports, chutes, one-way ladders) are severed before bidirectional physical streets or collapsed corridors.
    3. *Parallel-convergent one-way sinks & long-cycle teleport hubs*: Convergent parallel one-way drops into a common destination direction rank first; on long non-Euclidean cycles ($\text{len} \ge 10$), one-way exits leaving initial divergent zero-bidirectional fan-out hubs (zero reciprocal/corridor neighbors and $\ge 3$ distinct one-way outgoing destinations) and long-range non-local portals (lacking an alternative path within $\le 9$ hops) take precedence ahead of local threshold hops.
    4. *Edge weight*: Shorter atomic connections are severed before expanded macro-corridors.
    5. *Multi-axis warp-ramp contradiction minimization & orthogonality* (gated on ramp-eligible candidates—bidirectional/corridor edges or short non-convergent 1-way cycles with $\text{len} \le 6$, weight 1, and unique incoming destination direction—when a cycle or SCC violates Euclidean consistency along 1 or 2 axes $\text{axes} \subset \{0, 1, 2\}$): Ranks orthogonal pairs ($\text{disp}[k] = 0$ for all $k \in \text{axes}$) first, minimizes total remaining component SCC contradictions across those failing axes, and tags `"warp_ramp_axes": tuple(axes)` in `severed_chords` so downstream MILP stages reconstruct an elastic warp ramp rather than severing structural vertical shafts or on-axis trunks.
    6. *Degree prioritization*: On long cycles ($\text{len} \ge 10$), one-way chords prefer severing high-degree hub-incident portals rather than low-degree entrance thresholds; on bidirectional and short-cycle chords, peripheral low-degree connections are severed before central arterial intersections and town squares.
    7. *Canonical vertex ordering*: Deterministic tie-breaking on sorted endpoint identifiers.
  - After resolving canonical basis cycles and per-axis Tarjan SCC contradictions, inspects surviving strictly one-way, weight-1, non-corridor non-virtual, non-external edges within their owning biconnected components (`_sever_imbalanced_one_way_portals`) whose alternative shortest weighted path has girth $\ge 10$ and weighted cycle imbalance either satisfying $(\max - \min) \ge 3$ and $\max \ge 4 \min$ along any axis $k \in \{0, 1, 2\}$, or—for long-girth shortcuts ($\text{girth} \ge 20$)—moderate multi-axis imbalance satisfying $(\max - \min) \ge 4$ and $\max \ge 2.5 \min$ along at least two axes simultaneously (excluding collinear degree-2 ladder rungs via `_is_collinear_deg2_rung`), iteratively severing the highest-priority shortcut portal (preferring divergent one-way fan-out hub exits, $d_k = 0$ on an imbalanced axis, larger imbalance, higher endpoint degree, and larger girth).
  - Following cycle severing, deduplicates any remaining `(center, ray_direction)` buckets on `virtual_rooms` (`_deduplicate_same_ray_entrances(..., virtual_only=True)`) shared by $\ge 2$ distinct neighbor rooms, retaining the highest-priority neighbor (prioritizing external relationships ahead of reciprocity/corridor status, outgoing edge presence from `center`, edge weight, undirected neighbor degree, and lowest VNUM) and severing excess same-ray entrances to avoid overlapping room placements.
  - Minimal cut chords (`LayoutEdge.cut = True`) resolve contradictory loops into Euclidean-satisfiable topologies while preserving connection stubs and exit metadata for rendering.
- **`ChainedSimplifier`**: Sequentially chains multiple simplifier passes (e.g., `HallwayCompactor` followed by `WarpSeverer`), performs full all-room same-ray neighbor deduplication (`_deduplicate_same_ray_entrances(..., virtual_only=False)`) across accumulated edges and severed chords, restores intermediate rooms and active non-terminal edges for compacted corridors severed without `warp_ramp_axes` via `uncompact_severed_corridors` (`hallways.py`, severing only the terminal atomic hop while leaving `warp_ramp_axes` corridors compacted), and finishes by invoking `uncompact_forced_crossing_corridors` (`hallways.py`): over uncut planar (`dz == 0`) edges between loaded rooms, it builds same-Z planar components (`g_z`), horizontal rows (`g_row`), vertical columns (`g_col`), and X/Y condensation DAGs (aborting unchanged under a residual-warp guard if any strict-axis edge endpoints share an SCC). Whenever a disjoint same-Z `(row R, col C)` pair strictly straddles each other on both X and Y axes, straddling compacted corridors (leaving non-straddling segments compacted) have their intermediate rooms and edges restored from the original graph and their compacted macro-edges dropped while preserving `coord_unit`, `virtual_rooms`, `severed_chords`, and `axis_constraints`.

#### Stage 3: Hierarchical Tree Decomposition (`TreeBuilder`)
Decomposes the simplified topology into a hierarchical `SolveTree` of localized subproblems via a sequential pipeline of transformation passes:
- **`SolveTree.seed`**: Initializes an initial seed tree rooted at a single block node containing all rooms in the layout graph.
- **`PipelineTreeBuilder` (`pipeline.py`)**: Executes the canonical 4-pass transformation pipeline:
  1. **`BlockCutDecompositionPass` (`block_cut.py`)**: Partitions disconnected components (0-cuts) into independent weakly connected components under `world_root` and decomposes biconnected blocks via articulation points (1-cuts) into a block-cut tree. Articulation rooms act as shared gateway anchor points between adjacent blocks, propagating custom 3D displacements onto `BridgeCut` contracts when bridge edges span multiple axes. Applies a purely topological monotone bridge grouping pass over 1-room `BridgeCut` chains across strictly 1-axis cardinal directions ($\pm X, \pm Y, \pm Z$; `< 4` active cardinal directions): along linear caterpillar spines (`non_leaf_count <= 1`), consecutive 1-room bridge blocks and attached 1-room leaf alcoves absorb into a single monotone bridge cluster; at multi-branch forks (`non_leaf_count >= 2` non-leaf child blocks, where a leaf block is a 1-room block with no child blocks), non-leaf child absorption stops so branching subtrees emit as separate child `BridgeCut` blocks while 1-room leaf alcoves within `< 4` directions still absorb.
  2. **`SpqrDecompositionPass` (`spqr.py`)**: Refines biconnected blocks with $\ge 4$ rooms by identifying 2-cut separation pairs (split pairs), categorizing nodes into:
     - `rigid_cluster` ($R$-nodes): Triconnected components solved via leaf MILP formulation.
     - `series_loop` ($S$-nodes): Cycles or series chains solved sequentially.
     - `split_pair_container` ($P$-nodes): Parallel paths between common split pairs.
     Strips the block's own anchor room for canonical disjoint room ownership and directly attaches 1-cut child blocks to the specific descendant SPQR node that owns their gateway anchor.
  3. **`TransverseSNodeSplitPass` (`transforms.py`)**: Identifies series loop ($S$-node) children across 2-pole split pairs $\{p_0, p_1\}$ with internal span steps along axes orthogonal to the boundary exit ports. Constructs a layer-neutral `PositionalConstraintDAG` from non-cut skeleton edges (contributing directional lower bounds $\Delta_k \ge 1$ along their axis and zero-offset equalities on transverse axes) and sibling child spine displacements to compute pole-to-pole lower bounds, classifying each axis as fixed when both directed bounds are zero ($\Delta_k = 0$), positively required by a pole when a bound proves $\text{coord}_k(p) - \text{coord}_k(\text{other}) \ge 1$, or unconstrained (eliding cuts). For each deficient boundary pole requiring $+k$ freedom (when its boundary exit does not already provide $-k$ inward freedom) and for deviating fixed axes without a tight zero-discrepancy cycle, evaluates all valid candidate 1-axis cardinal or independent multi-axis (`displacement is not None`, excluding coupled 45-degree compass diagonals) steps along the spine path and selects the balanced split location minimizing $\max(\text{size}_A, \text{size}_B)$ across the resulting sides (including anchored and attached sub-child subtree sizes), tie-breaking by $|\text{size}_A - \text{size}_B|$, distance to the spine midpoint, and deterministic index. When poles share a direct edge matching zero net displacement on a fixed axis $k$ ($\text{direct}_k = \text{net}_k = 0$) yet neither pole exit covers $k$ and the spine takes both positive and negative steps along $k$ (concentric arches), both opposing $+k$ and $-k$ legs are severed so the arch can expand orthogonally around its poles. Decomposes severed chains into sibling clusters configured with elastic `BridgeCut` contracts (falling back to `ArticulationPointCut` if entrance edges are ambiguous), assigns nested sub-children to their target split sub-node (placing orphan sub-children without direct spine anchors alongside the sub-node holding their graph-adjacent rooms), and bubbles the split clusters up past intermediate empty split-pair containers to the lowest common ancestor (LCA) node whose full descendant subtree (`node_subtree_rooms`) owns both `owning_poles` (falling back to `anchor in node.rooms` only when `owning_poles is None`), or adopts them directly at the block root level if no subtree inside the block owns both boundary poles, collapsing single-child containers to preserve disjoint room ownership. Fixed axes are recorded in `forced_axis_alignments` on sub-node metadata to maintain coordinate alignment. $S$-nodes whose boundary poles are directly connected by an edge matching the child's transverse span—both in net signed displacement and with zero back-and-forth absolute transverse excursion when direct transverse displacement is zero—preserve tight Euclidean cycles and remain intact.
  4. **`OrthogonalBridgePromotionPass` (`transforms.py`)**: Promotes orthogonal 1-cut `BridgeCut` child subtrees ($\mathbf{d}_{\text{in}} \cdot \mathbf{d}_{\text{exit}} = 0$ across strictly 1-axis cardinal edges) upward past collinear linear hallway rungs so orthogonal side spurs become siblings under the owning ancestor. Both direct promotion (`can_bubble_direct`) and pass-through bubbling (`can_bubble_through`) are guarded by `node_is_linear_rung` (`len(node.children) <= 1`), preventing multi-child branching hubs from detaching individual orthogonal subtrees out of the hub while keeping remaining sub-boxes attached.
- **Tree Builders**:
  - `PipelineTreeBuilder`: The canonical `TreeBuilder` implementing this transformation pipeline, promoting nested helpful 1-cut `BridgeCut` subtrees to intra-component `AxisConstraint` LCAs (`_promote_axis_constraint_bridges`) when no direct child bridge already provides elasticity along the constrained axis—and, when no existing nested `BridgeCut` qualifies, inspecting monotone-grouped descendant blocks for safe internal 1-cut bridge edges (preserving all external graph attachments, boundary ports, and outside bridge anchor dependencies) to split and promote the detached `BridgeCut` subtree to the constraint's LCA—propagating deduplicated `warp_ramp_axes`-tagged severed chords as `WarpRampChord` metadata records on each chord's lowest common ancestor (LCA) `SolveTreeNode`, attaching deduplicated cross-component severed edges as `cross_component_severed_edges` metadata tuples on `WORLD_ROOT` (`_attach_cross_component_severed_edges`), and routing `LayoutGraph.axis_constraints` via `_attach_axis_constraints` onto each intra-component constraint's deepest non-`WORLD_ROOT` LCA node (or `WORLD_ROOT.metadata["cross_component_axis_constraints"]` for cross-component rules).
  - `BlockCutTreeBuilder`: Facade executing `SolveTree.seed` through `BlockCutDecompositionPass`.
  - `SpqrTreeBuilder`: Alias for `PipelineTreeBuilder`.

#### Stage 4: Mathematical Optimization (`TreeSolver`)
Assigns local 3D coordinates to rooms within each `SolveTreeNode` through Mixed-Integer Linear Programming (MILP) using Coin-OR CBC via Pyomo:
- **`HierarchicalClusterSolver` / `solve_cluster` (`cluster.py`)**:
  - Solves individual clusters (both atomic leaf clusters and composite parent container clusters embedding child macro-boxes) through a modular 5-stage pipeline:
    1. **Stage 1: Inventory & Interface Classification (`inventory.py`)**: Ingests the cluster node, solved child solutions, and layout graph into a `ClusterInventory`. Inventories direct parent rooms, child macro-boxes, and boundary ports, recursively derives child keep-out sub-boxes (`child_sub_boxes`) tailored to the parent interface by excluding connecting boundary ports via orthogonal decomposition (`derive_child_sub_boxes` backed by `decompose_into_orthogonal_sub_boxes` in `geometry/decomposition.py`, which partitions 3D voxel sets greedily using a contiguous `z`-interval intersection sweep and a 2D monotonic-stack histogram maximal-rectangle pass with deterministic lexicographic tie-breaking); for composite children, aggregates constituent parent rooms and translated child keep-out sub-boxes and decomposes them into disjoint orthogonal boxes (excluding boundary ports), preserving internal concavities and voids rather than enclosing them in coarse bounding blocks. When `LayoutOptions.surface_separation` is enabled (the default), inventory also constructs the parallel 2D/3D ground-surface and ground-level building layers: `_collect_surface_rooms` records real `SURFACE_TERRAINS` rooms plus compacted corridor intermediates marked ground-surface, `_collect_ground_inside_rooms` records `TerrainType.INSIDE` rooms reachable horizontally (`dz == 0`) over uncut edges from ground-surface rooms (including planar non-surface corridor intermediates when both endpoints are visited), `derive_child_surface_boxes` projects interior child surface rooms and internal horizontal surface corridor cells (`surface_corridor_coordinates`, propagated recursively by `normalize_cluster_solution` excluding boundary-port XY footprints) onto `z = 0`, `derive_child_surface_3d_boxes` and `derive_child_building_boxes` retain true-Z orthogonal boxes for interior ground-surface (including `surface_corridor_coordinates`) and ground-level `INSIDE` rooms respectively (excluding boundary ports strictly by room ID so vertically stacked interior rooms retain their keep-out footprint), and traversable horizontal planar edges—both single-axis cardinal edges and coupled 45° planar diagonal edges (`NE`, `NW`, `SE`, `SW`, excluding `independent_axes=True` 3D slopes, warp-ramp edges, and non-traversable `spatial_link` edges)—are flagged `is_surface_corridor=True` whenever they are either compacted edges carrying a ground-surface intermediate or unit edges connecting two ground-surface rooms. Active-edge helpers (`is_cardinal_edge`, `is_planar_diagonal_edge`, `is_supported_corridor_edge`, and `corridor_endpoint_margins`) classify supported corridors and compute symmetric active-axis endpoint margins (`min` of the outgoing/incoming endpoint footprint extents across active planar axes) so corridor interiors exit square footprints cleanly on scaled rooms. Classifies all incident boundary connections into canonical `ActiveEdge`s (tagging external multi-axis displacement edges with `independent_axes=True` and per-axis minimum bounds `axis_min_lengths` decoupled across planar and vertical axes) via typed child handlers (`SplitPairHandler`, `GatewayCutHandler`, `InterChildBridgeHandler`) that encapsulate alignment rules and active edge generation (internal room-room exits, gateway bridges, 1-cut articulation points, and symmetric split-pair boundary port elastic corridors with transverse slack); `GatewayCutHandler` excludes all non-owned external boundary ports via `_get_child_external_ports`, while `InterChildBridgeHandler` excludes cut-contract external anchors/poles and ports owned by sibling children (preserving unowned internal sub-ports exposed on synthetic child summaries) so sibling-owned anchors on reactive-split pieces cannot hijack parent gateway or inter-child edges. Additionally, `_build_warp_ramp_edges` resolves LCA `warp_ramp_chords` onto cluster rooms or child boundary/internal ports and tests primary-axis ordering compatibility against the Stage-0 `PositionalConstraintDAG`: DAG-compatible chords (excluding cardinal chords whose endpoints are provably self-blocked by their own child's keep-out sub-boxes against the relaxed positional DAG) become warp-ramp `ActiveEdge`s carrying `warp_ramp_axes` and `allow_transverse_slack=True`, whereas primary-conflicting or self-blocked chords downgrade to `SoftAttractionEdge` entries so orthogonal trunks never turn infeasible. Finally, `_build_axis_constraints` resolves LCA `AxisConstraint` records into `ClusterAxisConstraint` entries and validates each against the cluster's Stage-0 `PositionalConstraintDAG`, keeping satisfiable rules `hard=True` while degrading contradictory ones to `hard=False` soft constraints.
    2. **Stage 2: Basic MILP Formulation (`formulation.py`)**: Builds the Pyomo `ConcreteModel` encapsulated within `ClusterFormulation`, a rich domain class with member coordinate and bounding box accessors (`get_point`, `get_room_box`, `get_child_sub_box`, `get_child_surface_box`, `get_child_surface_3d_box`, `get_child_building_box`, `get_corridor_interior_box`, `get_corridor_full_box`, `get_corridor_envelope_box`, and `get_corridor_diag_bounds`). Rooms occupy terrain-scaled integer footprints on a lattice of resolution `coord_unit`: by default, when `LayoutOptions.terrain_scales` is `None`, rooms use uniform `1:1:1` unit footprints (`UNIFORM_TERRAIN_SCALES`, `coord_unit = 1`), whereas custom terrain scaling ratios (such as `1:1:2` via `TERRAIN_SCALES_1_1_2` or `--terrain-scales 1:1:2`, and `1:2:4` via `DEFAULT_TERRAIN_SCALES`) refine the lattice to `coord_unit = 2` half-cell coordinates when even scales are present: a room $u$ with scale $s_u$ spans closed horizontal bounds $[x_u - \text{lo}_u, x_u + \text{hi}_u] \times [y_u - \text{lo}_u, y_u + \text{hi}_u]$ on its elevation plane $z_u$, enforcing minimum adjacent edge length $L_{\min}(u, v) = \text{hi}_u + \text{lo}_v + 1$ horizontally. `_get_corridor_box` computes X, Y, and Z bounds independently using `corridor_endpoint_margins` so cardinal and planar 45° diagonal segments yield tight enclosing boxes; for coupled planar diagonals, `get_corridor_diag_bounds` projects the segment onto the rotated linear functionals $u = x - y$ and $v = x + y$, collapsing $u$ to the exact constant $x_1 - y_1$ on `NE`/`SW` edges and $v$ to $x_1 + y_1$ on `NW`/`SE` edges. Declares room coordinates ($x_r, y_r, z_r$), child macro-box origins ($c_x, c_y, c_z$), primary edge length dilation variables ($L_e \ge L_{\min}$), independent secondary axial length variables (`model.L_axis`) for multi-axis `independent_axes=True` external edges so horizontal runs and vertical drops scale independently without locking slopes to 45°, non-negative constraint violation slack variables (`model.s_axis_viol`) for contradicted soft axis constraints, continuous transverse spring slack variables ($\vec{s}_{\text{transverse}}$ keyed by `(edge_id, axis)` uniformly across all orthogonal axes `"x"`, `"y"`, `"z"` for `allow_transverse_slack=True` corridors and along `warp_ramp_axes`, reflected in `_get_corridor_box` and `get_corridor_envelope_box`), soft $L_1$ attraction auxiliary variables for `soft_attraction_edges` (weighted at `10.0`), and bounding span variables. Fixes origin anchors, establishes gateway alignment equalities, active edge displacement equations ($\mathbf{p}_2 - \mathbf{p}_1 = \vec{d} \cdot \vec{L}_e + \vec{s}_{\text{transverse}}$), hard and soft single-axis constraint relations, and attaches the optimization objective minimizing primary/secondary edge dilation (`s_stretch_*` and `s_axis_stretch_*`), bounding envelope span, soft $L_1$ warp attraction, high-weight soft axis-constraint violations (`5000.0`), low-cost (`100.0`) warp-ramp slack excluded from Stage-1/2/3 shear escalation/locking, reduced non-ramp transverse slack (`0.1 * w_transverse`) on warp-ramp edges, and transverse boundary slack penalties, utilizing `inventory.child_sub_boxes` for physical 3D child macro-box sub-boxes and `inventory.child_surface_boxes`, `inventory.child_surface_3d_boxes`, and `inventory.child_building_boxes` for Layer-2 keep-out footprints without inflating `m_big`. The transverse slack penalty enforces a quadratic scaling invariant $W_{\text{transverse}} = 10 \times M^2$ where $M = \max(50, \sum_{e \in \text{active\_edges}} L_{\min}(e))$; because edge stretch costs are penalized linearly ($10 \times (L_e - L_{\min}(e))$), stretching any number of edges across the entire cluster is mathematically guaranteed to be strictly cheaper than taking 1 unit of diagonal transverse shear ($W_{\text{transverse}} \ge 25{,}000$), ensuring that transverse displacement is used strictly as a last resort only when on-axis alignment is topologically or geometrically impossible.
    3. **Stage 3: Geometric Clearance & Separation Constraints (`clearance.py`, `clearance_boxes.py`, `spatial_dag.py`, `constraints.py`)**: Enforces dual-layer clearance via member methods on `ClusterFormulation` (`formulation.apply_clearances()`) and `ClearanceConstraintBuilder`. Layer 1 enforces inviolable physical 3D non-overlap via disjunctive Big-M constraints querying `inventory.child_sub_boxes`: pairwise box-box separation (room vs. room, child sub-box vs. child sub-box, room vs. child sub-box), corridor segment non-penetration against third-party parent rooms and external boundary ports (`self.local_rooms` in `add_corridor_room_separation` and `detect_cluster_collisions` Category 4) and sibling child boxes, and 3D crossing separation for non-incident perpendicular, skew, collinear-overlapping, or diagonal corridors (including wide compacted cardinal corridors intersecting planar diagonals). Both Layer 1 and Layer 2 cover single-axis cardinal corridors and coupled 45° planar diagonal corridors (`NE`, `NW`, `SE`, `SW`, excluding `independent_axes=True` 3D slopes). For pairs involving planar diagonals, `add_disjunctive_box_separation` augments the 6 cardinal half-spaces with the exact Separating Axis Theorem (SAT) rotated linear half-spaces along $u = x - y$ (`dp`, `dm`) and/or $v = x + y$ (`sp`, `sm`)—forming 8-way disjunctions against boxes or cardinal/parallel corridors and 10-way disjunctions between perpendicular diagonals (catching half-integer crossings)—using Big-M constant $4 M$ to accommodate the doubled coordinate span of $x \pm y$; diagonal binary variables and constraints are materialized only when diagonal direction codes are present, leaving cardinal-only models unchanged. Corresponding collision detectors perform exact SAT lattice-interval tests (`_diag_segment_intersects_xy_box` and `_corridor_xy_sat_overlap`) so rooms, child sub-boxes, or corridors occupying an off-diagonal corner of a diagonal's axis-aligned bounding box are never falsely flagged or forbidden. Layer 2 enforces two families of soft clearance gated against `zero_shear_dag = ClusterPositionalDAG.from_formulation(..., ignore_transverse_slack=True)`, which retains zero-offset equalities on `allow_transverse_slack=True` edges (still skipping `warp_ramp_axes`) so vertically locked structures are skipped cleanly without populating `unsatisfiable_collisions` or inducing shear: (a) symmetric ground-surface-vs-ground-surface planar XY separation across distinct elevations (`surface_child_child`, `surface_room_child`, `surface_room`, `surface_corridor_child`, `surface_corridor_room`, `surface_corridor_crossing`, priority tiers `6..11`), restricted strictly to `PLANAR_DIRECTIONS` (`r`, `l`, `a`, `b`) plus any required diagonal SAT codes, where `surface_corridor_crossing` compares strict interior corridor boxes (`full=False`) for non-incident horizontal surface corridors so vertically linked bridge/river endpoints never trigger spurious crossings; and (b) asymmetric ground-level building-over-surface separation (`building_child_surface_child`, `building_room_surface_child`, `building_child_surface_room`, `building_room_surface_room`, `building_child_surface_corridor`, `building_room_surface_corridor`, priority tiers `12..17`, `BUILDING_OVERHANG_CATEGORIES`), firing strictly when a ground-level `INSIDE` building sits above an outdoor ground-surface room, child surface 3D box, or planar surface corridor (`z_bldg > z_surf`) and permitting `PLANAR_AND_DOWN_DIRECTIONS` (`r`, `l`, `a`, `b`, `d`) plus any required diagonal SAT codes so underground tunnels remain free to pass beneath outdoor surfaces while preventing ground-level buildings from overhanging them. Sky, upper-floor, underground, and `AIR` entities do not participate in Layer 2. For transversely sheared compacted corridors (`is_compacted=True`), `_corridor_interior_aabb` spans both endpoints' transverse bounds across physical clearance checks (including `corridor_room` AABB detection), `ClearanceConstraintBuilder.get_corridor_interior_box` delegates slack-enabled compacted edges to `get_corridor_envelope_box`, and `ExactCollisionCutGrower._grow_active_edge_child_cut` defers sheared compacted corridors and planar diagonals to exact standard cuts. `ClusterPositionalDAG.from_formulation(..., allow_z_slack=False)` seeds per-axis minimum step bounds (`get_axis_min_length`) and hard `ClusterAxisConstraint` relations alongside active edges while symmetrically omitting rigid equality constraints on `ae.warp_ramp_axes` across X, Y, and Z as well as transverse X/Y equalities on `allow_transverse_slack=True` edges (retaining Z equalities in Stages 0–2 until `allow_z_slack=True` in Stage 3 and resetting pruned cuts via `ClearanceConstraintBuilder.reset_cuts_and_rebuild_dag`) so direction pruning matches the MILP slack axes; `ClusterPositionalDAG.check_candidate_diagonal_direction` and `filter_extra_diagonal_directions` further prune provably contradicted `dp`/`dm`/`sp`/`sm` half-spaces using pairwise X/Y difference upper bounds before checking for empty direction sets (`UNSATISFIABLE_COLLISION` or surface skip). During Stage 0 while transverse slack is locked, `ClearanceConstraintBuilder.activate_zero_shear_spatial_dag` uses `zero_shear_dag` for tighter cardinal and diagonal cut pruning, and passes `zero_shear_locked=True` to `ExactCollisionCutGrower` so non-warp-ramp horizontal cardinal edges use full orthogonal travel-axis dilation and narrow-gap filling; injected cuts are reset via `reset_cuts_and_rebuild_dag(allow_z_slack=False)` if escalation unlocks vertical or horizontal slack. During delayed cut injection, `ExactCollisionCutGrower` accelerates planar Z-locked physical child-child, Layer-2 2D surface child-child, and Z-locked asymmetric ground-level building-over-surface child-child Minkowski obstacle box synthesis via X-run-length interval merging (`_minkowski_diff_2d_intervals` with `max_run_pairs` bounds and `max_rect_2d_from_intervals` without pixel expansion), caching per-pair Minkowski interval maps for the lifetime of the cluster solve while reserving the pairwise cell-product guard (`|O_1| \cdot |O_2| > 25{,}000`) for unlocked-Z 3D Minkowski cuts, and exposes exact grown surface and building-overhang cuts (`mink_surface_child_child`, `grown_surface_room_child`, `grown_surface_corridor_child`, `mink_building_child_surface_child`) gated by `zero_shear_dag`. Surface and building-overhang cut injections record transactional `_SurfaceCutBatch` checkpoints capturing injected components, surface norm keys, macro-pair skip keys, an `unsatisfiable_collisions` watermark, and any secondary physical cuts injected while the batch remains unconfirmed, so rolling back a conflicting batch cleanly restores the prior feasible state and suppresses macro-pair retries across both grown and sub-box paths.
    4. **Stage 4: Solve & Geometry Extraction (`solver.py`, `cluster.py`)**: Configures solver parameters and adaptive cluster timeouts (`compute_adaptive_cluster_timeout` scaling with `len(node.rooms) + max(len(node.children), n_sub_boxes // 4)`), invokes the MILP solver (Coin-OR CBC, omitting explicit `threads=1` from solver options so CBC runs in its synchronous default single-threaded mode without pthread stalls while keeping crash-fallback thread capping), validates termination status (raising `LayoutInfeasibleError` when infeasible and `LayoutSolverError` on other failures or non-integer premature exits), and extracts solved unnormalized coordinates and child offsets into a `SolvedClusterExtraction`. During iterative cutting-plane optimization (`solve_cluster_with_cutting_planes`), Stage 0 locks transverse slack and activates `zero_shear_dag` on `clearance_builder` (`activate_zero_shear_spatial_dag`), resetting injected cuts and rebuilding `spatial_dag` (`reset_cuts_and_rebuild_dag(allow_z_slack=False)`) if slack unlocks into Stage 1 or Stage 2. Layer-2 ground-surface cuts run in the dedicated `SURFACE_CLEARANCE` phase after physical and mandatory compacted-crossing clearance (with incumbent ranking `clean > surface > physical`): whenever a surface cut batch triggers infeasibility, physical deadlock, or solver failure, `_rollback_surface_on_conflict` rolls back the batch (narrowing batch size to 1 on multi-pair batches, or marking the macro pair skipped and restoring full batching on single-pair batches) without escalating transverse shear or failing, confirming pending batches once physical clearance succeeds (exponentially ramping any narrowed batch limit back up to `max_cuts_per_pass`) and falling back to the best verified incumbent once rollbacks reach the per-cluster cap or surface attempts exhaust. Whenever `ClearanceConstraintBuilder.inject_clearance_cuts` records any non-`corridor_crossing` `UNSATISFIABLE_COLLISION` outside surface rollback, the loop first probes `ClusterPositionalDAG.from_formulation(formulation, allow_z_slack=False)` (including diagonal SAT codes) at Stage 0 to escalate if unlocking vertical/horizontal slack resolves a violation, next probes `allow_z_slack=True` when locked Z transverse slack exists (escalating straight to Stage 3 via `reset_for_z_slack_unlock`), and otherwise immediately terminates (falling back to any unit-crossing-pre-cut verified incumbent if available, or immediately raising `UnresolvableCollisionError`) without spending further solver iterations even when other pairs inject `new_cuts > 0`. Transverse slack follows a 4-stage vertical-first escalation (`0 -> 1 -> 2 -> 3`): all transverse slack is initially locked to zero (stage 0) to avoid objective ill-conditioning during branch-and-bound, unlocking vertical-only (`dx == dy == 0, dz != 0`) transverse slack first when purely vertical elastic edges exist (stage 1) while attaching a bounded total shear cap (`enforce_max_transverse_slack(4 * coord_unit)` as `transverse_slack_ub`) on `> 20`-entity clusters to avoid large-shear branch-and-bound thrashing (relaxing via `clear_transverse_slack_upper_bound` to unbounded stage 1 when an intermediate `LayoutSolverError` occurs with `stage1_shear_cap_active` and `pass_timeout >= 30`—keeping Stage 1 vertical-only without unlocking horizontal shear—as well as before ever adding `horizontal_transverse_slack_lb` or escalating to stage 2), next unlocking planar/sloped X/Y horizontal transverse slack via `unlock_horizontal_transverse_slack` (stage 2), and finally unlocking Z transverse slack via `unlock_z_transverse_slack` + `reset_for_z_slack_unlock` (stage 3); `allow_iter0_planar_escalation=False` permits Stage 1 vertical slack at iteration 0 while blocking Stage 2/3 escalation until a subsequent iteration or fallback call. When `defer_sheared_polish_children` is provided and Stage 2+ accumulates two or more timeouts with no physically clean incumbent (`best_physical_extraction is None`), the speculative Stage-2 churn circuit breaker aborts with `UnresolvableCollisionError(..., speculative_stage2_abort=True)` carrying `saved_unsat_collisions` (or the active physical violations) so reactive splitting can intervene immediately instead of stalling on large sheared clusters. Whenever a `> 20`-entity cluster escalates out of stage 0 (into stages 1, 2, or 3), `ClusterFormulation.activate_conditioned_shear_objective` temporarily replaces the search objective with a conditioned shear penalty (`search_weight = 2000.0` on `_conditioned_shear_obj`) while retaining canonical `w_transverse` on deactivated `model.obj` for incumbent ranking via `_extract_objective_value` (restored via `restore_base_objective` on exit); when a stage proves infeasible (`LayoutInfeasibleError`), lower-bound cuts (`transverse_slack_lb` from stage 0, `horizontal_transverse_slack_lb` from stage 1, or `z_transverse_slack_lb` from stage 2) prune the infeasible subspace, and all temporary lower/upper shear bounds are cleared on exit. When `defer_sheared_polish_children` is provided and a Stage-2+ candidate exhibits nonzero planar transverse shear touching any listed child (`ClusterFormulation.has_nonzero_planar_shear_for_children`), `solve_cluster_with_cutting_planes` sets `deferred_sheared_polish=True` (propagated by `solve_cluster` as `_deferred_sheared_polish` metadata) and returns immediately without entering surface clearance, optional crossing cuts, or fixed-shear polishing. When transverse slack was unlocked mid-solve (`has_slack and slack_stage > 0`), `CONVERGENCE` passes are capped to `min(remaining_budget, max(30s, 2 * base_timeout))` on `> 50`-entity clusters with nonzero transverse shear and `min(remaining_budget, max(30s, base_timeout))` otherwise; moreover, when a sheared cluster (`has_slack and slack_stage > 0` with nonzero transverse shear) enters pre-unit-crossing or final `CONVERGENCE` (bypassing the iteration-0 fast exit when nonzero shear is present), `ClusterFormulation.fixed_transverse_slack_stretch_polish` temporarily locks each unfixed elastic edge's `(s_transverse_p, s_transverse_m)` to its canonical integer shear `(max(0, delta), max(0, -delta))`, deactivates active slack lower and upper bounds (`transverse_slack_lb`, `horizontal_transverse_slack_lb`, `z_transverse_slack_lb`, `transverse_slack_ub`), and optimizes pure `stretch_expr` (restoring whichever search objective—`_conditioned_shear_obj` or `model.obj`—was previously active, along with slack bounds and unfixed states afterward while preserving canonical variable values for objective tracking) so `w_transverse` does not swamp `ratio_gap`. On large (`> 20`-entity) sheared clusters, convergence delegates inside the fixed-shear context to iterative fixed-shear polishing (`_run_iterative_fixed_shear_polish`): Phase 1 performs fast compact-region clearance passes injecting physical and mandatory-crossing cuts until a clean candidate is found (up to 15 single-threaded passes starting at a `15s` timeout with `ratioGap >= 0.20` on `<= 50`-entity clusters, and up to 20 multi-threaded passes starting at an `8s` timeout—escalating from `16s` on `LayoutSolverError`—with adaptive `ratioGap` relaxation `0.20 -> 0.40` after a `TIMEOUT` candidate on `> 50`-entity clusters), and Phase 2 performs up to 5 tight passes at target `ratio_gap` (capped at `max(30s, base_timeout)` per pass on `> 50`-entity clusters within the `min(remaining_budget, max(30s, 2 * base_timeout))` budget), snapshotting and restoring piecewise stretch variables (`s_stretch_1`..`3` and `s_axis_stretch_1`..`3`) whenever Phase 2 fails, collides, or does not improve stretch, or raising `LayoutSolverError` if no clean polish candidate is found within budget so `solve_cluster_with_cutting_planes` preserves its verified incumbent. When resolving corridor crossings, mandatory crossings (compacted multi-room hallways and degree-1 pendant gateway bridges) are co-injected at lower tier priority during physical clearance and separated ahead of aesthetic unit-edge crossings. Before injecting optional unit-edge crossing cuts, if the physically clean layout came from a relaxed intermediate `ratioGap`, `TIMEOUT`, or `max_solutions` limit, a pre-unit-crossing `CONVERGENCE` optimization runs at `ratio_gap` to tighten coordinates (re-entering clearance if new physical or mandatory crossings emerge) and secure a converged incumbent; optional unit-edge crossing cuts are then gated on `remaining_budget >= min(15s, 75% of cluster budget)`, a round cap (`5` rounds), and an elapsed repair time cap (`15s`, also returning the verified incumbent on post-cap physical collisions), with intermediate passes capped at `20s` when `intermediate_pass_timeout` is unset, so low-budget or stubborn clusters never stall on aesthetic cuts and preserve zero-shear alignment if unit-edge crossing cuts prove non-planar. Small clusters ($\le 20$ entities) request single-threaded execution across Pass 0, intermediate, `CONVERGENCE`, and polish passes; medium clusters ($21\text{--}50$ entities) run single-threaded on intermediate passes while keeping multi-threaded execution on Pass 0, `CONVERGENCE`, and $> 50$-entity clusters. When `intermediate_ratio_gap` is unset, clusters with transverse slack in Stage 2+ (`has_slack and slack_stage >= 2`) relax the intermediate `ratioGap` to at least `0.50`, and clusters with `n_entities > 20` or active transverse slack (`has_slack and slack_stage > 0`) adaptively relax the intermediate `ratioGap` ($0.20 \to 0.50$ after 1 intermediate timeout or at 25% elapsed cluster budget, and $\to 0.80$ after $\ge 2$ intermediate timeouts or at 55% elapsed cluster budget), stickily escalate `intermediate_timeout` monotonically (`max(intermediate_timeout, min(30s, max(intermediate_timeout * 1.5, 15s)))`) after intermediate retries when `intermediate_pass_timeout` is unset and outside `SURFACE_CLEARANCE`, drop escalated CBC retries with `next_timeout >= 30` to `threads = 1` to avoid repeating multi-threaded `intermediateNonInteger` stalls, track scalar objective values (`_extract_objective_value`) so strictly worse timed-out passes never displace better clean or physical incumbents, and fall back to verified incumbents on tail-budget solver timeouts.
    5. **Stage 5: Coordinate Normalization (`normalization.py`)**: Translates local coordinates and child offsets by minimum bounding box offsets so coordinates align at origin $(0, 0, 0)$, constructing the immutable `NodeSolution` recording normalized local coordinates, child offsets, solver status, descendant room coordinates, and child keep-out sub-boxes in metadata for recursive parent propagation. `_iter_aligned_corridor_cells` rasterizes aligned cardinal and coupled planar 45° diagonal corridor interiors using Chebyshev step counts (`max(|dx|, |dy|, |dz|)`) and active-axis minimum endpoint margins (skipping `independent_axes=True` 3D slopes), recording synthetic internal corridor keep-out cells in `all_room_coordinates` (and `surface_corridor_coordinates` for planar surface corridors) while collecting axis-aligned interiors of delegated boundary gateway edges (excluding `sp_` and `wr_` edges) in `boundary_corridor_cells` (persisted in metadata only when non-empty). Both newly generated and child-inherited synthetic `"corridor_*"` / `"surface_corridor_*"` keys coinciding with `boundary_corridor_cells` are pruned without ever removing integer room keys, so soft internal unit-corridor crossings cannot deadlock parent gateway clearance.
  - Generates a `NodeSolution` containing normalized local coordinates and child offsets in metadata, decoupled from MILP obstacle mechanics.
- **`HierarchicalTreeSolver` (`tree.py`)**:
  - Coordinates bottom-up leaf-to-root post-order traversal across the entire `SolveTree`, solving children before parent containers and aggregating individual `NodeSolution` records into a unified `TreeSolution` while partitioning or promoting `axis_constraints` whenever dynamic splits or articulation unpacking alter child boundaries. After solving an `ArticulationPointCut` cluster whose anchor outward rays remain blocked by internal rooms, non-incident internal edges, or non-detached child sub-boxes (and whose sub-children are not eligible for detachment), `_try_resolve_articulation_ray_blockage` delegates to the shared `_solve_with_open_ray_constraints` helper, which prunes unconditionally separated entities and contradicted directions against `ClusterPositionalDAG.from_formulation(..., allow_z_slack=True)` (respecting exact vs. transverse-slack corridor axes and returning `None` early on deadlocked rays) before re-solving the cluster with semi-infinite open-ray disjunctive separation constraints (`add_disjunctive_box_separation`) so internal geometry shifts laterally off the open ray without forcing parent shear (falling back safely on `LayoutSolverError`). Symmetrically, for `BridgeCut` clusters (anchorless `anchor_vnum is None`, anchored clusters whose sub-boxes trap an anchor ray via `derive_child_sub_boxes` without triggering child splitting, or clusters carrying `severed_bridge_edges`), `_try_resolve_severed_bridge_ray_blockage` checks every owned port or anchor with uncut outward neighbors outside the node's subtree and re-solves blocked neighbor-extent swaths (`eff_ext`) via `_solve_with_open_ray_constraints`. For horizontal cardinal surface `BridgeCut` gateways whose higher- or lower-Z interior ground-surface rooms or elevated ground-level `INSIDE` buildings block the gateway port's outward 2D XY ray, `_try_resolve_surface_bridge_ray_blockage` delegates to `_solve_with_surface_open_ray_constraints` (filtering planar ray directions for surfaces and planar-plus-downward directions for ground-level buildings against `zero_shear_dag`, keeping 3D physical ray separation active, and discarding any sheared candidate) so parent surface corridors can connect without intersecting overhanging interior geometry. Before solving a composite parent cluster, inspects solved child geometry for outward ray blockages at gateway anchors: splits ray-blocked `BridgeCut` children across internal orthogonal planar bridges and detaches nested ray-blocking `BridgeCut` sub-children from `ArticulationPointCut` children (guarding against detaching sub-children whose cut direction is parallel to a blocked ray continuing past its immediate neighbor, `_ray_continues_beyond_neighbor`, where open-ray re-solving handles clearance instead) so the parent solver can stretch connecting corridors to clear anchor rays, then resynthesizes split pieces back into the original child's `NodeSolution`. When a parent solve raises `LayoutInfeasibleError` or `UnresolvableCollisionError` (either directly or after reactive-split candidates fail with no valid incumbent), `_has_blocked_articulation_outward_ray` identifies enclosing `ArticulationPointCut` children whose solved rings or grandchild sub-boxes obstruct an anchor outward neighbor's footprint swath, reactively unpacks them one at a time into the parent solve so the enclosing cycle can expand around scaled parent rooms, and resynthesizes their `NodeSolution` and sub-boxes via `_resynthesize_unpacked_articulation_child` while keeping parent `local_coordinates` strictly disjoint. When a parent solve raises `LayoutInfeasibleError` or `UnresolvableCollisionError` without a valid diagnostic split, `_try_resolve_split_pair_ray_blockage` reactively checks `SplitPairCut` children for blocked outward cardinal rays on owned rooms and boundary ports, re-solving blocked children via `_solve_with_open_ray_constraints` and committing updated child solutions into `TreeSolution`. When a composite parent owns splittable 2-cut children—including `SplitPairCut` children and Stage-3 split pieces carrying `owning_poles` (`is_split_pair_origin`)—applies bounded reactive directional cut-set splitting (`reactive_split.py`) strictly on Class-2 geometric triggers—either catching `UnresolvableCollisionError` deadlocks (`diagnose_unresolvable_collision`), catching `LayoutInfeasibleError` (`solve_3d_deformation_diagnostic` ahead of incumbent fallback or articulation unpacking), or detecting post-solve planar transverse shear (`detect_planar_transverse_shear`, skipping permitted `warp_ramp_axes` offsets and diagnosed via `diagnose_transverse_shear` and the capability-gated 3D interface-deformation LP `solve_3d_deformation_diagnostic` which permits low-weight warp-ramp slack and Z slack on `sp_span` edges, enforces independent multi-axis lengths + hard `axis_constraints`, and resolves kept sub-child attachment ports inside `_find_directional_cut`). On speculative rounds of complex clusters (`len(rooms) + max(len(children), n_sub_boxes // 4) > 20`) where further splitting remains possible, `_solve_node` sets `allow_iter0_planar_escalation=False` (falling back to `True` if no diagnostic split succeeds or on `LayoutSolverError` without a valid incumbent) and passes `defer_sheared_polish_children` covering splittable children and their split siblings sharing `reactive_split_origin` (retrying the same round with `defer_sheared_polish_children=None` if `UnresolvableCollisionError.speculative_stage2_abort` fires without a working Trigger A1 split); if the winning solution retains `_deferred_sheared_polish` after the split loop exits, one final un-deferred `solve_cluster` polish pass runs and strips the marker from metadata. `split_child_along_direction` returns `(piece_nodes, unpacked_nodes)` where `_partition_side_connected_components` splits each cut side into connected piece nodes (preserving connectivity across un-severed edges, child boundary ports, and shared un-severed parent attach ports, naming multiple components `*_S`, `*_S_c1`, ..., `*_T`, `*_T_c1`, ...) while selectively unpacking nested 2-cut shells (re-packing uncut unpacked 2-cut children whose subtree, boundary ports, and uncut external neighbors remain strictly on one side without touching severed edges so their cached `NodeSolution`s are reused intact) and tracking `sibling_rooms` across all resulting pieces; pieces are solved bottom-up, best valid incumbents are tracked, `_try_resolve_articulation_ray_blockage` runs at convergence, and `_resynthesize_split_child_solution` recursively resynthesizes the original child and unpacked descendant solutions while omitting synthetic `"corridor_*"` cells overlapping parent `boundary_corridor_cells` (never dropping real integer room keys), without child dissolution or extra Pass-0 overhead on normal clusters.
- **Cluster Solve Debug Visualizer & SolveTree Explorer (`debug.py`)**:
  - `render_cluster_solve_svg(extraction, inventory, output_path, title=None, graph=None)` produces standalone isometric SVG diagrams capturing the mathematical and geometric state of individual cluster MILP solves.
  - Visualizes:
    - **Parent Rooms**: Rendered at their solved 3D coordinates $(x, y, z)$, annotated with VNUMs, coordinates, and optional names from graph metadata, highlighting boundary ports.
    - **Active Edges**: Styled by interface classification (corridor edges, split-pair corridors, gateway/bridge edges, direct room-room edges) with directional arrows, length constraint badges, and dashed strokes for transverse spring slack.
    - **Child Macro-Boxes & Keep-Out Sub-Boxes**: Renders bounding boxes and decomposed sub-boxes positioned at solved child offsets, displaying internal child rooms, boundary ports, and dimension envelopes.
    - **Interactive Hyperlinks & Navigation**: Child macro-boxes and header pills enclose `<a xlink:href="cluster_<child_id>.svg">` hyperlinks with tooltips, allowing instant drill-down from parent clusters to child solves in the browser; header cards contain direct navigation links back to `index.html` and parent cluster diagrams.
  - `render_debug_solve_tree_index(tree, output_dir, area_name=None)` generates an interactive, two-pane HTML dashboard (`index.html`) in the debug directory:
    - **Metrics Bar**: Displays root cluster ID, total cluster nodes, tree depth, total rooms, and solve status (`OPTIMAL`).
    - **Left Navigation Pane**: Renders a collapsible SolveTree hierarchy with color-coded node type badges (`RIGID_CLUSTER`, `SERIES_LOOP`, `SPLIT_PAIR_CONTAINER`, `BLOCK`), topological cut contracts, room/child count pills, live search filtering by ID or room VNUM, and direct external SVG links.
    - **Right Preview Pane**: Embeds an active SVG diagram preview inside a responsive `<iframe>`, dynamically updated when selecting tree nodes or drilling into child macro-boxes, with header actions to open standalone SVGs.
  - Integrated into `HierarchicalTreeSolver.solve_tree` and `solve_cluster` via `LayoutOptions.debug_solve_dir` or CLI flags `--debug-solve` / `--debug-solve-dir`.

#### Stage 5: Coordinate Assembly & Restoration (`LayoutAssembler`)
Reconstructs global coordinates from tree solutions via `HierarchicalLayoutAssembler`:
- **Top-Down Coordinate Accumulation**: Traverses `SolveTree` from the root downward, propagating cumulative coordinate offsets:
  $$\mathbf{x}_{\text{global}}(u) = \mathbf{x}_{\text{parent\_origin}} + \mathbf{T}_{\text{child}} + \mathbf{x}_{\text{local}}(u)$$
- **Articulation & Gateway Coherence**: Preserves consistent positioning across cut-vertices and split-pair gateway rooms shared across parent and child nodes.
- **Corridor Decompression**: Expands compressed `CorridorSegment` chains, linearly interpolating intermediate room coordinates between solved corridor endpoints.
- **Anchored & Shelf Packing for Disconnected Components**: Places the primary component under `WORLD_ROOT` at $(0, 0, 0)$ and iteratively anchors linked or axis-constrained components carrying `cross_component_severed_edges` or `cross_component_axis_constraints` metadata relative to already-placed endpoints via a deterministic 3D collision-free offset search (`pack_world_root_components`) over room and internal non-cut corridor cell footprints (scoring cross-component axis-bound satisfaction alongside minimal $|\Delta z|$, zero half-space violations $(\mathbf{p}_v - \mathbf{p}_u) \cdot \mathbf{d} > 0$, and minimal $L_1$ displacement; when `surface_separation` is enabled, preferring the first 3D-free candidate whose projected 2D ground-surface XY cells do not overlap previously placed surface cells and falling back to the first 3D-free offset if none is surface-disjoint), falling back to sequential 1D X-axis bounding-box shelf packing with configurable padding $\Delta_{\text{pad}} \ge 2$ when unlinked or blocked while keeping cross-component overlap at zero.
- **Virtual Anchor Stripping & Global Normalization**: Strips synthesized `virtual_rooms` from assembled coordinates and scale maps after shelf packing and corridor decompression, then offsets remaining real rooms so $\min(x) = 0$, $\min(y) = 0$, and $\min(z) = 0$.
- **Result Contract**: Returns a `SolvedLayout` containing `coordinates` (`Mapping[int, Coord3D]`), `room_scales` (`Mapping[int, int]`), `coord_unit`, and `LayoutDiagnostics` (`SolverStatus`, execution duration).

#### Convenience Factory Method
`HierarchicalLayoutSolver.production(...)` (also exported as `production` from `romutil.layout`) instantiates the complete 5-stage production pipeline configured with `ChainedSimplifier([HallwayCompactor(), WarpSeverer()])`, `PipelineTreeBuilder()`, `HierarchicalTreeSolver()`, and `HierarchicalLayoutAssembler()`.

---

### 4.3. Subsystem 3: Decoupled Rendering Subsystem — [`romutil/renderers/`](../romutil/renderers/)

The rendering subsystem is fully decoupled from room models and solvers. It implements the [`BaseRenderer`](../romutil/renderers/base.py) protocol:

```python
class BaseRenderer(Protocol):
    def render(
        self,
        graph: WorldGraph,
        layout: SolvedLayout,
        output_path: Path | str,
        options: RenderOptions | None = None,
    ) -> Path: ...
```

Renderers consume immutable `(WorldGraph, SolvedLayout)` pairs without inspecting solver-only constraints or synthetic layout edges, ensuring externally specified layout-only links influence solved room geometry without introducing spurious rendered exits:
- **[`SVGRenderer`](../romutil/renderers/svg.py)**:
  - Generates 2:1 dimetric oblique isometric vector graphics (`.svg`).
  - Projects 3D integer coordinates $(x, y, z)$ to 2D screen coordinates $(u, v)$:
    $$u = (x - y) \cdot S_x + u_0$$
    $$v = (x + y) \cdot S_y - z \cdot S_z + v_0$$
  - Applies a strict Painter's Algorithm depth sort ordering rooms by composite depth $D = x + y + 10 \cdot z$ to ensure foreground rooms correctly occlude background geometry.
  - Supports elevation plane splitting (`split_levels=True` in `RenderOptions`) to produce per-level vector maps (`<outbase>_z{z}.svg`).
  - Colors rooms dynamically by sector type, area membership, or elevation gradient via `get_color(z)`.
- **[`HTMLRenderer`](../romutil/renderers/html.py)**:
  - Generates standalone, single-file interactive web map viewers (`.html`) requiring no external runtime dependencies or CDNs.
  - Serializes graph topology and solved coordinates into compact embedded JSON within [`templates/viewer.html`](../romutil/templates/viewer.html).
  - Features interactive Pan/Zoom (coalesced via `requestAnimationFrame` with zoom-based LOD, cached viewport metrics, and an offscreen minimap room-layer buffer), delegated SVG interaction handlers, indexed exit highlighting, room search, elevation level and zone filtering, multi-mode room coloring (elevation floor, zone provenance, normalized canonical terrain type, and area level tier with interactive filtering legends), incoming/outgoing exit inspection, mob details, and visual edge highlighting.
- **[`WebGLRenderer`](../romutil/renderers/webgl.py)**:
  - Generates standalone, single-file interactive WebGL2 3D map viewers (`_3d.html` when bundled with other formats, or `.html` when invoked alone with an `.html` output path) requiring no external runtime dependencies or CDNs.
  - Serializes graph topology and solved 3D coordinates into compact embedded JSON within [`templates/viewer_3d.html`](../romutil/templates/viewer_3d.html).
  - Renders rooms as instanced lit 3D boxes (opaque active pass and optional transparent dimmed ghost pass) and exits as 3D line segments with GPU-interpolated vertical gradients and instanced directional arrow cones for one-way exits, paired with a synced 2D canvas overlay for collision-avoided zone/room LOD labels, mob count indicators, and a live 3D orientation compass.
  - Supports orbit/pan/zoom camera controls, perspective/orthographic projection toggling, camera presets (`3D Iso`, `Top`, `Side`), vertical Z-scale exaggeration, floor slicing (`Hide Dimmed`), CPU ray-AABB/ray-segment picking, shortest-path speedwalk, search, and inspector sidebar parity with `HTMLRenderer`.
- **[`JSONRenderer`](../romutil/renderers/json.py)**:
  - Exports structured map datasets (`.json`) containing metadata, bounding boxes, room coordinates, normalized terrain types alongside raw sector IDs, exits, and zone boundaries for external tooling and web frontends.
- **Format Registry & Dispatcher**:
  - `RENDERERS`: Registry dictionary mapping format strings (`"svg"`, `"json"`, `"html"`, `"webgl"`) to renderer classes.
  - `get_renderer(format_name)`: Factory returning the corresponding renderer instance.
  - `render_map(graph, layout, output_path, options)`: Polymorphic dispatcher supporting both decoupled `(WorldGraph, SolvedLayout)` signatures and legacy room database adapters.

---

### 4.4. Execution Contract & CLI — [`romutil/cli.py`](../romutil/cli.py)

The console entry point `romutil` (invoked via `uv run romutil`) wires the 3 subsystems into an automated end-to-end pipeline:

1. **Ingestion**: Parses input area files or CircleMUD directories into an immutable `WorldGraph`, optionally loading one or more external room relationship JSON files via `--relationships`.
2. **Solving**:
   - Executes the 5-stage production pipeline:
     ```python
     solver = HierarchicalLayoutSolver(
         simplifier=ChainedSimplifier([HallwayCompactor(), WarpSeverer()]),
         tree_builder=PipelineTreeBuilder(),
         tree_solver=HierarchicalTreeSolver(),
         assembler=HierarchicalLayoutAssembler(),
     )
     layout = solver.solve(
         graph,
         LayoutOptions(timeout_seconds=solver_timeout or 60, relationships=resolved_relationships),
     )
     ```
3. **Rendering**:
   - Dispatches the `(graph, layout)` pair to each requested format (`--format svg,html,webgl,json`) via `BaseRenderer`.
   - Supports elevation plane splitting (`--split-levels`).
   - Copies primary `<outbase>.svg` to `<outbase>0.svg` when elevation splitting is disabled for compatibility with downstream visual tools.

#### CLI Usage Examples
```bash
# Generate isometric SVG map using production hierarchical solver
uv run romutil <area.are> [-outbase <name>]

# Generate SVG, HTML viewer, WebGL2 3D viewer, and JSON simultaneously
uv run romutil <area.are> --format svg,html,webgl,json

# Supplement area topology with external room relationship file(s)
uv run romutil <area.are> --relationships examples/relationships/midgaard.json

# Export split-elevation SVGs
uv run romutil <area.are> --split-levels

# Configure solver timeout limit in seconds
uv run romutil <area.are> --solver-timeout 120

# Export per-cluster MILP solve debug SVG visualizations
uv run romutil <area.are> --debug-solve [--debug-solve-dir _site/debug_solves]

# Ingest CircleMUD / tbaMUD split world directory
uv run romutil --circle-dir <world_dir> [-outbase <name>]
```

---

### 4.5. Dynamic Map Generation & Web Deployment

Map assets and showcase source corpora are resolved dynamically rather than checked into version control:
- **Build Automation (`scripts/build_pages.py`)**: Resolves curated showcase areas and composite clusters from commit-pinned upstream repositories (reusing the repository registry and shallow-checkout logic from [`scripts/validate_corpus.py`](../scripts/validate_corpus.py) inside local gitignored `.corpus_cache/`, fetched via `--fetch-only` or automatically during builds unless `--no-fetch` is passed, with environment-variable and local-directory overrides) to compile standalone interactive HTML viewers and isometric SVG maps into an ephemeral `_site/` distribution directory.
- **CI & GitHub Pages Workflows (`.github/workflows/ci.yml`, `.github/workflows/pages.yml`)**: Cache `.corpus_cache/` and fetch pinned showcase repositories prior to running full-region verification tests and deploying the compiled site artifact to GitHub Pages via Actions.

---

### 4.6. External Corpus Validation Harness — [`scripts/validate_corpus.py`](../scripts/validate_corpus.py)

Verifies parser robustness across upstream MUD repositories without checking third-party assets into git history:
- Fetches upstream public repositories on demand using shallow clones (`git clone --depth 1`) target-pinned to immutable commit SHAs into local `.corpus_cache/`.
- Mirrors the verified repository catalog in [`docs/MUD_REPOSITORIES.md`](MUD_REPOSITORIES.md) across 15 canonical codebases (ROM, Merc, Envy, DikuMUD, CircleMUD, SMAUG, ANATOLIA, ACK!MUD).
- Executes [`Parser().parse()`](../romutil/parser.py) across all discovered files, logging room and exit counts and emitting structured verification telemetry (`corpus_summary.json`).

---

## 5. Testing & Verification Workflow

The development workflow is standardized using **`uv`**, **`pytest`**, and **`pre-commit`**:

### Running Tests
```bash
uv run pytest
```
Code coverage thresholds are enforced automatically across the package on every test run.

### Running Static Type Analysis
```bash
uv run mypy romutil tests
```
Ensures strict type compliance across all domain models, pipeline interfaces, solvers, and renderers.

### Pre-commit Hooks
Automated pre-commit hooks verify code quality before commits:
```bash
uv run pre-commit run --all-files
```
- Normalizes end-of-file formatting and removes trailing whitespace.
- Validates YAML syntax and blocks accidental large file additions.

### Continuous Integration (CI)
The automated GitHub Actions workflow ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)) executes on all pushes and pull requests targeting `main`. It verifies:
- Installation and provisioning across target Python versions (3.12, 3.13, 3.14).
- Pinned dependency resolution via `uv`.
- Full static type checking with `mypy`.
- Pre-commit formatting and lint hygiene.
- Full test suite execution with strict coverage validation.

---

## 6. Container Runtime Architecture

ROMUtil provides reproducible, containerized execution using Docker and VS Code Dev Containers.

### 6.1. Multi-Stage Container Architecture — [`Dockerfile`](../Dockerfile)

The container runtime uses a multi-stage Docker build rooted on `python:3.14-slim`:

1. **Build Stage (`builder`)**:
   - Copies the official `uv` binary from `ghcr.io/astral-sh/uv:latest`.
   - Executes `uv sync --frozen --no-dev --no-editable` with bytecode pre-compilation (`UV_COMPILE_BYTECODE=1`) and copy linking (`UV_LINK_MODE=copy`) into `/app/.venv`.
2. **Runtime Stage (`runtime`)**:
   - Minimal `python:3.14-slim` base image.
   - Installs the Coin-OR CBC solver binary (`coinor-cbc`) via `apt-get` without extraneous recommendations.
   - Bundles the `uv` binary for dynamic command execution.
   - Copies the pre-compiled virtual environment from the builder stage, adding `/app/.venv/bin` to `PATH`.
   - Declares `/data` as an explicit `VOLUME` and `WORKDIR`.
   - Defines `ENTRYPOINT ["romutil"]` with default `CMD ["--help"]`.

#### Container Execution Model
```bash
docker run -v $(pwd)/area:/data romutil /data/midgaard.are -outbase /data/midgaard
```

### 6.2. IDE Containerized Development — [`.devcontainer/devcontainer.json`](../.devcontainer/devcontainer.json)

For VS Code and Dev Container-compliant environments, [`.devcontainer/devcontainer.json`](../.devcontainer/devcontainer.json) provisions a standardized developer workspace:
- Builds directly from [`Dockerfile`](../Dockerfile).
- Integrates the official Git devcontainer feature.
- Configures virtual environment interpreter resolution (`/app/.venv/bin/python`) and automated `pytest` test discovery.
- Executes `uv sync` during initialization to install dependencies, linters, and hooks.
