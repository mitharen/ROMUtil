"""Unified Stage 3 hierarchical tree transformation pipeline builder."""

from __future__ import annotations

import collections
from typing import Any, Sequence

from romutil.layout.hierarchy.block_cut import BlockCutDecompositionPass
from romutil.layout.hierarchy.spqr import SpqrDecompositionPass
from romutil.layout.hierarchy.transforms import (
    OrthogonalBridgePromotionPass,
    TransverseSNodeSplitPass,
    TreeTransformationPass,
    TreeTransformationPipeline,
)
from romutil.layout.ir import (
    CorridorSegment,
    LayoutEdge,
    LayoutGraph,
    SimplifiedGraph,
    SolveTree,
    SolveTreeNode,
    TreeNodeType,
    WarpRampChord,
)
from romutil.layout.protocols import TreeBuilder
from romutil.types import LayoutOptions


def _collect_subtree_room_map(
    node: SolveTreeNode,
    out: dict[int, frozenset[int]],
) -> frozenset[int]:
    """Populate mapping from id(node) to total descendant room set."""
    rooms = set(node.rooms)
    for child in node.children:
        rooms.update(_collect_subtree_room_map(child, out))
    frozen = frozenset(rooms)
    out[id(node)] = frozen
    return frozen


def _find_lca_node_obj_id(
    root: SolveTreeNode,
    u: int,
    v: int,
    subtree_map: dict[int, frozenset[int]],
) -> int | None:
    """Return id(node) for the deepest non-WORLD_ROOT ancestor owning both u and v."""
    if u not in subtree_map[id(root)] or v not in subtree_map[id(root)]:
        return None
    cur = root
    while True:
        nxt = next(
            (
                child
                for child in cur.children
                if u in subtree_map[id(child)] and v in subtree_map[id(child)]
            ),
            None,
        )
        if nxt is None:
            break
        cur = nxt
    if cur.node_type == TreeNodeType.WORLD_ROOT:
        return None
    return id(cur)


def _extract_warp_ramp_axes(edge: LayoutEdge) -> tuple[int, ...]:
    """Extract sorted unique warp-ramp coordinate axes (0, 1, 2) from edge metadata."""
    raw_axes = edge.metadata.get("warp_ramp_axes") if edge.metadata else None
    if not isinstance(raw_axes, (tuple, list, set, frozenset)):
        return ()
    return tuple(
        sorted(
            {
                int(a)
                for a in raw_axes
                if isinstance(a, int) and not isinstance(a, bool) and a in (0, 1, 2)
            }
        )
    )


def _attach_warp_ramp_chords(
    tree: SolveTree,
    severed_chords: Sequence[LayoutEdge],
) -> SolveTree:
    """Deduplicate warp-ramp severed chords and attach each to its LCA SolveTreeNode."""
    grouped: dict[tuple[int, int], list[LayoutEdge]] = collections.defaultdict(list)
    for edge in severed_chords:
        if edge.src == edge.dst:
            continue
        if _extract_warp_ramp_axes(edge):
            pair = (min(edge.src, edge.dst), max(edge.src, edge.dst))
            grouped[pair].append(edge)

    if not grouped:
        return tree

    subtree_map: dict[int, frozenset[int]] = {}
    _collect_subtree_room_map(tree.root, subtree_map)

    chords_by_lca: dict[int, list[WarpRampChord]] = collections.defaultdict(list)
    for pair in sorted(grouped):
        chosen = min(grouped[pair], key=lambda e: (e.src, e.dst, int(e.direction)))
        lca_id = _find_lca_node_obj_id(tree.root, chosen.src, chosen.dst, subtree_map)
        if lca_id is None:
            continue
        union_axes = tuple(
            sorted({ax for e in grouped[pair] for ax in _extract_warp_ramp_axes(e)})
        )
        axes = union_axes if len(union_axes) <= 2 else _extract_warp_ramp_axes(chosen)
        corr = chosen.metadata.get("corridor") if chosen.metadata else None
        t_ext = corr.transverse_extent if isinstance(corr, CorridorSegment) else (0, 0)
        is_compacted = bool(chosen.metadata.get("is_compacted")) if chosen.metadata else False
        chords_by_lca[lca_id].append(
            WarpRampChord(
                src=chosen.src,
                dst=chosen.dst,
                direction=int(chosen.direction),
                warp_ramp_axes=axes,
                weight=max(1, int(chosen.weight)),
                is_compacted=is_compacted,
                transverse_extent=t_ext,
            )
        )

    if not chords_by_lca:
        return tree

    def _rebuild(node: SolveTreeNode) -> SolveTreeNode:
        new_children = tuple(_rebuild(child) for child in node.children)
        added = chords_by_lca.get(id(node))
        if added is None and new_children == node.children:
            return node
        new_meta = dict(node.metadata)
        if added:
            existing = [
                c
                for c in new_meta.get("warp_ramp_chords", ())
                if isinstance(c, WarpRampChord)
            ]
            seen_pairs = {
                (min(c.src, c.dst), max(c.src, c.dst)): idx
                for idx, c in enumerate(existing)
            }
            merged = list(existing)
            for chord in added:
                c_pair = (min(chord.src, chord.dst), max(chord.src, chord.dst))
                if c_pair not in seen_pairs:
                    seen_pairs[c_pair] = len(merged)
                    merged.append(chord)
                else:
                    idx = seen_pairs[c_pair]
                    prev = merged[idx]
                    combined_axes = tuple(
                        sorted(set(prev.warp_ramp_axes) | set(chord.warp_ramp_axes))
                    )
                    if len(combined_axes) <= 2 and combined_axes != prev.warp_ramp_axes:
                        merged[idx] = WarpRampChord(
                            src=prev.src,
                            dst=prev.dst,
                            direction=prev.direction,
                            warp_ramp_axes=combined_axes,
                            weight=prev.weight,
                            is_compacted=prev.is_compacted,
                            transverse_extent=prev.transverse_extent,
                        )
            new_meta["warp_ramp_chords"] = tuple(merged)
        return SolveTreeNode(
            node_id=node.node_id,
            node_type=node.node_type,
            rooms=node.rooms,
            children=new_children,
            metadata=new_meta,
        )

    new_root = _rebuild(tree.root)
    components = (
        new_root.children
        if new_root.node_type == TreeNodeType.WORLD_ROOT
        else (new_root,)
    )
    return SolveTree(root=new_root, components=components, graph=tree.graph)


def _attach_cross_component_severed_edges(
    tree: SolveTree,
    severed_chords: Sequence[LayoutEdge],
) -> SolveTree:
    """Attach deduplicated cross-component severed edges onto WORLD_ROOT metadata."""
    if (
        not severed_chords
        or tree.root.node_type != TreeNodeType.WORLD_ROOT
        or len(tree.root.children) < 2
    ):
        return tree

    subtree_map: dict[int, frozenset[int]] = {}
    _collect_subtree_room_map(tree.root, subtree_map)
    room_to_comp: dict[int, str] = {}
    for comp in tree.root.children:
        for room_id in subtree_map[id(comp)]:
            room_to_comp[room_id] = comp.node_id

    cross_edges: set[tuple[int, int, int]] = set()
    for edge in severed_chords:
        if edge.src == edge.dst:
            continue
        comp_src = room_to_comp.get(edge.src)
        comp_dst = room_to_comp.get(edge.dst)
        if comp_src is not None and comp_dst is not None and comp_src != comp_dst:
            cross_edges.add((edge.src, edge.dst, int(edge.direction)))

    if not cross_edges:
        return tree

    new_meta = dict(tree.root.metadata)
    new_meta["cross_component_severed_edges"] = tuple(sorted(cross_edges))
    new_root = SolveTreeNode(
        node_id=tree.root.node_id,
        node_type=tree.root.node_type,
        rooms=tree.root.rooms,
        children=tree.root.children,
        metadata=new_meta,
    )
    return SolveTree(root=new_root, components=new_root.children, graph=tree.graph)


class PipelineTreeBuilder(TreeBuilder):
    """Stage 3 tree builder executing a sequential pipeline of tree transformation passes."""

    def __init__(
        self,
        pipeline: TreeTransformationPipeline | None = None,
        *,
        block_cut_builder: Any = None,
    ) -> None:
        if pipeline is not None:
            self._pipeline = pipeline
        elif block_cut_builder is not None:
            if hasattr(block_cut_builder, "_pass") and isinstance(
                block_cut_builder._pass, TreeTransformationPass
            ):
                first_pass: TreeTransformationPass = block_cut_builder._pass
            else:
                first_pass = BlockCutDecompositionPass()
            self._pipeline = TreeTransformationPipeline([
                first_pass,
                SpqrDecompositionPass(),
                TransverseSNodeSplitPass(),
                OrthogonalBridgePromotionPass(),
            ])
        else:
            self._pipeline = self.default_pipeline()

    @property
    def pipeline(self) -> TreeTransformationPipeline:
        """Underlying transformation pipeline."""
        return self._pipeline

    @classmethod
    def default_pipeline(cls, graph: LayoutGraph | None = None) -> TreeTransformationPipeline:
        """Create canonical hierarchical tree transformation pipeline."""
        return TreeTransformationPipeline([
            BlockCutDecompositionPass(graph=graph),
            SpqrDecompositionPass(graph=graph),
            TransverseSNodeSplitPass(graph=graph),
            OrthogonalBridgePromotionPass(graph=graph),
        ])

    def build_tree(
        self,
        simplified: SimplifiedGraph,
        options: LayoutOptions | None = None,
    ) -> SolveTree:
        """Decompose a simplified graph into a hierarchical SolveTree via the pipeline."""
        seed = SolveTree.seed(simplified.graph)
        tree = self._pipeline.apply(seed)
        tree = _attach_warp_ramp_chords(tree, simplified.severed_chords)
        return _attach_cross_component_severed_edges(tree, simplified.severed_chords)


SpqrTreeBuilder = PipelineTreeBuilder
