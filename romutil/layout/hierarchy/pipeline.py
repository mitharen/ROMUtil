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
    BridgeCut,
    CorridorSegment,
    LayoutEdge,
    LayoutGraph,
    SimplifiedGraph,
    SolveTree,
    SolveTreeNode,
    SplitPairCut,
    TreeNodeType,
    WarpRampChord,
    bridge_cut_displacement,
)
from romutil.layout.protocols import TreeBuilder
from romutil.relationships import AxisConstraint
from romutil.types import LayoutOptions


def _promote_axis_constraint_bridges(
    tree: SolveTree,
    axis_constraints: tuple[AxisConstraint, ...],
) -> SolveTree:
    """Promote nested 1-cut BridgeCut subtrees to intra-component AxisConstraint LCAs."""
    if not axis_constraints:
        return tree

    def _find_lca_and_depth(
        root: SolveTreeNode,
        src: int,
        dst: int,
        sub_map: dict[int, frozenset[int]],
    ) -> tuple[SolveTreeNode | None, int]:
        if src not in sub_map[id(root)] or dst not in sub_map[id(root)]:
            return None, -1
        cur = root
        depth = 0
        if cur.node_type == TreeNodeType.WORLD_ROOT:
            matches = [
                ch
                for ch in cur.children
                if src in sub_map[id(ch)] and dst in sub_map[id(ch)]
            ]
            if len(matches) != 1:
                return None, -1
            cur = matches[0]
            depth = 1
        while True:
            matches = [
                ch
                for ch in cur.children
                if src in sub_map[id(ch)] and dst in sub_map[id(ch)]
            ]
            if len(matches) == 1:
                cur = matches[0]
                depth += 1
            else:
                break
        if cur.node_type == TreeNodeType.WORLD_ROOT:
            return None, -1
        return cur, depth

    def _direct_child_external_ports(child: SolveTreeNode) -> set[int]:
        ports: set[int] = set()
        ct = child.cut_contract
        if isinstance(ct, SplitPairCut):
            ports.update(int(p) for p in ct.poles)
        else:
            anchor_vnum = getattr(ct, "anchor_vnum", None)
            if anchor_vnum is not None:
                ports.add(int(anchor_vnum))
        if "boundary_ports" in child.metadata:
            ports.update(int(p) for p in child.metadata["boundary_ports"])
        contract_ports = getattr(ct, "boundary_ports", None)
        if contract_ports:
            ports.update(int(p) for p in contract_ports)
        return ports

    cur_root = tree.root
    init_sub_map: dict[int, frozenset[int]] = {}
    _collect_subtree_room_map(cur_root, init_sub_map)
    ordered = sorted(
        axis_constraints,
        key=lambda c: (
            _find_lca_and_depth(cur_root, c.src, c.dst, init_sub_map)[1],
            c.src,
            c.dst,
            c.axis,
            c.operator,
            c.min_distance,
        ),
    )

    for c in ordered:
        if c.operator == "gt":
            needed_sign_pairs: tuple[tuple[int, int], ...] = ((1, -1),)
        elif c.operator == "lt":
            needed_sign_pairs = ((-1, 1),)
        else:
            needed_sign_pairs = ((1, -1), (-1, 1))

        for src_sign, dst_sign in needed_sign_pairs:
            sub_map: dict[int, frozenset[int]] = {}
            root_rooms = _collect_subtree_room_map(cur_root, sub_map)
            if c.src not in root_rooms or c.dst not in root_rooms:
                break
            lca, _ = _find_lca_and_depth(cur_root, c.src, c.dst, sub_map)
            if lca is None:
                break

            def _path_to(node: SolveTreeNode, target: int) -> list[SolveTreeNode]:
                path = [node]
                cur = node
                while True:
                    matches = [ch for ch in cur.children if target in sub_map[id(ch)]]
                    if not matches:
                        break
                    cur = matches[0]
                    path.append(cur)
                return path

            def _oriented_disp(
                bnode: SolveTreeNode,
            ) -> tuple[tuple[int, int, int], int] | None:
                ct = bnode.cut_contract
                if not isinstance(ct, BridgeCut):
                    return None
                try:
                    disp = bridge_cut_displacement(ct)
                except ValueError:
                    return None
                u, v = ct.bridge_edge
                bsub = sub_map[id(bnode)]
                if u in bsub and v not in bsub:
                    return (-disp[0], -disp[1], -disp[2]), v
                if v in bsub and u not in bsub:
                    return disp, u
                return None

            def _is_helpful(
                bnode: SolveTreeNode,
                want_sign: int,
                *,
                pure_only: bool = False,
            ) -> bool:
                res = _oriented_disp(bnode)
                if res is None:
                    return False
                disp, _ = res
                if pure_only and sum(1 for val in disp if val != 0) != 1:
                    return False
                val = disp[c.axis]
                return (val > 0) if want_sign > 0 else (val < 0)

            p_src = _path_to(lca, c.src)
            p_dst = _path_to(lca, c.dst)

            if (len(p_src) >= 2 and _is_helpful(p_src[1], src_sign)) or (
                len(p_dst) >= 2 and _is_helpful(p_dst[1], dst_sign)
            ):
                continue

            def _outside_bridge_endpoints(root: SolveTreeNode, skip_id: str) -> set[int]:
                anchors: set[int] = set()

                def _walk(nd: SolveTreeNode) -> None:
                    if nd.node_id == skip_id:
                        return
                    ct = nd.cut_contract
                    if isinstance(ct, BridgeCut):
                        if ct.anchor_vnum is not None:
                            anchors.add(int(ct.anchor_vnum))
                        nd_sub = sub_map[id(nd)]
                        for ep in ct.bridge_edge:
                            if ep not in nd_sub:
                                anchors.add(int(ep))
                    for ch in nd.children:
                        _walk(ch)

                _walk(root)
                return anchors

            candidate: SolveTreeNode | None = None
            for pure_only in (True, False):
                for path, sign in ((p_src, src_sign), (p_dst, dst_sign)):
                    if len(path) < 3:
                        continue
                    direct_ext_ports = _direct_child_external_ports(path[1])
                    for nd in reversed(path[2:]):
                        if not _is_helpful(nd, sign, pure_only=pure_only):
                            continue
                        oriented = _oriented_disp(nd)
                        if oriented is None:
                            continue
                        _, outside_ep = oriented
                        if outside_ep not in lca.rooms and outside_ep in direct_ext_ports:
                            continue
                        if _outside_bridge_endpoints(lca, nd.node_id) & sub_map[id(nd)]:
                            continue
                        candidate = nd
                        break
                    if candidate is not None:
                        break
                if candidate is not None:
                    break

            if candidate is None:
                continue

            target_id = candidate.node_id
            lca_id = lca.node_id
            promoted_node = candidate

            def _rewrite(node: SolveTreeNode) -> SolveTreeNode:
                changed = False
                new_children: list[SolveTreeNode] = []
                for ch in node.children:
                    if ch.node_id == target_id:
                        changed = True
                        continue
                    rw_ch = _rewrite(ch)
                    if rw_ch is not ch:
                        changed = True
                    new_children.append(rw_ch)
                if node.node_id == lca_id:
                    new_children.append(promoted_node)
                    changed = True
                if not changed:
                    return node
                return SolveTreeNode(
                    node_id=node.node_id,
                    node_type=node.node_type,
                    rooms=node.rooms,
                    children=tuple(new_children),
                    metadata=dict(node.metadata),
                )

            cur_root = _rewrite(cur_root)

    components = (
        cur_root.children
        if cur_root.node_type == TreeNodeType.WORLD_ROOT
        else (cur_root,)
    )
    return SolveTree(root=cur_root, components=components, graph=tree.graph)


def _attach_axis_constraints(
    tree: SolveTree,
    axis_constraints: tuple[AxisConstraint, ...],
) -> SolveTree:
    """Attach each axis constraint to its deepest non-WORLD_ROOT LCA node or WORLD_ROOT."""
    if not axis_constraints:
        return tree

    subtree_rooms: dict[int, frozenset[int]] = {}
    root_rooms = _collect_subtree_room_map(tree.root, subtree_rooms)
    by_node: dict[int, list[AxisConstraint]] = {}
    cross_component: list[AxisConstraint] = []

    for constraint in axis_constraints:
        if constraint.src not in root_rooms or constraint.dst not in root_rooms:
            continue
        cur = tree.root
        if cur.node_type == TreeNodeType.WORLD_ROOT:
            comp_matches = [
                ch
                for ch in cur.children
                if constraint.src in subtree_rooms[id(ch)]
                and constraint.dst in subtree_rooms[id(ch)]
            ]
            if len(comp_matches) != 1:
                cross_component.append(constraint)
                continue
            cur = comp_matches[0]

        while True:
            child_matches = [
                ch
                for ch in cur.children
                if constraint.src in subtree_rooms[id(ch)]
                and constraint.dst in subtree_rooms[id(ch)]
            ]
            if len(child_matches) == 1:
                cur = child_matches[0]
            else:
                break
        by_node.setdefault(id(cur), []).append(constraint)

    if not by_node and not cross_component:
        return tree

    def _rewrite(node: SolveTreeNode) -> SolveTreeNode:
        new_children = tuple(_rewrite(ch) for ch in node.children)
        node_added = by_node.get(id(node))
        is_root = id(node) == id(tree.root)
        if not node_added and not (is_root and cross_component) and new_children == tuple(node.children):
            return node
        new_meta = dict(node.metadata)
        if node_added:
            existing = tuple(new_meta.get("axis_constraints", ()))
            new_meta["axis_constraints"] = existing + tuple(node_added)
        if is_root and cross_component:
            existing_cc = tuple(new_meta.get("cross_component_axis_constraints", ()))
            new_meta["cross_component_axis_constraints"] = existing_cc + tuple(cross_component)
        return SolveTreeNode(
            node_id=node.node_id,
            node_type=node.node_type,
            rooms=node.rooms,
            children=new_children,
            metadata=new_meta,
        )

    new_root = _rewrite(tree.root)
    new_components = (
        new_root.children
        if new_root.node_type == TreeNodeType.WORLD_ROOT
        else (new_root,)
    )
    return SolveTree(root=new_root, components=new_components, graph=tree.graph)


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
                displacement=chosen.displacement,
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
                            displacement=prev.displacement,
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

    cross_edges: set[tuple[Any, ...]] = set()
    for edge in severed_chords:
        if edge.src == edge.dst:
            continue
        comp_src = room_to_comp.get(edge.src)
        comp_dst = room_to_comp.get(edge.dst)
        if comp_src is not None and comp_dst is not None and comp_src != comp_dst:
            if edge.displacement is not None:
                cross_edges.add((edge.src, edge.dst, int(edge.direction), edge.displacement))
            else:
                cross_edges.add((edge.src, edge.dst, int(edge.direction)))

    if not cross_edges:
        return tree

    new_meta = dict(tree.root.metadata)
    new_meta["cross_component_severed_edges"] = tuple(
        sorted(cross_edges, key=lambda item: (item[0], item[1], item[2], len(item)))
    )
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
        tree = _promote_axis_constraint_bridges(tree, simplified.graph.axis_constraints)
        tree = _attach_warp_ramp_chords(tree, simplified.severed_chords)
        tree = _attach_cross_component_severed_edges(tree, simplified.severed_chords)
        return _attach_axis_constraints(tree, simplified.graph.axis_constraints)


SpqrTreeBuilder = PipelineTreeBuilder
