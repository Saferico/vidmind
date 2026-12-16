"""Mind-map shape: validation and normalisation.

Models produce almost-JSON with wrong key names, timestamps as numbers, or a
flat list instead of a tree.  Everything funnels through :func:`normalize` so the
UI can trust the shape it renders.
"""

from __future__ import annotations

from typing import Any

from ..utils import format_timestamp, parse_timestamp


def _clean_title(value: Any) -> str:
    text = str(value or "").strip()
    text = text.strip("\"'`-•* ")
    if len(text) > 120:
        text = text[:117].rstrip() + "..."
    return text


def _children_of(node: dict[str, Any]) -> list[Any]:
    for key in ("children", "nodes", "subpoints", "sub_points", "items", "points"):
        value = node.get(key)
        if isinstance(value, list):
            return value
    return []


def _title_of(node: dict[str, Any]) -> str:
    for key in ("title", "label", "name", "text", "heading", "topic"):
        if node.get(key):
            return _clean_title(node[key])
    return ""


def _timestamp_of(node: dict[str, Any], inherited: int) -> int:
    for key in ("timestamp", "start", "time", "t", "at", "seconds"):
        if key in node and node[key] not in (None, ""):
            seconds = parse_timestamp(node[key])
            if seconds is not None:
                return max(0, seconds)
    return inherited


def normalize(
    raw: Any,
    duration_seconds: float = 0.0,
    *,
    max_depth: int = 3,
    max_children: int = 7,
    fallback_title: str = "",
) -> dict[str, Any]:
    """Return ``{"title", "timestamp", "children": [...]}`` with sane values."""
    limit = int(duration_seconds or 0)

    def clamp(seconds: int) -> int:
        if limit and seconds > limit:
            return limit
        return seconds

    def walk(node: Any, depth: int, inherited: int) -> dict[str, Any] | None:
        if not isinstance(node, dict):
            if isinstance(node, str) and node.strip():
                node = {"title": node}
            else:
                return None
        title = _title_of(node)
        if not title:
            return None
        seconds = clamp(_timestamp_of(node, inherited))
        children: list[dict[str, Any]] = []
        if depth < max_depth:
            seen: set[str] = set()
            for child in _children_of(node)[: max_children * 2]:
                built = walk(child, depth + 1, seconds)
                if not built:
                    continue
                key = built["title"].lower()
                if key in seen:
                    continue
                seen.add(key)
                children.append(built)
                if len(children) >= max_children:
                    break
        return {"title": title, "timestamp": seconds, "children": children}

    if isinstance(raw, dict):
        root = raw
    elif isinstance(raw, list):
        # A bare list of themes: keep them under a synthetic root.
        root = {"title": fallback_title or "Video", "children": raw}
    else:
        root = {"title": fallback_title or "Video", "children": []}

    # Some models wrap the map: {"mindmap": {...}} or {"map": {...}}
    for key in ("mindmap", "mind_map", "map", "root"):
        wrapped = root.get(key)
        if isinstance(wrapped, dict):
            root = wrapped
            break
        if isinstance(wrapped, list):
            root = {"title": _title_of(root) or fallback_title or "Video", "children": wrapped}
            break

    title = _title_of(root) or fallback_title or "Video"
    top_children = _children_of(root)
    if not top_children and isinstance(root.get("children"), list):
        top_children = root["children"]

    built_children: list[dict[str, Any]] = []
    seen_top: set[str] = set()
    for child in top_children[: max_children * 2]:
        built = walk(child, 1, 0)
        if not built:
            continue
        key = built["title"].lower()
        if key in seen_top:
            continue
        seen_top.add(key)
        built_children.append(built)
        if len(built_children) >= max_children:
            break

    built_children.sort(key=lambda item: item["timestamp"])
    return {"title": title, "timestamp": 0, "children": built_children}


def is_usable(map_data: dict[str, Any], duration_seconds: float = 0.0) -> bool:
    """Guard against the maps small local models produce.

    A map is usable when it has at least three themes, no dead ends of depth one
    with a single child, and timestamps that actually point into the video.
    Otherwise the caller falls back to the extractive map, which is duller but
    correct.
    """
    children = map_data.get("children") or []
    if len(children) < 3:
        return False
    nodes = flatten(children)
    if len(nodes) < 6:
        return False
    with_time = [node for node in nodes if node["timestamp"] > 0]
    if len(with_time) < max(3, len(nodes) // 2):
        return False
    if duration_seconds:
        inside = [node for node in with_time if node["timestamp"] <= duration_seconds + 5]
        if len(inside) < len(with_time):
            return False
    # a single straight chain (each node has exactly one child) is not a map
    linear = all(len(node.get("children") or []) <= 1 for node in children)
    if linear and len(nodes) > len(children) * 2:
        return False
    return True


def flatten(nodes: list[dict[str, Any]], depth: int = 0) -> list[dict[str, Any]]:
    """Depth-first list of ``{"title", "timestamp", "depth"}`` for search and tests."""
    output: list[dict[str, Any]] = []
    for node in nodes or []:
        output.append(
            {"title": node.get("title", ""), "timestamp": node.get("timestamp", 0), "depth": depth}
        )
        output.extend(flatten(node.get("children", []), depth + 1))
    return output


def count_nodes(map_data: dict[str, Any]) -> int:
    return len(flatten(map_data.get("children", [])))


def to_markdown(map_data: dict[str, Any]) -> str:
    """Plain-text rendering, used by the CLI and by the chat context."""
    lines: list[str] = [f"# {map_data.get('title', 'Video')}"]

    def walk(nodes: list[dict[str, Any]], depth: int) -> None:
        for node in nodes:
            indent = "  " * depth
            lines.append(
                f"{indent}- {node['title']} [{format_timestamp(node['timestamp'])}]"
            )
            walk(node.get("children", []), depth + 1)

    walk(map_data.get("children", []), 0)
    return "\n".join(lines)
