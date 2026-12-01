from bisect import bisect_right
from pathlib import Path
from markdown_it import MarkdownIt
import python_indexing as pyi

# Documentation questions usually point at one short passage. Smaller,
# overlapping windows find that passage more precisely than 2000-character
# blocks, so markdown chunks are at most this long (or max_chunk_size if
# that is smaller).
MARKDOWN_WINDOW = 1000


def find_headings(text: str, starts: list[int]) -> list[tuple[int, int, str]]:
    """Returns (position, level, title) for every heading in the text."""
    try:
        tokens = MarkdownIt().parse(text)
    except Exception:
        return []

    headings = []
    for i, token in enumerate(tokens):
        if token.type == "heading_open" and token.map is not None:
            level = int(token.tag[1:])
            title = tokens[i + 1].content if i + 1 < len(tokens) else ""
            headings.append((starts[token.map[0]], level, title))
    return headings


def markdown_units(text: str, starts: list[int]) -> list[tuple[int, int]]:
    if not text:
        return []
    positions = [pos for pos, _, _ in find_headings(text, starts)]

    if not positions:
        return [(0, len(text))]
    positions[0] = 0
    positions.append(len(text))

    units = []
    for i in range(len(positions) - 1):
        units.append((positions[i], positions[i + 1]))
    return units


def last_line_start(starts: list[int], low: int, high: int) -> int:
    """Largest line start in (low, high], or -1 if there is none."""
    i = bisect_right(starts, high) - 1
    if i >= 0 and starts[i] > low:
        return starts[i]
    return -1


def sliding_windows(start: int, end: int, starts: list[int],
                    window: int) -> list[tuple[int, int]]:
    """Splits [start, end) into windows of at most `window` characters that
    overlap by about half a window. Windows start and end at line breaks
    whenever possible, a single very long line is cut hard."""
    stride = max(1, window // 2)
    result = []
    position = start
    while position < end:
        if end - position <= window:
            result.append((position, end))
            break
        cut = last_line_start(starts, position, position + window)
        window_end = cut if cut != -1 else position + window
        result.append((position, window_end))

        step = last_line_start(starts, position, position + stride)
        position = step if step != -1 else position + stride
    return result


def breadcrumbs(headings: list[tuple[int, int, str]], position: int) -> str:
    """Titles of all headings the position is nested in, e.g.
    'Quantization > FP8 > Usage'."""
    stack: dict[int, str] = {}
    for heading_pos, level, title in headings:
        if heading_pos > position:
            break
        stack = {lvl: t for lvl, t in stack.items() if lvl < level}
        stack[level] = title
    return " > ".join(stack.values())


def markdown_indexer(file_path: Path, project_root: Path,
                     max_chunk_size: int) -> list[pyi.Chunk]:
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
    except Exception:
        return []

    window = min(max_chunk_size, MARKDOWN_WINDOW)
    starts = pyi.line_starts(text)
    headings = find_headings(text, starts)

    spans: list[tuple[int, int]] = []
    for start, end in markdown_units(text, starts):
        if end - start <= window:
            spans.append((start, end))
        else:
            spans.extend(sliding_windows(start, end, starts, window))

    relative_path = Path(file_path).relative_to(project_root).as_posix()
    path = pyi.path_context(file_path, project_root)
    chunks = []
    for start, end in spans:
        chunk = pyi.Chunk(
            file_path=relative_path,
            first_character_index=start,
            last_character_index=end,
            text=text[start:end],
            context=f"{path} {breadcrumbs(headings, start)}",
        )
        chunks.append(chunk)

    return chunks
