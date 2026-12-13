"""Count islands on a map of land (1) and ocean (0).

Cells are connected horizontally and vertically, not diagonally.
"""

import argparse
import sys
from collections import deque
from collections.abc import Iterable, Sequence
from pathlib import Path

OCEAN = 0
LAND = 1

# Row and column shifts to the cells above, below, to the left and to the right.
NEIGHBOUR_OFFSETS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def count_islands(grid: Iterable[Iterable[int]]) -> int:
    """Count the islands on a map using breadth-first search.

    Takes O(M * N) time and memory for an M x N map.

    Args:
        grid: Rows of equal length with 0 (ocean) and 1 (land). Not modified.

    Returns:
        The number of islands.

    Raises:
        TypeError: If ``grid`` is not a sequence of rows.
        ValueError: If the rows differ in length or contain other values.
    """
    grid_copy = _copy_and_validate(grid)
    island_count = 0

    for row, row_values in enumerate(grid_copy):
        for col, value in enumerate(row_values):
            if value == LAND:
                island_count += 1
                _sink_island(grid_copy, row, col)

    return island_count


def _sink_island(grid: list[list[int]], start_row: int, start_col: int) -> None:
    """Turn one whole island into ocean, modifying the map in place.

    Uses a queue because recursion would hit Python's limit on a large island.

    Args:
        grid: The map.
        start_row: Row of any land cell of the island.
        start_col: Column of the same cell.
    """
    row_count, col_count = len(grid), len(grid[0])
    grid[start_row][start_col] = OCEAN
    queue = deque([(start_row, start_col)])

    while queue:
        row, col = queue.popleft()
        for row_offset, col_offset in NEIGHBOUR_OFFSETS:
            next_row, next_col = row + row_offset, col + col_offset
            is_on_map = 0 <= next_row < row_count and 0 <= next_col < col_count
            if is_on_map and grid[next_row][next_col] == LAND:
                # Sink the cell when it is added, not when it is taken out:
                # otherwise several neighbours could add it to the queue.
                grid[next_row][next_col] = OCEAN
                queue.append((next_row, next_col))


def _copy_and_validate(grid: Iterable[Iterable[int]]) -> list[list[int]]:
    """Copy a map, checking that it is rectangular and contains only 0 and 1.

    Args:
        grid: Rows of the map.

    Returns:
        A copy that is safe to modify.

    Raises:
        TypeError: If ``grid`` is not a sequence of rows.
        ValueError: If the rows differ in length or contain other values.
    """
    try:
        grid_copy = [list(row_values) for row_values in grid]
    except TypeError as error:
        raise TypeError("grid must be a sequence of rows, e.g. [[0, 1], [1, 0]]") from error

    for row_number, row_values in enumerate(grid_copy, start=1):
        if len(row_values) != len(grid_copy[0]):
            raise ValueError(
                f"all rows must have the same length, but row 1 has length {len(grid_copy[0])} "
                f"and row {row_number} has length {len(row_values)}"
            )
        for value in row_values:
            if value not in (OCEAN, LAND):
                raise ValueError(f"row {row_number}: expected only 0 and 1, got {value!r}")

    return grid_copy


def parse_grid(text: str) -> list[list[int]]:
    """Parse a map from text: a line with ``M N``, then M rows of N values.

    Args:
        text: The whole input. Blank lines are ignored.

    Returns:
        The map as a list of rows.

    Raises:
        ValueError: If the text does not follow the format.
    """
    lines = [line.split() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("input is empty, expected 'M N' followed by the matrix")

    header, *matrix = lines
    row_count, col_count = _parse_dimensions(header)
    if len(matrix) != row_count:
        raise ValueError(f"wrong number of matrix rows: expected {row_count}, got {len(matrix)}")

    for row_number, row_values in enumerate(matrix, start=1):
        if len(row_values) != col_count:
            raise ValueError(
                f"row {row_number} has wrong length: expected {col_count}, got {len(row_values)}"
            )
        for value in row_values:
            if value not in ("0", "1"):
                raise ValueError(f"row {row_number}: expected only 0 and 1, got {value!r}")

    return [[int(value) for value in row_values] for row_values in matrix]


def _parse_dimensions(header: Sequence[str]) -> tuple[int, int]:
    """Parse the map size.

    Args:
        header: The first input line split by spaces.

    Returns:
        The number of rows and the number of columns.

    Raises:
        ValueError: If the line is not two positive integers.
    """
    # int() alone would also accept "1_0" and "+1".
    if len(header) == 2 and all(value.isdecimal() for value in header):
        row_count, col_count = int(header[0]), int(header[1])
        if row_count > 0 and col_count > 0:
            return row_count, col_count
    raise ValueError(f"first line must be two positive integers 'M N', got {' '.join(header)!r}")


def main(argv: Sequence[str] | None = None) -> int:
    """Print the number of islands on a map from a file or standard input.

    Args:
        argv: Command-line arguments. ``None`` means ``sys.argv[1:]``.

    Returns:
        The exit code: 0 on success, 1 if the input cannot be read or is invalid.
    """
    parser = argparse.ArgumentParser(description="Count islands on a map of 0s and 1s.")
    parser.add_argument("path", nargs="?", type=Path, help="input file (default: standard input)")
    args = parser.parse_args(argv)

    try:
        text = args.path.read_text(encoding="utf-8") if args.path else sys.stdin.read()
        print(count_islands(parse_grid(text)))
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
