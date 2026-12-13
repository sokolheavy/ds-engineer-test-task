"""Tests for the island counter. Run ``pytest`` from the repository root."""

import io
import random
from pathlib import Path

import pytest

from islands import count_islands, main, parse_grid

EXAMPLES_DIR = Path(__file__).parent / "examples"


@pytest.mark.parametrize(
    ("file_name", "expected"),
    [("example_1.txt", 2), ("example_2.txt", 3), ("example_3.txt", 2)],
)
def test_examples_from_the_task(file_name, expected):
    """The three examples give the answers stated in the task."""
    text = (EXAMPLES_DIR / file_name).read_text(encoding="utf-8")
    assert count_islands(parse_grid(text)) == expected


@pytest.mark.parametrize(
    ("grid", "expected"),
    [
        pytest.param([], 0, id="no rows"),
        pytest.param([[]], 0, id="no columns"),
        pytest.param([[0]], 0, id="single ocean cell"),
        pytest.param([[1]], 1, id="single land cell"),
        pytest.param([[0, 0], [0, 0]], 0, id="only ocean"),
        pytest.param([[1, 1], [1, 1]], 1, id="only land"),
        pytest.param([[1, 0, 1, 1, 0, 1]], 3, id="single row"),
        pytest.param([[1], [0], [1], [1]], 2, id="single column"),
        pytest.param([[1, 0], [0, 1]], 2, id="diagonal is not connected"),
        pytest.param([[1, 0, 1], [1, 0, 1], [1, 1, 1]], 1, id="branches join later"),
        pytest.param([[1, 0, 0, 1]], 2, id="map does not wrap around"),
        pytest.param(
            [
                [1, 1, 1, 1, 1],
                [1, 0, 0, 0, 1],
                [1, 0, 1, 0, 1],
                [1, 0, 0, 0, 1],
                [1, 1, 1, 1, 1],
            ],
            2,
            id="island inside a lake",
        ),
    ],
)
def test_edge_cases(grid, expected):
    """Unusual map shapes and island layouts are counted correctly."""
    assert count_islands(grid) == expected


def test_large_island_does_not_hit_the_recursion_limit():
    """An island of 90,000 cells, far above the limit of about 1,000 calls, is counted."""
    assert count_islands([[1] * 300 for _ in range(300)]) == 1


def test_input_is_not_modified():
    """The caller's map stays the same after counting."""
    grid = [[1, 1], [0, 1]]
    count_islands(grid)
    assert grid == [[1, 1], [0, 1]]


def test_random_maps_match_union_find():
    """Compare the BFS result with a different algorithm on random maps."""
    generator = random.Random(0)
    for _ in range(300):
        rows, cols = generator.randint(1, 12), generator.randint(1, 12)
        land_share = generator.random()
        grid = [[int(generator.random() < land_share) for _ in range(cols)] for _ in range(rows)]
        assert count_islands(grid) == count_with_union_find(grid), grid


def count_with_union_find(grid):
    """Count islands by merging neighbouring land cells into groups.

    Args:
        grid: Rows of the map.

    Returns:
        The number of islands.
    """
    parent = {
        (row, col): (row, col)
        for row, values in enumerate(grid)
        for col, value in enumerate(values)
        if value
    }

    def find_root(cell):
        """Return the cell that represents the group of the given cell."""
        while parent[cell] != cell:
            cell = parent[cell]
        return cell

    for row, col in parent:
        for neighbour in ((row + 1, col), (row, col + 1)):
            if neighbour in parent:
                parent[find_root(neighbour)] = find_root((row, col))

    return sum(cell == root for cell, root in parent.items())


@pytest.mark.parametrize(
    ("grid", "error", "message"),
    [
        pytest.param([[0, 1], [1]], ValueError, "row 2 has length 1", id="rows differ in length"),
        pytest.param([[0, 1], [2, 0]], ValueError, "row 2: .* got 2", id="unknown value"),
        pytest.param(["01"], ValueError, "got '0'", id="text instead of numbers"),
        pytest.param([0, 1], TypeError, "sequence of rows", id="one-dimensional"),
        pytest.param(None, TypeError, "sequence of rows", id="none"),
    ],
)
def test_invalid_grid_is_rejected(grid, error, message):
    """A malformed map raises an error that says what is wrong."""
    with pytest.raises(error, match=message):
        count_islands(grid)


def test_parse_grid_ignores_blank_lines_and_extra_spaces():
    """Harmless formatting differences do not affect parsing."""
    assert parse_grid("\n2 3\n0  1 0\n\n 1 1 0 \n\n") == [[0, 1, 0], [1, 1, 0]]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        pytest.param("", "input is empty", id="empty input"),
        pytest.param("3\n0 1 0", "first line must be", id="one dimension"),
        pytest.param("1 2 3\n0 1", "first line must be", id="three dimensions"),
        pytest.param("a b\n0 1", "first line must be", id="dimensions are not numbers"),
        pytest.param("0 3", "first line must be", id="zero dimension"),
        pytest.param("-1 2\n0 1", "first line must be", id="negative dimension"),
        pytest.param("1_0 1\n0", "first line must be", id="underscore in dimension"),
        pytest.param("2 2\n0 1", "matrix rows: expected 2, got 1", id="missing row"),
        pytest.param("1 2\n0 1\n1 1", "matrix rows: expected 1, got 2", id="extra row"),
        pytest.param("2 2\n0 1\n1", "row 2 has wrong length: expected 2, got 1", id="short row"),
        pytest.param("1 2\n0 x", "row 1: expected only 0 and 1, got 'x'", id="letter"),
        pytest.param("1 2\n0 7", "row 1: expected only 0 and 1, got '7'", id="other number"),
    ],
)
def test_parse_grid_rejects_invalid_text(text, message):
    """Text that breaks the format raises an error that says what is wrong."""
    with pytest.raises(ValueError, match=message):
        parse_grid(text)


def test_main_reads_a_file(capsys):
    """The answer for a file passed as an argument is printed."""
    assert main([str(EXAMPLES_DIR / "example_2.txt")]) == 0
    assert capsys.readouterr().out == "3\n"


def test_main_reads_standard_input(capsys, monkeypatch):
    """Standard input is used when no file is given."""
    monkeypatch.setattr("sys.stdin", io.StringIO("1 3\n1 0 1\n"))
    assert main([]) == 0
    assert capsys.readouterr().out == "2\n"


@pytest.mark.parametrize("content", [None, "2 2\n0 1\n"], ids=["missing file", "invalid file"])
def test_main_reports_errors_without_a_traceback(content, capsys, tmp_path):
    """Errors go to standard error with exit code 1."""
    path = tmp_path / "map.txt"
    if content is not None:
        path.write_text(content, encoding="utf-8")

    assert main([str(path)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("Error: ")
