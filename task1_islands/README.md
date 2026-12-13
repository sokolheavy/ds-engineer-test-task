# Task 1. Counting islands

Counts the islands on an `M x N` map where `1` is land and `0` is ocean.

An island is a group of land cells connected horizontally or vertically. Cells that touch only at
a corner are separate islands: this follows from the second example in the task, where three cells
on a diagonal give the answer 3.

## Usage

Run from the repository root. The solution itself uses only the standard library.

```bash
python task1_islands/islands.py task1_islands/examples/example_1.txt    # from a file
python task1_islands/islands.py < task1_islands/examples/example_1.txt  # from standard input
```

Input is the map size `M N` followed by the matrix:

```
3 3
0 1 0
0 0 0
0 1 1
```

Output:

```
2
```

Invalid input gives a message and exit code 1, for example
`Error: row 2 has wrong length: expected 3, got 2`.

From Python (inside this folder):

```python
from islands import count_islands

count_islands([[0, 1, 0], [0, 0, 0], [0, 1, 1]])  # 2
```

## Approach

1. Scan the map cell by cell.
2. A land cell means a new island: add 1 to the counter.
3. Turn the whole island into ocean with breadth-first search (BFS), so it is not counted again.
4. Continue the scan.

**Time: O(M·N).** Each cell is scanned once and enters the queue at most once. This cannot be
improved asymptotically, because every cell has to be read.

**Memory: O(M·N)** for the copy of the map and, in the worst case, the queue.

Design choices:

- **Queue instead of recursion.** A recursive search fails with `RecursionError` on large islands.
- **BFS instead of an iterative DFS.** The running time is the same, but on a solid 300 x 300
  island the BFS queue held at most 300 cells, while a DFS stack grew to 44,851.
- **The caller's map is copied.** Counting should not change the input as a side effect.

A solid 1000 x 1000 island takes about 0.35 s (Python 3.12, Apple silicon).

## Tests

```bash
pytest task1_islands
```

The tests cover the three examples from the task, edge cases (empty map, single row or column,
an island inside a lake, a large island), invalid input, and the command line. The result is also
compared with an independent union-find implementation on 300 random maps.

## Files

| File | Contents |
| --- | --- |
| `islands.py` | Algorithm, input parsing and command line |
| `test_islands.py` | Tests |
| `examples/` | The three examples from the task |
