# Task 1. Counting islands

The script counts islands on an `M x N` map, where `1` is land and `0` is ocean.

Land cells belong to the same island if they touch horizontally or vertically. Diagonal cells do not
count as connected. The second example in the task shows this, because three cells on a diagonal give
the answer 3.

## How to run

Run everything from the repository root. This task uses only the standard library, so you only need
`pytest` for the tests.

```bash
python task1_islands/islands.py task1_islands/examples/example_1.txt
```

You can also pass the map through stdin.

```bash
python task1_islands/islands.py < task1_islands/examples/example_1.txt
```

The first line of the input is the map size `M N`, and the next lines are the map.

```
3 3
0 1 0
0 0 0
0 1 1
```

The output is the number of islands.

```
2
```

If the input is invalid, the script prints what is wrong and exits with code 1.

You can also call the function from Python, inside the `task1_islands` folder.

```python
from islands import count_islands

count_islands([[0, 1, 0], [0, 0, 0], [0, 1, 1]])  # 2
```

## Solution

I go through the map cell by cell. When I find land, I add 1 to the counter and run BFS from this cell.
BFS turns the whole island into ocean, so I do not count it again.

Time is O(M·N), because the main loop checks each cell once and each cell gets into the queue at most
once. Any solution has to read the whole map, so it cannot be faster than that. Memory is also O(M·N)
for the copy of the map and the queue.

I use a queue and not recursion, because recursive DFS hits the Python recursion limit on large
islands. DFS with a stack would work too, but it needs more memory. On a 300 x 300 map full of land the
stack grows to 44,851 cells, and the BFS queue has at most 300.

The function works on a copy, so the input map does not change. A 1000 x 1000 map full of land takes
about 0.35 s on my laptop.

## Tests

```bash
python -m pytest task1_islands
```

The tests cover the examples from the task, edge cases, invalid input and the command line. I also
compare the result with a union-find solution on 300 random maps.

## Files

| File | Description |
| --- | --- |
| `islands.py` | Algorithm, input parsing and command line |
| `test_islands.py` | Tests |
| `examples/` | The three examples from the task |
