#!/usr/bin/env python3
"""Futoshiki Blitz: fastest inequality grid solver.

Input (stdin, or /input/<id>.in files): T puzzles, each 'N K',
N rows of givens (0 = empty), then K lines 'r1 c1 r2 c2' meaning
grid[r1][c1] < grid[r2][c2]. Every row and column holds 1..N once
and each puzzle has a unique solution; output the solved grids.

Solver design, hand-written 2026-12-18 after a GitHub tool search
returned only tiny or GPL solvers: candidate bitmasks per cell,
inequality bounds propagated along constraint chains (a cell that
must be below m others cannot exceed N-m, and dually), then
backtracking that always branches on the emptiest cell (MRV) and
forward-checks row/column masks plus every inequality touching
the placed cell. N <= 8 and T <= 32, so this is comfortably fast.
Public sample verified locally: the 4x4 from the listing.
"""
import os
import sys
from pathlib import Path


def solve_one(n, grid, pairs):
    # less[a] = cells that must be greater than a; greater[a] dual.
    less = [[] for _ in range(n * n)]
    greater = [[] for _ in range(n * n)]
    for r1, c1, r2, c2 in pairs:
        a, b = r1 * n + c1, r2 * n + c2
        less[a].append(b)
        greater[b].append(a)
    return finish(n, grid, less, greater)


def chain_depth(start, nxt, memo):
    if start in memo:
        return memo[start]
    memo[start] = 0  # guard, constraints are acyclic in a puzzle
    best = 0
    for nb in nxt[start]:
        best = max(best, 1 + chain_depth(nb, nxt, memo))
    memo[start] = best
    return best


def finish(n, grid, less, greater):
    cells = [grid[r][c] for r in range(n) for c in range(n)]
    row_mask = [0] * n
    col_mask = [0] * n
    for idx, value in enumerate(cells):
        if value:
            row_mask[idx // n] |= 1 << value
            col_mask[idx % n] |= 1 << value
    up_memo, down_memo = {}, {}
    low = [1 + chain_depth(i, greater, down_memo) for i in range(n * n)]
    high = [n - chain_depth(i, less, up_memo) for i in range(n * n)]
    full = (1 << (n + 1)) - 2  # bits 1..n

    def candidates(idx):
        mask = full & ~row_mask[idx // n] & ~col_mask[idx % n]
        for v in range(1, low[idx]):
            mask &= ~(1 << v)
        for v in range(high[idx] + 1, n + 1):
            mask &= ~(1 << v)
        for nb in less[idx]:
            if cells[nb]:
                for v in range(cells[nb], n + 1):
                    mask &= ~(1 << v)
        for nb in greater[idx]:
            if cells[nb]:
                for v in range(1, cells[nb] + 1):
                    mask &= ~(1 << v)
        return mask

    def search(filled):
        if filled == n * n:
            return True
        best_idx, best_mask, best_count = -1, 0, 99
        for idx in range(n * n):
            if cells[idx] == 0:
                mask = candidates(idx)
                count = bin(mask).count("1")
                if count == 0:
                    return False
                if count < best_count:
                    best_idx, best_mask, best_count = idx, mask, count
                    if count == 1:
                        break
        r, c = divmod(best_idx, n)
        mask = best_mask
        while mask:
            bit = mask & -mask
            value = bit.bit_length() - 1
            cells[best_idx] = value
            row_mask[r] |= bit
            col_mask[c] |= bit
            if search(filled + 1):
                return True
            cells[best_idx] = 0
            row_mask[r] &= ~bit
            col_mask[c] &= ~bit
            mask &= mask - 1
        return False

    search(sum(1 for v in cells if v))
    return [cells[r * n:(r + 1) * n] for r in range(n)]


def solve_text(text):
    numbers = list(map(int, text.split()))
    if not numbers:
        return ""
    pos = 0
    t = numbers[pos]
    pos += 1
    out_lines = []
    for _ in range(t):
        n, k = numbers[pos], numbers[pos + 1]
        pos += 2
        grid = []
        for _r in range(n):
            grid.append(numbers[pos:pos + n])
            pos += n
        pairs = []
        for _i in range(k):
            pairs.append(tuple(numbers[pos:pos + 4]))
            pos += 4
        solved = solve_one(n, grid, pairs)
        out_lines.extend(" ".join(map(str, row)) for row in solved)
    return "\n".join(out_lines) + "\n"


def main():
    input_dir = Path("/input")
    files = sorted(input_dir.glob("*.in")) if input_dir.is_dir() else []
    if files:
        Path("/output").mkdir(parents=True, exist_ok=True)
        for path in files:
            result = solve_text(path.read_text())
            (Path("/output") / (path.stem + ".out")).write_text(result)
    else:
        sys.stdout.write(solve_text(sys.stdin.read()))


if __name__ == "__main__":
    main()
