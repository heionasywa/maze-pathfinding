import heapq
import time
import random
import numpy as np
from collections import deque
import csv
import os

# ============================================================
# GRID MAZE GENERATOR
# ============================================================

def generate_maze(size, obstacle_density):
    """
    Generate random grid maze with given size and obstacle density.
    Ensures start (0,0) and end (size-1, size-1) are always free.
    Uses random seed for reproducibility.
    """
    random.seed(42)
    grid = []
    for r in range(size):
        row = []
        for c in range(size):
            if (r == 0 and c == 0) or (r == size-1 and c == size-1):
                row.append(0)  # free
            else:
                row.append(1 if random.random() < obstacle_density else 0)
        grid.append(row)
    return grid

def is_valid(r, c, size, grid):
    return 0 <= r < size and 0 <= c < size and grid[r][c] == 0

# ============================================================
# BFS
# ============================================================

def bfs(grid, size):
    start = (0, 0)
    goal  = (size-1, size-1)
    queue = deque()
    queue.append((start, [start]))
    visited = {start}
    nodes_visited = 0

    while queue:
        (r, c), path = queue.popleft()
        nodes_visited += 1

        if (r, c) == goal:
            return path, nodes_visited

        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r+dr, c+dc
            if is_valid(nr, nc, size, grid) and (nr, nc) not in visited:
                visited.add((nr, nc))
                queue.append(((nr, nc), path + [(nr, nc)]))

    return None, nodes_visited  # no path found

# ============================================================
# DIJKSTRA
# ============================================================

def dijkstra(grid, size):
    start = (0, 0)
    goal  = (size-1, size-1)
    dist  = {start: 0}
    prev  = {start: None}
    pq    = [(0, start)]
    visited = set()
    nodes_visited = 0

    while pq:
        cost, (r, c) = heapq.heappop(pq)
        if (r, c) in visited:
            continue
        visited.add((r, c))
        nodes_visited += 1

        if (r, c) == goal:
            # reconstruct path
            path = []
            cur = goal
            while cur is not None:
                path.append(cur)
                cur = prev[cur]
            path.reverse()
            return path, nodes_visited

        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r+dr, c+dc
            if is_valid(nr, nc, size, grid) and (nr, nc) not in visited:
                new_cost = cost + 1
                if (nr, nc) not in dist or new_cost < dist[(nr, nc)]:
                    dist[(nr, nc)] = new_cost
                    prev[(nr, nc)] = (r, c)
                    heapq.heappush(pq, (new_cost, (nr, nc)))

    return None, nodes_visited

# ============================================================
# A* (Manhattan heuristic)
# ============================================================

def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def astar(grid, size):
    start = (0, 0)
    goal  = (size-1, size-1)
    g     = {start: 0}
    prev  = {start: None}
    pq    = [(heuristic(start, goal), 0, start)]
    visited = set()
    nodes_visited = 0

    while pq:
        f, cost, (r, c) = heapq.heappop(pq)
        if (r, c) in visited:
            continue
        visited.add((r, c))
        nodes_visited += 1

        if (r, c) == goal:
            path = []
            cur = goal
            while cur is not None:
                path.append(cur)
                cur = prev[cur]
            path.reverse()
            return path, nodes_visited

        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r+dr, c+dc
            if is_valid(nr, nc, size, grid) and (nr, nc) not in visited:
                new_g = cost + 1
                if (nr, nc) not in g or new_g < g[(nr, nc)]:
                    g[(nr, nc)] = new_g
                    prev[(nr, nc)] = (r, c)
                    f_val = new_g + heuristic((nr, nc), goal)
                    heapq.heappush(pq, (f_val, new_g, (nr, nc)))

    return None, nodes_visited

# ============================================================
# EXPERIMENT RUNNER
# ============================================================

def run_experiment(sizes, densities, repeat=5):
    results = []
    algos = {
        "BFS":      bfs,
        "Dijkstra": dijkstra,
        "A*":       astar
    }

    for size in sizes:
        for density in densities:
            for trial in range(repeat):
                # Vary seed per trial but keep it deterministic
                random.seed(42 + trial)
                grid = []
                for r in range(size):
                    row = []
                    for c in range(size):
                        if (r == 0 and c == 0) or (r == size-1 and c == size-1):
                            row.append(0)
                        else:
                            row.append(1 if random.random() < density else 0)
                    grid.append(row)

                for algo_name, algo_fn in algos.items():
                    t_start = time.perf_counter()
                    path, nodes = algo_fn(grid, size)
                    t_end   = time.perf_counter()
                    elapsed_ms = (t_end - t_start) * 1000

                    path_len = len(path) if path else -1
                    found    = path is not None

                    results.append({
                        "size":       size,
                        "density":    density,
                        "trial":      trial + 1,
                        "algorithm":  algo_name,
                        "found":      found,
                        "path_len":   path_len,
                        "nodes":      nodes,
                        "time_ms":    round(elapsed_ms, 4)
                    })
                    print(f"  size={size:4d} density={density:.0%} trial={trial+1} "
                          f"algo={algo_name:<9s} found={str(found):<5} "
                          f"path={path_len:4d} nodes={nodes:6d} time={elapsed_ms:.4f}ms")
    return results

# ============================================================
# AGGREGATE & SAVE
# ============================================================

def aggregate(results):
    from collections import defaultdict
    agg = defaultdict(list)
    for r in results:
        key = (r["size"], r["density"], r["algorithm"])
        agg[key].append(r)

    summary = []
    for (size, density, algo), rows in sorted(agg.items()):
        found_rows = [r for r in rows if r["found"]]
        summary.append({
            "size":           size,
            "density":        density,
            "algorithm":      algo,
            "success_rate":   round(len(found_rows) / len(rows), 2),
            "avg_path_len":   round(sum(r["path_len"] for r in found_rows) / len(found_rows), 2) if found_rows else -1,
            "avg_nodes":      round(sum(r["nodes"] for r in rows) / len(rows), 2),
            "avg_time_ms":    round(sum(r["time_ms"] for r in rows) / len(rows), 4),
        })
    return summary

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    SIZES     = [10, 20, 30, 50, 75, 100]
    DENSITIES = [0.10, 0.20, 0.30, 0.40]
    REPEAT    = 5

    print("=" * 70)
    print("PATHFINDING EXPERIMENT: BFS vs Dijkstra vs A*")
    print(f"Grid sizes: {SIZES}")
    print(f"Obstacle densities: {[f'{d:.0%}' for d in DENSITIES]}")
    print(f"Trials per config: {REPEAT}")
    print("=" * 70)

    results = run_experiment(SIZES, DENSITIES, REPEAT)
    summary = aggregate(results)

    # Save raw results
    os.makedirs("/home/claude/output", exist_ok=True)
    with open("/home/claude/output/raw_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    # Save summary
    with open("/home/claude/output/summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    print("\n" + "=" * 70)
    print("SUMMARY TABLE")
    print("=" * 70)
    print(f"{'Size':>5} {'Density':>8} {'Algorithm':>10} {'Success':>8} "
          f"{'PathLen':>8} {'Nodes':>8} {'Time(ms)':>10}")
    print("-" * 70)
    for s in summary:
        print(f"{s['size']:>5} {s['density']:>8.0%} {s['algorithm']:>10} "
              f"{s['success_rate']:>8.2f} {s['avg_path_len']:>8.2f} "
              f"{s['avg_nodes']:>8.2f} {s['avg_time_ms']:>10.4f}")

    print("\nDone. Files saved to /home/claude/output/")
