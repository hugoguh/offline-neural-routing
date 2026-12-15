"""Problem data: benchmark instance -> node table and distance matrix, as the official code builds them."""

import numpy as np

from routing import official


def load(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (nodes, distances), float32.

    nodes columns: x, y, visit duration, opening, closing, score, latest return. The last row is a copy of the
    start node. `pr*` files are Cordeau's format and `t*` files Gavalas'; others are not supported yet.
    """
    lines = (official.ROOT / "data" / "benchmark" / f"{name}.txt").read_text().splitlines()
    rows = [[float(v) for v in line.split()] for line in lines if line.split()]
    if name.startswith("pr"):
        # id x y duration score . . . open close (some rows have extra columns in the middle)
        table = [r[1:5] + r[-2:] for r in rows[2:]]  # x y duration score open close
    elif name.startswith("t"):
        day = int(rows[0][2])
        depot = rows[1]  # id x y duration score open close
        table = [depot[1:7]] + [r[1:5] + r[6 + 2 * day : 8 + 2 * day] for r in rows[2:]]
    else:
        raise ValueError(f"unsupported instance: {name}")
    table.append(table[0])
    latest_return = table[0][5]
    nodes = np.array([[x, y, d, o, c, s, latest_return] for x, y, d, s, o, c in table], dtype=np.float32)

    # Distances are computed in double precision and cut (not rounded) to 2 decimals.
    xy = np.array([r[:2] for r in table])
    dist = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    return nodes, (np.floor(100.0 * dist) / 100.0).astype(np.float32)
