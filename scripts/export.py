"""Export what the browser needs for both regions into build/ (git-ignored). Run with: uv run -m scripts.export"""

import json
from pathlib import Path

from routing import official
from routing.models.pointer_network import export as pointer_network
from routing.problems.optw import instance, rules

OUT = Path(__file__).resolve().parents[1] / "build"


def write_problem(region: str, model_path: Path, path: Path) -> Path:
    """What the JavaScript loop needs for one instance: the problem's node table and distances, the constants that
    scale its times and scores (the benchmark's, kept for every edited day), and the model's initial LSTM state. It pairs the two, so it belongs to neither."""
    nodes, distances = instance.load(region)
    description = json.loads(model_path.with_suffix(".json").read_text())
    problem = {"nodes": nodes.flatten().tolist(), "dist": distances.flatten().tolist(),
               "h0": description["h0"], "c0": description["c0"], "scale": rules.scale(nodes)}
    path.write_text(json.dumps(problem))
    return path


if __name__ == "__main__":
    for region in official.REGIONS:
        path = pointer_network.export(region, OUT / f"optw_{region}.onnx")
        write_problem(region, path, OUT / f"problem_{region}.json")
        print(f"saved build/{path.name} ({path.stat().st_size / 1024:.0f} KB)")
    rules.export(OUT / "state.onnx")
    print("saved build/state.onnx")
