"""Regression guard: partie5's Optuna plots need plotly + kaleido declared.

``part5_hyperparameter_tuning.py`` imports
``from optuna.visualization import plot_optimization_history,
plot_param_importances`` (the Plotly backend -- optuna does not bundle
plotly) and saves the figures with ``fig.write_image(...png)``, which
requires kaleido. Neither was declared in ``pyproject.toml``, so in a
fresh ``uv sync`` environment both figures silently failed inside their
``try/except`` blocks and only the matplotlib fallback was produced.

Stdlib only; runnable with unittest or pytest.
"""

import re
import unittest
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    tomllib = None

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _declared_dependencies():
    text = PYPROJECT.read_text(encoding="utf-8")
    if tomllib is not None:
        return tomllib.loads(text)["project"]["dependencies"]
    # Fallback: quoted strings inside the dependencies list.
    block = re.search(r"dependencies\s*=\s*\[(.*?)\]", text, re.S).group(1)
    return re.findall(r'"([^"]+)"', block)


def _floor_version(dependencies, name):
    """Return the >= floor of `name` as a tuple, or None if undeclared."""
    for dep in dependencies:
        match = re.match(rf"{re.escape(name)}\s*>=\s*([0-9][0-9A-Za-z.]*)", dep)
        if match:
            return tuple(int(part) for part in match.group(1).split("."))
    return None


class TestOptunaVisualizationDeps(unittest.TestCase):
    def test_plotly_declared_for_optuna_visualization(self):
        # kaleido>=1.0 requires plotly>=6.1.1, so the floor must reach it.
        floor = _floor_version(_declared_dependencies(), "plotly")
        self.assertIsNotNone(floor, "plotly is not declared in pyproject.toml")
        self.assertGreaterEqual(floor, (6, 1, 1))

    def test_kaleido_declared_for_write_image(self):
        floor = _floor_version(_declared_dependencies(), "kaleido")
        self.assertIsNotNone(floor, "kaleido is not declared in pyproject.toml")
        self.assertGreaterEqual(floor, (1, 0, 0))


if __name__ == "__main__":
    unittest.main()
