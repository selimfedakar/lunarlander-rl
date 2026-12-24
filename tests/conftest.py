"""Shared test setup: make src/ importable and keep CPU usage light."""
import argparse
import ast
import os
import sys

import pytest
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

torch.set_num_threads(1)


def build_cli_parser(script_name):
    """Rebuild the argparse parser defined in a script's __main__ block.

    The scripts define their parser inline under `if __name__ == "__main__":`, so
    we extract the parser-building statements (everything except the final
    `train(...)` call) and execute them. This keeps the tests in sync with the
    real CLI defaults, including flags added later, without running training.
    """
    path = os.path.join(SRC_DIR, script_name)
    with open(path) as f:
        tree = ast.parse(f.read(), filename=path)
    main_block = None
    for node in tree.body:
        if (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
                and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__"):
            main_block = node
    assert main_block is not None, f"no __main__ block in {script_name}"
    stmts = [s for s in main_block.body
             if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
                     and isinstance(s.value.func, ast.Name) and s.value.func.id == "train")]
    module = ast.Module(body=stmts, type_ignores=[])
    ns = {"argparse": argparse}
    exec(compile(module, path, "exec"), ns)
    return ns["p"]


@pytest.fixture
def dqn_args(tmp_path):
    """Factory returning a CLI-equivalent args namespace for dqn_scratch.train()."""
    parser = build_cli_parser("dqn_scratch.py")

    def make(*argv):
        return parser.parse_args(["--out-dir", str(tmp_path), *argv])

    return make
