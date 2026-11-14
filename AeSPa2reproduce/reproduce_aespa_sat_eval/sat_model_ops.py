"""Model operations used by the current SAT AeSPa bridge for comparison."""

import ast
from pathlib import Path

import torch


def initial_image(magnitude, phase):
    return torch.polar(magnitude, phase)


def coil_combine(image, cmap):
    magnitude = torch.sqrt(torch.sum(torch.abs(image) ** 2, dim=0))
    phase = torch.angle(torch.sum(image * torch.conj(cmap), dim=0))
    return torch.polar(magnitude, phase)


def aksm_tv_input(image):
    return torch.abs(image)


def detect_sat_bridge_protocol(bridge_path):
    """Identify the three model operations relevant to this comparison."""
    source = Path(bridge_path).read_text(encoding="utf-8-sig")
    tree = ast.parse(source)
    functions = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    try:
        combine = next(
            node.value for node in ast.walk(functions["_coil_combine"])
            if isinstance(node, ast.Return)
        )
        assignments = {}
        for node in ast.walk(functions["reconstruct"]):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        assignments.setdefault(target.id, node.value)
        initial = assignments["initial"]
        aksm_loss = assignments["aksm_loss"]
        tv_input = aksm_loss.args[0]
    except (KeyError, StopIteration, AttributeError, IndexError) as exc:
        raise RuntimeError("Cannot identify SAT bridge model operations") from exc

    def is_call(node, owner, name):
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == owner
            and node.func.attr == name
        )

    if (
        is_call(combine, "torch", "polar")
        and is_call(initial, "torch", "polar")
        and is_call(tv_input, "torch", "abs")
    ):
        return "sat"
    if (
        is_call(combine, "torch", "complex")
        and is_call(initial, "torch", "complex")
        and isinstance(tv_input, ast.Name)
        and tv_input.id == "attended_image"
    ):
        return "upstream"
    return "mixed"
