"""Task Target axis (target object x initial position): has every candidate object been the target, wherever it starts?

Added for language-conditioned tasks in which the instruction selects one of several objects
(the instructed pick HCIS-ToyColorPick-SingleArm-v0). Object Poses checks where objects start and
Object Properties checks how they are named, each on its own; this axis checks the joint factor:
for each target object, target episodes per cell of its starting area.

Files:
  ontology.ttl        TaskTargetAxis, TargetPositionRequirement, TargetAreaConfiguration, derived counts and placements
  shapes.ttl          SHACL rules on the spec and the dataset (requirement well-formed, task text present)
  rollout_shapes.ttl  SHACL rules on a rollout (every finished run has its instruction)
  coverage.py         target per episode (from the task text), per-cell counts (verify) and run placements (compare)
"""

from __future__ import annotations

from rdflib import Graph, URIRef

from ...graph import CP
from ...spec_template import todo_fields
from ...verifier import AxisCheck, AxisComparison, Verifier
from .coverage import check_task_target, compare_task_target, required_objects


def _owner(spec: Graph, node) -> str | None:
    req = node if (node, None, CP.TargetPositionRequirement) in spec else spec.value(None, CP.hasTargetArea, node)
    obj = spec.value(req, CP.hasTaskObject) if req is not None else None
    name = spec.value(obj, CP.name) if obj is not None else None
    return None if name is None else f"{name} target"


class TaskTargetVerifier(Verifier):
    name = "task_target"
    axis_class = CP.TaskTargetAxis
    package = __name__

    def spec_errors(self, spec: Graph) -> list[str]:
        if not any(spec.subjects(None, CP.TaskTargetAxis)):
            return []
        todo = todo_fields(spec, lambda n: _owner(spec, n))
        if todo:
            return ["Spec still has TODO values: " + ", ".join(todo)]
        errors = []
        for area in spec.subjects(None, CP.TargetAreaConfiguration):
            values = [spec.value(area, CP[f]) for f in ("areaXMin", "areaXMax", "areaYMin", "areaYMax")]
            if None in values:
                continue  # SHACL reports missing bounds
            try:
                x0, x1, y0, y1 = (float(v.toPython()) for v in values)
            except (TypeError, ValueError):
                errors.append(f"{_owner(spec, area) or area}: area bounds must be numbers")
                continue
            if not (x0 < x1 and y0 < y1):
                errors.append(f"{_owner(spec, area) or area}: empty area x {x0}..{x1}, y {y0}..{y1}")
        if not any(spec.subjects(None, CP.TargetPositionRequirement)):
            errors.append("Spec declares no cp:TargetPositionRequirement; nothing to check")
        return sorted(errors)

    def dataset_errors(self, graph: Graph, dataset: URIRef) -> list[str]:
        recorded = {str(n) for n in graph.objects(dataset, CP.recordedObject)}
        return [
            f"Dataset has no 'object_position.{name}' column, which the Task Target spec requires"
            for name in sorted(required_objects(graph, dataset) - recorded)
        ]

    def check(self, graph: Graph, dataset: URIRef) -> AxisCheck:
        return check_task_target(graph, dataset, self.name)

    def compare(self, graph: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef) -> AxisComparison:
        return compare_task_target(graph, rollout, dataset, comparison, self.name)
