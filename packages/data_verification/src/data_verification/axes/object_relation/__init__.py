"""Object Relation axis: has every placement of one object relative to another been demonstrated?

Object Poses checks each object's start area on its own. Its cells can all be filled while the two objects never
start side by side, which is where a gripper takes both or cannot get in. This axis checks the offset between two
start positions, optionally only for the instructions that select an object (target x distractor).

Files:
  ontology.ttl        ObjectRelationAxis, RelativePositionRequirement, OffsetAreaConfiguration, derived counts and placements
  shapes.ttl          SHACL rules on the spec
  rollout_shapes.ttl  (no further rules)
  coverage.py         offset per episode, per-cell counts (verify) and run placements (compare)
"""

from __future__ import annotations

from rdflib import Graph, URIRef

from ...graph import CP
from ...spec_template import todo_fields
from ...verifier import AxisCheck, AxisComparison, Verifier
from .coverage import check_object_relation, compare_object_relation, requirements


def _owner(spec: Graph, node) -> str | None:
    req = node if (node, None, CP.RelativePositionRequirement) in spec else spec.value(None, CP.hasOffsetArea, node)
    names = [spec.value(spec.value(req, p), CP.name) for p in (CP.hasTaskObject, CP.relativeTo)] if req is not None else [None]
    return None if None in names else f"{names[0]} relative to {names[1]}"


class ObjectRelationVerifier(Verifier):
    name = "object_relation"
    axis_class = CP.ObjectRelationAxis
    package = __name__

    def spec_errors(self, spec: Graph) -> list[str]:
        if not any(spec.subjects(None, CP.ObjectRelationAxis)):
            return []
        todo = todo_fields(spec, lambda n: _owner(spec, n))
        if todo:
            return ["Spec still has TODO values: " + ", ".join(todo)]
        errors = []
        for area in spec.subjects(None, CP.OffsetAreaConfiguration):
            values = [spec.value(area, CP[f]) for f in ("areaXMin", "areaXMax", "areaYMin", "areaYMax")]
            if None in values:
                continue  # SHACL reports missing bounds
            try:
                x0, x1, y0, y1 = (float(v.toPython()) for v in values)
            except (TypeError, ValueError):
                errors.append(f"{_owner(spec, area) or area}: offset bounds must be numbers")
                continue
            if not (x0 < x1 and y0 < y1):
                errors.append(f"{_owner(spec, area) or area}: empty offset area x {x0}..{x1}, y {y0}..{y1}")
        if not any(spec.subjects(None, CP.RelativePositionRequirement)):
            errors.append("Spec declares no cp:RelativePositionRequirement; nothing to check")
        return sorted(errors)

    def dataset_errors(self, graph: Graph, dataset: URIRef) -> list[str]:
        recorded = {str(n) for n in graph.objects(dataset, CP.recordedObject)}
        needed = {n for r in requirements(graph, dataset) for n in (r.obj, r.ref)}
        return [f"Dataset has no 'object_position.{name}' column, which the Object Relation spec requires" for name in sorted(needed - recorded)]

    def check(self, graph: Graph, dataset: URIRef) -> AxisCheck:
        return check_object_relation(graph, dataset, self.name)

    def compare(self, graph: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef) -> AxisComparison:
        return compare_object_relation(graph, rollout, dataset, comparison, self.name)
