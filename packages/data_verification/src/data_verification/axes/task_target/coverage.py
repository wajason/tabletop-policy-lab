"""Task Target axis: target episodes per (object, cell) in the dataset, and the rollout runs' (target, cell).

The target of an episode (or run) is the requirement whose cp:targetPhrase its task text (or
instruction) contains, as whole words, case-insensitive; when several phrases of different
requirements appear, the longest phrase wins. With none, the episode has no recognized target and is
not counted. The target's initial position (object_position.<name>) is placed on the requirement's
grid; positions outside the area are reported, not counted. A cell is covered when it holds at least
minEpisodesPerCell target episodes. A finished rollout run is covered on this axis when its target is
recognized and starts in a covered cell of that target's grid.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal

from rdflib import RDF, XSD, Graph, Literal, URIRef

from ...graph import CP, index_literal
from ...grid import cell_edge, dec, lattice_index
from ...verifier import AxisCheck, AxisComparison, Finding, ReportTable, pct, rate
from ..object_property.coverage import contains_phrase

REQUIREMENTS_QUERY = """
SELECT ?req ?name ?x0 ?x1 ?y0 ?y1 ?nx ?ny ?min WHERE {
    ?dataset cp:hasGeneralizationAxis ?axis .
    ?axis a cp:TaskTargetAxis ; cp:hasRequirement ?req .
    ?req a cp:TargetPositionRequirement ; cp:hasTaskObject ?obj ; cp:minEpisodesPerCell ?min ; cp:hasTargetArea ?area .
    ?obj cp:name ?name .
    ?area cp:areaXMin ?x0 ; cp:areaXMax ?x1 ; cp:areaYMin ?y0 ; cp:areaYMax ?y1 ; cp:numCellW ?nx ; cp:numCellH ?ny .
}
"""

PHRASES_QUERY = "SELECT ?phrase WHERE { ?req cp:targetPhrase ?phrase . }"

EPISODES_QUERY = """
SELECT ?index ?text ?name ?x ?y WHERE {
    ?dataset cp:hasEpisode ?episode .
    ?episode cp:index ?index .
    OPTIONAL { ?episode cp:taskDescription ?text }
    OPTIONAL { ?episode cp:hasTaskObject ?obj . ?obj cp:name ?name ; cp:hasPosition ?p . ?p cp:positionX ?x ; cp:positionY ?y . }
}
"""

RUNS_QUERY = """
SELECT ?run ?index ?status ?text ?name ?x ?y WHERE {
    ?rollout cp:hasRun ?run .
    ?run cp:index ?index ; cp:status ?status .
    FILTER (?status IN ("succeeded", "failed"))
    OPTIONAL { ?run cp:taskDescription ?text }
    OPTIONAL { ?run cp:hasTaskObject ?obj . ?obj cp:name ?name ; cp:hasPosition ?p . ?p cp:positionX ?x ; cp:positionY ?y . }
}
"""

NO_TARGET = "(no target)"


@dataclass
class TargetRequirement:
    iri: URIRef
    obj: str
    phrases: list[str]
    x0: Decimal
    x1: Decimal
    y0: Decimal
    y1: Decimal
    nx: int
    ny: int
    min_episodes: int

    def cell(self, x: Decimal, y: Decimal) -> tuple[int, int]:
        """Lattice indices (i, j) of a position; inside the area when 0 <= i < nx and 0 <= j < ny."""
        return lattice_index(x, self.x0, self.x1, self.nx), lattice_index(y, self.y0, self.y1, self.ny)

    def inside(self, i: int, j: int) -> bool:
        return 0 <= i < self.nx and 0 <= j < self.ny

    def cell_ranges(self, i: int, j: int) -> tuple[tuple[float, float], tuple[float, float]]:
        return ((float(cell_edge(self.x0, self.x1, self.nx, i)), float(cell_edge(self.x0, self.x1, self.nx, i + 1))),
                (float(cell_edge(self.y0, self.y1, self.ny, j)), float(cell_edge(self.y0, self.y1, self.ny, j + 1))))


def requirements(graph: Graph, dataset: URIRef) -> list[TargetRequirement]:
    reqs = []
    for row in graph.query(REQUIREMENTS_QUERY, initNs={"cp": CP}, initBindings={"dataset": dataset}):
        try:
            x0, x1, y0, y1 = (dec(v) for v in (row.x0, row.x1, row.y0, row.y1))
            nx, ny, minimum = int(row.nx), int(row.ny), int(row["min"])
        except (TypeError, ValueError, ArithmeticError):
            continue  # the SHACL shapes report malformed values
        if not (x0 < x1 and y0 < y1 and nx >= 1 and ny >= 1):
            continue
        phrases = sorted({str(r.phrase) for r in graph.query(PHRASES_QUERY, initNs={"cp": CP}, initBindings={"req": row.req})})
        reqs.append(TargetRequirement(row.req, str(row.name), phrases, x0, x1, y0, y1, nx, ny, minimum))
    return sorted(reqs, key=lambda r: r.obj)


def required_objects(graph: Graph, dataset: URIRef) -> set[str]:
    return {r.obj for r in requirements(graph, dataset)}


def classify_target(reqs: list[TargetRequirement], text: str | None) -> TargetRequirement | None:
    """The requirement whose phrase ``text`` contains (the longest phrase over all requirements), or None."""
    if not text:
        return None
    best, best_len = None, -1
    for req in reqs:
        for phrase in req.phrases:
            if len(phrase) > best_len and contains_phrase(text, phrase):
                best, best_len = req, len(phrase)
    return best


def _items(graph: Graph, query: str, binding: dict) -> dict[int, dict]:
    """index -> {"text", "node", "status", "positions": {name: (x, y)}} from EPISODES_QUERY or RUNS_QUERY."""
    items: dict[int, dict] = {}
    for row in graph.query(query, initNs={"cp": CP}, initBindings=binding):
        item = items.setdefault(int(row["index"]), {"text": None, "positions": {}, "node": row.get("run"),
                                                     "status": None if row.get("status") is None else str(row.status)})
        if row.text is not None:
            item["text"] = str(row.text)
        if row.name is not None and row.x is not None and row.y is not None:
            item["positions"][str(row.name)] = (dec(row.x), dec(row.y))
    return items


# ---- Dataset check -----------------------------------------------------------------


@dataclass
class TargetCoverage:
    req: TargetRequirement
    counts: list[list[int]]
    """counts[j][i]: target episodes starting in column i (x), row j (y)."""
    target_episodes: int
    outside: int

    @property
    def cells_covered(self) -> int:
        return sum(n >= self.req.min_episodes for row in self.counts for n in row)

    @property
    def cells_total(self) -> int:
        return self.req.nx * self.req.ny


@dataclass
class TaskTargetCheck(AxisCheck):
    coverage: list[TargetCoverage] = field(default_factory=list)
    no_target: int = 0
    episodes: int = 0

    def lines(self) -> list[str]:
        lines = []
        for t in self.coverage:
            r = t.req
            lines.append(
                f"[{r.obj} as target] {t.target_episodes} episodes ({', '.join(repr(p) for p in r.phrases)}); "
                f"x={float(r.x0):.3f}..{float(r.x1):.3f}  y={float(r.y0):.3f}..{float(r.y1):.3f}  "
                f"covered {t.cells_covered}/{t.cells_total} cells (>= {r.min_episodes} each)"
                + (f"; {t.outside} started outside the area" if t.outside else "")
            )
        if self.no_target:
            lines.append(f"{NO_TARGET}: {self.no_target}/{self.episodes} episodes name none of the listed targets")
        lines.append("")
        return lines

    def tables(self) -> list[ReportTable]:
        rows = [
            [t.req.obj, ", ".join(t.req.phrases), str(t.target_episodes), f"{t.req.nx} x {t.req.ny}", f">= {t.req.min_episodes}",
             f"{t.cells_covered}/{t.cells_total}", "met" if t.cells_covered == t.cells_total else "NOT met"]
            for t in self.coverage
        ]
        notes = [f"{self.no_target}/{self.episodes} episodes name none of the listed targets"] if self.no_target else []
        return [ReportTable("Task Target: target episodes per cell", ["Target", "Phrases", "Episodes", "Grid", "Per cell", "Cells covered", "Status"], rows, notes)] if rows else []


def check_task_target(graph: Graph, dataset: URIRef, axis: str) -> TaskTargetCheck:
    reqs = requirements(graph, dataset)
    episodes = _items(graph, EPISODES_QUERY, {"dataset": dataset})
    result = TaskTargetCheck(axis, episodes=len(episodes))
    per_req: dict[URIRef, Counter] = {r.iri: Counter() for r in reqs}
    n_target: Counter = Counter()
    outside: dict[URIRef, list[int]] = {r.iri: [] for r in reqs}
    missing: dict[URIRef, list[int]] = {r.iri: [] for r in reqs}
    no_target = []
    for index, item in sorted(episodes.items()):
        req = classify_target(reqs, item["text"])
        if req is None:
            no_target.append(index)
            continue
        n_target[req.iri] += 1
        pos = item["positions"].get(req.obj)
        if pos is None:
            missing[req.iri].append(index)
            continue
        i, j = req.cell(*pos)
        if req.inside(i, j):
            per_req[req.iri][(i, j)] += 1
        else:
            outside[req.iri].append(index)
    result.no_target = len(no_target)
    for req in reqs:
        counts = [[per_req[req.iri][(i, j)] for i in range(req.nx)] for j in range(req.ny)]
        result.coverage.append(TargetCoverage(req, counts, n_target[req.iri], len(outside[req.iri])))
        for j in range(req.ny):
            for i in range(req.nx):
                n = counts[j][i]
                node = URIRef(f"{req.iri}/target_cell/{j * req.nx + i}")
                for p, o in ((RDF.type, CP.TargetCellCount), (CP.cellI, Literal(i, datatype=XSD.integer)),
                             (CP.cellJ, Literal(j, datatype=XSD.integer)), (CP.episodeCount, index_literal(n))):
                    result.derived.add((node, p, o))
                result.derived.add((req.iri, CP.hasTargetCellCount, node))
                if n < req.min_episodes:
                    (xa, xb), (ya, yb) = req.cell_ranges(i, j)
                    result.findings.append(Finding(
                        "Violation",
                        f"target '{req.obj}' cell (i={i}, j={j}) x=[{xa:g}, {xb:g}] y=[{ya:g}, {yb:g}] has {n} target episode(s); "
                        f"needs at least {req.min_episodes}",
                        [str(node)], axis))
        if outside[req.iri]:
            result.findings.append(Finding(
                "Warning", f"target '{req.obj}' started outside its target area in {len(outside[req.iri])} episode(s); they do not count",
                [f"{dataset}/episode/{i}" for i in outside[req.iri]], axis))
        if missing[req.iri]:
            result.findings.append(Finding(
                "Violation", f"target '{req.obj}' has no recorded initial position (object_position.{req.obj}) in "
                f"{len(missing[req.iri])} episode(s)", [f"{dataset}/episode/{i}" for i in missing[req.iri]], axis))
    if no_target:
        result.findings.append(Finding(
            "Warning", f"{len(no_target)} episode(s) name none of the spec's targets ({', '.join(p for r in reqs for p in r.phrases)}); "
            "they do not count", [f"{dataset}/episode/{i}" for i in no_target], axis))
    result.coverage.sort(key=lambda t: t.req.obj)
    return result


# ---- Rollout comparison ------------------------------------------------------------


@dataclass
class TargetRuns:
    label: str
    runs_covered: int = 0
    succ_covered: int = 0
    runs_uncovered: int = 0
    succ_uncovered: int = 0
    uncovered_cells: Counter = field(default_factory=Counter)
    """(i, j) -> runs that started in that uncovered (or outside) cell."""


@dataclass
class TaskTargetComparison(AxisComparison):
    targets: dict[str, TargetRuns] = field(default_factory=dict)
    reqs: dict[str, TargetRequirement] = field(default_factory=dict)
    counts: dict[str, Counter] = field(default_factory=dict)
    cell_runs: dict[str, Counter] = field(default_factory=dict)
    cell_successes: dict[str, Counter] = field(default_factory=dict)
    """Target -> (i, j) -> rollout runs (successes) that started there, for the figures; cells outside the area included."""

    def _summary(self) -> tuple[int, int, int, int]:
        rc = sum(t.runs_covered for t in self.targets.values())
        sc = sum(t.succ_covered for t in self.targets.values())
        ru = sum(t.runs_uncovered for t in self.targets.values())
        su = sum(t.succ_uncovered for t in self.targets.values())
        return rc, sc, ru, su

    def lines(self) -> list[str]:
        lines = ["[task target] per target: rollout successes / runs, covered (target, cell) vs not"]
        for name, t in self.targets.items():
            lines.append(f"  {name:<14} covered {rate(t.succ_covered, t.runs_covered)}   not covered {rate(t.succ_uncovered, t.runs_uncovered)}")
        rc, sc, ru, su = self._summary()
        lines.append(f"  covered: {rc}/{rc + ru} runs ({pct(rc, rc + ru)})\n  success: {rate(sc, rc)} covered vs {rate(su, ru)} not covered")
        lines.append("")
        return lines

    def tables(self) -> list[ReportTable]:
        rows = [[name, rate(t.succ_covered, t.runs_covered), rate(t.succ_uncovered, t.runs_uncovered)] for name, t in self.targets.items()]
        rc, sc, ru, su = self._summary()
        notes = [f"covered: {rc}/{rc + ru} runs ({pct(rc, rc + ru)}); success {rate(sc, rc)} covered vs {rate(su, ru)} not covered"]
        return [ReportTable("Task Target: rollout runs by target", ["Target", "Covered (target, cell)", "Not covered"], rows, notes)]

    def hint_lines(self) -> list[str]:
        lines = []
        for name, t in self.targets.items():
            req = self.reqs.get(name)
            for (i, j), runs in sorted(t.uncovered_cells.items()):
                if req is None:
                    lines.append(f"  {runs} run(s) named no listed target; add its phrase to the spec")
                    continue
                if not req.inside(i, j):
                    lines.append(f"  target '{name}': {runs} run(s) started outside the target area at cell (i={i}, j={j}); widen the area")
                    continue
                (xa, xb), (ya, yb) = req.cell_ranges(i, j)
                have = self.counts.get(name, Counter())[(i, j)]
                lines.append(f"  target '{name}': record episodes with it as the target starting in x=[{xa:g}, {xb:g}] y=[{ya:g}, {yb:g}] "
                             f"(has {have}, needs {req.min_episodes}; {runs} run(s) started there)")
        return (["Task Target: what to record next:", *lines, ""]) if lines else []


def compare_task_target(graph: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef, axis: str) -> TaskTargetComparison:
    result = TaskTargetComparison(axis, {})
    reqs = requirements(graph, dataset)
    if not reqs:
        result.errors.append("The spec has no well-formed target position requirement; nothing to compare")
        return result
    result.reqs = {r.obj: r for r in reqs}
    episodes = _items(graph, EPISODES_QUERY, {"dataset": dataset})
    for req in reqs:
        result.counts[req.obj], result.cell_runs[req.obj], result.cell_successes[req.obj] = Counter(), Counter(), Counter()
        result.targets[req.obj] = TargetRuns(req.obj)
    for item in episodes.values():
        req = classify_target(reqs, item["text"])
        pos = item["positions"].get(req.obj) if req else None
        if req is not None and pos is not None:
            i, j = req.cell(*pos)
            if req.inside(i, j):
                result.counts[req.obj][(i, j)] += 1
    result.targets[NO_TARGET] = TargetRuns(NO_TARGET)
    runs = _items(graph, RUNS_QUERY, {"rollout": rollout})
    for index, item in sorted(runs.items()):
        succeeded = item["status"] == "succeeded"
        req = classify_target(reqs, item["text"])
        pos = item["positions"].get(req.obj) if req else None
        cell, covered = None, False
        if req is not None and pos is not None:
            cell = req.cell(*pos)
            covered = req.inside(*cell) and result.counts[req.obj][cell] >= req.min_episodes
            result.cell_runs[req.obj][cell] += 1
            result.cell_successes[req.obj][cell] += succeeded
        group = result.targets[req.obj if req else NO_TARGET]
        if covered:
            group.runs_covered += 1
            group.succ_covered += succeeded
        else:
            group.runs_uncovered += 1
            group.succ_uncovered += succeeded
            group.uncovered_cells[cell or (-1, -1)] += 1
        result.run_covered[index] = covered
        node = item["node"]
        placement = URIRef(f"{comparison}/target/{str(node).rsplit('/', 1)[-1]}")
        result.derived.add((comparison, CP.hasPlacement, placement))
        for p, o in ((RDF.type, CP.TargetPlacement), (CP.ofRun, node), (CP.covered, Literal(covered))):
            result.derived.add((placement, p, o))
        if req is not None:
            result.derived.add((placement, CP.ofTarget, req.iri))
        if cell is not None:
            result.derived.add((placement, CP.cellI, Literal(cell[0], datatype=XSD.integer)))
            result.derived.add((placement, CP.cellJ, Literal(cell[1], datatype=XSD.integer)))
    if not result.targets[NO_TARGET].runs_uncovered:
        del result.targets[NO_TARGET]
    else:
        result.findings.append(Finding("Warning", f"{result.targets[NO_TARGET].runs_uncovered} run(s) named none of the spec's targets",
                                       [str(rollout)], axis))
    rc, sc, ru, su = result._summary()
    if ru:
        result.findings.append(Finding("Warning", f"{ru} run(s) had a (target, cell) the dataset does not cover ({su} succeeded)",
                                       [str(rollout)], axis))
    return result
