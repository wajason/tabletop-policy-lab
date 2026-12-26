"""Object Relation axis: episodes per cell of the offset between two objects' start positions.

The offset is object minus reference, in metres along the axes of the env frame. Offsets outside the rectangle are
reported, not counted. With cp:minDistance, cells in which every offset is shorter than that distance are not required: the
task never starts that way. A finished rollout run is covered on this axis when, for every requirement that applies to it
(cp:whenTextContains), its offset lies in a cell that holds at least minEpisodesPerCell episodes.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from math import hypot

from rdflib import RDF, XSD, Graph, Literal, URIRef

from ...graph import CP, index_literal
from ...grid import dec
from ...verifier import AxisCheck, AxisComparison, Finding, ReportTable, pct, rate
from ..object_property.coverage import contains_phrase
from ..task_target.coverage import EPISODES_QUERY, RUNS_QUERY, TargetRequirement, _items

REQUIREMENTS_QUERY = """
SELECT ?req ?name ?ref ?x0 ?x1 ?y0 ?y1 ?nx ?ny ?min ?dist WHERE {
    ?dataset cp:hasGeneralizationAxis ?axis .
    ?axis a cp:ObjectRelationAxis ; cp:hasRequirement ?req .
    ?req a cp:RelativePositionRequirement ; cp:hasTaskObject ?obj ; cp:relativeTo ?other ; cp:minEpisodesPerCell ?min ; cp:hasOffsetArea ?area .
    ?obj cp:name ?name . ?other cp:name ?ref .
    ?area cp:areaXMin ?x0 ; cp:areaXMax ?x1 ; cp:areaYMin ?y0 ; cp:areaYMax ?y1 ; cp:numCellW ?nx ; cp:numCellH ?ny .
    OPTIONAL { ?area cp:minDistance ?dist }
}
"""


@dataclass
class RelationRequirement(TargetRequirement):  # same rectangle and grid; phrases = cp:whenTextContains
    ref: str = ""
    min_distance: float = 0.0

    @property
    def label(self) -> str:
        return f"{self.obj} - {self.ref}" + (f" ({' / '.join(self.phrases)})" if self.phrases else "")

    def applies(self, text: str | None) -> bool:
        return not self.phrases or (text is not None and any(contains_phrase(text, p) for p in self.phrases))

    def possible(self, i: int, j: int) -> bool:
        """False when even the corner of the cell farthest from zero is closer than cp:minDistance."""
        xs, ys = self.cell_ranges(i, j)
        return hypot(max(map(abs, xs)), max(map(abs, ys))) >= self.min_distance

    def offset_cell(self, positions: dict) -> tuple[int, int] | None:
        """Cell of the start offset (may lie outside the grid), or None without both positions."""
        a, b = positions.get(self.obj), positions.get(self.ref)
        return None if a is None or b is None else self.cell(a[0] - b[0], a[1] - b[1])


def requirements(graph: Graph, dataset: URIRef) -> list[RelationRequirement]:
    reqs = []
    for row in graph.query(REQUIREMENTS_QUERY, initNs={"cp": CP}, initBindings={"dataset": dataset}):
        try:
            x0, x1, y0, y1 = (dec(v) for v in (row.x0, row.x1, row.y0, row.y1))
            nx, ny, minimum = int(row.nx), int(row.ny), int(row["min"])
            distance = float(row.dist) if row.dist is not None else 0.0
        except (TypeError, ValueError, ArithmeticError):
            continue  # the SHACL shapes report malformed values
        if x0 < x1 and y0 < y1 and nx >= 1 and ny >= 1:
            phrases = sorted(str(p) for p in graph.objects(row.req, CP.whenTextContains))
            reqs.append(RelationRequirement(row.req, str(row.name), phrases, x0, x1, y0, y1, nx, ny, minimum, str(row.ref), distance))
    return sorted(reqs, key=lambda r: r.label)


def _count(req: RelationRequirement, episodes: dict[int, dict]) -> tuple[Counter, list[int], list[int]]:
    """(episodes per cell inside the grid, episodes outside it, episodes without positions)."""
    cells, outside, missing = Counter(), [], []
    for index, item in sorted(episodes.items()):
        if not req.applies(item["text"]):
            continue
        cell = req.offset_cell(item["positions"])
        if cell is None:
            missing.append(index)
        elif req.inside(*cell):
            cells[cell] += 1
        else:
            outside.append(index)
    return cells, outside, missing


@dataclass
class RelationCoverage:
    req: RelationRequirement
    counts: list[list[int]]
    """counts[j][i]: episodes with an offset in column i (x), row j (y)."""
    outside: int

    @property
    def required(self) -> list[int]:
        """Episodes in every cell that can occur."""
        return [n for j, row in enumerate(self.counts) for i, n in enumerate(row) if self.req.possible(i, j)]

    @property
    def cells_covered(self) -> int:
        return sum(n >= self.req.min_episodes for n in self.required)

    @property
    def cells_total(self) -> int:
        return len(self.required)


@dataclass
class ObjectRelationCheck(AxisCheck):
    coverage: list[RelationCoverage] = field(default_factory=list)

    def lines(self) -> list[str]:
        out = []
        for c in self.coverage:
            r = c.req
            out.append(f"[{r.label}] dx={float(r.x0):.3f}..{float(r.x1):.3f}  dy={float(r.y0):.3f}..{float(r.y1):.3f}  covered "
                       f"{c.cells_covered}/{c.cells_total} cells (>= {r.min_episodes} each; fewest {min(c.required, default=0)})"
                       + (f"; {r.nx * r.ny - c.cells_total} not possible below {r.min_distance:g} m" if c.cells_total < r.nx * r.ny else "")
                       + (f"; {c.outside} outside the rectangle" if c.outside else ""))
        return [*out, ""]

    def tables(self) -> list[ReportTable]:
        rows = [[c.req.label, f"{c.req.nx} x {c.req.ny}", f">= {c.req.min_episodes}", str(min(c.required, default=0)),
                 f"{c.cells_covered}/{c.cells_total}", "met" if c.cells_covered == c.cells_total else "NOT met"] for c in self.coverage]
        return [ReportTable("Object Relation: episodes per start offset", ["Offset", "Grid", "Per cell", "Fewest", "Cells covered", "Status"], rows, [])] if rows else []


def check_object_relation(graph: Graph, dataset: URIRef, axis: str) -> ObjectRelationCheck:
    result = ObjectRelationCheck(axis)
    episodes = _items(graph, EPISODES_QUERY, {"dataset": dataset})
    for req in requirements(graph, dataset):
        cells, outside, missing = _count(req, episodes)
        result.coverage.append(RelationCoverage(req, [[cells[(i, j)] for i in range(req.nx)] for j in range(req.ny)], len(outside)))
        for j in range(req.ny):
            for i in range(req.nx):
                n, node = cells[(i, j)], URIRef(f"{req.iri}/offset_cell/{j * req.nx + i}")
                for p, o in ((RDF.type, CP.OffsetCellCount), (CP.cellI, Literal(i, datatype=XSD.integer)),
                             (CP.cellJ, Literal(j, datatype=XSD.integer)), (CP.episodeCount, index_literal(n))):
                    result.derived.add((node, p, o))
                result.derived.add((req.iri, CP.hasOffsetCellCount, node))
                if n < req.min_episodes and req.possible(i, j):
                    (xa, xb), (ya, yb) = req.cell_ranges(i, j)
                    result.findings.append(Finding(
                        "Violation", f"offset {req.label} cell (i={i}, j={j}) dx=[{xa:g}, {xb:g}] dy=[{ya:g}, {yb:g}] has {n} episode(s); "
                        f"needs at least {req.min_episodes}", [str(node)], axis))
        if missing:
            result.findings.append(Finding("Violation", f"offset {req.label}: no recorded start positions in {len(missing)} episode(s)",
                                           [f"{dataset}/episode/{i}" for i in missing], axis))
        if outside:
            result.findings.append(Finding("Warning", f"offset {req.label} lies outside its rectangle in {len(outside)} episode(s); they do not count",
                                           [f"{dataset}/episode/{i}" for i in outside], axis))
    return result


@dataclass
class RelationRuns:
    runs_covered: int = 0
    succ_covered: int = 0
    runs_uncovered: int = 0
    succ_uncovered: int = 0
    uncovered_cells: Counter = field(default_factory=Counter)


@dataclass
class ObjectRelationComparison(AxisComparison):
    relations: dict[str, RelationRuns] = field(default_factory=dict)
    reqs: dict[str, RelationRequirement] = field(default_factory=dict)
    counts: dict[str, Counter] = field(default_factory=dict)
    cell_runs: dict[str, Counter] = field(default_factory=dict)
    cell_successes: dict[str, Counter] = field(default_factory=dict)

    def lines(self) -> list[str]:
        out = ["[object relation] rollout successes / runs, offset covered vs not"]
        out += [f"  {n:<24} covered {rate(t.succ_covered, t.runs_covered)}   not covered {rate(t.succ_uncovered, t.runs_uncovered)}" for n, t in self.relations.items()]
        k, n = sum(self.run_covered.values()), len(self.run_covered)
        return [*out, f"  every offset covered: {k}/{n} runs ({pct(k, n)})", ""]

    def tables(self) -> list[ReportTable]:
        rows = [[n, rate(t.succ_covered, t.runs_covered), rate(t.succ_uncovered, t.runs_uncovered)] for n, t in self.relations.items()]
        k, n = sum(self.run_covered.values()), len(self.run_covered)
        return [ReportTable("Object Relation: rollout runs by start offset", ["Offset", "Covered", "Not covered"], rows, [f"every offset covered: {k}/{n} runs ({pct(k, n)})"])]

    def hint_lines(self) -> list[str]:
        lines = []
        for name, t in self.relations.items():
            req = self.reqs[name]
            for cell, runs in sorted(t.uncovered_cells.items()):
                if not req.inside(*cell):
                    lines.append(f"  {name}: {runs} run(s) started outside the rectangle at cell (i={cell[0]}, j={cell[1]}); widen it")
                    continue
                (xa, xb), (ya, yb) = req.cell_ranges(*cell)
                lines.append(f"  {name}: record episodes with dx=[{xa:g}, {xb:g}] dy=[{ya:g}, {yb:g}] (has {self.counts[name][cell]}, needs {req.min_episodes}; {runs} run(s))")
        return ["Object Relation: what to record next:", *lines, ""] if lines else []


def compare_object_relation(graph: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef, axis: str) -> ObjectRelationComparison:
    result = ObjectRelationComparison(axis, {})
    reqs = requirements(graph, dataset)
    if not reqs:
        result.errors.append("The spec has no well-formed relative position requirement; nothing to compare")
        return result
    episodes = _items(graph, EPISODES_QUERY, {"dataset": dataset})
    for r in reqs:
        result.reqs[r.label], result.counts[r.label], result.relations[r.label] = r, _count(r, episodes)[0], RelationRuns()
        result.cell_runs[r.label], result.cell_successes[r.label] = Counter(), Counter()
    failed_uncovered = 0
    for index, item in sorted(_items(graph, RUNS_QUERY, {"rollout": rollout}).items()):
        succeeded, verdicts, node = item["status"] == "succeeded", [], item["node"]
        for k, r in enumerate(reqs):
            if not r.applies(item["text"]):
                continue
            cell = r.offset_cell(item["positions"])
            covered = cell is not None and r.inside(*cell) and result.counts[r.label][cell] >= r.min_episodes
            verdicts.append(covered)
            if cell is not None:
                result.cell_runs[r.label][cell] += 1
                result.cell_successes[r.label][cell] += succeeded
            t = result.relations[r.label]
            if covered:
                t.runs_covered, t.succ_covered = t.runs_covered + 1, t.succ_covered + succeeded
            else:
                t.runs_uncovered, t.succ_uncovered = t.runs_uncovered + 1, t.succ_uncovered + succeeded
                if cell is not None:
                    t.uncovered_cells[cell] += 1
            placement = URIRef(f"{comparison}/offset/{str(node).rsplit('/', 1)[-1]}/{k}")
            result.derived.add((comparison, CP.hasPlacement, placement))
            for p, o in ((RDF.type, CP.OffsetPlacement), (CP.ofRun, node), (CP.ofRelation, r.iri), (CP.covered, Literal(covered))):
                result.derived.add((placement, p, o))
            if cell is not None:
                result.derived.add((placement, CP.cellI, Literal(cell[0], datatype=XSD.integer)))
                result.derived.add((placement, CP.cellJ, Literal(cell[1], datatype=XSD.integer)))
        result.run_covered[index] = bool(verdicts) and all(verdicts)
        failed_uncovered += not result.run_covered[index]
    if failed_uncovered:
        result.findings.append(Finding("Warning", f"{failed_uncovered} run(s) started with an offset that the dataset does not cover", [str(rollout)], axis))
    return result
