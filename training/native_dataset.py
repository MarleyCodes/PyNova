"""v47 provenance overlap quarantine and audited local solution/repair export.

Reads code as text/AST only. No upstream Python execution or automatic training.
"""
import argparse
import ast
import json
from pathlib import Path
from autokernel.native_contracts import canonical, contract, digest, prompt
from autokernel.native_runner import audit, regular

CODE_FIELDS = ("reference", "solution", "parent", "python_reference_text",
               "original_python_code", "target", "completion")

class Alpha(ast.NodeTransformer):
    def __init__(self):
        self.names = {}
    def name(self, value):
        if value not in self.names:
            self.names[value] = "symbol_"+str(len(self.names))
        return self.names[value]
    def visit_Name(self, node):
        node.id = self.name(node.id)
        return node
    def visit_arg(self, node):
        node.arg = self.name(node.arg)
        return node
    def visit_FunctionDef(self, node):
        node.name = self.name(node.name)
        return self.generic_visit(node)
    visit_AsyncFunctionDef = visit_FunctionDef
    def visit_ClassDef(self, node):
        node.name = self.name(node.name)
        return self.generic_visit(node)

def fingerprints(text):
    exact = "exact:"+digest(text.strip().encode())
    tree = ast.parse(text)
    # Strip docstrings; comments/formatting disappear through AST parsing.
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            node.body = [n for n in node.body if not (
                isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
                and isinstance(n.value.value, str))]
    structural = ast.dump(Alpha().visit(tree), include_attributes=False)
    return {exact, "structural:"+digest(structural.encode())}

def overlap(records):
    """Quarantine full connected components, including transitive task-group matches."""
    parent = list(range(len(records)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen, invalid = {}, set()
    row_keys = []
    for i, row in enumerate(records):
        if row.get("split") not in ("train", "validation", "test"):
            raise ValueError("Every inventory row needs an authoritative split")
        if not all(isinstance(row.get(k), str) and row[k] for k in ("id", "source", "task_group_id")):
            raise ValueError("Missing provenance identity")
        keys = {"group:"+row["task_group_id"]}
        codes = [row[k] for k in CODE_FIELDS if isinstance(row.get(k), str) and row[k].strip()]
        if not codes:
            invalid.add(i)
        for code in codes:
            try:
                keys |= fingerprints(code)
            except (SyntaxError, ValueError, RecursionError):
                invalid.add(i)
                keys.add("exact:"+digest(code.strip().encode()))
        row_keys.append(keys)
        for key in keys:
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    groups = {}
    for i in range(len(records)):
        groups.setdefault(find(i), []).append(i)
    reasons, matches = {}, []
    for indices in groups.values():
        splits = {records[i]["split"] for i in indices}
        sources = {records[i]["source"] for i in indices}
        why = []
        if len(splits) > 1:
            why.append("cross_split_overlap")
        if any(source != "local" for source in sources):
            why.append("upstream_overlap_or_upstream_only")
        if any(i in invalid for i in indices):
            why.append("missing_or_unparseable_code")
        if why:
            for i in indices:
                reasons[i] = why
        if len(indices) > 1:
            matches.append(dict(ids=[records[i]["id"] for i in indices],
                                sources=sorted(sources), splits=sorted(splits)))
    return reasons, matches, row_keys

def read_inventory(path):
    rows = [json.loads(line) for line in regular(path, 536870912).decode().splitlines() if line.strip()]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate inventory IDs")
    return rows

def export(inventory, runs, output):
    rows = read_inventory(inventory)
    # All upstream records remain research-only; require the upstream inventories
    # before declaring local examples eligible. No assumption that 8,920 != 8,920.
    sources = {r.get("source") for r in rows}
    if not {"drkernel_recovered", "drkernel_coldstart", "local"} <= sources:
        raise ValueError("Need recovered, coldstart and local inventories before export")
    if not {"validation", "test"} <= {r.get("split") for r in rows}:
        raise ValueError("Held-out inventory coverage required")
    reasons, matches, keys = overlap(rows)
    additions, rejected = [], []
    inventory_sha = digest(regular(inventory, 536870912))
    for run in runs:
        try:
            evidence = audit(run)
            task = evidence["approval"]["task"]
            spec = contract(task)
            source = regular(run/"candidate.py").decode()
            generation = json.loads(regular(run/"generation.json"))
            if generation["source_sha256"] != digest(source.encode()) or generation["task"] != task:
                raise ValueError("Generation lineage differs from evaluated source")
            if spec["split"] != "train":
                raise ValueError("Holdout runs cannot become training examples")
            # Exact trusted reference identity must be registered with its task group.
            local = [i for i,r in enumerate(rows) if r["source"] == "local"
                     and r["task_group_id"] == spec["task_group"]
                     and r["split"] == "train"]
            if len(local) != 1 or local[0] in reasons:
                raise ValueError("Missing, ambiguous or contaminated local task group")
            trusted_reference = prompt(task).split("```python\n", 1)[1].split("\n```", 1)[0]
            if rows[local[0]].get("reference") != trusted_reference:
                raise ValueError("Inventory reference differs from trusted task")
            # Recheck local reference, solution AND all repair history against the
            # full inventory. A heldout target copied as a solution is contamination.
            texts = [source]
            messages = generation.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError("Missing generation messages")
            if messages[0] != {"role":"user", "content":prompt(task)}:
                raise ValueError("Unrecognized task prompt lineage")
            if generation.get("lineage"):
                if len(messages) != 3 or messages[1].get("role") != "assistant":
                    raise ValueError("Malformed repair lineage")
                texts.append(messages[1]["content"])
                if digest(texts[-1].encode()) != generation["lineage"]["parent_sha256"]:
                    raise ValueError("Parent source hash mismatch")
                parent_run = Path(generation["lineage"]["parent_run"])
                parent_evidence = audit(parent_run, require_success=False)
                if (parent_evidence["approval"]["source_sha256"] != generation["lineage"]["parent_sha256"]
                        or parent_evidence["approval"]["task"] != task):
                    raise ValueError("Repair parent differs from independently evaluated task/source")
                feedback = regular(parent_run/"native_result.json", 4194304)
                if (digest(feedback) != generation["lineage"]["feedback_sha256"]
                        or messages[2] != {"role":"user", "content":"Repair or optimize using this evaluation feedback:\n"+feedback.decode()}):
                    raise ValueError("Repair feedback lacks independently audited provenance")
            elif len(messages) != 1:
                raise ValueError("Unexpected history in solution example")
            candidate_keys = set().union(*(fingerprints(text) for text in texts))
            blocked = set().union(*(k for i,k in enumerate(keys) if i in reasons or rows[i]["split"] != "train"))
            if candidate_keys & blocked:
                raise ValueError("Solution/repair parent overlaps quarantined or heldout code")
            additions.append(dict(version="native_local_verified_v1", task_group_id=spec["task_group"],
                split="train", kind="repair" if generation.get("lineage") else "solution",
                messages=messages+[{"role":"assistant", "content":source}],
                source_sha256=digest(source.encode()), model= generation["profile"],
                lineage=generation.get("lineage"), evidence_sha256=digest(regular(run/"native_result.json",4194304)),
                inventory_sha256=inventory_sha, approval=evidence["approval"],
                performance=evidence["performance"], origin_run=str(run.resolve())))
        except (ValueError, KeyError, OSError, TypeError) as exc:
            rejected.append(dict(run=str(run), reason=str(exc)))
    # Deduplicate eligible targets by group and exact bytes.
    unique = {(r["task_group_id"],r["source_sha256"]):r for r in additions}
    output.mkdir(parents=True, exist_ok=False)
    (output/"train.jsonl").write_text("".join(json.dumps(r)+"\n" for r in unique.values()))
    (output/"quarantine.json").write_text(json.dumps(dict(
        inventory=[dict(id=rows[i]["id"], reasons=why) for i,why in reasons.items()],
        rejected_runs=rejected, overlaps=matches), indent=2))
    (output/"manifest.json").write_text(json.dumps(dict(version="native_dataset_v1",
        inventory_sha256=inventory_sha, eligible=len(unique), rejected=len(rejected),
        train_sha256=digest((output/"train.jsonl").read_bytes()),
        upstream_training_allowed=False, static_rewards_are_evidence=False,
        limitation="AST overlap is conservative, not semantic equivalence; inventory completeness requires provenance review"), indent=2))
    return len(unique)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("audit", "export"))
    p.add_argument("--inventory", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--runs", nargs="*", type=Path, default=[])
    a = p.parse_args()
    if a.action == "export":
        print(export(a.inventory, a.runs, a.output))
    else:
        rows = read_inventory(a.inventory)
        reasons, matches, _ = overlap(rows)
        with a.output.open("x") as f:
            json.dump(dict(quarantine={rows[i]["id"]:why for i,why in reasons.items()},
                           overlap_components=matches), f, indent=2)

if __name__ == "__main__":
    main()

