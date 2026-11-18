#!/usr/bin/env python3
"""PY//NOVA read-only Triton language API compatibility census of SFT release.

Scans candidate text using Python's ast.parse only. Never imports or executes
generated candidate modules. Imports only the installed *trusted* Triton
package to inspect which triton.language symbols exist in THIS environment.

This is an API-symbol compatibility heuristic, not a compile/correctness test.
CUDA/H100 results may differ from the installed local Triton API.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
import sys

SFT_FILES=("sft/coldstart_direct.jsonl",
           "sft/coldstart_repair.jsonl",
           "sft/makora_direct.jsonl")

def sha_file(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()

def digest_text(source:str)->str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()

def read_jsonl(path:Path):
    with path.open("r",encoding="utf-8") as f:
        for n,line in enumerate(f,1):
            if line.strip():
                try: yield json.loads(line)
                except (ValueError,TypeError) as e:
                    raise ValueError(f"Invalid JSON at {path}:{n}") from e

def expression_chain(node):
    parts=[]
    while isinstance(node,ast.Attribute):
        parts.append(node.attr)
        node=node.value
    if isinstance(node,ast.Name):
        return (node.id,*reversed(parts))
    return None

def aliases_and_imports(tree):
    aliases=set()
    direct=[]
    # All imports including those nested inside optional import/try blocks.
    for node in ast.walk(tree):
        if isinstance(node,ast.Import):
            for alias in node.names:
                if alias.name=="triton.language":
                    aliases.add(alias.asname or "triton")
        elif isinstance(node,ast.ImportFrom):
            if node.module=="triton":
                for alias in node.names:
                    if alias.name=="language":
                        aliases.add(alias.asname or "language")
            elif node.module=="triton.language":
                for alias in node.names:
                    if alias.name!="*":
                        direct.append(alias.name)
    return aliases,direct

def used_tl_symbols(source):
    tree=ast.parse(source)
    aliases,direct=aliases_and_imports(tree)
    # Canonical 'import triton.language as tl' and 'from triton import language as tl'.
    actual=set()
    aliases_short=set()
    for node in ast.walk(tree):
        if not isinstance(node,ast.Import):
            continue
        for alias in node.names:
            if alias.name=="triton.language" and alias.asname:
                aliases_short.add(alias.asname)
            elif alias.name=="triton.language" and not alias.asname:
                aliases_short.add("triton")
    for node in ast.walk(tree):
        if isinstance(node,ast.ImportFrom) and node.module=="triton":
            aliases_short.update((a.asname or a.name) for a in node.names
                                 if a.name=="language")
    # Each call/name may generate nested chains; only the longest chain matters.
    chains=set()
    for node in ast.walk(tree):
        if not isinstance(node,ast.Attribute):
            continue
        chain=expression_chain(node)
        if chain is None:
            continue
        root,*components=chain
        if root in aliases_short and components:
            if root=="triton" and components[0]=="language":
                components=components[1:]
            if components:
                chains.add(tuple(components))
    # Remove any strict prefix chain of a longer accessed symbol.
    leaves={c for c in chains if not any(
        len(other)>len(c) and other[:len(c)]==c for other in chains)}
    return leaves,set(direct)

def available_at(tl,chain):
    cur=tl
    for component in chain:
        try:
            cur=getattr(cur,component)
        except (AttributeError,ImportError):
            return False
    return True

def selftest():
    code="import triton.language as tl\nx=tl.arange(0,128)\ny=tl.isnan(x)\nz=tl.math.exp(x)\n"
    chains,direct=used_tl_symbols(code)
    assert chains=={("arange",),("isnan",),("math","exp")} and not direct
    code2="from triton import language as lang\nx=lang.sum(lang.arange(0,32))"
    chains,direct=used_tl_symbols(code2)
    assert chains=={("sum",),("arange",)} and not direct
    code3="from triton.language import sqrt, swizzle2d\nx=3"
    chains,direct=used_tl_symbols(code3)
    assert not chains and direct=={"sqrt","swizzle2d"}
    class Fake:
        arange=1
    assert available_at(Fake,("arange",))
    assert not available_at(Fake,("isnan",))
    print("Triton API census self-test: 5 checks passed")

def main(args):
    source=args.release.expanduser().resolve()
    manifest_path=source/"manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["version"]!="pynova_modelnew_sft_release_candidate_v2":
        raise ValueError("Unexpected v2 release schema")
    if manifest["training_approved"] is not False:
        raise ValueError("Expected not-yet-approved release candidate")
    if args.output.expanduser().resolve().exists():
        raise FileExistsError("Refusing to overwrite census output")

    # Only the installed trusted library is imported. No candidate code.
    triton=importlib.import_module("triton")
    tl=importlib.import_module("triton.language")
    supported_cache={}
    total=Counter()
    hits=Counter()
    by_mode=Counter()
    examples=defaultdict(list)
    rows=[]
    for name in SFT_FILES:
        input_path=source/name
        info=manifest["source_exports"][name]
        if sha_file(input_path)!=info["sha256"]:
            raise ValueError("SFT input hash mismatch: "+name)
        count=0
        for row in read_jsonl(input_path):
            count+=1
            meta=row["metadata"]
            candidate=row["messages"][-1]["content"]
            if digest_text(candidate)!=meta["source_sha256"]:
                raise ValueError("Candidate source mismatch: "+str(meta.get("candidate_id")))
            cid=meta["candidate_id"]
            src=meta["source"]
            mode=meta["sft_mode"]
            total["all_candidates"]+=1
            total[src+"_"+mode]+=1
            try:
                chains,direct=used_tl_symbols(candidate)
            except (SyntaxError,ValueError):
                total["unparseable_candidate"]+=1
                rows.append({"candidate_id":cid,"source":src,"mode":mode,
                             "source_sha256":meta["source_sha256"],
                             "issue":"ast_parse_failed","missing_symbols":[]})
                continue
            chains.update((symbol,) for symbol in direct)
            missing=[]
            for chain in sorted(chains):
                if chain not in supported_cache:
                    supported_cache[chain]=available_at(tl,chain)
                if not supported_cache[chain]:
                    missing.append("tl."+".".join(chain))
            if missing:
                total["candidates_with_missing_symbols"]+=1
                by_mode[src+"/"+mode]+=1
                for symbol in missing:
                    hits[symbol]+=1
                    if len(examples[symbol])<12:
                        examples[symbol].append({
                            "candidate_id":cid,
                            "source":src,
                            "mode":mode,
                            "source_sha256":meta["source_sha256"]})
                rows.append({"candidate_id":cid,"source":src,"mode":mode,
                             "source_sha256":meta["source_sha256"],
                             "issue":"missing_in_local_triton_language",
                             "missing_symbols":missing})
        if count!=info["rows"]:
            raise ValueError(f"Manifest row count mismatch {name}: {count}!={info['rows']}")
    if total["all_candidates"]!=manifest["rows"]["sft_total"]:
        raise ValueError("Total row count mismatch")

    out=args.output.expanduser().resolve()
    out.mkdir(parents=True)
    report_rows=out/"flagged_candidates.jsonl"
    with report_rows.open("x",encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n")
    report={
        "version":"pynova_triton_api_census_v1",
        "status":"local_api_symbol_scan_not_runtime_execution",
        "created_utc":datetime.now(timezone.utc).isoformat(),
        "release_manifest_sha256":sha_file(manifest_path),
        "installed_triton_version":str(triton.__version__),
        "python_version":sys.version.split()[0],
        "counts":dict(total),
        "missing_symbol_candidate_hits":dict(hits.most_common()),
        "affected_by_source_and_mode":dict(sorted(by_mode.items())),
        "examples_by_missing_symbol":dict(examples),
        "flagged_candidates_sha256":sha_file(report_rows),
        "checked_unique_symbol_paths":len(supported_cache),
        "all_scanned_symbol_paths":{"tl."+".".join(chain):available
                                    for chain,available in sorted(supported_cache.items())},
        "original_release_changed":False,
        "candidate_code_executed":False,
        "candidate_code_imported":False,
        "training_labels_changed":False,
        "limits":[
          "Static AST analysis identifies imported tl symbol paths missing in this specific local Triton version.",
          "Alias shadowing, dynamic imports, getattrs, and unrelated frontend errors may escape this scan.",
          "Installed local Triton version may differ from the upstream H100 execution environment.",
          "A missing symbol is strong API incompatibility evidence, not independent GPU numerical testing.",
          "Results are diagnostic only; do not rewrite SFT records or claim automatic training approval.",
        ]
    }
    with (out/"report.json").open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)
        f.write("\n")
    print("=== PY//NOVA TRITON API COMPATIBILITY CENSUS ===")
    print("Triton version:",triton.__version__)
    print("Candidates scanned:",total["all_candidates"])
    print("Candidates with missing symbols:",total["candidates_with_missing_symbols"])
    print("AST parse errors:",total["unparseable_candidate"])
    print("Most common unavailable symbols:")
    for sym,count in hits.most_common(20):
        print(f"  {sym}: {count}")
    print("Report:",out/"report.json")
    print("Candidate code never imported or executed.")
    
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release",type=Path,
                        default=Path.home()/"pynova-corpus-v2/release-candidate-001")
    parser.add_argument("--output",type=Path,
                        default=Path.home()/"pynova-corpus-v2/triton-api-census-001")
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    if args.self_test: selftest()
    else: main(args)
