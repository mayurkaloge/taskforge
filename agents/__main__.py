from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from pydantic import ValidationError
from pydantic_ai.messages import ModelRequest, ModelResponse, RetryPromptPart

from agents.runtime import (
    AgentDefinition, AgentRequest, DefinitionError, OutputType, RunResult, check_server, definition_files, discover, install_redaction, listen, load_agent,
    load_data_policy, load_pins, load_servers, load_tools, redact, run_agent, server_toolset, total_cost,
)
from agents.runtime.servers import listed_fingerprint, pin_matches, save_pins
from agents.runtime.registry_edit import snapshot
from agents.models import build_model, check_model, correlation_headers, missing_env, model_folder, model_settings

RUNS = ROOT / "runs"


def tool_budget(tool: str, folder=None) -> float:
    """What all calls of a model-backed tool may spend together in one run: calls_per_run of its definition's cap."""
    from agents.runtime.definition import DEFAULT_FOLDER

    info = load_tools().tools[tool]
    cap = load_agent(info.runs, folder or DEFAULT_FOLDER).usage_limits.cost_limit if info.runs else None
    return float(cap) * info.calls_per_run if cap is not None else 0.0


def reachable_tools(allowlist, folder=None) -> set[str]:
    """The allowed tools plus the tools of every assistant a model-backed one among them runs, all the way down."""
    from agents.runtime.definition import DEFAULT_FOLDER

    registry, seen, todo = load_tools(), set(), list(allowlist)
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        info = registry.tools.get(name)
        if info and info.runs:
            todo.extend(load_agent(info.runs, folder or DEFAULT_FOLDER).spec.tool_allowlist)
    return seen


def server_needs(allowlist, folder=None) -> dict[str, set[str]]:
    """Server name -> the tools of it a run with this allowlist may call."""
    registry, needs = load_tools(), {}
    for name in reachable_tools(allowlist, folder):
        info = registry.tools.get(name)
        if info and info.server:
            needs.setdefault(info.server, set()).add(info.remote)
    return needs


def parse_tools(tools: str) -> tuple[bool, dict[str, str]]:
    """'live' and pack settings ('<setting>:<value>'), comma-separated -> (connect to sources, settings). A setting no
    pack that is on reads is refused."""
    from agents.runtime.packs import pack_settings

    known = pack_settings()
    live, settings = False, {}
    for item in (t.strip() for t in tools.split(",") if t.strip()):
        key, colon, value = item.partition(":")
        if item == "live":
            live = True
        elif colon and key in known:
            settings[key] = value
        else:
            offered = ", ".join(f"{k}:<{about.split(',')[0]}> (pack {p})" for k, (p, about) in known.items())
            raise SystemExit(f"--tools takes live and the packs' settings, comma-separated ({offered or 'none'}); not {item!r}")
    return live, settings


def paid_tools(allowlist) -> list[str]:
    """The allowed tools that run a model of their own."""
    registry = load_tools()
    return [t for t in sorted(allowlist) if t in registry.tools and registry.tools[t].paid]


def list_agents() -> int:
    """Every assistant, one block each; a file that does not load is listed with the reason, and the others still are
    (exit 1 then, so a script sees it)."""
    from agents.evals import trust

    broken = 0
    for path in definition_files(listing=True):
        try:
            d = load_agent(path.stem)
        except DefinitionError as e:
            broken += 1
            print(f"{path.stem:<18} DOES NOT LOAD: {e}")
            continue
        t = trust(d)
        print(f"{d.spec.name:<18} {d.model:<22} output={d.output_type.name if d.output_type else d.spec.output_model.__name__} "
              f"tools={sorted(d.spec.tool_allowlist)} checks={len(d.spec.validators)} skills={len(d.spec.skills)} data={sorted(d.data)}")
        print(f"{'':<18} {t['label']}: {t['cases']} test cases" + (f", last {t['last']['cases_passed']}/{t['last']['cases']} on "
              f"{t['last']['model']}" if t.get("last") else "") + (f" (pack {d.pack.name})" if d.pack else ""))
        if d.description:
            print(f"{'':<18} {d.description}")
    return 1 if broken else 0


def list_parts() -> int:
    from agents.outputs import output_modules
    from agents.runtime.packs import enabled_packs

    packs = enabled_packs()
    print("Packs that are on (agents/config/packs.yaml):")
    for p in packs:
        print(f"  {p.name:<18} {p.label} {p.version}" + (f" (requires {', '.join(p.requires)})" if p.requires else ""))
        for k, about in p.settings.items():
            print(f"  {'':<18} setting {k}: {about}")
    print("\nOutput types (output: <path>), with the optional checks a definition can name under checks:")
    for pack, module in output_modules():
        for path, t in discover(module, OutputType):
            print(f"  {t.name:<14} {path}{f'  (pack {pack})' if pack else ''}\n  {'':<14} {t.description}")
            for p in t.optional:
                print(f"  {'':<14} - {p.name:<22} {p.description}{'' if p.default_on else ' (off by default)'}")
    print("\nApproved tools (tools: [<name>, ...]), from agents/config/tools.yaml and the packs':")
    registry = load_tools()
    servers = load_servers()
    for group in registry.groups:
        print(f"  {group.title}" + (f"  (pack {group.pack})" if group.pack else ""))
        for name in group.tools:
            t = registry.tools[name]
            where = servers[t.server].label if t.server else "ours"
            data = f"data: {', '.join(t.data)}" if t.data else f"data: what {t.runs}'s tools bring"
            print(f"    {name:<24} {t.label} ({where}; {data}{f'; runs {t.runs}: costs money' if t.paid else ''})")
            for c in t.checks:
                print(f"    {'':<24} - check {c.name}: {c.description}{'' if c.default_on else ' (off by default)'}")
    policy = load_data_policy()
    print("\nKinds of data (agents/config/data_policy.yaml):")
    for kind, about in policy.classes.items():
        print(f"  {kind:<12} {about}")
    print("Which model provider may receive which kinds:")
    for name, kinds in policy.providers.items():
        print(f"  {name:<12} {', '.join(k for k in policy.classes if k in kinds) or 'nothing'}  {policy.notes.get(name, '')}")
    return 0


def build_toolsets(allowlist: frozenset[str], tools: str, files: dict[str, Path], model, *, secrets=(), runs: list | None = None,
                   clients: dict | None = None, user: dict | None = None, run: bool = False) -> list:
    """The toolsets of every source a run with this allowlist needs (servers and APIs only when live), then our own
    tools from the modules the registry names; the allowlist is applied by the runner. An empty allowlist builds all
    our tools (to list and try them). ``clients`` replaces sources' addresses (in-process servers, for tests).
    ``user`` (id, name, groups): who the run is for, told to the servers that apply a person's own permissions.
    ``run``: for a run whose settings were checked already (the Studio's, at its start): an empty allowlist then means
    no tools at all, so nothing is built. The command line builds them all the same, which checks ``tools``."""
    from agents.runtime.local import ToolContext, build_local_toolsets

    if run and not allowlist:
        return []

    live, settings = parse_tools(tools)
    sources = []
    if live:
        servers, pins, registry = load_servers(), load_pins(), load_tools()
        for name, needed in sorted(server_needs(allowlist).items()):
            client = (clients or {}).get(name)
            if client is None and not servers[name].configured:
                raise RuntimeError(f"server {name}: set {servers[name].missing()} in .env, or drop its tools")
            renamed = {n: t.remote for n, t in registry.tools.items() if t.server == name and t.tool and t.remote in needed}
            sources.append(server_toolset(servers[name], needed, pins.get(name, {}), client=client, user=user, renamed=renamed))
    ctx = ToolContext(load_tools(), frozenset(reachable_tools(allowlist)) if allowlist else frozenset(), files, model,
                      tuple(secrets), runs, settings, sources)
    return [*sources, *build_local_toolsets(ctx)]


async def check_servers(allowlist, report, clients: dict | None = None) -> list:
    """The free availability check of every server a run with this allowlist needs, onto a preflight report."""
    servers, pins, results = load_servers(), load_pins(), []
    for name, needed in sorted(server_needs(allowlist).items()):
        result = await check_server(servers[name], needed, pins.get(name, {}), client=(clients or {}).get(name))
        save_tool_list(result)
        report.line(result.ok, servers[name].label, result.detail)
        results.append(result)
    return results


SERVER_LISTS = RUNS / "servers"


def save_tool_list(result) -> None:
    if result.listed:
        SERVER_LISTS.mkdir(parents=True, exist_ok=True)
        (SERVER_LISTS / f"{result.server}.json").write_text(json.dumps({"checked": time.time(), "tools": result.listed}, indent=1),
                                                            encoding="utf-8")


def saved_tool_list(server: str) -> tuple[list[dict], float | None]:
    """A server's tool list from its last check, and when it was saved."""
    path = SERVER_LISTS / f"{server}.json"
    if not path.is_file():
        return [], None
    data = json.loads(path.read_text(encoding="utf-8"))
    tools = data.get("tools", []) if isinstance(data, dict) else data
    checked = data.get("checked") if isinstance(data, dict) else None
    return [t for t in tools if isinstance(t, dict)], checked or path.stat().st_mtime


def list_servers(check: bool, pin: str | None, source: str | None) -> int:
    """Each server, whether it is configured, its approved tools and their pins; optionally check (free) or pin."""
    from agents.preflight import Report

    servers, pins, registry = load_servers(), load_pins(), load_tools()
    approved = {s: sorted({t.remote for t in registry.tools.values() if t.server == s}) for s in servers}
    if source and not pin:
        print("--from goes with --pin SERVER: it names the saved tool list to pin that server's tools from")
        return 2
    if pin:
        if pin not in servers:
            print(f"No server {pin!r} (known: {sorted(servers)})")
            return 2
        if source:
            try:
                data = json.loads(Path(source).read_text(encoding="utf-8"))
            except OSError as e:
                print(f"Cannot read {source}: {e.strerror or e}; nothing pinned")
                return 2
            except ValueError as e:
                print(f"{source} is not JSON ({e}); nothing pinned")
                return 2
            listed = data.get("tools", data) if isinstance(data, dict) else data
            if not isinstance(listed, list):
                print(f"{source} holds no tool list; nothing pinned")
                return 2
        else:
            result = asyncio.run(check_server(servers[pin], [], {}))
            if not result.listed:
                print(f"{pin}: {result.detail}")
                return 1
            save_tool_list(result)
            listed = result.listed
        by_name = {t["name"]: t for t in listed if isinstance(t, dict)}
        if missing := [n for n in approved[pin] if n not in by_name]:
            print(f"{pin} does not list {missing}; nothing pinned")
            return 1
        new = {n: listed_fingerprint(by_name[n]) for n in approved[pin]}
        old = pins.get(pin, {})
        changed = sorted(n for n in new if n in old and not pin_matches(old[n], by_name[n].get("description"), by_name[n].get("input_schema"), snapshot(pin).get(n)))
        pins[pin] = new
        save_pins(pins)
        print(f"Pinned {len(new)} tools of {pin}" + (f"; changed since the last pin: {changed}" if changed else ""))
        return 0
    report = Report()
    for name, server in servers.items():
        where = server.shown
        print(f"{name:<10} {server.label}: {where}  " + ("configured" if server.configured else f"needs {server.missing()} in .env"))
        for tool in approved[name]:
            print(f"    {tool:<28} {'pinned' if tool in pins.get(name, {}) else 'NOT PINNED (hidden from models)'}")
        if check:
            result = asyncio.run(check_server(server, approved[name], pins.get(name, {})))
            save_tool_list(result)
            report.line(result.ok, name, result.detail)
    return 0 if report.ok else 1


async def preflight(model: str, tools: str, allowlist: frozenset[str]) -> bool:
    from agents.preflight import Report

    report = Report()
    if missing := missing_env(model):
        report.line(False, "secrets", f"missing in .env: {missing}")
        return False
    check_model(report, model)
    if parse_tools(tools)[0]:
        await check_servers(allowlist, report)
    print("Preflight " + ("PASSED" if report.ok else "FAILED - not calling the model"))
    return report.ok


def run_cost(messages) -> float | None:
    try:
        return float(sum(m.cost().total_price for m in messages if isinstance(m, ModelResponse)))
    except Exception:
        return None


def run_summary(result: RunResult, model: str, redactor, sub_runs: list[RunResult]) -> dict[str, Any]:
    def one(r: RunResult) -> dict[str, Any]:
        feedback = [redactor(p.model_response()) for m in r.messages if isinstance(m, ModelRequest) for p in m.parts
                    if isinstance(p, RetryPromptPart) and p.tool_name and p.tool_name.startswith("final_result")]
        return {"tool_calls": [{"tool": c.name, "args": c.arg_names, "failed": c.failed} for c in r.tool_calls],
                "check_feedback": feedback,
                "usage": {"requests": r.usage.requests, "input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens,
                          "cost": run_cost(r.messages), "seconds": round(r.elapsed_s, 1)}}

    runs = [one(result)] + [one(r) for r in sub_runs]
    costs = [r["usage"]["cost"] for r in runs]
    return {"model": model, "declined": result.declined, "run": runs[0], "tool_runs": runs[1:],
            "total": {"requests": sum(r["usage"]["requests"] for r in runs),
                      "cost": None if any(c is None for c in costs) else round(sum(costs), 4)}}


async def run(d: AgentDefinition, args) -> int:
    from agents.preflight import secrets

    install_redaction(secrets())
    model = args.model or d.model
    if problem := d.data_problem(model):
        print(f"Refused: {problem}")
        return 2
    if warning := d.data_warning(model):
        print(f"Note: the data policy is not enforced; when it is, this run would be refused: {warning}")
    files: dict[str, Path] = {}
    for f in args.file or []:
        if Path(f).name.casefold() in {n.casefold() for n in files}:
            print(f"Two files are named {Path(f).name}; rename one")
            return 2
        files[Path(f).name] = Path(f)
    takes_json = d.spec.input_model is not AgentRequest
    if args.input.endswith(".json"):
        try:
            agent_input = json.loads(Path(args.input).read_text(encoding="utf-8"))
        except OSError as e:
            print(f"Cannot read {args.input}: {e.strerror or e}")
            return 2
        except ValueError as e:
            print(f"{args.input} is not JSON: {e}")
            return 2
    elif takes_json:
        print(f"{d.spec.name} takes a .json file matching its input ({d.spec.input_model.__name__}), not a request in words")
        return 2
    else:
        agent_input = {"request": args.input, "files": sorted(files)}
    try:
        d.spec.input_model.model_validate(agent_input)
    except ValidationError as e:
        print(f"The input does not match what {d.spec.name} takes ({d.spec.input_model.__name__}): {_problems(e)}"
              + ("" if takes_json else ". It takes a request in words, with --file for files"))
        return 2
    for name, path in files.items():
        if not path.is_file():
            print(f"No such file: {path}")
            return 2
    if not args.skip_preflight and not await preflight(model, args.tools, d.spec.tool_allowlist):
        return 2
    sub_runs: list[RunResult] = []
    out = Path(args.out) / d.spec.name / f"{model_folder(model)}-{time.strftime('%Y%m%d-%H%M%S')}-{os.urandom(2).hex()}"
    headers = correlation_headers(f"{d.spec.name}/{out.name}", d.spec.name, d.fingerprint(model), "cli")
    try:
        toolsets = build_toolsets(d.spec.tool_allowlist, args.tools, files, build_model(model, headers), secrets=secrets(), runs=sub_runs)
    except (RuntimeError, ValueError) as e:
        print(f"Cannot start: {e}")
        return 2
    print(f"Agent {d.spec.name} | model {model} | tools {sorted(d.spec.tool_allowlist)} | files {sorted(files)} | limits {d.usage_limits}")
    try:
        out.mkdir(parents=True)
    except OSError as e:
        print(f"Cannot write the results under {args.out}: {e.strerror or e}")
        return 2

    events: list[dict] = []
    try:
        with listen(events.append):
            result = await run_agent(d.spec, agent_input, model=build_model(model, headers), toolsets=toolsets,
                                     usage_limits=d.usage_limits, model_settings=model_settings(model), files=files)
    except Exception as e:
        msg = redact(f"{type(e).__name__}: {e}", secrets())
        spent = total_cost(events)
        failed_checks = [ev for ev in events if ev.get("type") == "checks" and not ev.get("passed")]
        if failed_checks and type(e).__name__ in ("UnexpectedModelBehavior", "UsageLimitExceeded"):
            why = ("so the run stopped" if type(e).__name__ == "UnexpectedModelBehavior"
                   else "and the run reached one of its limits before a result passed")
            msg = (f"The result failed the agent's checks {len(failed_checks)} times, {why}. What the checks said "
                   f"the last time:\n" + "\n".join(f"- {i}" for i in failed_checks[-1].get("issues") or []) + f"\n({msg})")
            msg = redact(msg, secrets())
        (out / "error.txt").write_text(msg, encoding="utf-8")
        with (out / "events.jsonl").open("w", encoding="utf-8") as f:
            for ev in events:
                f.write(redact(json.dumps(ev, default=str), secrets()) + "\n")
        failed = {"model": model, "error": msg, "check_feedback": [redact(str(i), secrets()) for ev in failed_checks for i in ev.get("issues") or []],
                  "tool_calls": [{"tool": ev.get("tool"), "ok": ev.get("ok")} for ev in events if ev.get("type") == "tool_result"],
                  "total": {"cost": spent}}
        (out / "run.json").write_text(json.dumps(failed, indent=2, default=str), encoding="utf-8")
        print(f"Run FAILED: {msg[:1500]}\nSpent: {'n/a' if spent is None else f'${spent:.4f}'}\nSaved: {out} (error.txt, run.json, events.jsonl)")
        return 1

    summary = run_summary(result, model, lambda s: redact(s, secrets()), sub_runs)
    summary["total"]["cost"] = total_cost(events)
    summary["served"] = list(result.served)
    (out / "output.json").write_text(redact(result.output.model_dump_json(indent=2), secrets()), encoding="utf-8")
    for name, text in d.output_files(result.output).items():
        (out / name).write_text(redact(text, secrets()), encoding="utf-8")
    (out / "run.json").write_text(redact(json.dumps(summary, indent=2), secrets()), encoding="utf-8")
    top, total = summary["run"], summary["total"]
    if result.declined:
        print(f"DECLINED as not this assistant's job: {result.declined}")
    print(f"Tool calls: {[c['tool'] for c in top['tool_calls']]} | check retries: {len(top['check_feedback'])} | tool runs: {len(sub_runs)}")
    cost = "n/a" if total["cost"] is None else f"${total['cost']:.4f}"
    print(f"Requests {total['requests']} | cost {cost} | {top['usage']['seconds']}s")
    print(f"Saved: {out}")
    return 0


async def evaluate(d: AgentDefinition, args) -> int:
    """Run an assistant on its test cases (its pack's and the deployment's) and score each result; stop before a case
    that could pass --max-cost. The report decides the assistant's status (agents/evals)."""
    from agents.evals import REPORTS, CaseResult, all_cases, new_report, save_report, score, served_in, summary
    from agents.preflight import secrets

    install_redaction(secrets())
    pairs = [(cf, c) for cf, c in all_cases(d.spec.name) if not args.case or c.name == args.case]
    if not pairs:
        print(f"No test cases for {d.spec.name}" + (f" named {args.case!r}" if args.case else "")
              + ": write them in the Studio, or in a pack's cases/" + f"{d.spec.name}.yaml")
        return 2
    model = args.model or d.model
    if problem := d.data_problem(model):
        print(f"Refused: {problem}")
        return 2
    if not args.skip_preflight and not await preflight(model, args.tools, d.spec.tool_allowlist):
        return 2
    cap = float(d.usage_limits.cost_limit) if d.usage_limits.cost_limit is not None else None
    report = new_report(d, model, all_cases(d.spec.name) if not args.case else pairs, "cli")
    out = REPORTS / d.spec.name / f"{model_folder(model)}-{time.strftime('%Y%m%d-%H%M%S')}"
    results: list[CaseResult] = []
    served: list[str] = []
    for case_file, case in pairs:
        spent = sum(r.cost or 0 for r in results)
        if cap is not None and spent + cap > args.max_cost:
            print(f"Stopped before {case.name}: ${spent:.4f} spent, and one more run may cost up to ${cap:.2f} (--max-cost {args.max_cost})")
            break
        folder = out / re.sub(r"[^\w-]+", "-", case.name)
        folder.mkdir(parents=True)
        files = {p.name: p for p in case.files}
        events: list[dict] = []
        started = time.perf_counter()
        result = CaseResult(case.name, folder=str(folder))
        try:
            headers = correlation_headers(f"{d.spec.name}/{out.name}/{folder.name}", d.spec.name, d.fingerprint(model), "cli")
            toolsets = build_toolsets(d.spec.tool_allowlist, args.tools, files, build_model(model, headers), secrets=secrets(), runs=[])
            with listen(events.append):
                run_result = await run_agent(d.spec, {"request": case.request, "files": sorted(files)}, model=build_model(model, headers),
                                             toolsets=toolsets, usage_limits=d.usage_limits, model_settings=model_settings(model), files=files)
        except Exception as e:
            result.error = redact(f"{type(e).__name__}: {e}", secrets())[:1000]
        else:
            served.append(",".join(run_result.served))
            output = run_result.output.model_dump(mode="json")
            (folder / "output.json").write_text(redact(json.dumps(output, indent=2), secrets()), encoding="utf-8")
            for name, text in d.output_files(run_result.output).items():
                (folder / name).write_text(redact(text, secrets()), encoding="utf-8")
            (folder / "run.json").write_text(json.dumps(run_summary(run_result, model, lambda t: redact(t, secrets()), []), indent=2),
                                             encoding="utf-8")
            result.scores = score(case_file, case, output)
        result.cost, result.seconds = total_cost(events), round(time.perf_counter() - started, 1)
        results.append(result)
        print(f"\n{case.name}: {'PASSED' if result.passed else 'FAILED'}"
              f" (${result.cost or 0:.4f}, {result.seconds}s)" + (f" run failed: {result.error}" if result.error else ""))
        for sc in result.scores:
            print(f"  [{'PASS' if sc.passed else 'FAIL'}] {sc.criterion}" + (f": {sc.detail}" if sc.detail else ""))
    report["served"] = served_in(served)
    report.update(summary(results), finished=time.time(), complete=not args.case and len(results) == len(pairs))
    save_report(report, out)
    cost = "n/a" if report["cost"] is None else f"${report['cost']:.4f}"
    print(f"\n{report['cases_passed']}/{report['cases']} cases passed, {report['scores_passed']}/{report['scores']} scores; "
          f"cost {cost}. Saved: {out}")
    return 0 if report["cases_passed"] == report["cases"] == len(pairs) else 1


def list_cases() -> int:
    from agents.evals import case_files

    files = case_files()
    for f in files:
        print(f"{f.assistant:<20} {len(f.cases)} cases  ({f'pack {f.pack}' if f.pack else 'the deployment'}: {f.path.name})")
        for c in f.cases:
            print(f"  {c.name:<18} {c.request[:90]}")
    if not files:
        print("No test cases in the packs that are on or the deployment.")
    return 0


def rescore(d: AgentDefinition, folder: str, case_name: str | None) -> int:
    """Score a saved result again (free): the output.json in ``folder``, against its case."""
    from agents.evals import all_cases, score

    path = Path(folder) / "output.json"
    name = case_name or Path(folder).name
    pair = next(((f, c) for f, c in all_cases(d.spec.name) if c.name == name or re.sub(r"[^\w-]+", "-", c.name) == name), None)
    if pair is None or not path.is_file():
        print(f"Need {path} and a case named {name!r} for {d.spec.name} (give --case)")
        return 2
    try:
        output = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as e:
        print(f"{path} is not JSON ({e}); nothing scored")
        return 2
    scores = score(pair[0], pair[1], output)
    for sc in scores:
        print(f"  [{'PASS' if sc.passed else 'FAIL'}] {sc.criterion}" + (f": {sc.detail}" if sc.detail else ""))
    return 0 if all(sc.passed for sc in scores) else 1


def _problems(e: ValidationError) -> str:
    """A pydantic error in a line: each field and what is wrong with it."""
    return "; ".join(f"{'.'.join(str(p) for p in x['loc']) or 'the input'}: {x['msg']}" for x in e.errors()[:5])


class _Said:
    """What the command line prints, with every secret it knows of redacted, and a character the console can't show
    escaped rather than ending the run."""

    def __init__(self, stream, secrets: tuple[str, ...]):
        self.stream, self.secrets = stream, secrets

    def write(self, text: str) -> int:
        text = redact(text, self.secrets)
        try:
            return self.stream.write(text)
        except UnicodeEncodeError:
            encoding = getattr(self.stream, "encoding", None) or "ascii"
            return self.stream.write(text.encode(encoding, "backslashreplace").decode(encoding))

    def flush(self) -> None:
        self.stream.flush()

    def __getattr__(self, name: str):
        return getattr(self.stream, name)


def _secrets() -> tuple[str, ...]:
    from agents.preflight import secrets

    try:
        return tuple(secrets())
    except Exception:
        return tuple(v for k, v in os.environ.items() if v and len(v) >= 8 and re.search(r"(KEY|TOKEN|SECRET|PASSWORD)$", k))


def main(argv: list[str] | None = None) -> int:
    """The command line. What it prints is redacted; a definition, a pack setting or an input that is wrong is refused
    in one line (exit 2), never a traceback."""
    from agents.runtime.packs import PackError

    out, err = sys.stdout, sys.stderr
    known = _secrets()
    sys.stdout, sys.stderr = _Said(out, known), _Said(err, known)
    try:
        return _main(argv)
    except (DefinitionError, PackError) as e:
        print(f"Bad definition: {e}")
        return 2
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
            return 2
        raise
    except Exception:
        import traceback

        traceback.print_exc(file=sys.stderr)
        return 1
    finally:
        sys.stdout, sys.stderr = out, err


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agents", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="show the agents in agents/definitions")
    sub.add_parser("parts", help="show the output types, checks and tools a definition can use")
    sv = sub.add_parser("servers", help="show the MCP servers, their approved tools and pins")
    sv.add_argument("--check", action="store_true", help="connect to each configured server and compare its tools with the pins (free)")
    sv.add_argument("--pin", metavar="SERVER", help="pin the approved tools of SERVER as it lists them now (after reviewing them)")
    sv.add_argument("--from", dest="source", metavar="LIST.json", help="with --pin: pin from a saved tool list instead of connecting")
    r = sub.add_parser("run", help="run one agent on a request (plus files) or an input file")
    r.add_argument("agent")
    r.add_argument("input", help='the request in words, or a .json file matching the agent\'s input schema')
    r.add_argument("--file", action="append", help="a file to attach (repeatable)")
    r.add_argument("--model", help="override the definition's model, e.g. openai:gpt-4.1-mini")
    r.add_argument("--tools", default="live", help="live (contact the sources, default) and the packs' settings as <setting>:<value>, "
                   "comma-separated; see `python -m agents parts`")
    r.add_argument("--out", default=str(RUNS))
    r.add_argument("--skip-preflight", action="store_true")
    e = sub.add_parser("eval", help="run an assistant on its test cases and score the results (paid); none named lists the cases")
    e.add_argument("agent", nargs="?")
    e.add_argument("--model", help="override the definition's model")
    e.add_argument("--case", help="only this case")
    e.add_argument("--tools", default="live", help="as for run")
    e.add_argument("--max-cost", type=float, default=1.0, help="USD for all the cases together; stops before a case that could pass it (default 1)")
    e.add_argument("--score", metavar="DIR", help="re-score the saved result in DIR (a case's folder) instead of running (free)")
    e.add_argument("--out", default=str(RUNS))
    e.add_argument("--skip-preflight", action="store_true")
    args = parser.parse_args(argv)

    if args.command == "list":
        return list_agents()
    if args.command == "parts":
        return list_parts()
    if args.command == "servers":
        return list_servers(args.check, args.pin, args.source)
    if args.command == "eval" and not args.agent:
        return list_cases()
    d = load_agent(args.agent)
    if args.command == "eval":
        return rescore(d, args.score, args.case) if args.score else asyncio.run(evaluate(d, args))
    return asyncio.run(run(d, args))


if __name__ == "__main__":
    sys.exit(main())
