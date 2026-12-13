"""Index static checks and their evidence within one map revision."""
from collections import Counter
from difflib import SequenceMatcher
from itertools import islice
import json
import os
from pathlib import Path

from .repair_tasks import document


SURFACE_GUIDE = "configs/workflows/instructions/surface-continuity.md"


def compact_results(events, workspace):
    if not events:
        return
    newest = events[-1].get("request_id")
    guide = workspace / SURFACE_GUIDE
    reads = {e["request_id"] for e in events if e["kind"] == "agent_action"
             and SURFACE_GUIDE in e["action"].get("arguments_json", "")}
    instructions = guide.read_text().splitlines(keepends=True) if reads and guide.is_file() else []
    later = []
    for event in reversed(events):
        result = event.get("result", {})
        field = "log_tail" if "log_tail" in result else "text"
        text = result.get(field, "")
        if len(text) < 512:
            continue
        lines = text.splitlines(keepends=True)
        sources = later
        if instructions and event["request_id"] != newest and event["request_id"] in reads:
            sources = [("surface_guide", instructions), *later]
        for source, reference in sources:
            matches = SequenceMatcher(None, lines, reference).get_matching_blocks()
            for start, other, count in reversed(matches):
                if len("".join(lines[start:start + count])) >= 512:
                    lines[start:start + count] = [f"[See {source} lines {other + 1}-{other + count}]\n"]
        result[field] = "".join(lines)
        later.append((f'{event["request_id"]} {field}', lines))


def surface_sections(workspace):
    guide = workspace / SURFACE_GUIDE
    if not guide.is_file():
        return {}
    lines = guide.read_text().splitlines()
    headings = [(n, line.lstrip("# ")) for n, line in enumerate(lines, 1) if line.startswith("#")]
    return {title: [n, end - n] for (n, title), (end, _) in zip(headings, headings[1:] + [(len(lines) + 1, "")])}


def read_excerpt(path, args):
    start = max(1, int(args.get("start_line", 1)))
    column = max(0, int(args.get("start_column", 0)))
    count = max(0, min(int(args.get("lines", 180)), 500))
    result = dict(path=str(path), start_line=start, start_column=column, truncated=False)
    parts = []
    budget = 24000
    with path.open(errors="replace") as stream:
        for line_number, line in enumerate(islice(stream, start - 1, start + count), start):
            offset = column if line_number == start else 0
            line = line[offset:]
            if line_number == start + count or len(line) > budget:
                result.update(truncated=line_number < start + count, next_line=line_number)
                if not parts and count:
                    parts.append(line[:budget])
                    result["next_column"] = offset + budget
                break
            parts.append(line)
            budget -= len(line)
    result["text"] = "".join(parts)
    return result


def lookup(index, notes, args, workspace):
    if args.get("request_id"):
        return {"evidence": index["evidence"][args["request_id"]]}
    if "remaining_from" in args:
        start = int(args["remaining_from"])
        surface = index["surface"]
        remaining, _ = current_alerts(surface, workspace)
        if remaining is None:
            return {"source_status": "recheck"}
        return {"remaining_ids": remaining[start:start + 30], "total": len(remaining)}
    identity = args.get("review_task") or index.get("active")
    if identity:
        task = index["tasks"].get(identity, {})
        receipts = task.get("evidence", [])
        return dict(task_id=identity, status=task_status(task, notes, workspace),
                    conditions=task.get("conditions", []),
                    observations=[notes[key] for key in task.get("notes", [])[-3:]],
                    evidence={key: index["evidence"][key] for key in receipts[-6:]})
    return {"tasks": {k: task_status(v, notes, workspace) for k, v in index["tasks"].items()}}


def file_stamp(path):
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    return [stat.st_size, stat.st_mtime_ns]


def register_surface_report(path):
    output = os.environ.get("MAP_REVIEW_OUTPUTS")
    if output:
        with Path(output).open("a") as stream:
            stream.write(str(Path(path).resolve()) + "\n")


def task_index(revision, handoff):
    tasks = {}
    if handoff.get("review_revision") == revision - 1:
        findings = document(handoff.get("task_file")).get("findings", handoff["findings"])
        for identity, conditions in findings.items():
            tasks[identity] = dict(status="open", conditions=conditions if isinstance(conditions, list) else [])
    return dict(revision=revision, tasks=tasks, evidence={})


def surface_index(index, path, workspace, map_name):
    report = document(path)
    if report.get("revision") != index["revision"] or report.get("map", "").rsplit("/", 1)[-1] != map_name:
        return
    preview = "remaining_ids" in report and "audit" in report
    audit = Path(report["audit"]) if preview else Path(path)
    source = document(audit) if preview else report
    if not source.get("native") or "unresolved" not in source or source.get("revision") != index["revision"]:
        return
    relative = os.path.relpath(audit, workspace)
    stamp = file_stamp(audit)
    prior = index.get("surface", {})
    if preview and prior and prior["audit"] != relative:
        return
    if prior.get("audit") != relative or prior.get("stamp") != stamp:
        index["surface"] = dict(audit=relative, stamp=stamp, original=list(dict.fromkeys(source["unresolved"])))
    if preview:
        evidence = ("sites", "roadside_use_review", "outside_travel_disclosures", "walking_impact_review",
                    "outer_joint_review", "driving_surface_review")
        inputs = {report[key]: file_stamp(report[key]) for key in evidence if report.get(key)}
        index["surface"]["preview"] = dict(path=os.path.relpath(path, workspace), stamp=file_stamp(path),
                                            inputs=inputs, remaining=report["remaining_ids"])


def current_alerts(surface, workspace):
    if surface["stamp"] != file_stamp(workspace / surface["audit"]):
        return None, None
    preview = surface.get("preview")
    if (preview and preview["stamp"] == file_stamp(workspace / preview["path"])
            and all(stamp and stamp == file_stamp(path) for path, stamp in preview["inputs"].items())):
        return preview["remaining"], preview["path"]
    return surface["original"], None


def finish_job(index, row, outcome, workspace, map_name):
    row.update(status="finished", exit_code=outcome["exit_code"])
    if outcome["exit_code"] == 0:
        for output in outcome.get("review_outputs", []):
            surface_index(index, output, workspace, map_name)


def record_note(index, note_id, note):
    source = note["evidence_request"]
    evidence = index["evidence"].get(source, {})
    identity = note.get("task_id") or evidence.get("task_id") or note.get("path") or note["check"]
    task = index["tasks"].setdefault(identity, {})
    task.setdefault("notes", []).append(note_id)
    task["status"] = note.get("status", "open" if note.get("next_check") else "observed")
    if source in index["evidence"] and source not in task.get("evidence", ()):
        evidence.setdefault("task_id", identity)
        task.setdefault("evidence", []).append(source)
    if note.get("task_id") and task["status"] == "open" and not index.get("active"):
        index["active"] = identity
    if task["status"] in ("verified", "needs_changes") and index.get("active") == identity:
        index.pop("active")


def index_event(index, event, notes, workspace, map_name):
    if (event["revision"] != index["revision"] or event.get("role", event["stage"]) != "static_review"
            or event["stage"] != "static_review"):
        return
    request = event.get("request_id")
    kind = event["kind"]
    if kind == "agent_action" and event["action"]["kind"] == "tool":
        action = event["action"]
        if request in notes:
            record_note(index, request, notes[request])
        try:
            args = json.loads(action["arguments_json"] or "{}")
        except ValueError:
            args = {}
        target = args.get("review_task") if isinstance(args, dict) else None
        if isinstance(target, str) and target.strip():
            index["active"] = target.strip()
        row = dict(tool=action["tool"], question=action["reason"])
        if action["tool"] == "read" and isinstance(args, dict) and args.get("review_audit"):
            row["review_audit"] = True
        if index.get("active"):
            identity = index["active"]
            row["task_id"] = identity
            task = index["tasks"].setdefault(identity, dict(status="open"))
            if action["tool"] != "review":
                task.setdefault("evidence", []).append(request)
        index["evidence"][request] = row
        return
    if request not in index["evidence"] or kind not in ("action_result", "job_result", "action_error"):
        return
    row = index["evidence"][request]
    if kind == "action_error":
        row["error"] = event["error"]
        return
    result = event["result"]
    path = result.get("image_attached_to_next_request") or result.get("path")
    if path:
        row.update(path=os.path.relpath(path, workspace), file_stamp=result.get("review_file_stamp"))
        for key in ("start_line", "start_column", "next_line", "next_column", "start_byte", "truncated"):
            if key in result:
                row[key] = result[key]
        if row.get("review_audit"):
            surface_index(index, path, workspace, map_name)
    if result.get("written"):
        row["written"] = os.path.relpath(result["written"], workspace)
    if result.get("job_id"):
        row.update(job_id=result["job_id"], status=result.get("status", "running"))
        if result.get("log"):
            row["log"] = os.path.relpath(result["log"], workspace)
        outcome = result.get("result") or {}
        if "exit_code" in outcome:
            finish_job(index, row, outcome, workspace, map_name)


def observation(note, workspace):
    item = {k: v for k, v in note.items() if k not in ("check", "file_stamp", "task_id")}
    if "path" in item:
        stamp = file_stamp(workspace / item["path"])
        if not stamp or stamp != note.get("file_stamp"):
            item["source_status"] = "recheck"
    for key in ("observed", "next_check"):
        if len(item.get(key, "")) > 240:
            item[key] = item[key][:240] + "…"
    return item


def task_status(task, notes, workspace):
    checked = set()
    for key in reversed(task.get("notes", [])):
        note = notes[key]
        path = note.get("path")
        if path and path not in checked:
            if not note.get("file_stamp") or file_stamp(workspace / path) != note["file_stamp"]:
                return "recheck"
            checked.add(path)
    return task.get("status", "open")


def prior_view(index, ids, workspace):
    views = [key for key in ids if index["evidence"][key]["tool"] == "image"
             and index["evidence"][key].get("path")]
    if not views:
        return None
    last = index["evidence"][views[-1]]
    view = dict(path=last["path"], request_id=views[-1], question=last["question"][:160])
    if file_stamp(workspace / last["path"]) != last.get("file_stamp"):
        view["source_status"] = "recheck"
    return view


def task_packet(index, notes, workspace, filename):
    tasks = index["tasks"]
    active = index.get("active")
    packet = dict(file=os.path.relpath(filename, workspace))
    by_status = Counter()
    pending = []
    corrections = []
    for key, task in tasks.items():
        status = task_status(task, notes, workspace)
        by_status[status] += 1
        if key != active and status in ("open", "recheck", "observed"):
            pending.append(key)
        if status == "needs_changes":
            corrections.append(key)
        if key == active:
            focus = dict(id=key, status=status)
            if task.get("conditions"):
                focus["conditions"] = task["conditions"][:3]
            if task.get("notes"):
                focus["latest"] = observation(notes[task["notes"][-1]], workspace)
            ids = task.get("evidence", [])
            focus["checks"] = len(ids)
            focus["recent"] = ids[-3:]
            view = prior_view(index, ids, workspace)
            if view:
                focus["view"] = view
            packet["active"] = focus
    packet.update(counts=dict(by_status), pending=pending[:4])
    if corrections:
        packet["needs_changes"] = corrections[:4]
    if "surface" in index:
        surface = index["surface"]
        summary = dict(audit=surface["audit"], original=len(surface["original"]))
        remaining, coverage = current_alerts(surface, workspace)
        if remaining is None:
            summary["source_status"] = "recheck"
        else:
            if coverage:
                summary["coverage"] = coverage
            unseen = [key for key in remaining if key not in tasks]
            summary.update(remaining=len(remaining), unexamined_examples=unseen[:4])
        packet["surface"] = summary
    if index["evidence"]:
        last = next(reversed(index["evidence"].values()))
        if last.get("path"):
            matching = [key for key, row in index["evidence"].items()
                        if row.get("path") == last["path"] and row["tool"] == last["tool"]
                        and row.get("start_line") == last.get("start_line")
                        and row.get("start_column", 0) == last.get("start_column", 0)
                        and row.get("start_byte") == last.get("start_byte")
                        and row.get("file_stamp") and row["file_stamp"] == last.get("file_stamp")]
            if len(matching) > 1:
                prior = index["evidence"][matching[-2]]
                repeated = dict(uses=len(matching), previous=matching[-2], question=prior["question"])
                previous = next((n for n in reversed(notes.values()) if n["evidence_request"] in matching), None)
                if previous:
                    repeated["observation"] = observation(previous, workspace)
                packet["revisited"] = repeated
    return packet
