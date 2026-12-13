"""Associate review findings and construction evidence with graph tasks."""
from collections import defaultdict
import json
from pathlib import Path


GRAPH_INPUTS = ("information_graph", "generation_conditions")


def document(path):
    if path and Path(path).is_file():
        try:
            data = json.loads(Path(path).read_text())
        except (UnicodeDecodeError, ValueError):
            return {}
        if isinstance(data, dict):
            return data
    return {}


def reference(workspace, owner, value):
    if isinstance(value, str) and value:
        for base in (workspace, Path(owner).parent):
            path = (base / value).resolve()
            if path.is_file():
                return str(path)
    return None


def manifest_inputs(workspace, name, path, revision, *, required=False):
    data = document(path)
    if data.get("revision", revision) != revision:
        if required:
            raise ValueError(f"{name} refers to a different revision: {path}")
        return {}
    values = {key: data.get(key) for key in GRAPH_INPUTS}
    if name == "structure_report" and not values["generation_conditions"]:
        values["generation_conditions"] = data.get("source_generation_conditions")
    inputs = {}
    for key, value in values.items():
        if isinstance(value, str) and value:
            resolved = reference(workspace, path, value)
            if resolved:
                inputs[key] = resolved
            elif required:
                raise ValueError(f"{name} references a missing {key}: {value}")
    return inputs


def register_inputs(artifacts, inputs, revision):
    for name, path in inputs.items():
        existing = artifacts.get(name, {})
        if existing.get("path") != path or existing.get("stage") != "information":
            artifacts[name] = dict(path=path, stage="information", revision=revision)


def review_handoff(workspace, feedback, artifacts, review_files, graph_enabled, *, archived=False):
    stage, revision = feedback["from_stage"], feedback["revision"]
    submitted = document(review_files.get(stage))
    findings = {item["id"]: [] for item in feedback["findings"]}
    handoff = dict(review_revision=revision, review_stage=stage, review_artifacts=review_files,
                   findings=findings)
    if submitted.get("revision", revision) != revision:
        message = f"The {stage} report must refer to revision {revision}."
        if not archived:
            raise ValueError(message)
        handoff["review_reference_issue"] = message
        return handoff, {}
    if not graph_enabled:
        return handoff, {}

    candidate = {k: artifacts[k]["path"] for k in GRAPH_INPUTS if k in artifacts}
    graph_info = submitted.get("graph", {})
    graph_info = graph_info if isinstance(graph_info, dict) else {}
    owner = review_files.get(stage, workspace)
    graph_path = candidate.get("information_graph")
    handoff["candidate"] = candidate
    for name in ("runtime_manifest", "structure_report"):
        manifest = artifacts.get(name, {})
        if manifest.get("revision") == revision:
            path = manifest["path"]
            data = document(path)
            value = data.get("source_information_delta")
            if data.get("revision", revision) == revision and value:
                handoff["source_information_delta"] = dict(manifest=path, file=reference(workspace, path, value))
                if not handoff["source_information_delta"]["file"]:
                    handoff["source_information_delta"]["unavailable_reference"] = value
                break
    references = {key: reference(workspace, owner, graph_info[key])
                  for key in ("current_graph", "reviewed_graph", "review") if graph_info.get(key)}
    missing = {key: graph_info[key] for key, path in references.items() if not path}
    if missing:
        handoff["unavailable_review_files"] = missing
    current = references.get("current_graph")
    if "current_graph" in missing or (current and graph_path and current != graph_path):
        message = f"The reviewed graph does not match an available candidate: {graph_info['current_graph']}"
        if not archived:
            raise ValueError(message)
        handoff["review_reference_issue"] = message
        return handoff, {}
    reviewed = references.get("reviewed_graph")
    properties = references.get("review")
    if reviewed:
        handoff["reviewed_graph"] = reviewed
    if properties:
        handoff["property_review"] = properties
    if current and not graph_path:
        handoff["current_graph"] = current

    reported = {f["id"]: f for f in submitted.get("findings", []) if isinstance(f, dict) and "id" in f}
    affected = {key: reported.get(key, {}).get("affected_conditions", []) for key in findings}
    if (len(findings) == 1 and not any(affected.values())
            and (not reported or reported.keys() == findings.keys())):
        affected[next(iter(findings))] = graph_info.get("affected_conditions", [])
    if not any(affected.values()):
        return handoff, {}

    from .information_graph import latest_decisions, task_packet

    data = document(reviewed or graph_path or current)
    rows = document(properties).get("feedback", data.get("property_reviews", []))
    reviews = {(r["task"], r["source_id"]): r for r in rows if "task" in r and "source_id" in r}
    decisions = latest_decisions(data) if "decisions" in data else {}
    by_property = defaultdict(list)
    for (task, source), row in reviews.items():
        for prop in row.get("missing_properties", []):
            by_property[source, prop].append(task)
    for (task, source), decision in decisions.items():
        for prop in decision.get("required_properties", []):
            if task not in by_property[source, prop] and (task, source) not in reviews:
                by_property[source, prop].append(task)

    roots = set()
    for finding, conditions in affected.items():
        for entry in conditions:
            if isinstance(entry, str) and "/" in entry:
                source, prop = entry.rsplit("/", 1)
                entry = dict(source_id=source, property=prop)
            if not isinstance(entry, dict) or not entry.get("source_id") or not entry.get("property"):
                continue
            source, prop = entry["source_id"], entry["property"]
            roots.add(source)
            tasks = [entry["task"]] if entry.get("task") else by_property[source, prop] or [None]
            for task in tasks:
                condition = dict(source_id=source, property=prop)
                if task:
                    condition["task"] = task
                row = reviews.get((task, source), {})
                if prop in row.get("missing_properties", []):
                    condition["missing_in_review"] = True
                    if entry.get("next_actions"):
                        condition["next_actions"] = entry["next_actions"]
                    elif row["missing_properties"] == [prop] and row.get("next_actions"):
                        condition["next_actions"] = row["next_actions"]
                    elif row.get("next_actions"):
                        condition["see_property_review"] = True
                if condition not in findings[finding]:
                    findings[finding].append(condition)

    known = roots.intersection(n["id"] for n in data.get("nodes", []))
    if roots - known:
        handoff["unmapped_sources"] = sorted(roots - known)
    if not known:
        return handoff, {}
    packet = task_packet(data, sorted(known), hops=1)
    dependencies = dict(roots=sorted(known), nodes=[[n["id"], n["kind"]] for n in packet["nodes"]],
                        edges=[[e["source"], e["relation"], e["target"]] for e in packet["edges"]],
                        decisions=[{k: d[k] for k in ("source_id", "task", "choice")} for d in packet["decisions"]])
    return handoff, dependencies


def evidence_step(progress, findings, request_id, action, result, note, workspace):
    finding = note.get("finding_id")
    if not finding and len(findings) == 1:
        finding = next(iter(findings))
    if not isinstance(finding, str) or finding not in findings:
        return
    item = progress.setdefault(finding, {})
    last = item.get("last_tool", {})
    images = item.setdefault("images", {})
    if note.get("confirmed"):
        source = note.get("evidence_request") or last.get("request_id")
        observation = dict(confirmed=note["confirmed"], recorded_in=request_id)
        if source:
            observation["evidence_request"] = source
            if source == last.get("request_id"):
                observation["evidence"] = {k: v for k, v in last.items() if k != "request_id"}
        item.setdefault("observations", []).append(observation)
        for image in images.values():
            if image["request_id"] == source:
                image["observation"] = dict(evidence_request=source, confirmed=note["confirmed"])
                break
        item.pop("next_check", None)
    if note.get("next_check"):
        item["next_check"] = note["next_check"]
    if action["kind"] != "tool":
        return
    receipt = dict(tool=action["tool"], request_id=request_id)
    for field in ("path", "written", "image_attached_to_next_request", "image_mtime_ns", "job_id", "status", "error"):
        if field in result:
            value = result[field]
            if field in ("path", "written", "image_attached_to_next_request"):
                path = Path(value)
                value = str(path.relative_to(workspace)) if path.is_relative_to(workspace) else str(path)
            receipt[field] = value
    if "image_attached_to_next_request" in receipt:
        path = receipt["image_attached_to_next_request"]
        image = images.pop(path, {})
        if "image_mtime_ns" in receipt:
            if image.get("image_mtime_ns") != receipt["image_mtime_ns"]:
                image.pop("observation", None)
            image["image_mtime_ns"] = receipt["image_mtime_ns"]
        image.update(request_id=request_id, uses=image.get("uses", 0) + 1,
                     question=note.get("next_check") or action["reason"])
        images[path] = image
    item["last_tool"] = receipt
    if isinstance(result.get("result"), dict) and "exit_code" in result["result"]:
        receipt["exit_code"] = result["result"]["exit_code"]


def finish_repair_job(progress, request_id, result):
    for item in progress.values():
        receipt = item.get("last_tool", {})
        if receipt.get("request_id") == request_id and receipt.get("job_id") == result["job_id"]:
            receipt.update(status=result["status"], wait_outcome=result["wait_outcome"])
            if isinstance(result.get("result"), dict):
                receipt["exit_code"] = result["result"].get("exit_code")
            return True
    return False


def progress_packet(progress):
    packet = {}
    for key, item in progress.items():
        entry = {k: v for k, v in item.items() if k not in ("images", "observations")}
        if item.get("observations"):
            entry["recent_observations"] = item["observations"][-3:]
        entry["recent_images"] = [dict(path=path, **image)
                                  for path, image in list(item["images"].items())[-3:]]
        packet[key] = entry
    return packet
