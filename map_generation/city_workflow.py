"""Manage construction stages, review feedback, and saved runs."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import signal
import sys
import time
from datetime import datetime, timezone

from .repair_tasks import (GRAPH_INPUTS, evidence_step, finish_repair_job, manifest_inputs, progress_packet,
                           register_inputs, review_handoff)
from . import review_tasks


STAGES = (
    "source_selection", "coarse", "fusion", "information", "structure",
    "appearance", "compile", "static_review", "dynamic_review", "delivery",
)
REVIEW_STAGES = {"static_review", "dynamic_review"}
ROLE_INSTRUCTIONS = {
    "decision": ("construction.md",),
    "static_review": ("review.md",),
    "dynamic_review": ("review.md", "dynamic_policy.md"),
}
REQUIRED_ARTIFACTS = {
    "source_selection": {"city_config", "source_catalog", "area_selection"},
    "coarse": {"coarse_scene"},
    "fusion": {"fused_scene", "source_review"},
    "information": {"information_graph", "generation_conditions"},
    "structure": {"structure_report", "road_scene"},
    "appearance": {"appearance_report", "asset_manifest", "road_appearance_plan"},
    "compile": {"native_build", "runtime_manifest", "surface_geometry", "road_calibration"},
    "static_review": {"static_review", "native_views", "surface_continuity", "road_appearance"},
    "dynamic_review": {"dynamic_review", "driving_results", "traffic_results", "paired_results", "dynamic_policy_results"},
    "delivery": {"delivery_manifest", "reproduction_manifest"},
}

def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".writing")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def action_schema():
    string = {"type": "string"}
    return {
        "type": "object", "additionalProperties": False,
        "properties": {
            "kind": {"type": "string", "enum": ["tool", "advance", "feedback", "blocked"]},
            "reason": string, "tool": string, "arguments_json": string,
            "artifacts": {"type": "array", "items": {
                "type": "object", "additionalProperties": False,
                "properties": {"name": string, "path": string}, "required": ["name", "path"]}},
            "target_stage": string,
            "findings": {"type": "array", "items": {
                "type": "object", "additionalProperties": False,
                "properties": {"id": string, "description": string, "required_change": string,
                               "evidence": {"type": "array", "items": string}},
                "required": ["id", "description", "required_change", "evidence"]}},
            "summary": string,
        },
        "required": ["kind", "reason", "tool", "arguments_json", "artifacts", "target_stage", "findings", "summary"],
    }


class CityWorkflow:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.state_path = self.directory / "state.json"
        self.state = read_json(self.state_path)
        self.config = self.state["config"]
        self.workspace = Path(self.config["workspace"]).resolve()
        self._workers = {}
        if "role_recent" not in self.state:
            history = {}
            action_roles = {}
            for item in self.state.get("recent", []):
                stage = item["stage"]
                role = item.get("role") or (stage if stage in REVIEW_STAGES else "decision")
                identity = item.get("request_id")
                if item["kind"] == "agent_action":
                    action_roles[identity] = role
                elif identity and not item.get("role"):
                    if identity not in action_roles:
                        continue
                    role = action_roles[identity]
                history.setdefault(role, []).append(dict(item, role=role))
            self.state["role_recent"] = history
        self.state["jobs"] = sorted({*self.state["jobs"], *(p.name for p in (self.directory / "jobs").glob("job-*"))})

    @classmethod
    def create(cls, directory, config):
        directory = Path(directory).resolve()
        if (directory / "state.json").exists():
            raise ValueError("A workflow already exists here; use resume.")
        workspace = Path(config["workspace"]).resolve()
        if not workspace.is_dir():
            raise ValueError(f"Missing workspace: {workspace}")
        if not config.get("resources"):
            raise ValueError("Supply the allocated GPU/CPU resource pairs.")
        config = dict(config, workspace=str(workspace))
        write_json(directory / "state.json", {
            "version": 1, "created_at": utc_now(), "config": config,
            "stage": STAGES[0], "status": "running", "revision": 1,
            "sequence": 0, "pending_request": None, "artifacts": {},
            "completed_stages": [], "feedback": [], "recent": [], "jobs": [],
        })
        return cls(directory)

    def save(self):
        write_json(self.state_path, self.state)

    def role(self):
        stage = self.state["stage"]
        return stage if stage in REVIEW_STAGES else "decision"

    def stages(self):
        return STAGES

    def required_artifacts(self, stage):
        required = set(REQUIRED_ARTIFACTS[stage])
        if stage in ('compile', 'static_review') and 'road_appearance_plan' not in self.state['artifacts']:
            required.add('road_appearance_plan')
        if stage == 'static_review' and 'road_calibration' not in self.state['artifacts']:
            required.add('road_calibration')
        return required

    def agent_settings(self, role=None):
        settings = dict(self.config["agent"])
        roles = settings.pop("roles", {})
        settings.update(roles.get(role or self.role(), {}))
        return settings

    def configure_agent(self, settings):
        for role in ("decision", *sorted(REVIEW_STAGES)):
            resolved = {**settings, **settings.get("roles", {}).get(role, {})}
            if resolved.get("provider") not in {"mailbox", "http"} or not resolved.get("model"):
                raise ValueError(f"Agent role {role} needs provider (mailbox/http) and model.")
            if resolved["provider"] == "http" and not resolved.get("base_url"):
                raise ValueError(f"HTTP Agent role {role} needs base_url.")
        self.config["agent"] = settings
        self.event("agent_configuration", {"settings": settings,
            "pending_request_preserved": self.state.get("pending_request")})

    def job_index(self):
        jobs = []
        for identity in self.state["jobs"]:
            folder = self.directory / "jobs" / identity
            result = folder / "result.json"
            if result.exists() and identity not in self.state["jobs"][-8:]:
                continue
            spec = read_json(folder / "spec.json")
            jobs.append({"job_id": identity, "resource": spec["resource"],
                         "service": spec.get("service", False),
                         "purpose": spec.get("purpose", ""), "spec": str(folder / "spec.json"),
                         "result": str(result) if result.exists() else None,
                         "log": str(folder / "output.log"),
                         "status": "finished" if result.exists() else "running"})
        return jobs

    def compact_job_paths(self, packet):
        if not packet["jobs"] or not self.workspace.is_relative_to(self.directory):
            return

        paths = {}
        for job in packet["jobs"]:
            for field in ("spec", "result", "log"):
                path = job[field]
                if path:
                    paths[path] = os.path.relpath(path, self.workspace)
                    job[field] = paths[path]

        for event in packet["recent_events"]:
            if event["kind"] != "action_result":
                continue
            receipt = event["result"]
            if "job_id" in receipt and "spec" in receipt and "log_tail" not in receipt:
                for field in ("spec", "log"):
                    path = receipt.get(field)
                    if path in paths:
                        receipt[field] = paths[path]
        packet["job_paths_relative_to"] = "environment.workspace"

    def event(self, kind, content, role=None):
        role = role or self.role()
        item = {"time": utc_now(), "stage": self.state["stage"],
                "revision": self.state["revision"], "role": role, "kind": kind, **content}
        with (self.directory / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
        self.state["recent"].append(item)
        self.state["recent"] = self.state["recent"][-12:]
        self.state.setdefault("role_recent", {}).setdefault(role, []).append(item)
        self.state["role_recent"][role] = self.state["role_recent"][role][-12:]

    def prompt_events(self, role):
        events = deepcopy(self.state.get("role_recent", {}).get(role, []))
        results = {item["request_id"]: item.get("result", {}) for item in events
                   if item["kind"] == "action_result" and "request_id" in item}
        for item in events:
            action = item.get("action", {})
            raw = action.get("arguments_json") or "{}"
            has_note = role in REVIEW_STAGES and '"review_note"' in raw
            if item["kind"] != "agent_action" or (action.get("tool") != "write" and not has_note):
                continue
            try:
                arguments = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(arguments, dict):
                continue
            if has_note and "review_note" in arguments:
                arguments.pop("review_note")
                action["arguments_json"] = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
            if (action.get("tool") != "write" or not isinstance(arguments.get("text"), str)
                    or len(arguments["text"]) < 1024):
                continue
            summary = {key: value for key, value in arguments.items() if key != "text"}
            summary["text_characters"] = len(arguments["text"])
            edit = results.get(item["request_id"], {}).get("edit_record")
            if edit:
                summary["text_file"] = str(Path(edit) / "after.txt")
            action.pop("arguments_json")
            action["arguments_summary"] = summary
            item["action_file"] = str(self.directory / "actions" / (item["request_id"] + ".json"))
        seen = {}
        for item in reversed(events):
            result = item.get("result")
            if not isinstance(result, dict):
                continue
            result.pop("review_file_stamp", None)
            for field in ("text", "log_tail"):
                text = result.get(field)
                if not isinstance(text, str) or len(text) < 512:
                    continue
                key = (field, result.get("path"), result.get("job_id"),
                       result.get("start_line"), result.get("start_byte"), text)
                if key in seen:
                    result.pop(field)
                    result[field + "_in_request"] = seen[key]
                else:
                    seen[key] = item.get("request_id")
        if role == "static_review":
            review_tasks.compact_results(events, self.workspace)
        return events

    def review_notes_path(self):
        return self.directory / "reviews" / f"r{self.state['revision']}" / f"{self.role()}-notes.json"

    def static_index(self):
        path = self.review_notes_path().with_name("static_review-tasks.json")
        revision = self.state["revision"]
        index = getattr(self, "_review_index", None)
        if not index or index["revision"] != revision:
            index = read_json(path) if path.is_file() else review_tasks.task_index(
                revision, self.state.get("repair_tasks", {}))
            self._review_index = index
        journal = self.directory / "events.jsonl"
        changed = not path.is_file()
        if journal.is_file() and journal.stat().st_size > index.get("offset", 0):
            notes = self.review_notes_path()
            observations = read_json(notes) if notes.is_file() else {}
            with journal.open("rb") as stream:
                stream.seek(index.get("offset", 0))
                for line in stream:
                    review_tasks.index_event(index, json.loads(line), observations, self.workspace,
                                             self.config.get("map_name"))
                index["offset"] = stream.tell()
            changed = True
        for row in index["evidence"].values():
            if row.get("status") != "running":
                continue
            result = self.directory / "jobs" / row["job_id"] / "result.json"
            if result.is_file():
                review_tasks.finish_job(index, row, read_json(result), self.workspace, self.config.get("map_name"))
                changed = True
        if changed:
            write_json(path, index)
        return index

    def remember_review_note(self, note, events, request_id, evidence_index=None):
        fields = ("check", "observed", "evidence_request")
        if not isinstance(note, dict) or not all(isinstance(note.get(k), str) and note[k].strip() for k in fields):
            return "Supply check, observed and evidence_request."
        source = next((e["result"] for e in reversed(events)
                       if e["kind"] in ("action_result", "job_result") and e.get("role", e["stage"]) == self.role()
                       and e.get("revision") == self.state["revision"] and e.get("request_id") == note["evidence_request"]), {})
        entry = {k: note[k].strip() for k in fields}
        if self.role() == "static_review":
            if isinstance(note.get("task_id"), str) and note["task_id"].strip():
                entry["task_id"] = note["task_id"].strip()
            if note.get("status") in ("open", "verified", "needs_changes"):
                if note["status"] != "open" and note.get("next_check"):
                    return "Keep the task open while a check is pending."
                entry["status"] = note["status"]
        evidence = source.get("image_attached_to_next_request") or source.get("path")
        if evidence:
            entry.update(path=os.path.relpath(evidence, self.workspace), file_stamp=source.get("review_file_stamp"))
        elif source.get("job_id") and source.get("status") == "finished":
            entry["job_id"] = source["job_id"]
        elif self.role() == "static_review":
            saved = (evidence_index or {}).get(note["evidence_request"], {})
            if saved.get("path"):
                entry.update(path=saved["path"], file_stamp=saved.get("file_stamp"))
            elif saved.get("job_id") and saved.get("status") == "finished":
                entry["job_id"] = saved["job_id"]
            else:
                return "Cite a file, image or finished job from this static review."
        else:
            return "Cite a recent image, file read or finished job from this review."
        if evidence_index is not None and "task_id" not in entry:
            task = evidence_index.get(entry["evidence_request"], {}).get("task_id")
            if task:
                entry["task_id"] = task
        if isinstance(note.get("next_check"), str) and note["next_check"].strip():
            entry["next_check"] = note["next_check"].strip()
        path = self.review_notes_path()
        notes = read_json(path) if path.is_file() else {}
        notes[request_id] = entry
        write_json(path, notes)

    def review_progress(self):
        path = self.review_notes_path()
        if not path.is_file():
            return {}
        checks = {}
        for entry in reversed(read_json(path).values()):
            name = entry.get("task_id") or entry["check"]
            if name in checks:
                continue
            checks[name] = review_tasks.observation(entry, self.workspace)
            if len(checks) == 6:
                break
        return {"file": os.path.relpath(path, self.workspace), "checks": checks}

    def api_usage(self):
        from map_generation.agent_provider import message_input_type

        counts = dict(completed_calls=0, usage_reported_calls=0, cache_reported_calls=0,
                      cache_hit_calls=0, cache_write_reported_calls=0, prompt_tokens=0,
                      completion_tokens=0, cached_prompt_tokens=0, cache_write_tokens=0)
        by_input = {}
        for path in (self.directory / "responses").glob("*.json"):
            response = read_json(path)
            metadata = response.get("metadata", {})
            if metadata.get("transport") != "chat_completions":
                continue
            usage = response.get("raw_response", {}).get("usage") or {}
            details = usage.get("prompt_tokens_details") or {}
            input_type = metadata.get("input_type")
            if input_type is None:
                request_path = self.directory / "requests" / path.name
                input_type = message_input_type(read_json(request_path)["messages"]) if request_path.is_file() else "unknown"
            group = by_input.setdefault(input_type, counts.copy())
            group["completed_calls"] += 1
            if "prompt_tokens" in usage and "completion_tokens" in usage:
                group["usage_reported_calls"] += 1
                group["prompt_tokens"] += usage["prompt_tokens"]
                group["completion_tokens"] += usage["completion_tokens"]
            if details.get("cached_tokens") is not None:
                group["cache_reported_calls"] += 1
                group["cached_prompt_tokens"] += details["cached_tokens"]
                group["cache_hit_calls"] += int(details["cached_tokens"] > 0)
            if details.get("cache_write_tokens") is not None:
                group["cache_write_reported_calls"] += 1
                group["cache_write_tokens"] += details["cache_write_tokens"]
        totals = {key: sum(group[key] for group in by_input.values()) for key in counts}
        return {**totals, "by_input": by_input}

    def path(self, value):
        path = Path(value)
        return path.resolve() if path.is_absolute() else (self.workspace / path).resolve()

    def reopen(self, instruction):
        if self.state["status"] != "complete":
            raise ValueError("reopen requires a completed workflow; use respond or note for an active run.")
        snapshot = self.directory / "completions" / f"completion-{self.state['sequence']:05d}.json"
        write_json(snapshot, self.state)
        self.state.setdefault("external_instructions", []).append(instruction)
        self.event("workflow_reopened", {"previous_status": "complete",
                                        "completion_snapshot": str(snapshot), **instruction})
        self.state.update(status="running", pending_request=None)

    def repairing(self):
        feedback = self.state["feedback"]
        return (self.role() == "decision" and bool(feedback)
                and feedback[-1].get("revision") == self.state["revision"] - 1
                and STAGES.index(self.state["stage"]) <= STAGES.index(feedback[-1]["from_stage"])
                and self.state["stage"] != "delivery")

    def repair_handoff(self, feedback, artifacts, submitted, *, archived=False):
        graph_enabled = "information_graph" in self.required_artifacts("information")
        handoff, dependencies = review_handoff(self.workspace, feedback, artifacts, submitted, graph_enabled,
                                               archived=archived)
        folder = self.directory / "repairs" / f"revision-{feedback['revision'] + 1:04d}"
        handoff["progress_file"] = str(folder / "progress.json")
        if dependencies:
            path = folder / "dependencies.json"
            write_json(path, dependencies)
            handoff["dependency_file"] = str(path)
            if len(json.dumps(dependencies, ensure_ascii=False)) <= 4000:
                handoff["dependencies"] = dependencies
        path = folder / "tasks.json"
        write_json(path, handoff)
        packet = dict(handoff, task_file=str(path))
        if len(json.dumps(handoff["findings"], ensure_ascii=False)) > 5000:
            packet["findings"] = {key: {"affected_count": len(conditions)}
                                  for key, conditions in handoff["findings"].items()}
        return packet

    def archived_inputs(self, artifacts, revision):
        inputs = {}
        for name in ("structure_report", "runtime_manifest"):
            report = artifacts.get(name, {})
            if report.get("revision") == revision:
                inputs.update(manifest_inputs(self.workspace, name, report["path"], revision))
        return inputs

    def restore_repair(self):
        graph_enabled = "information_graph" in self.required_artifacts("information")
        if "candidate_inputs_registered" not in self.state:
            if graph_enabled:
                revision = self.state["revision"]
                artifacts = self.state["artifacts"]
                register_inputs(artifacts, self.archived_inputs(artifacts, revision), revision)
            self.state["candidate_inputs_registered"] = True
        if self.state.get("repair_tasks") or not self.repairing():
            return
        feedback = self.state["feedback"][-1]
        revision = feedback["revision"]
        snapshot = self.directory / "revisions" / f"revision-{revision:04d}.json"
        artifacts = read_json(snapshot)["artifacts"] if snapshot.is_file() else {}
        if graph_enabled:
            register_inputs(artifacts, self.archived_inputs(artifacts, revision), revision)
        files = {}
        progress = {}
        findings = {f["id"] for f in feedback["findings"]}
        journal = self.directory / "events.jsonl"
        if journal.is_file():
            with journal.open() as stream:
                tool_action = None
                for line in stream:
                    event = json.loads(line)
                    event_revision = event["revision"]
                    action = event.get("action", {})
                    if (event_revision == revision and event["stage"] == feedback["from_stage"]
                            and action.get("kind") == "feedback" and action.get("findings") == feedback["findings"]):
                        files = {a["name"]: str(self.path(a["path"])) for a in action["artifacts"]}
                        stage = feedback["from_stage"]
                        if stage not in files:
                            report = self.directory / stage / f"r{revision}" / f"{stage}.json"
                            if report.is_file():
                                signed = read_json(report)
                                ids = {f.get("id") for f in signed.get("findings", []) if isinstance(f, dict)}
                                if (signed.get("request_id") == event["request_id"]
                                        and signed.get("revision") == revision and ids == findings):
                                    files[stage] = str(report)
                    elif (event_revision == revision + 1 and event["stage"] not in REVIEW_STAGES
                          and event.get("role", "decision") == "decision"):
                        if action.get("kind") == "tool":
                            tool_action = event
                        elif event["kind"] == "job_result":
                            finish_repair_job(progress, event.get("request_id"), event["result"])
                        elif (tool_action and event["kind"] in {"action_result", "action_error"}
                              and event.get("request_id") == tool_action["request_id"]):
                            result = event.get("result") or {"error": event.get("error")}
                            evidence_step(progress, findings, event["request_id"], tool_action["action"],
                                          result, {}, self.workspace)
                            tool_action = None
        self.state["repair_tasks"] = self.repair_handoff(feedback, artifacts, files, archived=True)
        self.state["repair_progress"] = progress
        write_json(self.state["repair_tasks"]["progress_file"], progress)
        if graph_enabled and "information" in self.state["completed_stages"]:
            inputs = {k: artifacts[k]["path"] for k in GRAPH_INPUTS if k in artifacts
                      and self.state["artifacts"].get(k, {}).get("revision", 0) <= revision}
            register_inputs(self.state["artifacts"], inputs, revision)

    def request(self):
        from map_generation.agent_provider import AgentRequest, workflow_parameters
        pending = self.state.get("pending_request")
        if pending:
            stored = read_json(self.directory / "requests" / (pending + ".json"))
            return AgentRequest(**stored)
        self.restore_repair()
        number = self.state["sequence"] + 1
        identity = f"{self.config['run_id']}-{number:05d}"
        stage = self.state["stage"]
        role = self.role()
        setting = self.agent_settings(role)
        workflow_root = Path("configs/workflows")
        instruction_files = [
            workflow_root / "prompts/common.md",
            workflow_root / "instructions/method.md",
            *(workflow_root / "instructions" / name for name in ROLE_INSTRUCTIONS[role]),
            workflow_root / "prompts" / f"{role}.md",
        ]
        instructions = "\n\n".join((self.workspace / path).read_text() for path in instruction_files)
        packet = {
            "task": self.config["task"], "run_id": self.config["run_id"],
            "run_directory": str(self.directory),
            "role": role,
            "role_session": f"{self.config['run_id']}/{role}",
            "environment": self.config,
            "enabled_stages": self.stages(),
            "tool_reference": TOOL_REFERENCE,
            "instruction_files": [str(path) for path in instruction_files],
            "recipe": "configs/workflows/instructions/construction.md",
            "tool_catalog": "configs/workflows/city_tools.json",
            "full_event_log": str(self.directory / "events.jsonl"),
            "job_directory": str(self.directory / "jobs"),
            "stage": stage, "revision": self.state["revision"],
            "required_artifacts_to_advance": sorted(self.required_artifacts(stage)),
            "artifacts": self.state["artifacts"], "completed_stages": self.state["completed_stages"],
            "feedback": self.state["feedback"],
            "prior_revision_manifests": [str(p) for p in sorted((self.directory / "revisions").glob("*.json"))],
            **({"repair_tasks": self.state["repair_tasks"]} if self.repairing() else {}),
            "external_instructions": self.state.get("external_instructions", []),
            "jobs": self.job_index(),
            "recent_events": self.prompt_events(role),
            **({"repair_progress": progress_packet(self.state["repair_progress"])}
               if self.repairing() and self.state.get("repair_progress") else {}),
        }
        if role in REVIEW_STAGES:
            progress = self.review_progress()
            if progress:
                packet["review_progress"] = progress
        if role == "static_review":
            packet["tool_reference"] = dict(TOOL_REFERENCE,
                review={"review_task": "task ID, or omit for the active check",
                        "request_id": "look up one earlier result", "remaining_from": "surface alert offset"},
                read={**TOOL_REFERENCE["read"], "start_column": 0,
                      "surface_guide": review_tasks.SURFACE_GUIDE,
                      "sections_as_start_line_and_lines": review_tasks.surface_sections(self.workspace)})
            notes = self.review_notes_path()
            packet["review_tasks"] = review_tasks.task_packet(
                self.static_index(), read_json(notes) if notes.is_file() else {}, self.workspace,
                notes.with_name("static_review-tasks.json"))
            active = packet["review_tasks"].get("active")
            if active and "review_progress" in packet:
                packet["review_progress"]["checks"].pop(active["id"], None)
        if setting["provider"] == "http" and not self.state.get("next_images"):
            self.compact_job_paths(packet)
        content = [{"type": "text", "text": json.dumps(packet, ensure_ascii=False, separators=(",", ":"))}]
        for item in self.state.pop("next_images", []):
            content.append({"type": "image_file", "path": item, "detail": "high"})
        messages = [{"role": "system", "content": instructions}, {"role": "user", "content": content}]
        params = {"request_id": identity, "model": setting["model"],
                  "messages": messages, "response_schema": action_schema(),
                  "parameters": workflow_parameters(setting),
                  "response_mode": setting.get("response_mode", "json_schema")}
        if setting["provider"] == "http":
            params["context_prefix_ends"] = ["job_directory", "external_instructions"]
        write_json(self.directory / "requests" / (identity + ".json"), params)
        self.state.update(sequence=number, pending_request=identity)
        self.save()
        return AgentRequest(**params)

    def apply(self, action, request_id):
        if request_id != self.state["pending_request"]:
            raise ValueError("Response is for a different workflow request.")
        self.restore_repair()
        write_json(self.directory / "actions" / (request_id + ".json"), action)
        issuing_role = self.role()
        evidence = self.static_index()["evidence"] if issuing_role == "static_review" else None
        previous_events = self.state.get("role_recent", {}).get(issuing_role, ())
        repair = self.state.get("repair_tasks") if self.repairing() else None
        progress = self.state.get("repair_progress")
        note = {}
        self.event("agent_action", {"request_id": request_id, "action": action})
        try:
            kind = action["kind"]
            if not action.get("reason"):
                raise ValueError("Supply the evidence-based reason for this action.")
            if kind == "tool":
                arguments = json.loads(action["arguments_json"] or "{}")
            elif repair and action.get("arguments_json"):
                try:
                    arguments = json.loads(action["arguments_json"])
                except ValueError:
                    arguments = {}
            else:
                arguments = {}
            if repair and isinstance(arguments, dict):
                note = arguments.pop("repair", {})
            if kind == "tool":
                if action["tool"] in {"stop", "restart_service"}:
                    arguments.setdefault("reason", action["reason"])
                note_error = None
                if issuing_role in REVIEW_STAGES and "review_note" in arguments:
                    try:
                        note_error = self.remember_review_note(arguments.pop("review_note"), previous_events,
                                                               request_id, evidence)
                    except OSError as error:
                        note_error = str(error)
                result = self.tool(action["tool"], arguments)
                if issuing_role in REVIEW_STAGES:
                    path = result.get("image_attached_to_next_request") or result.get("path")
                    if path:
                        result["review_file_stamp"] = review_tasks.file_stamp(path)
                    if note_error:
                        result["review_note_error"] = note_error
            elif kind == "advance":
                result = self.advance(action)
            elif kind == "feedback":
                result = self.feedback(action)
            elif kind == "blocked":
                self.state["status"] = "blocked"
                result = {"blocking_question": action["summary"], "findings": action["findings"]}
            else:
                raise ValueError(f"Unknown action kind: {kind}")
            self.event("action_result", {"request_id": request_id, "result": result}, issuing_role)
        except (ValueError, OSError, KeyError, TypeError) as error:
            result = {"error": str(error)}
            self.event("action_error", {"request_id": request_id, "error": str(error),
                                        "error_type": type(error).__name__}, issuing_role)
        if issuing_role == "static_review" and action.get("kind") == "tool":
            self.static_index()
        if repair and (action.get("kind") == "tool" or note):
            evidence_step(progress, repair["findings"],
                          request_id, action, result, note if isinstance(note, dict) else {}, self.workspace)
            write_json(repair["progress_file"], progress)
        self.state["pending_request"] = None
        self.save()

    def check_road_appearance(self, stage, supplied, review=None):
        from scripts.scene.measure_road_appearance import (
            check_adopted_inputs, check_outer_coverage, load_plan, validate_report, validate_review,
        )
        artifacts = self.state['artifacts']
        revision = self.state['revision']
        directory = self.directory / 'road_appearance' / f'revision-{revision:04d}'
        plan_path = supplied.get('road_appearance_plan') or artifacts['road_appearance_plan']['path']
        plan = load_plan(plan_path, self.config['map_name'])
        if 'road_appearance_plan' in supplied and 'fused_scene' in artifacts:
            check_outer_coverage(plan, artifacts['fused_scene']['path'])
        if 'road_calibration' in supplied:
            calibration = validate_report(supplied['road_calibration'], plan, revision, 'calibration')
            if stage == 'compile':
                check_adopted_inputs(calibration, supplied['runtime_manifest'])
        if stage == 'static_review':
            if 'road_calibration' not in supplied:
                calibration = read_json(artifacts['road_calibration']['path'])
                check_adopted_inputs(calibration, artifacts['runtime_manifest']['path'])
            measured = validate_report(supplied['road_appearance'], plan, revision, 'review')
            validate_review(calibration, measured, review.get('road_appearance', {}), self.workspace)
        if 'road_appearance_plan' in supplied:
            write_json(directory / 'plan.json', plan)
            supplied['road_appearance_plan'] = str(directory / 'plan.json')
        if 'road_calibration' in supplied:
            write_json(directory / 'calibration.json', calibration)
            supplied['road_calibration'] = str(directory / 'calibration.json')

    def advance(self, action):
        stage = self.state["stage"]
        supplied = {a["name"]: str(self.path(a["path"])) for a in action["artifacts"]}
        required = self.required_artifacts(stage)
        missing = required - supplied.keys()
        if missing:
            raise ValueError(f"Stage {stage} still needs artifacts: {sorted(missing)}")
        if (supplied.keys() - required) & {'road_appearance_plan', 'road_calibration', 'road_appearance'}:
            raise ValueError('Revise the road view plan at appearance and the adopted material at compile')
        for name, value in supplied.items():
            self.require_artifact(value)
        if any(not (self.directory / "jobs" / j / "result.json").exists()
               and not read_json(self.directory / "jobs" / j / "spec.json").get("service") for j in self.state["jobs"]):
            raise ValueError("Observe outstanding tool jobs before advancing the stage.")
        graph_inputs = {}
        if stage in ("structure", "compile") and "information_graph" in self.required_artifacts("information"):
            manifest = "structure_report" if stage == "structure" else "runtime_manifest"
            graph_inputs = {k: supplied[k] for k in GRAPH_INPUTS if k in supplied}
            declared = manifest_inputs(self.workspace, manifest, supplied[manifest], self.state["revision"], required=True)
            if any(k in graph_inputs and graph_inputs[k] != path for k, path in declared.items()):
                raise ValueError(f"Submitted graph inputs differ from {manifest}.")
            graph_inputs.update(declared)
            current_graph = self.state["artifacts"].get("information_graph", {}).get("path")
            if ("information_graph" in graph_inputs and graph_inputs["information_graph"] != current_graph
                    and "generation_conditions" not in graph_inputs):
                raise ValueError(f"Identify the generation_conditions used with the new graph in {manifest}.")
        if stage == 'compile':
            from scripts.scene.audit_surface_continuity import validate_geometry
            validate_geometry(read_json(supplied['surface_geometry']), self.state['revision'])
        if stage in ('appearance', 'compile'):
            self.check_road_appearance(stage, supplied)
        if stage in REVIEW_STAGES:
            report = read_json(supplied[stage])
            if report.get("status") != "pass" or not report.get("evidence"):
                raise ValueError("Review needs a pass report with actual evidence; otherwise send feedback.")
            if report.get("revision") != self.state["revision"]:
                raise ValueError("Review must refer to the current construction revision.")
            for evidence in report["evidence"]:
                self.require_artifact(str(self.path(evidence)))
            if stage == "static_review":
                from scripts.scene.audit_surface_continuity import validate_surface_review
                gap_review = report.get('surface_gap_review')
                disclosure = report.get('outside_travel_disclosures')
                roadside_use = report.get('roadside_use_review')
                outer_joints = report.get('outer_joint_review')
                walking_impact = report.get('walking_impact_review')
                driving_surfaces = report.get('driving_surface_review')
                validate_surface_review(supplied['surface_continuity'], self.config['map_name'], self.state['revision'],
                                        self.state['artifacts'].get('surface_geometry', {}).get('path'),
                                        self.path(gap_review) if gap_review else None,
                                        self.path(disclosure) if disclosure else None,
                                        self.path(roadside_use) if roadside_use else None,
                                        self.path(walking_impact) if walking_impact else None,
                                        self.path(outer_joints) if outer_joints else None,
                                        driving_surfaces=self.path(driving_surfaces) if driving_surfaces else None)
                conditions = self.state['artifacts'].get('generation_conditions')
                if conditions:
                    from .source_sign_mounting import mounting_contracts, verify_mounting_report
                    mounts = mounting_contracts(read_json(conditions['path']))
                    if mounts:
                        evidence = report.get('sign_mount_verification')
                        if not evidence:
                            raise ValueError('Provide sign_mount_verification from the saved native map')
                        verify_mounting_report(mounts,read_json(self.path(evidence)),self.state['revision'],self.config['map_name'])
                self.check_road_appearance(stage, supplied, report)
            if stage == "dynamic_review":
                from map_testing.dynamic import validate_workflow_artifact
                validate_workflow_artifact(supplied['dynamic_policy_results'], self.config, self.state['revision'])
            self.state.setdefault("review_requests", {})[stage] = {
                "request_id": self.state["pending_request"], "role": self.role(),
                "revision": self.state["revision"], "report": supplied[stage]}
        if stage == "delivery":
            enabled_reviews = REVIEW_STAGES.intersection(self.stages())
            if not enabled_reviews.issubset(self.state["completed_stages"]):
                raise ValueError("Both native reviews must finish on the current revision.")
        for name, path in supplied.items():
            if name in graph_inputs:
                continue
            self.state["artifacts"][name] = {"path": path, "stage": stage, "revision": self.state["revision"]}
        register_inputs(self.state["artifacts"], graph_inputs, self.state["revision"])
        self.state["completed_stages"].append(stage)
        if stage == "delivery":
            self.state["status"] = "complete"
        else:
            stages = self.stages()
            self.state["stage"] = stages[stages.index(stage) + 1]
        return {"completed_stage": stage, "next_stage": self.state["stage"], "status": self.state["status"]}

    @staticmethod
    def require_artifact(value):
        path = Path(value)
        if not path.exists() or (path.is_file() and path.stat().st_size == 0) or (path.is_dir() and next(path.iterdir(), None) is None):
            raise ValueError(f"Artifact does not exist or is empty: {value}")

    def feedback(self, action):
        target = action["target_stage"]
        if target not in STAGES or STAGES.index(target) > STAGES.index(self.state["stage"]):
            raise ValueError("Feedback must return to the affected current or earlier construction stage.")
        if not action["findings"] or any(not f.get("evidence") for f in action["findings"]):
            raise ValueError("Feedback needs the observed problem and its evidence references.")
        feedback = {"from_stage": self.state["stage"], "target_stage": target,
                    "revision": self.state["revision"], "findings": action["findings"]}
        submitted = {a["name"]: str(self.path(a["path"])) for a in action.get("artifacts", [])}
        if self.state["stage"] in submitted:
            self.require_artifact(submitted[self.state["stage"]])
        if self.state["stage"] == "static_review" and "static_review" in submitted:
            walking = read_json(submitted["static_review"]).get("walking_impact_review")
            if walking:
                from map_generation.walking_impact import read_walking_review
                details = read_walking_review(self.path(walking), self.config['map_name'], self.state['revision'])
                for finding in action['findings']:
                    if details.get(finding['id'], {}).get('disposition') == 'simplify':
                        raise ValueError(f"Keep {finding['id']} as a disclosed walking detail in the static report")
        handoff = self.repair_handoff(feedback, self.state["artifacts"], submitted)
        self.state["feedback"].append(feedback)
        self.state["repair_tasks"] = handoff
        self.state["repair_progress"] = {}
        write_json(handoff["progress_file"], {})
        write_json(self.directory / "revisions" / f"revision-{self.state['revision']:04d}.json",
                   {"revision": self.state["revision"], "artifacts": self.state["artifacts"],
                    "completed_stages": self.state["completed_stages"], "feedback": action["findings"],
                    "review_artifacts": submitted, "repair_tasks": handoff["task_file"]})
        invalid = set(STAGES[STAGES.index(target):])
        self.state["artifacts"] = {k: v for k, v in self.state["artifacts"].items() if v["stage"] not in invalid}
        self.state["completed_stages"] = [s for s in self.state["completed_stages"] if s not in invalid]
        self.state["review_requests"] = {k: v for k, v in self.state.get("review_requests", {}).items()
                                         if k not in invalid}
        self.state["revision"] += 1
        self.state["stage"] = target
        return {"repair_stage": target, "revision": self.state["revision"],
                "invalidated_stages": sorted(invalid), "previous_files_preserved": True}

    def tool(self, name, args):
        if name == "review" and self.role() == "static_review":
            notes = self.review_notes_path()
            return review_tasks.lookup(self.static_index(), read_json(notes) if notes.is_file() else {}, args,
                                       self.workspace)
        if name == "read_tail":
            path = self.path(args["path"])
            count = max(0, min(int(args.get("bytes", 14000)), 24000))
            with path.open("rb") as stream:
                end = stream.seek(0, os.SEEK_END)
                start = max(0, end - count)
                stream.seek(start)
                data = stream.read(count)
            return {"path": str(path), "start_byte": start, "bytes_read": len(data),
                    "text": data.decode(errors="replace"), "truncated": start > 0}
        if name == "read":
            path = self.path(args["path"])
            if self.role() == "static_review":
                return review_tasks.read_excerpt(path, args)
            start, count = int(args.get("start_line", 1)), min(int(args.get("lines", 180)), 500)
            with path.open(errors="replace") as stream:
                import itertools
                text = "".join(itertools.islice(stream, max(0, start - 1), max(0, start - 1) + count))
            return {"path": str(path), "start_line": start, "text": text[:24000], "truncated": len(text) > 24000}
        if name == "list":
            path = self.path(args.get("path", "."))
            import itertools
            files = list(itertools.islice(path.glob(args.get("pattern", "*")), 201))
            return {"paths": [str(f) for f in files[:200]], "truncated": len(files) > 200}
        if name == "write":
            path = self.path(args["path"])
            if self.state["stage"] in REVIEW_STAGES and not path.is_relative_to(self.directory):
                raise ValueError("Review Agents write findings in the workflow directory; construction changes go through feedback.")
            path.parent.mkdir(parents=True, exist_ok=True)
            edit = self.directory / "edits" / f"{self.state['sequence']:05d}"
            edit.mkdir(parents=True, exist_ok=True)
            if path.exists():
                (edit / "before.txt").write_text(path.read_text())
            (edit / "after.txt").write_text(args["text"])
            write_json(edit / "target.json", {"path": str(path), "stage": self.state["stage"]})
            path.write_text(args["text"])
            return {"written": str(path), "bytes": path.stat().st_size, "edit_record": str(edit)}
        if name == "image":
            path = self.path(args["path"])
            if not path.is_file():
                raise FileNotFoundError(path)
            self.state.setdefault("next_images", []).append(str(path))
            if self.repairing():
                return {"image_attached_to_next_request": str(path), "image_mtime_ns": path.stat().st_mtime_ns}
            return {"image_attached_to_next_request": str(path)}
        if name == "restart_service":
            identity = args["job_id"]
            if identity not in self.state["jobs"]:
                raise ValueError("Only a service owned by this workflow can be restarted.")
            folder = self.directory / "jobs" / identity
            spec = read_json(folder / "spec.json")
            result = read_json(folder / "result.json") if (folder / "result.json").is_file() else {}
            if not spec.get("service") or not result.get("exit_code") or result.get("stopped_by_agent"):
                raise ValueError(f"{identity} must be a service that exited with an error.")
            return self.start_job(dict(resource=spec["resource"], argv=spec["argv"][3:],
                                       cwd=spec["cwd"], env=spec["env"], service=True,
                                       purpose=args.get("reason") or spec.get("purpose", "")),
                                  restart_of=identity, previous_spec=spec, failed_at=result["finished_at"])
        if name in {"run", "poll"}:
            timeout = float(args.get("timeout_seconds", 0))
            if name == "run":
                snapshot = self.start_job(args)
                job = self.directory / "jobs" / snapshot["job_id"]
                if (job / "result.json").is_file():
                    snapshot.update(self.job_snapshot(snapshot["job_id"]))
            else:
                job = self.directory / "jobs" / args["job_id"]
                if not job.is_dir():
                    raise FileNotFoundError(job)
                until = time.monotonic() + float(args.get("wait_seconds", 0))
                result = job / "result.json"
                while not result.exists() and time.monotonic() < until:
                    time.sleep(.2)
                snapshot = self.job_snapshot(args["job_id"])
            if (snapshot.get("status") != "finished" and args.get("wait_for_completion", True)
                    and not read_json(job / "spec.json").get("service")):
                self.state["waiting_job"] = {
                    "job_id": snapshot["job_id"], "request_id": self.state["pending_request"],
                    "deadline": time.time() + timeout if timeout > 0 else None,
                }
                snapshot["waiting_for_completion"] = True
            return snapshot
        if name == "stop":
            identity = args["job_id"]
            if identity not in self.state["jobs"]:
                raise ValueError("Only a job owned by this workflow can be stopped.")
            folder = self.directory / "jobs" / identity
            if (folder / "result.json").exists():
                return read_json(folder / "result.json")
            reason = args["reason"]
            pid = read_json(folder / "worker.json")["pid"]
            try:
                os.killpg(pid, signal.SIGTERM)
                time.sleep(.5)
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process = self._workers.pop(identity, None)
            if process:
                process.wait(timeout=10)
            result = dict(exit_code=None, stopped_by_agent=True, reason=reason, finished_at=utc_now())
            write_json(folder / "result.json", result)
            return result
        raise ValueError(f"Unknown tool: {name}")

    def job_snapshot(self, identity):
        folder = self.directory / "jobs" / identity
        result = folder / "result.json"
        log = folder / "output.log"
        tail = ""
        if log.exists():
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 14000))
                tail = stream.read().decode(errors="replace")
        finished = result.exists()
        process = self._workers.get(identity)
        if finished and process is not None and process.poll() is not None:
            self._workers.pop(identity)
        return {"job_id": identity, "status": "finished" if finished else "running",
                "result": read_json(result) if finished else None,
                "log": str(log), "log_tail": tail}

    def resume_wait(self):
        waiting = self.state["waiting_job"]
        identity = waiting["job_id"]
        folder = self.directory / "jobs" / identity
        outcome = None
        if (folder / "result.json").exists():
            outcome = "finished"
        elif waiting.get("deadline") and time.time() >= waiting["deadline"]:
            outcome = "timeout"
        elif (folder / "worker.json").exists():
            process = self._workers.get(identity)
            if process is not None:
                if process.poll() is not None:
                    outcome = "worker_exited"
            else:
                try:
                    os.kill(read_json(folder / "worker.json")["pid"], 0)
                except ProcessLookupError:
                    outcome = "worker_exited"
        if outcome is None:
            return False
        snapshot = self.job_snapshot(identity)
        snapshot["wait_outcome"] = outcome
        if outcome == "worker_exited":
            snapshot["error"] = "Worker exited without a result; inspect the worker log and stop remaining job processes."
            snapshot["worker_log"] = str(folder / "worker.log")
        self.event("job_result", {"request_id": waiting["request_id"], "result": snapshot})
        if self.role() == "static_review":
            self.static_index()
        progress = self.state.get("repair_progress", {})
        if finish_repair_job(progress, waiting["request_id"], snapshot):
            write_json(self.state["repair_tasks"]["progress_file"], progress)
        self.state.pop("waiting_job")
        self.save()
        return True

    def start_job(self, args, *, restart_of=None, previous_spec=None, failed_at=None):
        identity = f"job-{self.state['sequence']:05d}"
        folder = self.directory / "jobs" / identity
        if folder.exists():
            return {"job_id": identity, "resumed_existing_execution": True,
                    "spec": str(folder / "spec.json"), "log": str(folder / "output.log")}
        slot = args.get("resource", next(iter(self.config["resources"])))
        resource = self.config["resources"][slot]
        cpu_only = bool(args.get("cpu_only", False))
        if cpu_only and args.get("service"):
            raise ValueError("CPU-only helpers cannot also be service jobs.")
        for existing_identity in self.state["jobs"]:
            folder = self.directory / "jobs" / existing_identity
            existing = read_json(folder / "spec.json")
            if (restart_of and existing.get("service") and existing["resource"] == slot
                    and int(existing_identity.removeprefix("job-")) > int(restart_of.removeprefix("job-"))):
                raise ValueError(f"{existing_identity} already superseded service {restart_of}.")
            if not (folder / "result.json").exists() and existing["resource"] == slot:
                if cpu_only or existing.get("cpu_only"):
                    if cpu_only and existing.get("cpu_only"):
                        raise ValueError(f"Resource {slot} has CPU-only helper {existing_identity}; poll/stop it before another helper.")
                    continue
                if existing.get("service") and not args.get("service"):
                    continue
                if (restart_of and not existing.get("service")
                        and datetime.fromisoformat(existing["created_at"]) <= datetime.fromisoformat(failed_at)):
                    continue
                raise ValueError(f"Resource {slot} has job {existing_identity}; poll/stop it before another computation or service.")
        argv = args["argv"]
        if not isinstance(argv, list) or not argv or not all(isinstance(v, str) for v in argv):
            raise ValueError("run.argv is a nonempty string array.")
        folder = self.directory / "jobs" / identity
        environment = {**self.config.get("environment", {}), **args.get("env", {})}
        environment.update(MAP_CPUSET=resource["cpus"], MAP_GPU=str(resource["gpu"]),
                           CUDA_VISIBLE_DEVICES=str(resource["gpu"]),
                           MAP_RPC_PORT=str(resource["port"]), OPENBLAS_NUM_THREADS="1",
                           OMP_NUM_THREADS=str(resource.get("threads", 2)))
        if cpu_only:
            environment.update(MAP_GPU="", CUDA_VISIBLE_DEVICES="",
                               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                               BLIS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
        spec = {"argv": ["taskset", "-c", resource["cpus"], *argv],
                "cwd": str(self.path(args.get("cwd", "."))), "env": environment,
                "resource": slot, "service": bool(args.get("service", False)), "cpu_only": cpu_only,
                "purpose": args.get("purpose", ""), "created_at": utc_now()}
        if self.role() == "static_review" and not spec["service"]:
            spec["env"]["MAP_REVIEW_OUTPUTS"] = str(folder / "review_outputs.txt")
        if restart_of:
            if any(spec[key] != previous_spec[key] for key in ("argv", "cwd", "env", "resource")):
                raise ValueError(f"The current allocation or environment differs from service {restart_of}.")
            spec["restart_of"] = restart_of
        folder.mkdir(parents=True, exist_ok=False)
        write_json(folder / "spec.json", spec)
        with (folder / "worker.log").open("w") as log:
            process = subprocess.Popen([sys.executable, "-m", "scripts.workflow.run", "worker", "--job", str(folder)],
                                       cwd=self.workspace, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        write_json(folder / "worker.json", {"pid": process.pid})
        self._workers[identity] = process
        self.state["jobs"].append(identity)
        return {"job_id": identity, "worker_pid": process.pid, "spec": str(folder / "spec.json"),
                "log": str(folder / "output.log")}


TOOL_REFERENCE = {
    "read": {"path": "repo-relative or absolute", "start_line": 1, "lines": 180},
    "read_tail": {"path": "existing log file", "bytes": 14000,
                  "description": "Read at most 24000 final bytes without scanning the prefix or starting a helper; may begin within a line."},
    "list": {"path": ".", "pattern": "*"},
    "write": {"path": "file", "text": "complete content; changes recorded"},
    "image": {"path": "image file; delivered as image input next turn"},
    "run": {"argv": ["executable", "arguments"], "cwd": ".", "resource": "configured slot",
            "env": {}, "service": False, "cpu_only": False, "wait_for_completion": True,
            "timeout_seconds": 0,
            "purpose": "which construction or measurement this performs"},
    "restart_service": {"job_id": "failed service job ID",
                        "description": "Restart a failed service with its saved command, environment and allocation while its original client continues. The new job starts a new episode."},
    "poll": {"job_id": "job-00001", "wait_seconds": 20,
             "wait_for_completion": True, "timeout_seconds": 0,
             "description": "Wait locally for a finite job to finish; timeout_seconds sets an optional checkpoint. Set wait_for_completion=false for an intermediate snapshot. Service jobs always return a snapshot."},
    "stop": {"job_id": "job-00001", "reason": "stop this workflow's server or unsuccessful job"},
}


def run_worker(directory):
    directory = Path(directory)
    spec = read_json(directory / "spec.json")
    started = time.monotonic()
    try:
        with (directory / "output.log").open("w") as stream:
            process = subprocess.Popen(spec["argv"], cwd=spec["cwd"],
                                       env={**os.environ, **spec["env"]}, stdout=stream, stderr=subprocess.STDOUT)
            write_json(directory / "process.json", {"pid": process.pid})
            code = process.wait()
        result = {"exit_code": code, "elapsed_seconds": time.monotonic() - started, "finished_at": utc_now()}
        outputs = directory / "review_outputs.txt"
        if outputs.is_file():
            result["review_outputs"] = outputs.read_text().splitlines()
    except OSError as error:
        result = {"exit_code": None, "error": str(error), "elapsed_seconds": time.monotonic() - started}
    write_json(directory / "result.json", result)
