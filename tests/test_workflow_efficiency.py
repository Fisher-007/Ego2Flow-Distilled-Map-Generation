"""Check local job waiting, request context, and reported API usage."""
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from unittest.mock import patch

from map_generation.agent_provider import _chat_payload
from map_generation.city_workflow import CityWorkflow, read_json, write_json
from scripts.workflow.run import main as runner_main


ROOT = Path(__file__).resolve().parents[1]


def action(kind="tool", **values):
    return dict(kind=kind, reason="Synthetic workflow check", tool=values.get("tool", ""),
                arguments_json=values.get("arguments_json", "{}"), artifacts=[],
                target_stage="", findings=[], summary=values.get("summary", ""))


class Reply:
    status = 200
    headers = {}

    def __init__(self, value):
        self.value = value

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps({"choices": [{"finish_reason": "stop", "message": {
            "content": json.dumps(self.value)}}]}).encode()


class WorkflowEfficiencyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        self.run = self.directory / "run"
        config = dict(run_id="synthetic", task="Synthetic map construction", workspace=str(ROOT),
                      agent=dict(provider="http", base_url="https://fixture.invalid/v1", model="fixture"),
                      resources={"map": dict(cpus="0", gpu=0, port=25000)}, environment={})
        self.workflow = CityWorkflow.create(self.run, config)

    def tearDown(self):
        self.temporary.cleanup()

    def job(self, service=False):
        identity = f"job-{len(self.workflow.state['jobs']) + 1:05d}"
        folder = self.run / "jobs" / identity
        write_json(folder / "spec.json", dict(resource="map", service=service,
                                             purpose="Synthetic long job"))
        write_json(folder / "worker.json", {"pid": os.getpid()})
        (folder / "output.log").write_text("Synthetic work in progress\n")
        self.workflow.state["jobs"].append(identity)
        self.workflow.save()
        return identity, folder

    def begin_wait(self, identity, **options):
        request = self.workflow.request()
        self.workflow.apply(action(tool="poll", arguments_json=json.dumps(
            dict(job_id=identity, wait_seconds=0, **options))), request.request_id)

    def invoke(self, transport, max_actions=1):
        with patch("map_generation.agent_provider.urlopen", side_effect=transport), \
             patch.object(sys, "argv", ["run", "resume", "--run", str(self.run),
                                        "--max-actions", str(max_actions)]), \
             redirect_stdout(io.StringIO()):
            runner_main()

    def test_long_wait_resumes_without_intermediate_api_calls(self):
        identity, folder = self.job()
        calls = []
        elapsed = 0.

        def transport(request, **kwargs):
            calls.append(json.loads(request.data))
            if len(calls) == 1:
                return Reply(action(tool="poll", arguments_json=json.dumps(
                    dict(job_id=identity, wait_seconds=0))))
            self.assertEqual(elapsed, 2400.)
            packet = json.loads(calls[-1]["messages"][1]["content"][0]["text"])
            result = packet["recent_events"][-1]["result"]
            self.assertEqual(result["result"]["exit_code"], 0)
            self.assertIn("Synthetic completion", result["log_tail"])
            return Reply(action("blocked", summary="Synthetic test complete"))

        self.invoke(transport)
        saved = read_json(self.run / "state.json")
        self.assertEqual(saved["waiting_job"]["job_id"], identity)
        self.assertIsNone(saved["pending_request"])

        def sleep(seconds):
            nonlocal elapsed
            elapsed += seconds
            if elapsed >= 2400:
                (folder / "output.log").write_text("Synthetic completion\n")
                write_json(folder / "result.json", {"exit_code": 0})

        with patch("scripts.workflow.run.time.sleep", side_effect=sleep), \
             patch("scripts.workflow.run.time.monotonic", side_effect=lambda: elapsed):
            self.invoke(transport)
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(list((self.run / "requests").glob("*.json"))), 2)
        self.assertNotIn("waiting_job", read_json(self.run / "state.json"))

    def test_failure_and_logs_are_returned_after_wait(self):
        identity, folder = self.job()
        self.begin_wait(identity)
        write_json(folder / "result.json", {"exit_code": 7})
        (folder / "output.log").write_text("Synthetic compiler failure\n")
        resumed = CityWorkflow(self.run)
        self.assertTrue(resumed.resume_wait())
        packet = json.loads(resumed.request().messages[1]["content"][0]["text"])
        result = packet["recent_events"][-1]["result"]
        self.assertEqual(result["result"]["exit_code"], 7)
        self.assertIn("Synthetic compiler failure", result["log_tail"])
        self.assertEqual(resumed.state["completed_stages"], [])

    def test_finite_worker_finishes_before_the_next_agent_request(self):
        self.workflow.config["resources"]["map"]["cpus"] = str(min(os.sched_getaffinity(0)))
        self.workflow.save()
        calls = 0

        def transport(request, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return Reply(action(tool="run", arguments_json=json.dumps(dict(
                    argv=[sys.executable, "-c", "import time; time.sleep(0.3); print('Synthetic worker failure'); raise SystemExit(7)"],
                    cpu_only=True, purpose="Synthetic worker completion"))))
            if calls == 2:
                identity = read_json(self.run / "state.json")["jobs"][0]
                return Reply(action(tool="poll", arguments_json=json.dumps(
                    dict(job_id=identity, wait_seconds=0))))
            packet = json.loads(json.loads(request.data)["messages"][1]["content"][0]["text"])
            result = packet["recent_events"][-1]["result"]
            self.assertEqual(result["result"]["exit_code"], 7)
            self.assertIn("Synthetic worker failure", result["log_tail"])
            return Reply(action("blocked", summary="Synthetic failure received"))

        try:
            self.invoke(transport, max_actions=3)
            self.assertEqual(calls, 3)
        finally:
            workflow = CityWorkflow(self.run)
            for identity in workflow.state["jobs"]:
                workflow.tool("stop", dict(job_id=identity, reason="Synthetic test cleanup"))

    def test_services_and_explicit_snapshots_do_not_suspend_the_agent(self):
        for service, options in ((True, {}), (False, {"wait_for_completion": False})):
            with self.subTest(service=service):
                identity, _ = self.job(service=service)
                self.begin_wait(identity, **options)
                self.assertNotIn("waiting_job", self.workflow.state)
                result = self.workflow.state["recent"][-1]["result"]
                self.assertEqual(result["status"], "running")

    def test_timed_inspection_keeps_the_job_running(self):
        identity, folder = self.job()
        with patch("map_generation.city_workflow.time.time", return_value=100):
            self.begin_wait(identity, timeout_seconds=60)
        resumed = CityWorkflow(self.run)
        with patch("map_generation.city_workflow.time.time", return_value=159):
            self.assertFalse(resumed.resume_wait())
        with patch("map_generation.city_workflow.time.time", return_value=160):
            self.assertTrue(resumed.resume_wait())
        result = resumed.state["recent"][-1]["result"]
        self.assertEqual(result["wait_outcome"], "timeout")
        self.assertEqual(result["status"], "running")
        self.assertFalse((folder / "result.json").exists())

    def test_exited_worker_returns_control_for_recovery(self):
        identity, folder = self.job()
        self.begin_wait(identity)
        resumed = CityWorkflow(self.run)
        with patch("map_generation.city_workflow.os.kill", side_effect=ProcessLookupError):
            self.assertTrue(resumed.resume_wait())
        result = resumed.state["recent"][-1]["result"]
        self.assertEqual(result["wait_outcome"], "worker_exited")
        self.assertIn("worker.log", result["worker_log"])
        self.assertFalse((folder / "result.json").exists())

    def test_write_bodies_are_referenced_and_unique_read_evidence_is_kept(self):
        body = "source geometry record\n" * 800
        target = self.directory / "geometry.txt"
        request = self.workflow.request()
        self.workflow.apply(action(tool="write", arguments_json=json.dumps(
            dict(path=str(target), text=body))), request.request_id)
        events_before = deepcopy(self.workflow.state["role_recent"])
        packet = json.loads(self.workflow.request().messages[1]["content"][0]["text"])
        self.assertNotIn(body, json.dumps(packet))
        saved = packet["recent_events"][0]
        self.assertEqual(read_json(saved["action_file"])["arguments_json"],
                         json.dumps(dict(path=str(target), text=body)))
        self.assertEqual(Path(saved["action"]["arguments_summary"]["text_file"]).read_text(), body)
        self.assertEqual(self.workflow.state["role_recent"], events_before)

        evidence = "measured road boundary " * 80
        for identity, text in (("read-1", evidence), ("read-2", "other evidence " * 80),
                               ("read-3", evidence)):
            self.workflow.event("action_result", {"request_id": identity,
                "result": {"path": str(target), "start_line": 1, "text": text}})
        events_before = deepcopy(self.workflow.state["role_recent"])
        events = self.workflow.prompt_events("decision")
        reads = {item["request_id"]: item["result"] for item in events if item["kind"] == "action_result"}
        self.assertEqual(reads["read-1"]["text_in_request"], "read-3")
        self.assertEqual(reads["read-3"]["text"], evidence)
        self.assertEqual(reads["read-2"]["text"], "other evidence " * 80)
        self.assertEqual(self.workflow.state["role_recent"], events_before)
        self.assertEqual(self.workflow.prompt_events("static_review"), [])

        request = self.workflow.request()
        self.workflow.apply(action(tool="write", arguments_json=json.dumps(
            dict(path=str(target), text="Short construction note"))), request.request_id)
        event = self.workflow.prompt_events("decision")[-2]
        self.assertEqual(json.loads(event["action"]["arguments_json"])["text"], "Short construction note")

    def test_fixed_context_precedes_changing_stage_and_feedback(self):
        first = self.workflow.request()
        self.workflow.apply(action(tool="list", arguments_json=json.dumps(
            {"path": str(self.directory)})), first.request_id)
        self.workflow.state.update(stage="coarse", revision=2,
                                   feedback=[{"findings": [{"description": "Synthetic open finding"}]}])
        second = self.workflow.request()
        first_text = first.messages[1]["content"][0]["text"]
        second_text = second.messages[1]["content"][0]["text"]
        self.assertEqual(first_text.split(',"stage":', 1)[0], second_text.split(',"stage":', 1)[0])
        self.assertIn("Synthetic open finding", second_text)
        self.assertEqual(first.messages[0], second.messages[0])

    def test_cache_parameters_are_forwarded_when_configured(self):
        self.assertNotIn("prompt_cache_key", _chat_payload(self.workflow.request()))
        self.workflow.state["pending_request"] = None
        self.workflow.config["agent"]["parameters"] = {"prompt_cache_key": "synthetic-map"}
        request = self.workflow.request()
        self.assertEqual(_chat_payload(request)["prompt_cache_key"], "synthetic-map")
        resumed = CityWorkflow(self.run)
        self.assertEqual(resumed.request().to_dict(), request.to_dict())

    def test_usage_counts_saved_http_responses_and_reported_tokens(self):
        for identity, transport, usage in (
            ("one", "chat_completions", dict(prompt_tokens=1000, completion_tokens=100,
                                             prompt_tokens_details={"cached_tokens": 768})),
            ("two", "chat_completions", dict(prompt_tokens=500, completion_tokens=50)),
            ("three", "chat_completions", None),
            ("mailbox", "mailbox", dict(prompt_tokens=900, completion_tokens=20)),
        ):
            write_json(self.run / "responses" / (identity + ".json"),
                       dict(metadata={"transport": transport}, raw_response={"usage": usage}))
        expected = dict(completed_calls=3, usage_reported_calls=2, cache_reported_calls=1,
                        prompt_tokens=1500, completion_tokens=150, cached_prompt_tokens=768)
        self.assertEqual(self.workflow.api_usage(), expected)
        output = io.StringIO()
        with patch.object(sys, "argv", ["run", "status", "--run", str(self.run)]), redirect_stdout(output):
            runner_main()
        self.assertEqual(json.loads(output.getvalue())["api_usage"], expected)


if __name__ == "__main__":
    unittest.main()
