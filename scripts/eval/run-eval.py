#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import sys
import threading
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

KIT_SRC = Path(__file__).resolve().parents[2] / "opensource" / "horus-bench-kit" / "src"
if str(KIT_SRC) not in sys.path:
    sys.path.insert(0, str(KIT_SRC))

from eval_events import Observation, apply_event  # noqa: E402
from eval_files import is_sha256, report_path, safe_label, write_json  # noqa: E402
from eval_report import (  # noqa: E402
    ResourcePeaks,
    build_report,
    llm_mapped_outside_docker_stats,
    parse_docker_stats,
    parse_meminfo_swap_used,
    question_record,
    questions_peak_checks,
    resummarize,
    titles_from_query_result,
)
from eval_scoring import ROUTE_AGENT, ROUTE_DIRECT, ROUTE_NONE  # noqa: E402
from eval_stack import (  # noqa: E402
    LLM_CONTAINER,
    LLM_PORT,
    build_tag,
    llm_usage,
    parse_memory_events,
    parse_memory_stat,
    parse_process_status,
    parse_prometheus,
    parse_props,
    parse_routing_decisions,
    parse_server_args,
    parse_whole_number,
    routing_decision,
)
from eval_testset import (  # noqa: E402
    CATEGORIES,
    DEFAULT_TESTSET_PATH,
    IN_CORPUS_CATEGORIES,
    REPO_ROOT,
    corpus_problems,
    corpus_root,
    file_sha256,
    load_testset,
    select_items,
    validate_testset,
)
from horus_bench_kit import host  # noqa: E402
from horus_bench_kit.cli.eval import utf8_output  # noqa: E402
from horus_bench_kit.files import TIMESTAMP_FORMAT, now_utc  # noqa: E402
from horus_bench_kit.target import observed_values, progress_line, run_items  # noqa: E402, F401
from horus_bench_kit.target import testset_info as testset_section  # noqa: E402
from horus_eval_profile import WARMUP_QUESTION  # noqa: E402

PERF_DIR = Path(__file__).resolve().parent.parent / "perf"
DEFAULT_OUT_DIR = REPO_ROOT / "benchmarks"
DEFAULT_SWAP_CONTAINER = "mas"
TOKEN_REFRESH_S = 600.0
DOCKER_TIMEOUT_S = 30.0
TERMINAL_TASK_STATUSES = frozenset({"completed", "failed", "cancelled", "canceled"})
ACCEPTED_SUBMIT_STATUSES = frozenset({200, 202})
ROUTES_BY_EVENT_ROUTE = {"direct_answer": ROUTE_DIRECT, "agent": ROUTE_AGENT, "none": ROUTE_NONE}
CANCELED_TASK_STATUSES = frozenset({"cancelled", "canceled"})
LATE_EVENT_GRACE_S = 3.0
CORPUS_POLL_INTERVAL_S = 5.0
SERVER_SETTINGS = (
    "LLM_BACKEND",
    "LLM_VLLM_URL",
    "LLM_VLLM_MODEL",
    "KNOWLEDGE_STORE_N_RESULTS",
    "AGENT_MAX_NEW_TOKENS",
    "AGENT_MAX_CONTEXT_CHARS",
    "AGENT_STREAM_TOKENS",
    "AGENT_RESPONSE_CACHE",
    "LLM_SERVER_THREADS",
    "LLM_TORCH_INTRAOP_THREADS",
    "AGENT_TORCH_INTRAOP_THREADS",
)


def load_script(path: Path, module_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


pipeline = load_script(PERF_DIR / "benchmark-pipeline.py", "benchmark_pipeline")
quality = load_script(PERF_DIR / "quality-benchmark.py", "quality_benchmark")


def observation_fields(observation: Observation) -> dict[str, Any]:
    return {
        "first_event_s": observation.first_event_s,
        "dispatch_s": observation.dispatch_s,
        "retrieval_s": observation.retrieval_s,
        "reasoning_start_s": observation.reasoning_start_s,
        "ttft_s": observation.ttft_s,
        "answered_by": observation.answered_by,
        "retrieval_steps": observation.retrieval_steps,
        "retrieved_sources": observation.retrieved_sources,
        "cited_sources": observation.cited_sources,
        "models": list(observation.models),
        "devices": list(observation.devices),
    }


async def _cancel(task: asyncio.Task) -> None:
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


class EvalClient(pipeline.PipelineBench):
    def __init__(
        self,
        mas_url: str,
        ks_url: str,
        *,
        event_timeout: float,
        submit_timeout: float,
        poll_interval: float,
        connect: Any = None,
    ) -> None:
        super().__init__(mas_url, ks_url, lambda _text: 0, "unused", event_timeout)
        self.submit_timeout = submit_timeout
        self.poll_interval = poll_interval
        self.connect = connect or pipeline.websockets.connect
        self.clock = time.monotonic
        self.credentials: tuple[str, str] | None = None
        self.token_obtained_at = 0.0

    async def sign_in(self, username: str, password: str) -> bool:
        self.credentials = (username, password)
        return await self._renew_token()

    async def _renew_token(self) -> bool:
        if not await self.authenticate(*self.credentials):
            return False
        self.token_obtained_at = self.clock()
        return True

    async def keep_token_fresh(self) -> None:
        if self.credentials and self.clock() - self.token_obtained_at >= TOKEN_REFRESH_S:
            await self._renew_token()

    async def ask(self, question: str, conversation_name: str) -> dict[str, Any]:
        outcome: dict[str, Any] = {"mode": "chat", "status": "error"}
        await self.keep_token_fresh()
        conversation_id = await self.create_conversation(conversation_name)
        if conversation_id is None:
            outcome["error"] = "could not create a conversation"
            return outcome
        outcome["conversation_id"] = conversation_id
        observation = Observation()
        url = f"{self.ws_base}/chat/{conversation_id}/?token={self.token}"
        started = time.perf_counter()
        try:
            async with self.connect(url, max_size=16 * 1024 * 1024, open_timeout=20) as socket:
                started = time.perf_counter()
                await self._exchange(
                    socket, question, conversation_id, observation, outcome, started
                )
        except Exception as exc:  # noqa: BLE001
            if not outcome.get("task_id") and not outcome.get("error"):
                outcome["error"] = f"websocket failed: {type(exc).__name__}: {exc}"
        if observation.route in ROUTES_BY_EVENT_ROUTE:
            outcome["observed_route"] = ROUTES_BY_EVENT_ROUTE[observation.route]
        if outcome.get("task_id"):
            if observation.done:
                outcome.update(
                    status="ok",
                    answer=observation.answer,
                    total_s=observation.total_s,
                    timing_source="websocket",
                )
            else:
                await self._poll(outcome["task_id"], started, outcome)
        return {**observation_fields(observation), **outcome}

    async def _exchange(
        self,
        socket: Any,
        question: str,
        conversation_id: int,
        observation: Observation,
        outcome: dict[str, Any],
        started: float,
    ) -> None:
        listener = asyncio.create_task(self._listen(socket, observation, started))
        try:
            body = await self._submit(question, conversation_id, started, outcome)
        except (httpx.HTTPError, RuntimeError, ValueError) as exc:
            await _cancel(listener)
            outcome["error"] = f"new_task failed: {type(exc).__name__}: {exc}"
            return
        if not body.get("task_id"):
            await _cancel(listener)
            outcome.update(
                status="ok",
                observed_route=ROUTE_DIRECT if body.get("result") else ROUTE_NONE,
                answer=body.get("result") or body.get("message") or "",
                total_s=outcome["submit_http_s"],
                timing_source="http",
            )
            return
        outcome.update(task_id=body["task_id"], observed_route=ROUTE_AGENT)
        remaining = self.event_timeout - (time.perf_counter() - started)
        finished, _pending = await asyncio.wait({listener}, timeout=max(remaining, 0.0))
        if not finished:
            await _cancel(listener)

    async def _submit(
        self, question: str, conversation_id: int, started: float, outcome: dict[str, Any]
    ) -> dict[str, Any]:
        payload = {
            "demand": question,
            "conversation_id": conversation_id,
            "skills_required": [],
            "mode": "auto",
        }
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.mas_url}/tasks/new_task/",
                json=payload,
                headers=self._headers(),
                timeout=self.submit_timeout,
            )
        outcome["submit_http_s"] = round(time.perf_counter() - started, 3)
        if response.status_code not in ACCEPTED_SUBMIT_STATUSES:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")
        body = response.json()
        if not isinstance(body, dict):
            raise ValueError(f"unexpected new_task body: {str(body)[:200]}")
        return body

    async def _listen(self, socket: Any, observation: Observation, started: float) -> None:
        finished_at: float | None = None
        while True:
            timeout = None
            if finished_at is not None:
                timeout = LATE_EVENT_GRACE_S - (time.perf_counter() - finished_at)
                if timeout <= 0:
                    return
            try:
                raw = await asyncio.wait_for(socket.recv(), timeout=timeout)
            except asyncio.TimeoutError:
                return
            except Exception:  # noqa: BLE001
                return
            try:
                event = json.loads(raw)
            except (TypeError, ValueError):
                continue
            if not isinstance(event, dict):
                continue
            apply_event(observation, event, round(time.perf_counter() - started, 3))
            if observation.done and finished_at is None:
                finished_at = time.perf_counter()

    async def _get_task(self, client: httpx.AsyncClient, task_id: str) -> httpx.Response:
        await self.keep_token_fresh()
        url = f"{self.mas_url}/tasks/{task_id}"
        response = await client.get(url, headers=self._headers(), timeout=30.0)
        if response.status_code == 401 and self.credentials and await self._renew_token():
            response = await client.get(url, headers=self._headers(), timeout=30.0)
        return response

    async def _poll(self, task_id: str, started: float, outcome: dict[str, Any]) -> None:
        deadline = started + self.event_timeout
        async with httpx.AsyncClient() as client:
            while True:
                try:
                    response = await self._get_task(client, task_id)
                    detail = response.json() if response.status_code == 200 else {}
                except (httpx.HTTPError, ValueError):
                    detail = {}
                status = str(detail.get("status") or "").lower()
                if status in TERMINAL_TASK_STATUSES:
                    outcome.update(
                        status=polled_status(status),
                        error=None if status == "completed" else f"task {status}",
                        answer=detail.get("result") or "",
                        total_s=round(time.perf_counter() - started, 3),
                        timing_source="poll",
                    )
                    return
                if time.perf_counter() >= deadline:
                    outcome.update(
                        status="timeout",
                        error=f"no final answer within {self.event_timeout:.0f}s",
                    )
                    return
                await asyncio.sleep(self.poll_interval)


def polled_status(task_status: str) -> str:
    if task_status == "completed":
        return "ok"
    return "timeout" if task_status in CANCELED_TASK_STATUSES else "error"


async def stored_titles(ks_url: str) -> list[str]:
    async with httpx.AsyncClient() as client:
        response = await client.get(f"{ks_url}/file", timeout=30.0)
    response.raise_for_status()
    return [str(doc.get("title")) for doc in response.json().get("documents", [])]


async def scan_corpus(ks_url: str, corpus_token: str, timeout: float = 900.0) -> str:
    headers = {"X-Corpus-Token": corpus_token}
    async with httpx.AsyncClient() as client:
        response = await client.post(f"{ks_url}/corpus/scan", headers=headers, timeout=30.0)
        if response.status_code not in (202, 409):
            return f"HTTP {response.status_code}: {response.text[:200]}"
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            status = await client.get(f"{ks_url}/corpus/status", headers=headers, timeout=30.0)
            state = status.json().get("state") if status.status_code == 200 else None
            if state in ("completed", "failed", "idle"):
                return state
            await asyncio.sleep(CORPUS_POLL_INTERVAL_S)
    return "timeout"


async def ensure_corpus(ks_url: str, testset: dict[str, Any], corpus_token: str | None) -> bool:
    expected = list(testset["corpus"])
    try:
        problems = corpus_problems(expected, await stored_titles(ks_url))
        if problems and corpus_token:
            print(f"[info] corpus scan: {await scan_corpus(ks_url, corpus_token)}")
            problems = corpus_problems(expected, await stored_titles(ks_url))
    except (httpx.HTTPError, ValueError) as exc:
        problems = [f"knowledge store unreachable at {ks_url}: {exc}"]
    for problem in problems:
        print(f"[error] {problem}")
    if problems:
        print("[error] load demo_assets/ first (or pass --corpus-token, or --skip-corpus-check)")
    return not problems


def retrieve(ks_url: str, question: str, top_k: int) -> dict[str, Any]:
    outcome: dict[str, Any] = {"mode": "retrieval", "status": "error", "timing_source": "http"}
    started = time.perf_counter()
    with httpx.Client() as client:
        try:
            result = quality.call_knowledge_store(client, ks_url, question, top_k)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 404:
                outcome["error"] = f"HTTP {exc.response.status_code}"
                return outcome
            result = {"raw": {}, "elapsed_ms": (time.perf_counter() - started) * 1000.0}
        except httpx.HTTPError as exc:
            outcome["error"] = f"{type(exc).__name__}: {exc}"
            return outcome
    outcome.update(
        status="ok",
        total_s=round(result["elapsed_ms"] / 1000.0, 3),
        retrieved_sources=[titles_from_query_result(result["raw"])],
    )
    return outcome


def docker_text(argv: list[str], timeout: float = DOCKER_TIMEOUT_S) -> str | None:
    return host.run_text(["docker", *argv], timeout=timeout)


def docker_exec(container: str, *command: str) -> str | None:
    return docker_text(["exec", container, *command])


def docker_memory_usage() -> dict[str, int]:
    output = docker_text(
        ["stats", "--no-stream", "--format", "{{.Name}}\t{{.MemUsage}}"], timeout=60
    )
    return parse_docker_stats(output or "")


def swap_used_bytes() -> int | None:
    try:
        import psutil

        return int(psutil.swap_memory().used)
    except Exception:  # noqa: BLE001
        pass
    try:
        return parse_meminfo_swap_used(Path("/proc/meminfo").read_text(encoding="utf-8"))
    except OSError:
        return None


def docker_host_swap_used_bytes(container: str | None) -> int | None:
    if not container:
        return None
    return parse_meminfo_swap_used(docker_exec(container, "cat", "/proc/meminfo") or "")


def container_cgroup_facts(names: list[str]) -> dict[str, dict[str, Any]]:
    peaks: dict[str, int | None] = {}
    oom_kills: dict[str, int | None] = {}
    memory_stats: dict[str, dict[str, int] | None] = {}
    for name in sorted(names):
        peaks[name] = parse_whole_number(docker_exec(name, "cat", "/sys/fs/cgroup/memory.peak"))
        events = parse_memory_events(docker_exec(name, "cat", "/sys/fs/cgroup/memory.events"))
        oom_kills[name] = events.get("oom_kill")
        memory_stats[name] = parse_memory_stat(
            docker_exec(name, "cat", "/sys/fs/cgroup/memory.stat")
        )
    return {
        "container_lifetime_peak_mem_bytes": peaks,
        "container_oom_kills": oom_kills,
        "container_memory_stat": memory_stats,
    }


def container_restart_counts(names: list[str]) -> dict[str, int | None]:
    return {
        name: parse_whole_number(docker_text(["inspect", "--format", "{{.RestartCount}}", name]))
        for name in sorted(names)
    }


def llm_process_memory(container: str | None) -> dict[str, Any] | None:
    return (
        parse_process_status(docker_exec(container, "cat", "/proc/1/status")) if container else None
    )


def llm_mapped_outside_now(container: str) -> int | None:
    memory_stat = parse_memory_stat(docker_exec(container, "cat", "/sys/fs/cgroup/memory.stat"))
    return llm_mapped_outside_docker_stats(llm_process_memory(container), memory_stat)


class ResourceSampler(threading.Thread):
    def __init__(
        self, interval: float, swap_container: str | None = None, llm_container: str | None = None
    ) -> None:
        super().__init__(daemon=True)
        self.interval = interval
        self.swap_container = swap_container
        self.llm_container = llm_container
        self.peaks = ResourcePeaks()
        self.window: ResourcePeaks | None = None
        self.since_questions_start: ResourcePeaks | None = None
        self.at_questions_start: dict[str, Any] | None = None
        self._lock = threading.Lock()
        self._stopping = threading.Event()

    def sample(self) -> tuple[dict[str, int], int | None]:
        usage = docker_memory_usage()
        llm_outside = (
            llm_mapped_outside_now(self.llm_container) if self.llm_container in usage else None
        )
        swap = swap_used_bytes()
        docker_host_swap = docker_host_swap_used_bytes(self.swap_container)
        with self._lock:
            for peaks in (self.peaks, self.window, self.since_questions_start):
                if peaks is not None:
                    peaks.add(usage, swap, docker_host_swap, self.llm_container, llm_outside)
        return usage, docker_host_swap

    def mark_questions_start(self) -> None:
        with self._lock:
            self.since_questions_start = ResourcePeaks()
        usage, docker_host_swap = self.sample()
        with self._lock:
            names = sorted(set(usage) | set(self.peaks.container_peaks))
        self.at_questions_start = {
            **container_cgroup_facts(names),
            "llm_process": llm_process_memory(self.llm_container),
            "docker_host_swap_used_bytes": docker_host_swap,
        }

    def run(self) -> None:
        while not self._stopping.is_set():
            self.sample()
            self._stopping.wait(self.interval)

    def begin_window(self) -> None:
        with self._lock:
            self.window = ResourcePeaks()

    def end_window(self) -> dict[str, Any] | None:
        with self._lock:
            window, self.window = self.window, None
        return window.window_dict() if window else None

    def finish(self) -> dict[str, Any]:
        self._stopping.set()
        self.join(timeout=90)
        resources = self.peaks.as_dict()
        started = (self.at_questions_start or {}).get("container_lifetime_peak_mem_bytes") or {}
        names = sorted(set(resources["container_peak_mem_bytes"]) | set(started))
        resources.update(container_cgroup_facts(names))
        resources["container_restarts"] = container_restart_counts(names)
        resources["llm_process"] = llm_process_memory(self.llm_container)
        questions = self.since_questions_start
        questions_swap_peak = questions.docker_host_swap_peak if questions else None
        resources.update(
            questions_peak_checks(resources, self.at_questions_start, questions_swap_peak)
        )
        return resources


def read_routing_decisions(mas_url: str) -> dict[str, dict[str, float]] | None:
    try:
        response = httpx.get(f"{mas_url.rstrip('/')}/metrics", timeout=10.0)
    except httpx.HTTPError:
        return None
    return parse_routing_decisions(response.text) if response.status_code == 200 else None


# Sprout (issue #210) publishes llama-server's counters under its own prefix,
# with the same meaning: read them as llama-server's, so tokens/s are measured
# the same way for both engines.
OTHER_SERVER_COUNTER_PREFIXES = ("sprout:",)
LLAMA_SERVER_COUNTER_PREFIX = "llamacpp:"


def as_llama_server_counters(values: dict[str, float]) -> dict[str, float]:
    counters = dict(values)
    for name, value in values.items():
        for prefix in OTHER_SERVER_COUNTER_PREFIXES:
            if name.startswith(prefix):
                counters.setdefault(LLAMA_SERVER_COUNTER_PREFIX + name[len(prefix) :], value)
    return counters


def read_llm_counters(container: str, port: int) -> dict[str, float]:
    url = f"http://localhost:{port}/metrics"
    return as_llama_server_counters(
        parse_prometheus(docker_exec(container, "curl", "-fsS", "-m", "10", url))
    )


def llama_server_facts(container: str | None) -> dict[str, Any] | None:
    if not container:
        return None
    try:
        config = json.loads(
            docker_text(["inspect", "--format", "{{json .Config}}", container]) or ""
        )
    except ValueError:
        return None
    if not isinstance(config, dict):
        return None
    args = [str(arg) for arg in config.get("Cmd") or []]
    settings = parse_server_args(args)
    port = settings.get("port") or LLM_PORT
    props = parse_props(
        docker_exec(container, "curl", "-fsS", "-m", "10", f"http://localhost:{port}/props")
    )
    model_path = props.get("model_path") or settings.get("model")
    verified = docker_exec(container, "cat", f"{model_path}.sha256") if model_path else None
    image = config.get("Image")
    return {
        "container": container,
        "image": image,
        "args": args,
        "settings": settings,
        "port": port,
        "build_info": props.get("build_info"),
        "build": build_tag(props.get("build_info"))
        or build_tag(str(image or "").rsplit(":", 1)[-1]),
        "n_ctx": props.get("n_ctx"),
        "model_path": model_path,
        "model_sha256": (verified or "").strip().lower() if is_sha256(verified) else None,
    }


class QuestionProbes:
    def __init__(
        self,
        sampler: ResourceSampler | None,
        llama_server: dict[str, Any] | None,
        mas_url: str | None = None,
    ) -> None:
        self.sampler = sampler
        self.llama_server = llama_server
        self.mas_url = mas_url
        self.counters: dict[str, float] | None = None
        self.routing: dict[str, dict[str, float]] | None = None

    def read_counters(self) -> dict[str, float] | None:
        if not self.llama_server:
            return None
        return read_llm_counters(self.llama_server["container"], self.llama_server["port"])

    def read_routing(self) -> dict[str, dict[str, float]] | None:
        return read_routing_decisions(self.mas_url) if self.mas_url else None

    async def start(self) -> None:
        if self.sampler:
            await asyncio.to_thread(self.sampler.mark_questions_start)

    async def before(self) -> None:
        if self.sampler:
            self.sampler.begin_window()
        self.counters = await asyncio.to_thread(self.read_counters)
        self.routing = await asyncio.to_thread(self.read_routing)

    async def after(self, outcome: dict[str, Any]) -> None:
        if self.llama_server:
            outcome["llm"] = llm_usage(self.counters, await asyncio.to_thread(self.read_counters))
        if self.mas_url:
            outcome["routing_decision"] = routing_decision(
                self.routing, await asyncio.to_thread(self.read_routing)
            )
        if self.sampler:
            outcome["resources"] = self.sampler.end_window()


def machine_info(args: argparse.Namespace, docker: dict[str, Any] | None) -> dict[str, Any]:
    overrides = {
        "cpu_model": args.cpu_model,
        "ram": args.ram,
        "ram_speed": args.ram_speed,
        "disk_type": args.disk_type,
    }
    collected = host.collect_host(host.docker_data_path(docker))
    machine = host.machine_section(args.reference, collected, overrides, docker)
    gpu = pipeline.gpu_info()
    machine["gpu"] = None if "error" in gpu else gpu
    return machine


def model_info(args: argparse.Namespace, llama_server: dict[str, Any] | None) -> dict[str, Any]:
    server = llama_server or {}
    sha256 = args.model_sha256.lower() if args.model_sha256 else server.get("model_sha256")
    if args.model_sha256:
        sha256_source = "given"
    elif sha256:
        sha256_source = (
            "llm container: the .sha256 written next to the GGUF once its hash was verified"
        )
    else:
        sha256_source = None
    return {
        "name": args.model_name or (server.get("settings") or {}).get("alias"),
        "file": args.model_file
        or (Path(server["model_path"]).name if server.get("model_path") else None),
        "sha256": sha256,
        "sha256_source": sha256_source,
    }


def testset_info(args: argparse.Namespace, testset: dict[str, Any], items: list[dict]) -> dict:
    filters = {"ids": args.ids, "categories": args.category, "limit": args.limit}
    return testset_section(
        args.testset,
        testset,
        items,
        filters,
        root=REPO_ROOT,
        sha256=file_sha256(Path(args.testset).resolve()),
    )


class ChatTarget:
    name = "chat"

    def __init__(self, client: EvalClient, label: str) -> None:
        self.client = client
        self.label = label

    async def ask(
        self, question: str, *, item_id: str, files: Sequence[Path] = ()
    ) -> dict[str, Any]:
        return await self.client.ask(question, f"eval-{safe_label(self.label)}-{item_id}")


class RetrievalTarget:
    name = "retrieval"

    def __init__(self, ks_url: str, top_k: int) -> None:
        self.ks_url = ks_url
        self.top_k = top_k

    async def ask(
        self, question: str, *, item_id: str, files: Sequence[Path] = ()
    ) -> dict[str, Any]:
        return await asyncio.to_thread(retrieve, self.ks_url, question, self.top_k)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Horus evaluation test set against a live stack."
    )
    parser.add_argument("--label", help="Run label, used in benchmarks/<label>-<date>.json")
    parser.add_argument("--mode", choices=["chat", "retrieval"], default="chat")
    parser.add_argument("--testset", default=str(DEFAULT_TESTSET_PATH))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--ids", type=lambda raw: [p.strip() for p in raw.split(",") if p.strip()])
    parser.add_argument(
        "--category", type=lambda raw: [p.strip() for p in raw.split(",") if p.strip()]
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--mas-url", default=os.environ.get("MAS_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--ks-url", default=os.environ.get("KS_URL", "http://127.0.0.1:8080"))
    parser.add_argument("--username", default=os.environ.get("SUPER_USER_USERNAME", "admin"))
    parser.add_argument("--password", default=os.environ.get("SUPER_USER_PASSWORD", "secret"))
    parser.add_argument("--token", default=os.environ.get("MAS_TOKEN"))
    parser.add_argument("--event-timeout", type=float, default=1800.0)
    parser.add_argument("--submit-timeout", type=float, default=900.0)
    parser.add_argument("--poll-interval", type=float, default=5.0)
    parser.add_argument("--agent-wait", type=float, default=300.0)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--skip-corpus-check", action="store_true")
    parser.add_argument("--corpus-token", default=os.environ.get("CORPUS_SCAN_TOKEN"))
    parser.add_argument("--sample-resources", action="store_true")
    parser.add_argument("--sample-interval", type=float, default=10.0)
    parser.add_argument("--swap-container", default=DEFAULT_SWAP_CONTAINER)
    parser.add_argument("--llm-container", default=LLM_CONTAINER)
    parser.add_argument("--llama-cpp-build")
    parser.add_argument("--model-name")
    parser.add_argument("--model-file")
    parser.add_argument("--model-sha256")
    parser.add_argument("--reference")
    parser.add_argument("--cpu-model")
    parser.add_argument("--ram")
    parser.add_argument("--ram-speed")
    parser.add_argument("--disk-type")
    parser.add_argument("--resummarize", metavar="REPORT_JSON")
    return parser


def argument_errors(args: argparse.Namespace) -> list[str]:
    if args.resummarize:
        return []
    errors = []
    if not args.label:
        errors.append("--label is required")
    else:
        try:
            safe_label(args.label)
        except ValueError as exc:
            errors.append(f"--label: {exc}")
    if args.model_sha256 and not is_sha256(args.model_sha256):
        errors.append("--model-sha256 must be 64 hexadecimal characters")
    if args.category and set(args.category) - set(CATEGORIES):
        errors.append(f"--category must be among {', '.join(CATEGORIES)}")
    if args.limit is not None and args.limit < 1:
        errors.append("--limit must be at least 1")
    return errors


def chosen_items(args: argparse.Namespace, testset: dict[str, Any]) -> list[dict[str, Any]]:
    items = testset["items"]
    if args.mode == "retrieval" and not args.category:
        items = [item for item in items if item["category"] in IN_CORPUS_CATEGORIES]
    return select_items(items, args.ids, args.category, args.limit)


async def prepare_chat(args: argparse.Namespace, client: EvalClient) -> bool:
    if args.token:
        client.token = args.token
    elif not await client.sign_in(args.username, args.password):
        return False
    return await client.wait_for_agent(timeout=args.agent_wait) is not None


async def run_questions(
    args: argparse.Namespace,
    testset: dict[str, Any],
    items: list[dict[str, Any]],
    on_record: Any,
    probes: QuestionProbes | None = None,
) -> list[dict[str, Any]] | None:
    if not args.skip_corpus_check and not await ensure_corpus(
        args.ks_url, testset, args.corpus_token
    ):
        return None
    target: ChatTarget | RetrievalTarget = RetrievalTarget(args.ks_url, args.top_k)
    if args.mode == "chat":
        client = EvalClient(
            args.mas_url,
            args.ks_url,
            event_timeout=args.event_timeout,
            submit_timeout=args.submit_timeout,
            poll_interval=args.poll_interval,
        )
        if not await prepare_chat(args, client):
            return None
        if not args.no_warmup:
            print(f"[info] warmup (not scored): {WARMUP_QUESTION}")
            await client.ask(WARMUP_QUESTION, f"eval-warmup-{safe_label(args.label)}")
        target = ChatTarget(client, args.label)
    return await run_items(target, items, record=question_record, on_record=on_record, hooks=probes)


def main() -> int:
    utf8_output()
    args = build_parser().parse_args()
    errors = argument_errors(args)
    if errors:
        for error in errors:
            print(f"[error] {error}")
        return 2
    if args.resummarize:
        path = Path(args.resummarize)
        report = resummarize(json.loads(path.read_text(encoding="utf-8")))
        write_json(path, report)
        print(json.dumps(report["summary"]["manual_review"], indent=2))
        return 0
    if args.mode == "chat" and pipeline.websockets is None:
        print("[error] chat mode needs the 'websockets' package: pip install websockets")
        return 2

    testset = load_testset(args.testset)
    problems = validate_testset(testset, corpus_root(testset, args.testset))
    if problems:
        for problem in problems:
            print(f"[error] testset: {problem}")
        return 2
    items = chosen_items(args, testset)
    if not items:
        print("[error] no test items match the filters")
        return 2

    started_at = datetime.now(UTC)
    out_path = report_path(args.out_dir, args.label, started_at.date())
    sampler = None
    if args.sample_resources:
        sampler = ResourceSampler(
            args.sample_interval, args.swap_container or None, args.llm_container or None
        )
    llama_server = llama_server_facts(args.llm_container or None)
    if llama_server is None and args.llm_container:
        print(
            f"[info] no llama-server container {args.llm_container!r}: server metrics are not recorded"
        )
    docker = host.docker_facts()
    run = {
        "mode": args.mode,
        "started_at": started_at.strftime(TIMESTAMP_FORMAT),
        "finished_at": None,
        "completed": False,
        "git_commit": pipeline.git_commit(),
        "mas_url": args.mas_url,
        "ks_url": args.ks_url,
        "event_timeout_s": args.event_timeout,
        "submit_timeout_s": args.submit_timeout,
        "top_k": args.top_k if args.mode == "retrieval" else None,
        "warmup": WARMUP_QUESTION if args.mode == "chat" and not args.no_warmup else None,
        "server_settings": {key: pipeline._server_param(key, "unset") for key in SERVER_SETTINGS},
        "observed_models": [],
        "observed_devices": [],
    }
    static = {
        "label": args.label,
        "testset": testset_info(args, testset, items),
        "llama_cpp_build": args.llama_cpp_build or (llama_server or {}).get("build"),
        "llama_server": llama_server,
        "model": model_info(args, llama_server),
        "machine": machine_info(args, docker),
    }
    for missing in host.missing_fields(static["machine"]):
        print(f"[warn] machine {missing}")

    def save(records: list[dict[str, Any]], resources: dict[str, Any] | None = None) -> None:
        run["observed_models"] = observed_values(records, "models")
        run["observed_devices"] = observed_values(records, "devices")
        write_json(out_path, build_report(run=run, records=records, resources=resources, **static))

    print(f"[info] {len(items)} question(s), writing {out_path}")
    if sampler:
        sampler.start()
    chat = args.mode == "chat"
    probes = QuestionProbes(sampler, llama_server if chat else None, args.mas_url if chat else None)
    records = asyncio.run(run_questions(args, testset, items, save, probes))
    resources = sampler.finish() if sampler else None
    if records is None:
        return 1
    run.update(finished_at=now_utc(), completed=True)
    save(records, resources)
    summary = build_report(run=run, records=records, **static)["summary"]
    headline = (
        "answer_correct_auto",
        "source_correct_auto",
        "source_rank",
        "source_basis",
        "route_correct",
        "total_s",
        "ttft_s",
        "dispatch_s",
        "routing",
        "llm",
    )
    print(json.dumps({key: summary[key] for key in headline}, indent=2))
    print(f"[done] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
