#!/usr/bin/env python3
"""
OASP Group 3-Way Race Coordinator (`oasp.group.v1`)
===================================================
Zero-dependency Python 3 asyncio coordinator that works identically against:
  - 4x / 1x Mac Studio Ultra (`OminiX-API` + `dsv41-serve`, MLX / TB5 RDMA)
  - 8x Huawei Ascend 910B1 (`OminiX-API` + `glm53-ascend-serve` / `dsv41-ascend-serve`)

Supports both Unix Domain Socket (`unix://~/.ominix/oasp.sock`) and WebSocket
(`ws://127.0.0.1:8088/v1/oasp/ws`) OASP transports.

Modes:
  1. `turn-race`  — Pre-warm `shared_ctx_id` via `ctx.fork(warm="eager")`, submit N
                    parallel branches into one `group.create` (`race`, `quorum`, `all`),
                    measure shared-prefix KV hit %, winner latency, and sibling abort.
  2. `agent-race` — Launch 3 isolated multi-turn agent sessions (default 2+1 portfolio:
                    fast greedy `low/T=0.0` interactive + shared-prefix `low/T=0.65` +
                    deep `high/T=0.35`) bound to one unsealed OASP group (`OASP_GROUP_ID`).
                    * `--stop-policy first-pass` (TB2.1): calls `group.cancel` the instant
                      the first racer passes `--verify-cmd`, killing losing NPU/Metal decodes.
                    * `--stop-policy best-score` (AlgoTune / FCS): runs racers in parallel up
                      to `--deadline-sec`, runs `--verify-cmd` sequentially for noiseless CPU
                      timing, and selects `argmax(score)`.
  3. `self-test`  — Runs an end-to-end local mock UDS OASP server test verifying both modes.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import re
import shutil
import signal
import ssl
import struct
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse


# ---------------------------------------------------------------------------
# Default 2+1 Racing Portfolios
# ---------------------------------------------------------------------------

@dataclass
class RacerSpec:
    name: str
    effort: str = "low"
    temperature: float = 0.0
    seed: int = 11
    schedule_class: str = "agent"
    priority: int = 128
    strategy_hint: str = ""

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RacerSpec":
        return cls(
            name=str(d["name"]),
            effort=str(d.get("effort", "low")),
            temperature=float(d.get("temperature", 0.0)),
            seed=int(d.get("seed", 42)),
            schedule_class=str(d.get("schedule_class", d.get("class", "agent"))),
            priority=int(d.get("priority", 128)),
            strategy_hint=str(d.get("strategy_hint", "")),
        )


PRESET_RACERS: Dict[str, List[RacerSpec]] = {
    "tb21": [
        RacerSpec(
            name="fast-greedy",
            effort="low",
            temperature=0.0,
            seed=11,
            schedule_class="interactive",
            priority=200,
            strategy_hint="Take the most direct, minimal verified fix and run tests early.",
        ),
        RacerSpec(
            name="shared-explorer",
            effort="low",
            temperature=0.65,
            seed=42,
            schedule_class="agent",
            priority=128,
            strategy_hint="Inspect edge cases carefully and consider an alternative clean solution path.",
        ),
        RacerSpec(
            name="deep-reasoner",
            effort="high",
            temperature=0.35,
            seed=99,
            schedule_class="agent",
            priority=128,
            strategy_hint="Analyze root causes thoroughly before editing; verify every constraint.",
        ),
    ],
    "algotune": [
        RacerSpec(
            name="jit-compiled",
            effort="low",
            temperature=0.0,
            seed=11,
            schedule_class="interactive",
            priority=200,
            strategy_hint="Focus on Cython/Numba/C++ compiled hot loops with exact numerical parity.",
        ),
        RacerSpec(
            name="vectorized-scipy",
            effort="low",
            temperature=0.65,
            seed=42,
            schedule_class="agent",
            priority=128,
            strategy_hint="Focus on NumPy/SciPy BLAS/LAPACK vectorization and eliminating Python overhead.",
        ),
        RacerSpec(
            name="deep-algorithmic",
            effort="high",
            temperature=0.35,
            seed=99,
            schedule_class="agent",
            priority=128,
            strategy_hint="Redesign the algorithm to reduce asymptotic complexity before micro-optimizing.",
        ),
    ],
    "fcs": [
        RacerSpec(
            name="fast-baseline",
            effort="low",
            temperature=0.0,
            seed=11,
            schedule_class="interactive",
            priority=200,
            strategy_hint="Land a clean, valid, tested baseline implementation quickly, then improve.",
        ),
        RacerSpec(
            name="stochastic-opt",
            effort="low",
            temperature=0.70,
            seed=42,
            schedule_class="agent",
            priority=128,
            strategy_hint="Explore heuristic / hybrid search strategies to maximize evaluation score.",
        ),
        RacerSpec(
            name="deep-planner",
            effort="high",
            temperature=0.35,
            seed=99,
            schedule_class="agent",
            priority=128,
            strategy_hint="Derive a strong mathematical/algorithmic formulation before coding.",
        ),
    ],
}


# ---------------------------------------------------------------------------
# Zero-Dependency Async OASP Client (Unix NDJSON + RFC 6455 WebSocket)
# ---------------------------------------------------------------------------

class OaspRpcError(RuntimeError):
    def __init__(self, code: int, message: str, data: Any = None):
        super().__init__(f"OASP RPC {code}: {message}")
        self.code = code
        self.message = message
        self.data = data


class _MinimalWsTransport:
    """Minimal RFC 6455 text-frame WebSocket client over asyncio streams."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self._reader = reader
        self._writer = writer
        self._write_lock = asyncio.Lock()

    @classmethod
    async def connect(cls, url: str, api_key: Optional[str] = None) -> "_MinimalWsTransport":
        parsed = urlparse(url)
        use_tls = parsed.scheme == "wss"
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if use_tls else 80)
        path = parsed.path or "/v1/oasp/ws"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        ssl_ctx = ssl.create_default_context() if use_tls else None
        reader, writer = await asyncio.open_connection(host, port, ssl=ssl_ctx)

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        headers = [
            f"GET {path} HTTP/1.1",
            f"Host: {host}:{port}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {key}",
            "Sec-WebSocket-Version: 13",
        ]
        if api_key:
            headers.append(f"Authorization: Bearer {api_key}")
        req = ("\r\n".join(headers) + "\r\n\r\n").encode("utf-8")
        writer.write(req)
        await writer.drain()

        status_line = await reader.readline()
        if b"101" not in status_line:
            writer.close()
            raise ConnectionError(f"WebSocket handshake failed: {status_line.decode(errors='replace').strip()}")
        expected_accept = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")
        got_accept = None
        while True:
            line = await reader.readline()
            if line in (b"\r\n", b"\n", b""):
                break
            if line.lower().startswith(b"sec-websocket-accept:"):
                got_accept = line.split(b":", 1)[1].strip().decode("ascii")
        if got_accept and got_accept != expected_accept:
            writer.close()
            raise ConnectionError("Invalid Sec-WebSocket-Accept header")
        return cls(reader, writer)

    async def send_text(self, text: str) -> None:
        payload = text.encode("utf-8")
        await self._send_frame(0x1, payload)

    async def _send_frame(self, opcode: int, payload: bytes) -> None:
        mask_key = os.urandom(4)
        n = len(payload)
        header = bytearray([0x80 | (opcode & 0x0F)])
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", n))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", n))
        masked = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
        async with self._write_lock:
            self._writer.write(bytes(header) + mask_key + masked)
            await self._writer.drain()

    async def recv_text(self) -> Optional[str]:
        fragments: List[bytes] = []
        while True:
            try:
                hdr = await self._reader.readexactly(2)
            except asyncio.IncompleteReadError:
                return None
            b0, b1 = hdr[0], hdr[1]
            fin = bool(b0 & 0x80)
            opcode = b0 & 0x0F
            masked = bool(b1 & 0x80)
            length = b1 & 0x7F
            if length == 126:
                length = struct.unpack("!H", await self._reader.readexactly(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", await self._reader.readexactly(8))[0]
            mask = await self._reader.readexactly(4) if masked else b""
            data = await self._reader.readexactly(length) if length else b""
            if masked:
                data = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
            if opcode == 0x8:  # Close
                return None
            if opcode == 0x9:  # Ping -> Pong
                await self._send_frame(0xA, data)
                continue
            if opcode == 0xA:  # Pong
                continue
            fragments.append(data)
            if fin:
                return b"".join(fragments).decode("utf-8")

    async def close(self) -> None:
        try:
            await self._send_frame(0x8, b"")
        except Exception:
            pass
        self._writer.close()
        try:
            await self._writer.wait_closed()
        except Exception:
            pass


class _UnixNdjsonTransport:
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self._reader = reader
        self._writer = writer
        self._write_lock = asyncio.Lock()

    @classmethod
    async def connect(cls, path: str) -> "_UnixNdjsonTransport":
        expanded = os.path.expanduser(path)
        reader, writer = await asyncio.open_unix_connection(expanded, limit=16 * 1024 * 1024)
        return cls(reader, writer)

    async def send_text(self, text: str) -> None:
        raw = (text + "\n").encode("utf-8")
        async with self._write_lock:
            self._writer.write(raw)
            await self._writer.drain()

    async def recv_text(self) -> Optional[str]:
        line = await self._reader.readline()
        if not line:
            return None
        return line.decode("utf-8").rstrip("\r\n")

    async def close(self) -> None:
        self._writer.close()
        try:
            await self._writer.wait_closed()
        except Exception:
            pass


class OaspClient:
    """Async multiplexed JSON-RPC 2.0 OASP/1.0-draft client."""

    def __init__(self, endpoint: str, api_key: Optional[str] = None):
        self.endpoint = endpoint
        self.api_key = api_key
        self._transport: Any = None
        self._next_id = 0
        self._pending: Dict[int, asyncio.Future] = {}
        self._task_queues: Dict[str, asyncio.Queue] = {}
        self._group_events: asyncio.Queue = asyncio.Queue()
        self._reader_task: Optional[asyncio.Task] = None
        self.hello_result: Dict[str, Any] = {}

    @staticmethod
    def normalize_endpoint(url: str) -> Tuple[str, str]:
        if url.startswith("unix://"):
            return ("unix", url[len("unix://"):])
        if url.startswith("/") or url.startswith("~"):
            return ("unix", url)
        if url.startswith("http://"):
            ws_url = "ws://" + url[len("http://"):].rstrip("/")
            if ws_url.endswith("/v1"):
                ws_url += "/oasp/ws"
            elif not ws_url.endswith("/oasp/ws"):
                ws_url += "/v1/oasp/ws"
            return ("ws", ws_url)
        if url.startswith("https://"):
            ws_url = "wss://" + url[len("https://"):].rstrip("/")
            if ws_url.endswith("/v1"):
                ws_url += "/oasp/ws"
            elif not ws_url.endswith("/oasp/ws"):
                ws_url += "/v1/oasp/ws"
            return ("ws", ws_url)
        return ("ws", url)

    async def connect(self) -> Dict[str, Any]:
        kind, target = self.normalize_endpoint(self.endpoint)
        if kind == "unix":
            self._transport = await _UnixNdjsonTransport.connect(target)
        else:
            self._transport = await _MinimalWsTransport.connect(target, api_key=self.api_key)
        self._reader_task = asyncio.create_task(self._read_loop())
        self.hello_result = await self.call(
            "oasp/hello",
            {
                "protocol": "oasp/1.0-draft",
                "client": {"name": "oasp-group-race", "version": "0.1.0"},
                "profiles": ["oasp.core.v1", "oasp.group.v1", "oasp.kv.v1", "oasp.schedule.v1"],
                "telemetry": {"engine_state_interval_ms": 0},
            },
        )
        return self.hello_result

    async def close(self) -> None:
        if self._reader_task:
            self._reader_task.cancel()
            try:
                await self._reader_task
            except asyncio.CancelledError:
                pass
        if self._transport:
            await self._transport.close()

    async def _read_loop(self) -> None:
        try:
            while True:
                raw = await self._transport.recv_text()
                if raw is None:
                    break
                if not raw.strip():
                    continue
                msg = json.loads(raw)
                if "id" in msg and msg["id"] is not None and "method" not in msg:
                    fut = self._pending.pop(msg["id"], None)
                    if fut and not fut.done():
                        if "error" in msg and msg["error"] is not None:
                            err = msg["error"]
                            fut.set_exception(
                                OaspRpcError(
                                    int(err.get("code", -32000)),
                                    str(err.get("message", "RPC error")),
                                    err.get("data"),
                                )
                            )
                        else:
                            fut.set_result(msg.get("result"))
                elif msg.get("method") == "task/event":
                    params = msg.get("params") or {}
                    tid = params.get("task_id")
                    if tid:
                        q = self._task_queues.setdefault(tid, asyncio.Queue())
                        await q.put(params)
                elif msg.get("method") == "group/event":
                    await self._group_events.put(msg.get("params") or {})
        except asyncio.CancelledError:
            raise
        finally:
            for fut in list(self._pending.values()):
                if not fut.done():
                    fut.set_exception(ConnectionError("OASP transport closed"))
            self._pending.clear()

    async def call(self, method: str, params: Dict[str, Any], timeout: float = 60.0) -> Dict[str, Any]:
        self._next_id += 1
        req_id = self._next_id
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[req_id] = fut
        frame = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        await self._transport.send_text(frame)
        return await asyncio.wait_for(fut, timeout=timeout)

    def task_queue(self, task_id: str) -> asyncio.Queue:
        return self._task_queues.setdefault(task_id, asyncio.Queue())


# ---------------------------------------------------------------------------
# Mode 1: Single-Turn OASP Group Race (`turn-race`)
# ---------------------------------------------------------------------------

async def run_turn_race(
    endpoint: str,
    api_key: Optional[str],
    model: str,
    system_prompt: str,
    user_prompt: str,
    racers: List[RacerSpec],
    policy: str = "race",
    quorum_k: int = 2,
    max_output_tokens: int = 1024,
    warm_shared_ctx: bool = True,
    pin_ttl_ms: int = 120_000,
    timeout_s: float = 180.0,
) -> Dict[str, Any]:
    client = OaspClient(endpoint, api_key=api_key)
    await client.connect()
    t0 = time.monotonic()
    created_ctxs: List[str] = []
    try:
        shared_ctx_id: Optional[str] = None
        warm_info: Dict[str, Any] = {}
        if warm_shared_ctx:
            # Warm once with the primary effort tier (typically `low`) so all same-effort
            # racers hit 100% shared KV prefix with zero redundant prefill.
            primary_effort = racers[0].effort if racers else "low"
            fork_params: Dict[str, Any] = {
                "model": model,
                "instructions": system_prompt,
                "items": [{"role": "user", "content": user_prompt}],
                "warm": "eager",
                "pin_ttl_ms": pin_ttl_ms,
                "reasoning_effort": primary_effort,
            }
            warm_res = await client.call("ctx.fork", fork_params, timeout=timeout_s)
            shared_ctx_id = warm_res["ctx_id"]
            created_ctxs.append(shared_ctx_id)
            warm_info = warm_res

        policy_val: Any = {"quorum": quorum_k} if policy == "quorum" else policy
        grp_params: Dict[str, Any] = {
            "policy": policy_val,
            "expected_members": len(racers),
            "straggler_boost": True,
        }
        if shared_ctx_id:
            grp_params["shared_ctx_id"] = shared_ctx_id

        grp_res = await client.call("group.create", grp_params)
        group_id = grp_res["group_id"]

        # Submit all N racing branches concurrently into the group
        task_meta: Dict[str, Dict[str, Any]] = {}
        for r in racers:
            delta_text = r.strategy_hint if shared_ctx_id else (
                f"{user_prompt}\n\n{r.strategy_hint}".strip()
            )
            submit_params: Dict[str, Any] = {
                "modality": "llm",
                "model": model,
                "group_id": group_id,
                "delta": [{"role": "user", "content": delta_text}] if delta_text else [],
                "schedule": {"class": r.schedule_class, "priority": r.priority},
                "generation": {
                    "max_output_tokens": max_output_tokens,
                    "temperature": r.temperature,
                    "seed": r.seed,
                    "reasoning_effort": r.effort,
                },
            }
            if not shared_ctx_id:
                submit_params["instructions"] = system_prompt
            sub_res = await client.call("task.submit", submit_params)
            tid = sub_res["task_id"]
            task_meta[tid] = {
                "racer": r.name,
                "effort": r.effort,
                "temperature": r.temperature,
                "seed": r.seed,
                "priority": r.priority,
                "t_submit": time.monotonic(),
                "text": "",
                "reasoning": "",
                "state": "running",
                "output_ctx_id": None,
                "usage": None,
                "ttft_ms": None,
                "total_ms": None,
                "reprioritized": False,
            }

        async def collect_task(tid: str) -> None:
            q = client.task_queue(tid)
            meta = task_meta[tid]
            while True:
                ev = await asyncio.wait_for(q.get(), timeout=timeout_s)
                etype = ev.get("type")
                if etype == "task.delta":
                    if meta["ttft_ms"] is None:
                        meta["ttft_ms"] = round((time.monotonic() - meta["t_submit"]) * 1000.0, 1)
                    if ev.get("kind") == "text" and ev.get("delta"):
                        meta["text"] += ev["delta"]
                    elif ev.get("kind") == "reasoning" and ev.get("delta"):
                        meta["reasoning"] += ev["delta"]
                elif etype == "task.reprioritized":
                    meta["reprioritized"] = True
                    meta["priority"] = ev.get("priority", meta["priority"])
                elif etype in ("task.completed", "task.cancelled", "task.failed", "task.deadline_missed"):
                    meta["state"] = etype.split(".", 1)[1]
                    meta["total_ms"] = round((time.monotonic() - meta["t_submit"]) * 1000.0, 1)
                    meta["output_ctx_id"] = ev.get("output_ctx_id")
                    if ev.get("output_ctx_id"):
                        created_ctxs.append(ev["output_ctx_id"])
                    if ev.get("usage"):
                        meta["usage"] = ev["usage"]
                    if not meta["text"] and isinstance(ev.get("output"), list):
                        for item in ev["output"]:
                            if item.get("type") == "message":
                                for part in item.get("content", []):
                                    if part.get("type") == "output_text":
                                        meta["text"] += part.get("text", "")
                    break

        await asyncio.gather(*(collect_task(tid) for tid in task_meta))
        status = await client.call("group.status", {"group_id": group_id})

        # Collect any group/event notifications emitted during the race
        group_events = []
        while not client._group_events.empty():
            group_events.append(client._group_events.get_nowait())

        # Clean up warmed/branch contexts cleanly via cascade drop
        if shared_ctx_id:
            try:
                await client.call("ctx.drop", {"ctx_id": shared_ctx_id, "cascade": True})
            except Exception:
                pass

        return {
            "mode": "turn-race",
            "group_id": group_id,
            "policy": policy_val,
            "shared_ctx_id": shared_ctx_id,
            "warm": warm_info,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
            "group_status": status,
            "group_events": group_events,
            "tasks": {
                tid: {k: v for k, v in m.items() if k != "t_submit"}
                for tid, m in task_meta.items()
            },
        }
    finally:
        await client.close()


# ---------------------------------------------------------------------------
# Mode 2: Multi-Turn 3-Agent Session Race (`agent-race`)
# ---------------------------------------------------------------------------

def _render_template(template: str, vars_map: Dict[str, Any]) -> str:
    """Substitute only known `{key}` placeholders without breaking literal `{...}` in shell/awk/python commands."""
    out = template
    for k, v in vars_map.items():
        out = out.replace("{" + k + "}", str(v))
    return out


def _parse_score_from_output(stdout: str, returncode: int) -> Tuple[bool, float]:
    """Parse optional `SCORE=<float>` or JSON `{"score": <float>}` from verifier output."""
    text = stdout.strip()
    m = re.search(r"SCORE\s*=\s*([-+]?\d+(?:\.\d+)?)", text)
    if m:
        score = float(m.group(1))
        return (returncode == 0, score)
    if text.startswith("{"):
        try:
            obj = json.loads(text)
            if "score" in obj:
                return (returncode == 0, float(obj["score"]))
        except Exception:
            pass
    return (returncode == 0, 1.0 if returncode == 0 else 0.0)


async def _run_shell_cmd(cmd: str, cwd: str, env: Dict[str, str], timeout_s: float) -> Tuple[int, str, str]:
    proc = await asyncio.create_subprocess_shell(
        cmd,
        cwd=cwd,
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    try:
        out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        return (
            proc.returncode if proc.returncode is not None else -1,
            out_b.decode("utf-8", errors="replace"),
            err_b.decode("utf-8", errors="replace"),
        )
    except asyncio.TimeoutError:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        await asyncio.sleep(0.5)
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        return (-124, "", "verifier timeout")


async def run_agent_race(
    endpoint: str,
    api_key: Optional[str],
    model: str,
    racers: List[RacerSpec],
    agent_cmd_template: str,
    verify_cmd_template: Optional[str],
    base_workspace: Optional[str],
    stop_policy: str = "first-pass",
    pass_threshold: float = 1.0,
    deadline_sec: float = 1800.0,
    verify_timeout_sec: float = 300.0,
    warm_instructions: Optional[str] = None,
    bind_shared_ctx: bool = False,
    pin_ttl_ms: int = 300_000,
) -> Dict[str, Any]:
    """
    Coordinate N full multi-turn coding agent sessions under one unsealed `policy: "all"`
    OASP group. Every spawned agent inherits `OASP_GROUP_ID`, `OASP_TEMPERATURE`,
    `OASP_SEED`, `OASP_SCHEDULE_CLASS`, `OASP_PRIORITY` (and optional `OASP_SHARED_CTX_ID`).
    """
    client = OaspClient(endpoint, api_key=api_key)
    await client.connect()
    t0 = time.monotonic()

    root_tmp = tempfile.mkdtemp(prefix="oasp_agent_race_")
    shared_ctx_id: Optional[str] = None
    group_id: Optional[str] = None
    procs: Dict[str, asyncio.subprocess.Process] = {}
    workspaces: Dict[str, str] = {}
    results: Dict[str, Dict[str, Any]] = {}
    winner_name: Optional[str] = None
    group_cancelled = False

    async def cancel_group_once(reason: str) -> None:
        nonlocal group_cancelled
        if group_id and not group_cancelled:
            group_cancelled = True
            try:
                await client.call("group.cancel", {"group_id": group_id, "reason": reason})
            except Exception:
                pass

    async def kill_other_procs(keep: Optional[str]) -> None:
        for name, proc in list(procs.items()):
            if name == keep or proc.returncode is not None:
                continue
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        await asyncio.sleep(0.25)
        for name, proc in list(procs.items()):
            if name == keep or proc.returncode is not None:
                continue
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    try:
        # Optional eager warmup of shared system instructions into L1 KV cache
        if warm_instructions:
            warm_res = await client.call(
                "ctx.fork",
                {
                    "model": model,
                    "instructions": warm_instructions,
                    "items": [],
                    "warm": "eager",
                    "pin_ttl_ms": pin_ttl_ms,
                    "reasoning_effort": racers[0].effort if racers else "low",
                },
            )
            shared_ctx_id = warm_res.get("ctx_id")

        # Unsealed `policy: "all"` group: keeps accepting turns across all 3 multi-turn
        # agents until `group.cancel` is called upon verified win or deadline!
        grp_res = await client.call(
            "group.create",
            {
                "policy": "all",
                "straggler_boost": True,
                "deadline_ms": int(deadline_sec * 1000),
            },
        )
        group_id = grp_res["group_id"]

        # Prepare isolated workspace per racer
        for r in racers:
            ws = os.path.join(root_tmp, r.name)
            if base_workspace and os.path.isdir(base_workspace):
                shutil.copytree(base_workspace, ws, symlinks=True)
            else:
                os.makedirs(ws, exist_ok=True)
            workspaces[r.name] = ws

        # Spawn all racers concurrently
        verify_lock = asyncio.Lock()
        done_event = asyncio.Event()

        async def run_one_racer(r: RacerSpec) -> None:
            nonlocal winner_name
            ws = workspaces[r.name]
            t_start = time.monotonic()
            env = os.environ.copy()
            env.update(
                {
                    "OASP_GROUP_ID": group_id or "",
                    "OASP_MODEL": model,
                    "OASP_ENDPOINT": endpoint,
                    "OASP_RACER_NAME": r.name,
                    "OASP_EFFORT": r.effort,
                    "OASP_TEMPERATURE": f"{r.temperature}",
                    "OASP_SEED": str(r.seed),
                    "OASP_SCHEDULE_CLASS": r.schedule_class,
                    "OASP_PRIORITY": str(r.priority),
                    "OASP_STRATEGY_HINT": r.strategy_hint,
                }
            )
            if bind_shared_ctx and shared_ctx_id:
                env["OASP_SHARED_CTX_ID"] = shared_ctx_id

            fmt_vars = {
                "workspace": ws,
                "racer_name": r.name,
                "effort": r.effort,
                "temperature": r.temperature,
                "seed": r.seed,
                "priority": r.priority,
                "schedule_class": r.schedule_class,
                "strategy_hint": r.strategy_hint,
                "group_id": group_id or "",
                "model": model,
            }
            cmd = _render_template(agent_cmd_template, fmt_vars)
            proc = await asyncio.create_subprocess_shell(
                cmd,
                cwd=ws,
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
            procs[r.name] = proc
            out_b, err_b = await proc.communicate()
            agent_elapsed = round(time.monotonic() - t_start, 2)
            rec: Dict[str, Any] = {
                "name": r.name,
                "effort": r.effort,
                "temperature": r.temperature,
                "seed": r.seed,
                "priority": r.priority,
                "workspace": ws,
                "agent_rc": proc.returncode,
                "agent_elapsed_s": agent_elapsed,
                "stdout_tail": out_b.decode("utf-8", errors="replace")[-600:],
                "stderr_tail": err_b.decode("utf-8", errors="replace")[-400:],
                "verified": False,
                "passed": False,
                "score": 0.0,
            }
            results[r.name] = rec

            # In `first-pass` mode, verify immediately upon agent exit and early-cancel losers!
            if stop_policy == "first-pass" and not done_event.is_set():
                if verify_cmd_template:
                    async with verify_lock:
                        if done_event.is_set():
                            return
                        vcmd = _render_template(verify_cmd_template, fmt_vars)
                        vrc, vout, verr = await _run_shell_cmd(vcmd, ws, env, verify_timeout_sec)
                        passed, score = _parse_score_from_output(vout, vrc)
                        rec["verified"] = True
                        rec["verify_rc"] = vrc
                        rec["passed"] = passed and score >= pass_threshold
                        rec["score"] = score
                        rec["verify_tail"] = (vout + "\n" + verr).strip()[-400:]
                        if rec["passed"]:
                            winner_name = r.name
                            done_event.set()
                            await cancel_group_once(f"winner_verified:{r.name}")
                            await kill_other_procs(keep=r.name)
                elif proc.returncode == 0:
                    async with verify_lock:
                        if not done_event.is_set():
                            rec["verified"] = True
                            rec["passed"] = True
                            rec["score"] = 1.0
                            winner_name = r.name
                            done_event.set()
                            await cancel_group_once(f"winner_exited_ok:{r.name}")
                            await kill_other_procs(keep=r.name)

        tasks = [asyncio.create_task(run_one_racer(r)) for r in racers]
        try:
            await asyncio.wait_for(asyncio.gather(*tasks), timeout=deadline_sec)
        except asyncio.TimeoutError:
            await cancel_group_once("race_deadline_exceeded")
            await kill_other_procs(keep=None)
            await asyncio.gather(*tasks, return_exceptions=True)

        # In `best-score` mode (AlgoTune / Frontier-CS), run verification strictly
        # sequentially after racers complete so CPU timing measurements have zero contention!
        if stop_policy == "best-score" and verify_cmd_template:
            await cancel_group_once("race_agents_finished")
            best_score = float("-inf")
            for r in racers:
                rec = results.get(r.name)
                if not rec:
                    continue
                ws = workspaces[r.name]
                env = os.environ.copy()
                fmt_vars = {
                    "workspace": ws,
                    "racer_name": r.name,
                    "effort": r.effort,
                    "temperature": r.temperature,
                    "seed": r.seed,
                    "priority": r.priority,
                    "schedule_class": r.schedule_class,
                    "strategy_hint": r.strategy_hint,
                    "group_id": group_id or "",
                    "model": model,
                }
                vcmd = _render_template(verify_cmd_template, fmt_vars)
                vrc, vout, verr = await _run_shell_cmd(vcmd, ws, env, verify_timeout_sec)
                passed, score = _parse_score_from_output(vout, vrc)
                rec["verified"] = True
                rec["verify_rc"] = vrc
                rec["passed"] = passed
                rec["score"] = score
                rec["verify_tail"] = (vout + "\n" + verr).strip()[-400:]
                if passed and score > best_score:
                    best_score = score
                    winner_name = r.name

        group_status = await client.call("group.status", {"group_id": group_id})
        if shared_ctx_id:
            try:
                await client.call("ctx.drop", {"ctx_id": shared_ctx_id, "cascade": True})
            except Exception:
                pass

        return {
            "mode": "agent-race",
            "stop_policy": stop_policy,
            "group_id": group_id,
            "shared_ctx_id": shared_ctx_id,
            "winner": winner_name,
            "winner_workspace": workspaces.get(winner_name) if winner_name else None,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "group_status": group_status,
            "racers": [results.get(r.name, {"name": r.name}) for r in racers],
            "workspaces_root": root_tmp,
        }
    finally:
        await client.close()


# ---------------------------------------------------------------------------
# Built-in End-to-End Self-Test (Mock UDS OASP/1.0 Server)
# ---------------------------------------------------------------------------

async def run_self_test() -> None:
    tmp_dir = tempfile.mkdtemp(prefix="oasp_race_selftest_")
    sock_path = os.path.join(tmp_dir, "oasp.sock")

    groups: Dict[str, Dict[str, Any]] = {}
    active_tasks: Dict[str, asyncio.Task] = {}
    ctx_seq = 0
    grp_seq = 0
    tsk_seq = 0

    async def handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal ctx_seq, grp_seq, tsk_seq

        async def send(obj: Dict[str, Any]) -> None:
            writer.write((json.dumps(obj) + "\n").encode("utf-8"))
            await writer.drain()

        while True:
            raw = await reader.readline()
            if not raw:
                break
            req = json.loads(raw.decode("utf-8"))
            rid = req.get("id")
            method = req.get("method")
            params = req.get("params") or {}

            if method == "oasp/hello":
                await send({
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {
                        "protocol": "oasp/1.0-draft",
                        "engine_epoch_id": "ep_selftest",
                        "accepted_profiles": ["oasp.core.v1", "oasp.group.v1"],
                    },
                })
            elif method == "ctx.fork":
                ctx_seq += 1
                cid = f"ctx_{ctx_seq}"
                await send({
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {"ctx_id": cid, "token_count": 256, "cached_tokens": 0, "kv_tier": "l1"},
                })
            elif method == "ctx.drop":
                await send({"jsonrpc": "2.0", "id": rid, "result": {"ok": True, "dropped": 1}})
            elif method == "group.create":
                grp_seq += 1
                gid = f"grp_{grp_seq}"
                groups[gid] = {
                    "group_id": gid,
                    "policy": params.get("policy", "all"),
                    "shared_ctx_id": params.get("shared_ctx_id"),
                    "state": "open",
                    "task_ids": [],
                    "completed": [],
                    "cancelled": [],
                }
                await send({"jsonrpc": "2.0", "id": rid, "result": {"group_id": gid, "state": "open"}})
            elif method == "group.status":
                g = groups[params["group_id"]]
                await send({
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {
                        "group_id": g["group_id"],
                        "state": g["state"],
                        "total_members": len(g["task_ids"]),
                        "completed": len(g["completed"]),
                        "cancelled": len(g["cancelled"]),
                    },
                })
            elif method == "group.cancel":
                g = groups[params["group_id"]]
                g["state"] = "cancelled"
                cancelled = []
                for tid in g["task_ids"]:
                    if tid not in g["completed"] and tid not in g["cancelled"]:
                        g["cancelled"].append(tid)
                        cancelled.append(tid)
                        t = active_tasks.get(tid)
                        if t and not t.done():
                            t.cancel()
                        await send({
                            "jsonrpc": "2.0",
                            "method": "task/event",
                            "params": {"task_id": tid, "type": "task.cancelled", "reason": params.get("reason", "cancelled")},
                        })
                await send({
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {"group_id": g["group_id"], "state": "cancelled", "cancelled_task_ids": cancelled},
                })
            elif method == "task.submit":
                gid = params.get("group_id")
                if gid and groups[gid]["state"] in ("satisfied", "cancelled"):
                    await send({
                        "jsonrpc": "2.0",
                        "id": rid,
                        "error": {"code": -32014, "message": "group is closed"},
                    })
                    continue
                tsk_seq += 1
                tid = f"tsk_{tsk_seq}"
                if gid:
                    groups[gid]["task_ids"].append(tid)
                await send({"jsonrpc": "2.0", "id": rid, "result": {"task_id": tid, "state": "queued"}})

                gen = params.get("generation") or {}
                temp = float(gen.get("temperature", 0.0))
                delay = 0.05 if temp == 0.0 else 0.8

                async def run_mock_task(task_id: str, group_id: Optional[str], d: float) -> None:
                    try:
                        await asyncio.sleep(d)
                        if group_id and groups[group_id]["state"] in ("satisfied", "cancelled"):
                            return
                        await send({
                            "jsonrpc": "2.0",
                            "method": "task/event",
                            "params": {"task_id": task_id, "type": "task.delta", "kind": "text", "delta": f"answer({task_id})"},
                        })
                        if group_id:
                            g = groups[group_id]
                            g["completed"].append(task_id)
                        await send({
                            "jsonrpc": "2.0",
                            "method": "task/event",
                            "params": {
                                "task_id": task_id,
                                "type": "task.completed",
                                "status": "completed",
                                "output_ctx_id": f"ctx_out_{task_id}",
                                "usage": {"input_tokens": 256, "input_tokens_details": {"cached_tokens": 256}, "output_tokens": 8},
                            },
                        })
                        if group_id and groups[group_id]["policy"] == "race":
                            g = groups[group_id]
                            g["state"] = "satisfied"
                            sibs = []
                            for other in g["task_ids"]:
                                if other != task_id and other not in g["completed"] and other not in g["cancelled"]:
                                    g["cancelled"].append(other)
                                    sibs.append(other)
                                    ot = active_tasks.get(other)
                                    if ot and not ot.done():
                                        ot.cancel()
                                    await send({
                                        "jsonrpc": "2.0",
                                        "method": "task/event",
                                        "params": {"task_id": other, "type": "task.cancelled", "reason": "group_satisfied"},
                                    })
                            await send({
                                "jsonrpc": "2.0",
                                "method": "group/event",
                                "params": {
                                    "type": "group.satisfied",
                                    "group_id": group_id,
                                    "winner_task_ids": [task_id],
                                    "cancelled_task_ids": sibs,
                                },
                            })
                    except asyncio.CancelledError:
                        return

                active_tasks[tid] = asyncio.create_task(run_mock_task(tid, gid, delay))

    server = await asyncio.start_unix_server(handle_client, path=sock_path)
    try:
        # 1. Test turn-race (`policy="race"`): fast T=0.0 wins, 2 siblings cancelled
        res1 = await run_turn_race(
            endpoint=f"unix://{sock_path}",
            api_key=None,
            model="glm-5.3",
            system_prompt="You are a helpful coding agent.",
            user_prompt="Optimize matrix solve.",
            racers=PRESET_RACERS["tb21"],
            policy="race",
        )
        assert res1["group_status"]["state"] == "satisfied", res1
        assert res1["group_status"]["completed"] == 1, res1
        assert res1["group_status"]["cancelled"] == 2, res1
        states = {v["racer"]: v["state"] for v in res1["tasks"].values()}
        assert states["fast-greedy"] == "completed", states
        assert states["shared-explorer"] == "cancelled", states
        assert states["deep-reasoner"] == "cancelled", states

        # 2. Test agent-race `first-pass`: fast-greedy passes verifier -> cancels losing agents
        agent_cmd = (
            "python3 -c 'import os, time; "
            "r=os.environ[\"OASP_RACER_NAME\"]; "
            "time.sleep(0.05 if r==\"fast-greedy\" else 5.0); "
            "open(\"solution.txt\",\"w\").write(r + \":\" + os.environ[\"OASP_GROUP_ID\"])'"
        )
        verify_cmd = "python3 -c 'import os; assert os.path.exists(\"solution.txt\"); print(\"SCORE=1.0\")'"
        res2 = await run_agent_race(
            endpoint=f"unix://{sock_path}",
            api_key=None,
            model="glm-5.3",
            racers=PRESET_RACERS["tb21"],
            agent_cmd_template=agent_cmd,
            verify_cmd_template=verify_cmd,
            base_workspace=None,
            stop_policy="first-pass",
            deadline_sec=10.0,
        )
        assert res2["winner"] == "fast-greedy", res2
        assert res2["group_status"]["state"] == "cancelled", res2
        assert res2["elapsed_s"] < 3.0, f"expected early cancel, got {res2['elapsed_s']}s"
        shutil.rmtree(res2["workspaces_root"], ignore_errors=True)

        # 3. Test agent-race `best-score` (AlgoTune style): all 3 finish, sequential verify picks argmax
        algo_agent_cmd = (
            "python3 -c 'import os; "
            "scores={\"jit-compiled\": 2.1, \"vectorized-scipy\": 1.4, \"deep-algorithmic\": 8.75}; "
            "open(\"speedup.txt\",\"w\").write(str(scores[os.environ[\"OASP_RACER_NAME\"]]))'"
        )
        algo_verify_cmd = "python3 -c 'print(\"SCORE=\" + open(\"speedup.txt\").read().strip())'"
        res3 = await run_agent_race(
            endpoint=f"unix://{sock_path}",
            api_key=None,
            model="glm-5.3",
            racers=PRESET_RACERS["algotune"],
            agent_cmd_template=algo_agent_cmd,
            verify_cmd_template=algo_verify_cmd,
            base_workspace=None,
            stop_policy="best-score",
            deadline_sec=10.0,
        )
        assert res3["winner"] == "deep-algorithmic", res3
        by_name = {r["name"]: r["score"] for r in res3["racers"]}
        assert abs(by_name["deep-algorithmic"] - 8.75) < 1e-6, by_name
        shutil.rmtree(res3["workspaces_root"], ignore_errors=True)

        print("PASS: oasp_group_race.py self-test (turn-race + agent-race first-pass + agent-race best-score)")
    finally:
        server.close()
        await server.wait_closed()
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def _load_racers(preset: str, racers_json: Optional[str]) -> List[RacerSpec]:
    if racers_json:
        raw = Path(racers_json).read_text() if os.path.isfile(racers_json) else racers_json
        return [RacerSpec.from_dict(x) for x in json.loads(raw)]
    return list(PRESET_RACERS[preset])


def main() -> None:
    parser = argparse.ArgumentParser(description="OASP Group 3-Way Race Coordinator (oasp.group.v1)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_turn = sub.add_parser("turn-race", help="Single-turn OASP group race with shared_ctx_id warmup")
    p_turn.add_argument("--endpoint", default=os.environ.get("OASP_ENDPOINT", "ws://127.0.0.1:8088/v1/oasp/ws"))
    p_turn.add_argument("--api-key", default=os.environ.get("OMINIX_API_KEY"))
    p_turn.add_argument("--model", default="glm-5.3")
    p_turn.add_argument("--system", default="You are a precise software engineering assistant.")
    p_turn.add_argument("--prompt", required=True)
    p_turn.add_argument("--preset", choices=sorted(PRESET_RACERS.keys()), default="tb21")
    p_turn.add_argument("--racers-json", default=None)
    p_turn.add_argument("--policy", choices=["race", "quorum", "all"], default="race")
    p_turn.add_argument("--quorum-k", type=int, default=2)
    p_turn.add_argument("--max-tokens", type=int, default=1024)
    p_turn.add_argument("--no-warm", action="store_true")
    p_turn.add_argument("--out-json", default=None)

    p_agent = sub.add_parser("agent-race", help="Full multi-turn 3-agent session race under one OASP group")
    p_agent.add_argument("--endpoint", default=os.environ.get("OASP_ENDPOINT", "ws://127.0.0.1:8088/v1/oasp/ws"))
    p_agent.add_argument("--api-key", default=os.environ.get("OMINIX_API_KEY"))
    p_agent.add_argument("--model", default="glm-5.3")
    p_agent.add_argument("--preset", choices=sorted(PRESET_RACERS.keys()), default="tb21")
    p_agent.add_argument("--racers-json", default=None)
    p_agent.add_argument("--agent-cmd", required=True, help="Shell template, e.g. 'octos run --model oasp/{model} --effort {effort} ...'")
    p_agent.add_argument("--verify-cmd", default=None, help="Verifier command returning exit 0 or printing SCORE=<float>")
    p_agent.add_argument("--workspace", default=None, help="Base workspace directory copied for each racer")
    p_agent.add_argument("--stop-policy", choices=["first-pass", "best-score"], default="first-pass")
    p_agent.add_argument("--pass-threshold", type=float, default=1.0)
    p_agent.add_argument("--deadline-sec", type=float, default=1800.0)
    p_agent.add_argument("--verify-timeout-sec", type=float, default=300.0)
    p_agent.add_argument("--warm-instructions", default=None)
    p_agent.add_argument("--bind-shared-ctx", action="store_true")
    p_agent.add_argument("--out-json", default=None)

    sub.add_parser("self-test", help="Run built-in end-to-end mock UDS OASP self-test")

    args = parser.parse_args()
    if args.cmd == "self-test":
        asyncio.run(run_self_test())
        return

    racers = _load_racers(args.preset, args.racers_json)
    if args.cmd == "turn-race":
        res = asyncio.run(
            run_turn_race(
                endpoint=args.endpoint,
                api_key=args.api_key,
                model=args.model,
                system_prompt=args.system,
                user_prompt=args.prompt,
                racers=racers,
                policy=args.policy,
                quorum_k=args.quorum_k,
                max_output_tokens=args.max_tokens,
                warm_shared_ctx=not args.no_warm,
            )
        )
    else:
        res = asyncio.run(
            run_agent_race(
                endpoint=args.endpoint,
                api_key=args.api_key,
                model=args.model,
                racers=racers,
                agent_cmd_template=args.agent_cmd,
                verify_cmd_template=args.verify_cmd,
                base_workspace=args.workspace,
                stop_policy=args.stop_policy,
                pass_threshold=args.pass_threshold,
                deadline_sec=args.deadline_sec,
                verify_timeout_sec=args.verify_timeout_sec,
                warm_instructions=args.warm_instructions,
                bind_shared_ctx=args.bind_shared_ctx,
            )
        )

    out_str = json.dumps(res, indent=2)
    if args.out_json:
        Path(args.out_json).write_text(out_str + "\n")
    print(out_str)


if __name__ == "__main__":
    main()
