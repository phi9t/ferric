"""Finite exact-value CUDA/NCCL acceptance workload; invoke with two-node torchrun."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import select
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import torch
import torch.distributed as dist

_SELF_DIR = str(Path(__file__).resolve().parent)
if _SELF_DIR not in sys.path:
    sys.path.insert(0, _SELF_DIR)

from contract import (
    DEFAULT_GPUS_PER_NODE,
    MATRIX_SIZE,
    RANK_SCHEMA,
    expected_checks,
    normalize_gpu_uuid,
    require,
    source_identity,
    validate_environment,
    validate_inventory,
    validate_results,
)

ENVIRONMENT_KEYS = (
    "CUDA_VISIBLE_DEVICES",
    "MASTER_ADDR",
    "MASTER_PORT",
    "NCCL_NET",
    "NCCL_SOCKET_IFNAME",
    "NCCL_IB_DISABLE",
    "NCCL_IB_HCA",
    "NCCL_P2P_DISABLE",
    "NCCL_SHM_DISABLE",
    "NCCL_DEBUG",
    "NCCL_DEBUG_SUBSYS",
    "NCCL_DEBUG_FILE",
    "TORCH_NCCL_BLOCKING_WAIT",
    "TORCH_NCCL_ASYNC_ERROR_HANDLING",
)


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}-{uuid.uuid4().hex}")
    with temporary.open("x") as output:
        json.dump(value, output, sort_keys=True)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def loaded_libraries() -> list:
    paths = set()
    prefixes = (
        "libcuda.so",
        "libcudart.so",
        "libnccl.so",
        "libtorch_cuda.so",
        "libcublas",
    )
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5].startswith("/"):
            path = Path(fields[5])
            if path.name.startswith(prefixes):
                paths.add(path)
    records = []
    for path in sorted(paths):
        info = path.stat()
        records.append(
            {
                "name": path.name,
                "path": str(path),
                "size": info.st_size,
                "device": info.st_dev,
                "inode": info.st_ino,
            }
        )
    return records


def runtime_version(libraries: list, prefix: str, symbol: str) -> int:
    matches = [item["path"] for item in libraries if item["name"].startswith(prefix)]
    require(len(matches) == 1, f"expected exactly one loaded {prefix}, found {matches}")
    library = ctypes.CDLL(matches[0])
    function = getattr(library, symbol)
    function.argtypes = [ctypes.POINTER(ctypes.c_int)]
    function.restype = ctypes.c_int
    version = ctypes.c_int()
    result = function(ctypes.byref(version))
    require(result == 0 and version.value > 0, f"{symbol} failed: {result}")
    return version.value


def provenance() -> tuple[dict, list]:
    libraries = loaded_libraries()
    versions = {
        "torch": str(torch.__version__),
        "torch_git": torch.version.git_version,
        "cuda_build": torch.version.cuda,
        "cuda_runtime": runtime_version(
            libraries, "libcudart.so", "cudaRuntimeGetVersion"
        ),
        "nccl": runtime_version(libraries, "libnccl.so", "ncclGetVersion"),
        "driver_api": runtime_version(libraries, "libcuda.so", "cuDriverGetVersion"),
        "python": sys.version,
        "executable": sys.executable,
    }
    return versions, libraries


def transport_evidence(path: Path) -> dict:
    info = path.stat()
    with path.open("rb") as source:
        data = source.read(2 * 1024 * 1024)
    text = data.decode("utf-8", errors="replace")
    selected = sorted(set(re.findall(r"Using network ([^\s]+)", text)))
    lines = [
        line
        for line in text.splitlines()
        if "Using network " in line or "NET/" in line or "Bootstrap :" in line
    ]
    truncated = info.st_size > len(data)
    return {
        "selected_networks": selected,
        "log_path": str(path),
        "log_bytes": info.st_size,
        "log_sha256": None if truncated else hashlib.sha256(data).hexdigest(),
        "log_truncated": truncated,
        "observed_lines": lines[:48],
    }


def launch_watchdog(path: Path, record: dict, deadline_ns: int) -> subprocess.Popen:
    descriptor = os.pidfd_open(os.getpid())
    failure = {
        **record,
        "status": "failed",
        "phase": "hard_deadline",
        "error": "rank exceeded its independent process deadline",
        "process_group_destroyed": False,
    }
    try:
        child = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).with_name("deadline.py")),
                str(descriptor),
                str(deadline_ns),
                str(path),
            ],
            pass_fds=(descriptor,),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
    finally:
        os.close(descriptor)
    child.stdin.write(json.dumps(failure).encode())
    child.stdin.close()
    ready, _, _ = select.select([child.stdout], [], [], 3)
    if not ready or child.stdout.readline(32) != b"READY\n":
        child.kill()
        child.wait(timeout=3)
        raise RuntimeError("rank deadline watchdog did not become ready")
    child.stdout.close()
    require(child.poll() is None, "rank deadline watchdog exited during startup")
    return child


def stop_watchdog(child: subprocess.Popen) -> None:
    require(child.poll() is None, "rank deadline watchdog exited unexpectedly")
    child.terminate()
    try:
        result = child.wait(timeout=3)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=3)
        raise RuntimeError("rank deadline watchdog did not stop") from None
    require(
        result == -signal.SIGTERM, "rank deadline watchdog failed during cancellation"
    )


def verify_tensor(
    name: str,
    actual: torch.Tensor,
    expected: torch.Tensor,
    record: dict,
    path: Path,
    started: float,
) -> None:
    require(
        torch.equal(actual, expected), f"{name}: GPU values differ from exact reference"
    )
    check = {
        "passed": True,
        "elements": actual.numel(),
        "checksum": int(actual.to(torch.int64).sum().item()),
        "dtype": str(actual.dtype),
        "elapsed_ms": round((time.monotonic() - started) * 1000, 3),
    }
    require(
        {key: check[key] for key in ("elements", "checksum")}
        == expected_checks(
            record["rank"], record["elements"], gpus_per_node=record["gpus_per_node"]
        )[name],
        f"{name}: independent checksum differs",
    )
    record["checks"][name] = check
    record["phase"] = name
    atomic_json(path, record)


def operations(record: dict, path: Path, timeout: int, deadline_ns: int) -> None:
    rank, count = record["rank"], record["elements"]
    world_size = record["world_size"]
    ranks_sum = world_size * (world_size - 1) // 2
    device = torch.device("cuda", record["local_rank"])

    def wait(work) -> None:
        remaining = (deadline_ns - time.monotonic_ns()) / 1_000_000_000
        require(remaining > 0, "rank deadline expired")
        require(
            work.wait(timeout=timedelta(seconds=min(timeout, remaining))) is not False,
            "collective wait timed out",
        )

    def check(name, actual, expected, started):
        verify_tensor(name, actual, expected, record, path, started)

    started = time.monotonic()
    rows = torch.arange(1, MATRIX_SIZE + 1, device=device, dtype=torch.float32) + rank
    columns = torch.arange(1, MATRIX_SIZE + 1, device=device, dtype=torch.float32)
    left = rows[:, None].expand(MATRIX_SIZE, MATRIX_SIZE).contiguous()
    right = columns[None, :].expand(MATRIX_SIZE, MATRIX_SIZE).contiguous()
    product = left @ right
    expected = MATRIX_SIZE * rows[:, None] * columns[None, :]
    check("matmul", product, expected, started)
    del rows, columns, left, right, product, expected

    base = torch.arange(count, dtype=torch.int64, device=device)
    started = time.monotonic()
    reduced = base + rank
    wait(dist.all_reduce(reduced, op=dist.ReduceOp.SUM, async_op=True))
    check("all_reduce", reduced, world_size * base + ranks_sum, started)
    del reduced

    started = time.monotonic()
    source = base + rank * 1_000_000
    gathered = torch.empty(world_size * count, device=device, dtype=torch.int64)
    wait(dist.all_gather_into_tensor(gathered, source, async_op=True))
    expected = (
        torch.arange(world_size, device=device)[:, None] * 1_000_000 + base
    ).flatten()
    check("all_gather", gathered, expected, started)
    del source, gathered, expected

    started = time.monotonic()
    source = (
        torch.arange(world_size * count, device=device, dtype=torch.int64)
        + rank * 1_000_000
    )
    scattered = torch.empty(count, device=device, dtype=torch.int64)
    wait(
        dist.reduce_scatter_tensor(
            scattered, source, op=dist.ReduceOp.SUM, async_op=True
        )
    )
    expected = world_size * (rank * count + base) + ranks_sum * 1_000_000
    check("reduce_scatter", scattered, expected, started)
    del source, scattered, expected

    started = time.monotonic()
    broadcast = base + 777777 if rank == world_size - 1 else torch.full_like(base, -1)
    wait(dist.broadcast(broadcast, src=world_size - 1, async_op=True))
    check("broadcast", broadcast, base + 777777, started)
    del broadcast

    started = time.monotonic()
    peers = torch.arange(world_size, device=device, dtype=torch.int64)[:, None]
    source = (rank * 100_000_000 + peers * 1_000_000 + base).contiguous()
    received = torch.empty_like(source)
    wait(dist.all_to_all_single(received, source, async_op=True))
    expected = peers * 100_000_000 + rank * 1_000_000 + base
    check("all_to_all", received, expected, started)
    torch.cuda.synchronize(device)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--timeout-seconds", type=int, default=120)
    parser.add_argument("--deadline-seconds", type=int, default=240)
    parser.add_argument("--elements", type=int, default=4096)
    parser.add_argument(
        "--gpus-per-node", type=int, choices=(4, 8), default=DEFAULT_GPUS_PER_NODE
    )
    args = parser.parse_args()
    require(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.run_id) is not None,
        "run-id must be a fresh filename-safe identifier",
    )
    require(args.output.is_absolute(), "output must be an absolute writable directory")
    require(1 <= args.timeout_seconds <= 180, "timeout-seconds must be 1..180")
    require(
        args.timeout_seconds + 15 <= args.deadline_seconds <= 600,
        "deadline must exceed operation timeout by at least 15s and be <=600s",
    )
    ranks = validate_environment(
        dict(os.environ), gpus_per_node=args.gpus_per_node
    )  # Before any CUDA call.
    expected_checks(ranks["rank"], args.elements, gpus_per_node=args.gpus_per_node)
    require(sys.platform == "linux", "Linux with pidfd support is required")
    started = time.monotonic()
    deadline_ns = time.monotonic_ns() + args.deadline_seconds * 1_000_000_000
    directory = args.output / args.run_id
    directory.mkdir(parents=True, exist_ok=True)
    rank = ranks["rank"]
    with (directory / f"rank-{rank:02d}.claim").open("x") as claim:
        json.dump({"pid": os.getpid(), "rank": rank, "run_id": args.run_id}, claim)
    path = directory / f"rank-{rank:02d}.json"
    log = directory / f"nccl-rank-{rank:02d}.log"
    require(not log.exists(), "NCCL log already exists; choose a fresh run ID")
    os.environ.update(
        {
            "NCCL_DEBUG": "INFO",
            "NCCL_DEBUG_SUBSYS": "INIT,NET",
            "NCCL_DEBUG_FILE": str(log),
            "TORCH_NCCL_BLOCKING_WAIT": "1",
            "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
        }
    )
    record = {
        "schema": RANK_SCHEMA,
        "run_id": args.run_id,
        "source_sha256": source_identity(),
        **ranks,
        "hostname": os.uname().nodename,
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "elements": args.elements,
        "matmul_size": MATRIX_SIZE,
        "status": "running",
        "phase": "preflight",
        "checks": {},
        "process_group_destroyed": False,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            key: os.environ[key] for key in ENVIRONMENT_KEYS if key in os.environ
        },
    }
    atomic_json(path, record)
    watchdog = None
    exit_code = 1
    try:
        watchdog = launch_watchdog(path, record, deadline_ns)
        version = re.match(r"^(\d+)\.(\d+)\.(\d+)", str(torch.__version__))
        require(
            version is not None and tuple(map(int, version.groups())) >= (2, 7, 1),
            "PyTorch >=2.7.1 is required",
        )
        require(dist.is_nccl_available(), "PyTorch NCCL backend is unavailable")
        require(
            torch.cuda.device_count() == args.gpus_per_node,
            f"exactly {args.gpus_per_node} CUDA devices must be visible",
        )
        torch.set_num_threads(1)
        torch.cuda.set_device(ranks["local_rank"])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        device = torch.device("cuda", ranks["local_rank"])
        properties = torch.cuda.get_device_properties(device)
        record.update(
            {
                "gpu_uuid": normalize_gpu_uuid(str(properties.uuid)),
                "visible_devices": args.gpus_per_node,
                "gpu_name": properties.name,
                "gpu_memory_bytes": properties.total_memory,
                "compute_capability": [properties.major, properties.minor],
            }
        )
        dist.init_process_group(
            "nccl",
            init_method="env://",
            timeout=timedelta(seconds=args.timeout_seconds),
            device_id=device,
        )
        require(dist.get_backend() == "nccl", "unexpected collective backend")
        record["phase"] = "initialized"
        inventory = [None] * ranks["world_size"]
        dist.all_gather_object(inventory, record)
        validate_inventory(
            inventory,
            run_id=args.run_id,
            source_sha256=record["source_sha256"],
            gpus_per_node=args.gpus_per_node,
        )
        torch.cuda.reset_peak_memory_stats(device)
        operations(record, path, args.timeout_seconds, deadline_ns)
        record["runtime"], record["libraries"] = provenance()
        record["transport"] = transport_evidence(log)
        record["max_torch_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        record["max_torch_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        record["status"] = "checks_passed"
        atomic_json(path, record)
        successes = [None] * ranks["world_size"]
        dist.all_gather_object(successes, record)
        summary = validate_results(
            successes,
            run_id=args.run_id,
            source_sha256=record["source_sha256"],
            require_final=False,
            gpus_per_node=args.gpus_per_node,
        )
        if rank == 0:
            atomic_json(directory / "collectives-verified.json", summary)
        dist.barrier(device_ids=[ranks["local_rank"]])
        dist.destroy_process_group()
        record["process_group_destroyed"] = True
        stop_watchdog(watchdog)
        watchdog = None
        record["deadline_watchdog_cancelled"] = True
        record["transport"] = transport_evidence(log)
        record.update(
            status="passed",
            phase="complete",
            elapsed_seconds=time.monotonic() - started,
        )
        atomic_json(path, record)
        print(
            json.dumps({"rank": rank, "status": "passed", "receipt": str(path)}),
            flush=True,
        )
        exit_code = 0
    except Exception as error:
        record.update(
            status="failed",
            error=f"{type(error).__name__}: {error}"[:4000],
            elapsed_seconds=time.monotonic() - started,
        )
        atomic_json(path, record)
        print(
            json.dumps({"rank": rank, "status": "failed", "error": record["error"]}),
            flush=True,
        )
    finally:
        if dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception as error:
                print(
                    f"rank {rank} teardown failed: {error}", file=sys.stderr, flush=True
                )
        if watchdog is not None and watchdog.poll() is None:
            watchdog.terminate()
            try:
                watchdog.wait(timeout=3)
            except subprocess.TimeoutExpired:
                watchdog.kill()
                watchdog.wait(timeout=3)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
