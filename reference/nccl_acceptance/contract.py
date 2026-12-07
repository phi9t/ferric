"""Portable evidence contract for a finite two-node CUDA/NCCL check."""

from __future__ import annotations

import hashlib
import re
import uuid
from collections import defaultdict
from pathlib import Path

DEFAULT_GPUS_PER_NODE = 8
NODE_COUNT = 2
MATRIX_SIZE = 128
RANK_SCHEMA = "ferric.nccl-rank/v1"
OPERATIONS = (
    "matmul",
    "all_reduce",
    "all_gather",
    "reduce_scatter",
    "broadcast",
    "all_to_all",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def configured_world_size(gpus_per_node: int) -> int:
    require(
        type(gpus_per_node) is int and gpus_per_node in (4, 8),
        "gpus_per_node must be explicitly 4 or 8 (default 8)",
    )
    return NODE_COUNT * gpus_per_node


def normalize_gpu_uuid(value: str) -> str:
    require(isinstance(value, str), "GPU UUID must be a string")
    raw = value[4:] if value[:4].lower() == "gpu-" else value
    return "GPU-" + str(uuid.UUID(raw))


def source_identity(directory: Path | None = None) -> str:
    root = directory or Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in ("contract.py", "deadline.py", "report.py", "workload.py"):
        digest.update(name.encode() + b"\0" + (root / name).read_bytes() + b"\0")
    return digest.hexdigest()


def validate_environment(
    environment: dict, *, gpus_per_node: int = DEFAULT_GPUS_PER_NODE
) -> dict:
    world_size = configured_world_size(gpus_per_node)
    try:
        values = {
            target: int(environment[source])
            for target, source in (
                ("rank", "RANK"),
                ("local_rank", "LOCAL_RANK"),
                ("node_rank", "GROUP_RANK"),
                ("world_size", "WORLD_SIZE"),
                ("local_world_size", "LOCAL_WORLD_SIZE"),
            )
        }
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "torchrun must supply integer rank and world-size variables"
        ) from error
    require(
        values["world_size"] == world_size, f"WORLD_SIZE must be exactly {world_size}"
    )
    require(
        values["local_world_size"] == gpus_per_node,
        f"LOCAL_WORLD_SIZE must be exactly {gpus_per_node}",
    )
    require(0 <= values["node_rank"] < 2, "GROUP_RANK must be 0 or 1")
    require(
        0 <= values["local_rank"] < gpus_per_node,
        f"LOCAL_RANK must be 0..{gpus_per_node - 1}",
    )
    require(
        values["rank"] == values["node_rank"] * gpus_per_node + values["local_rank"],
        "global/local/node rank mapping is inconsistent",
    )
    values["gpus_per_node"] = gpus_per_node
    return values


def expected_checks(
    rank: int, elements: int, *, gpus_per_node: int = DEFAULT_GPUS_PER_NODE
) -> dict:
    world_size = configured_world_size(gpus_per_node)
    require(type(rank) is int and 0 <= rank < world_size, "invalid rank")
    require(
        type(elements) is int and 1 <= elements <= 65536, "elements must be 1..65536"
    )
    n, e, ranks_sum = MATRIX_SIZE, elements, world_size * (world_size - 1) // 2
    offsets = e * (e - 1) // 2
    column_sum = n * (n + 1) // 2
    values = {
        "matmul": (n * n, n * (n * rank + column_sum) * column_sum),
        "all_reduce": (e, world_size * offsets + e * ranks_sum),
        "all_gather": (
            world_size * e,
            world_size * offsets + e * 1_000_000 * ranks_sum,
        ),
        "reduce_scatter": (
            e,
            world_size * (rank * e * e + offsets) + e * 1_000_000 * ranks_sum,
        ),
        "broadcast": (e, e * 777777 + offsets),
        "all_to_all": (
            world_size * e,
            e * (100_000_000 * ranks_sum + world_size * rank * 1_000_000)
            + world_size * offsets,
        ),
    }
    return {
        name: {"elements": count, "checksum": total}
        for name, (count, total) in values.items()
    }


def validate_inventory(
    rows: list,
    *,
    run_id: str,
    source_sha256: str,
    gpus_per_node: int = DEFAULT_GPUS_PER_NODE,
) -> list:
    world_size = configured_world_size(gpus_per_node)
    require(
        isinstance(rows, list) and len(rows) == world_size,
        f"exactly {world_size} rank records are required",
    )
    require(all(isinstance(row, dict) for row in rows), "rank records must be objects")
    require(
        all(type(row.get("rank")) is int for row in rows),
        "each rank must be an integer",
    )
    require(
        sorted(row["rank"] for row in rows) == list(range(world_size)),
        "missing or duplicate rank",
    )
    groups = defaultdict(list)
    all_uuids = []
    geometry = set()
    for row in rows:
        rank = row["rank"]
        require(row.get("schema") == RANK_SCHEMA, f"rank {rank}: wrong schema")
        require(row.get("run_id") == run_id, f"rank {rank}: mixed run IDs")
        require(
            row.get("source_sha256") == source_sha256,
            f"rank {rank}: mixed source identities",
        )
        require(
            type(row.get("world_size")) is int
            and row["world_size"] == world_size
            and type(row.get("local_world_size")) is int
            and row["local_world_size"] == gpus_per_node
            and type(row.get("gpus_per_node")) is int
            and row["gpus_per_node"] == gpus_per_node,
            f"rank {rank}: wrong world geometry",
        )
        require(
            type(row.get("local_rank")) is int
            and row["local_rank"] == rank % gpus_per_node,
            f"rank {rank}: wrong local rank",
        )
        require(
            type(row.get("node_rank")) is int
            and row["node_rank"] == rank // gpus_per_node,
            f"rank {rank}: wrong node rank",
        )
        require(
            type(row.get("visible_devices")) is int
            and row["visible_devices"] == gpus_per_node,
            f"rank {rank}: expected {gpus_per_node} visible GPUs",
        )
        require(
            isinstance(row.get("hostname"), str) and bool(row["hostname"]),
            "hostname is missing",
        )
        require(isinstance(row.get("boot_id"), str), "boot ID must be a string")
        boot_id = str(uuid.UUID(row["boot_id"]))
        gpu = normalize_gpu_uuid(row.get("gpu_uuid", ""))
        groups[(row["hostname"], boot_id)].append((rank, gpu, row["node_rank"]))
        all_uuids.append(gpu)
        expected_checks(rank, row.get("elements"), gpus_per_node=gpus_per_node)
        require(
            type(row.get("matmul_size")) is int and row["matmul_size"] == MATRIX_SIZE,
            f"rank {rank}: wrong matrix geometry",
        )
        geometry.add((row["elements"], row["matmul_size"]))
    require(len(geometry) == 1, "ranks disagree on tensor geometry")
    require(len(groups) == 2, "exactly two host/boot identities are required")
    require(len({host for host, _boot in groups}) == 2, "hostnames must be distinct")
    require(
        len({boot for _host, boot in groups}) == 2,
        "physical boot identities must be distinct",
    )
    require(len(set(all_uuids)) == world_size, "GPU UUIDs must be globally unique")
    nodes = []
    for (hostname, boot_id), members in sorted(groups.items()):
        require(
            len(members) == gpus_per_node,
            f"each host must contribute {gpus_per_node} ranks",
        )
        require(
            len({member[2] for member in members}) == 1,
            "node ranks cross host identities",
        )
        nodes.append(
            {
                "hostname": hostname,
                "boot_id": boot_id,
                "gpu_uuids": sorted(member[1] for member in members),
                "ranks": sorted(member[0] for member in members),
            }
        )
    return nodes


def validate_claims(
    nodes: list, expected: dict, *, gpus_per_node: int = DEFAULT_GPUS_PER_NODE
) -> None:
    configured_world_size(gpus_per_node)
    require(
        isinstance(expected, dict)
        and expected.get("schema") == "ferric.expected-gpu-nodes/v1",
        "expected-node document has the wrong schema",
    )
    desired = expected.get("nodes")
    require(
        isinstance(desired, list) and len(desired) == 2,
        "two expected nodes are required",
    )
    observed = {
        (node["hostname"], node["boot_id"]): set(node["gpu_uuids"]) for node in nodes
    }
    claimed = {}
    for node in desired:
        require(
            isinstance(node, dict) and isinstance(node.get("gpu_uuids"), list),
            "expected nodes require GPU UUID lists",
        )
        require(
            isinstance(node.get("boot_id"), str), "expected boot ID must be a string"
        )
        key = (node.get("hostname"), str(uuid.UUID(node["boot_id"])))
        require(
            isinstance(key[0], str) and bool(key[0]), "expected hostname is missing"
        )
        uuids = [normalize_gpu_uuid(value) for value in node["gpu_uuids"]]
        require(
            len(uuids) == gpus_per_node and len(set(uuids)) == gpus_per_node,
            f"each claim must name {gpus_per_node} unique GPUs",
        )
        require(key not in claimed, "duplicate expected node")
        claimed[key] = set(uuids)
    require(
        claimed == observed,
        "observed host/boot/GPU coverage differs from admitted claims",
    )


def validate_results(
    rows: list,
    *,
    run_id: str,
    source_sha256: str,
    expected_nodes: dict | None = None,
    expected_network: str | None = None,
    require_final: bool = True,
    gpus_per_node: int = DEFAULT_GPUS_PER_NODE,
) -> dict:
    world_size = configured_world_size(gpus_per_node)
    nodes = validate_inventory(
        rows, run_id=run_id, source_sha256=source_sha256, gpus_per_node=gpus_per_node
    )
    if expected_nodes is not None:
        validate_claims(nodes, expected_nodes, gpus_per_node=gpus_per_node)
    signatures = set()
    networks = set()
    for row in rows:
        rank = row["rank"]
        status = "passed" if require_final else "checks_passed"
        require(row.get("status") == status, f"rank {rank}: expected {status}")
        if require_final:
            require(
                row.get("process_group_destroyed") is True,
                f"rank {rank}: teardown incomplete",
            )
            require(
                row.get("deadline_watchdog_cancelled") is True,
                f"rank {rank}: deadline watchdog not reaped",
            )
        checks = row.get("checks")
        require(
            isinstance(checks, dict) and set(checks) == set(OPERATIONS),
            f"rank {rank}: missing checks",
        )
        for name, expected in expected_checks(
            rank, row["elements"], gpus_per_node=gpus_per_node
        ).items():
            check = checks[name]
            require(
                isinstance(check, dict) and check.get("passed") is True,
                f"rank {rank}: {name} failed",
            )
            for field, value in expected.items():
                require(
                    type(check.get(field)) is int and check[field] == value,
                    f"rank {rank}: {name} wrong {field}",
                )
        runtime = row.get("runtime")
        require(isinstance(runtime, dict), f"rank {rank}: runtime provenance missing")
        version = re.match(r"^(\d+)\.(\d+)\.(\d+)", str(runtime.get("torch", "")))
        require(
            version is not None and tuple(map(int, version.groups())) >= (2, 7, 1),
            "Torch >=2.7.1 required",
        )
        for key in ("cuda_runtime", "nccl", "driver_api"):
            require(
                type(runtime.get(key)) is int and runtime[key] > 0,
                f"rank {rank}: missing actual {key} version",
            )
        require(
            isinstance(runtime.get("cuda_build"), str) and bool(runtime["cuda_build"]),
            f"rank {rank}: CUDA build missing",
        )
        signatures.add(
            (
                runtime["torch"],
                runtime["cuda_build"],
                runtime["cuda_runtime"],
                runtime["nccl"],
            )
        )
        libraries = row.get("libraries", [])
        require(isinstance(libraries, list), f"rank {rank}: library provenance missing")
        for prefix in ("libcudart.so", "libnccl.so"):
            require(
                any(
                    isinstance(lib, dict)
                    and str(lib.get("name", "")).startswith(prefix)
                    and isinstance(lib.get("path"), str)
                    and lib["path"].startswith("/")
                    and type(lib.get("size")) is int
                    and lib["size"] > 0
                    for lib in libraries
                ),
                f"rank {rank}: loaded {prefix} missing",
            )
        transport = row.get("transport", {})
        require(
            isinstance(transport, dict), f"rank {rank}: transport provenance missing"
        )
        selected = transport.get("selected_networks")
        require(
            isinstance(selected, list)
            and bool(selected)
            and all(isinstance(x, str) and x for x in selected),
            f"rank {rank}: selected network was not observed",
        )
        require(
            transport.get("log_truncated") is False
            and re.fullmatch(r"[a-f0-9]{64}", str(transport.get("log_sha256", "")))
            is not None,
            f"rank {rank}: incomplete NCCL log evidence",
        )
        if expected_network is not None:
            require(
                set(selected) == {expected_network},
                f"rank {rank}: unexpected NCCL network",
            )
        networks.update(selected)
    require(len(signatures) == 1, "ranks loaded different Torch/CUDA/NCCL runtimes")
    return {
        "schema": "ferric.nccl-acceptance/v1",
        "status": "passed" if require_final else "collectives_verified",
        "run_id": run_id,
        "source_sha256": source_sha256,
        "rank_count": world_size,
        "node_count": NODE_COUNT,
        "gpus_per_node": gpus_per_node,
        "nodes": nodes,
        "checks": list(OPERATIONS),
        "selected_networks": sorted(networks),
        "runtime_signature": list(next(iter(signatures))),
        "scope": "numerical-workload; resource cleanup belongs to the external owner",
    }
