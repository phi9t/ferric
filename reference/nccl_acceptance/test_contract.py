"""Reject incomplete or mismatched explicitly configured two-node GPU evidence."""

import copy
import json
import os
import select
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import unittest
import uuid

from contract import (
    OPERATIONS,
    expected_checks,
    validate_environment,
    validate_inventory,
    validate_results,
    normalize_gpu_uuid,
    source_identity,
)

RUN_ID = "synthetic-run"
SOURCE = "a" * 64


def inventory():
    return [
        {
            "schema": "ferric.nccl-rank/v1",
            "run_id": RUN_ID,
            "source_sha256": SOURCE,
            "rank": rank,
            "local_rank": rank % 8,
            "node_rank": rank // 8,
            "world_size": 16,
            "local_world_size": 8,
            "gpus_per_node": 8,
            "hostname": f"node-{rank // 8}",
            "boot_id": str(uuid.UUID(int=rank // 8 + 1)),
            "gpu_uuid": f"GPU-{uuid.UUID(int=rank + 100)}",
            "visible_devices": 8,
            "elements": 4,
            "matmul_size": 128,
        }
        for rank in range(16)
    ]


def claims():
    rows = inventory()
    return {
        "schema": "ferric.expected-gpu-nodes/v1",
        "nodes": [
            {
                "hostname": rows[start]["hostname"],
                "boot_id": rows[start]["boot_id"],
                "gpu_uuids": [row["gpu_uuid"] for row in rows[start : start + 8]],
            }
            for start in (0, 8)
        ],
    }


def results():
    rows = inventory()
    for row in rows:
        row.update(
            {
                "status": "passed",
                "process_group_destroyed": True,
                "deadline_watchdog_cancelled": True,
                "checks": {
                    name: {"passed": True, **value}
                    for name, value in expected_checks(
                        row["rank"], row["elements"]
                    ).items()
                },
                "runtime": {
                    "torch": "2.7.1+cu118",
                    "cuda_build": "11.8",
                    "cuda_runtime": 11080,
                    "nccl": 22105,
                    "driver_api": 12020,
                },
                "transport": {
                    "selected_networks": ["Socket"],
                    "log_sha256": "b" * 64,
                    "log_truncated": False,
                },
                "libraries": [
                    {
                        "name": "libcudart.so.11.0",
                        "path": "/fixture/libcudart.so.11.0",
                        "size": 100,
                    },
                    {
                        "name": "libnccl.so.2",
                        "path": "/fixture/libnccl.so.2",
                        "size": 100,
                    },
                ],
            }
        )
    return rows


class ContractTests(unittest.TestCase):
    def verify(self, rows=None, expected=None):
        return validate_results(
            rows if rows is not None else results(),
            run_id=RUN_ID,
            source_sha256=SOURCE,
            expected_nodes=expected if expected is not None else claims(),
            expected_network="Socket",
        )

    def test_complete_fixture_passes_and_names_all_gpus(self):
        summary = self.verify()
        self.assertEqual(summary["status"], "passed")
        self.assertEqual(summary["rank_count"], 16)
        self.assertEqual(summary["gpus_per_node"], 8)
        self.assertEqual(summary["node_count"], 2)
        self.assertEqual(len(summary["nodes"]), 2)
        self.assertEqual(sum(len(node["gpu_uuids"]) for node in summary["nodes"]), 16)
        self.assertEqual(set(summary["checks"]), set(OPERATIONS))

    def test_missing_rank_fails(self):
        with self.assertRaises(ValueError):
            self.verify(results()[:-1])

    def test_duplicate_rank_fails(self):
        rows = results()
        rows[-1] = copy.deepcopy(rows[0])
        with self.assertRaises(ValueError):
            self.verify(rows)

    def test_same_physical_host_with_different_labels_fails(self):
        rows = results()
        for row in rows[8:]:
            row["boot_id"] = rows[0]["boot_id"]
        with self.assertRaises(ValueError):
            self.verify(rows)

    def test_duplicate_gpu_fails(self):
        rows = results()
        rows[7]["gpu_uuid"] = rows[6]["gpu_uuid"]
        with self.assertRaises(ValueError):
            self.verify(rows)

    def test_unclaimed_gpu_fails(self):
        expected = claims()
        expected["nodes"][1]["gpu_uuids"][-1] = f"GPU-{uuid.UUID(int=9999)}"
        with self.assertRaises(ValueError):
            self.verify(expected=expected)

    def test_wrong_value_fails_even_if_passed_boolean_is_true(self):
        rows = results()
        rows[11]["checks"]["all_to_all"]["checksum"] += 1
        with self.assertRaises(ValueError):
            self.verify(rows)

    def test_missing_collective_fails(self):
        rows = results()
        rows[2]["checks"].pop("reduce_scatter")
        with self.assertRaises(ValueError):
            self.verify(rows)

    def test_failed_rank_or_incomplete_teardown_fails(self):
        for change in (
            {"status": "failed"},
            {"process_group_destroyed": False},
            {"deadline_watchdog_cancelled": False},
        ):
            rows = results()
            rows[3].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.verify(rows)

    def test_wrong_run_or_source_fails(self):
        for change in ({"run_id": "other"}, {"source_sha256": "c" * 64}):
            rows = results()
            rows[3].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.verify(rows)

    def test_mixed_runtime_or_unobserved_transport_fails(self):
        rows = results()
        rows[4]["runtime"]["nccl"] = 22700
        with self.assertRaises(ValueError):
            self.verify(rows)
        rows = results()
        rows[4]["transport"]["selected_networks"] = []
        with self.assertRaises(ValueError):
            self.verify(rows)

    def test_wrong_device_geometry_fails(self):
        for change in (
            {"visible_devices": 7},
            {"local_rank": 8},
            {"local_world_size": 4},
        ):
            rows = inventory()
            rows[0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_inventory(rows, run_id=RUN_ID, source_sha256=SOURCE)

    def test_world_size_guard_runs_before_cuda(self):
        environment = {
            "RANK": "15",
            "LOCAL_RANK": "7",
            "GROUP_RANK": "1",
            "WORLD_SIZE": "16",
            "LOCAL_WORLD_SIZE": "8",
        }
        self.assertEqual(validate_environment(environment)["rank"], 15)
        environment["WORLD_SIZE"] = "8"
        with self.assertRaises(ValueError):
            validate_environment(environment)

    def test_exact_closed_form_checksums(self):
        values = expected_checks(3, 4)
        self.assertEqual(values["matmul"], {"elements": 16384, "checksum": 9130475520})
        self.assertEqual(
            values["reduce_scatter"], {"elements": 4, "checksum": 480000864}
        )
        self.assertEqual(values["all_reduce"], {"elements": 4, "checksum": 576})
        self.assertEqual(values["broadcast"], {"elements": 4, "checksum": 3111114})
        self.assertEqual(values["all_gather"]["elements"], 64)
        self.assertEqual(
            values["all_gather"]["checksum"],
            sum(
                source * 1_000_000 + offset
                for source in range(16)
                for offset in range(4)
            ),
        )
        self.assertEqual(
            values["all_to_all"]["checksum"],
            sum(
                source * 100_000_000 + 3 * 1_000_000 + offset
                for source in range(16)
                for offset in range(4)
            ),
        )

    def test_gpu_uuid_formats_normalize_without_accepting_mig(self):
        value = str(uuid.UUID(int=100))
        self.assertEqual(normalize_gpu_uuid(value), "GPU-" + value)
        self.assertEqual(normalize_gpu_uuid("gpu-" + value.upper()), "GPU-" + value)
        with self.assertRaises(ValueError):
            normalize_gpu_uuid("MIG-" + value)

    def test_report_cli_binds_actual_source_and_requires_all_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = results()
            for row in rows:
                row["source_sha256"] = source_identity()
                (root / f"rank-{row['rank']:02d}.json").write_text(json.dumps(row))
            expected = root / "expected.json"
            expected.write_text(json.dumps(claims()))
            command = [
                sys.executable,
                str(Path(__file__).with_name("report.py")),
                "--run-id",
                RUN_ID,
                "--expected-nodes",
                str(expected),
                "--rank-dir",
                str(root),
                "--expected-network",
                "Socket",
            ]
            passed = subprocess.run(command, capture_output=True, text=True, timeout=10)
            self.assertEqual(passed.returncode, 0, passed.stdout + passed.stderr)
            self.assertEqual(json.loads(passed.stdout)["rank_count"], 16)
            (root / "rank-15.json").unlink()
            failed = subprocess.run(command, capture_output=True, text=True, timeout=10)
            self.assertEqual(failed.returncode, 1, failed.stdout + failed.stderr)
            self.assertEqual(json.loads(failed.stdout)["status"], "failed")

    @unittest.skipUnless(
        sys.platform == "linux"
        and hasattr(os, "pidfd_open")
        and hasattr(signal, "pidfd_send_signal"),
        "Linux pidfd deadline",
    )
    def test_deadline_kills_only_its_bound_child_and_writes_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "rank.json"
            target = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(30)"]
            )
            descriptor = os.pidfd_open(target.pid)
            watchdog = None
            try:
                watchdog = subprocess.Popen(
                    [
                        sys.executable,
                        str(Path(__file__).with_name("deadline.py")),
                        str(descriptor),
                        str(time.monotonic_ns() + 1_000_000_000),
                        str(path),
                    ],
                    pass_fds=(descriptor,),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                )
                watchdog.stdin.write(b'{"status":"failed","phase":"hard_deadline"}')
                watchdog.stdin.close()
                ready, _, _ = select.select([watchdog.stdout], [], [], 2)
                self.assertTrue(ready, "deadline did not become ready")
                self.assertEqual(watchdog.stdout.readline(), b"READY\n")
                self.assertEqual(target.wait(timeout=4), -9)
                self.assertEqual(watchdog.wait(timeout=4), 124)
                self.assertEqual(json.loads(path.read_text())["phase"], "hard_deadline")
            finally:
                os.close(descriptor)
                if target.poll() is None:
                    target.kill()
                target.wait()
                if watchdog is not None:
                    if watchdog.poll() is None:
                        watchdog.kill()
                    watchdog.wait()
                    watchdog.stdout.close()


def four_results():
    """Independent eight-rank evidence; do not infer geometry in the validator."""
    rows = results()[:8]
    for row in rows:
        rank, count = row["rank"], row["elements"]
        node = rank // 4
        row.update(
            local_rank=rank % 4,
            node_rank=node,
            world_size=8,
            local_world_size=4,
            gpus_per_node=4,
            visible_devices=4,
            hostname=f"node-{node}",
            boot_id=str(uuid.UUID(int=node + 1)),
        )
        expected = {
            "all_reduce": [sum(k + s for s in range(8)) for k in range(count)],
            "all_gather": [s * 1_000_000 + k for s in range(8) for k in range(count)],
            "reduce_scatter": [
                sum(rank * count + k + s * 1_000_000 for s in range(8))
                for k in range(count)
            ],
            "broadcast": [777777 + k for k in range(count)],
            "all_to_all": [
                s * 100_000_000 + rank * 1_000_000 + k
                for s in range(8)
                for k in range(count)
            ],
        }
        for name, values in expected.items():
            row["checks"][name] = {
                "passed": True,
                "elements": len(values),
                "checksum": sum(values),
            }
    return rows


def four_claims():
    rows = four_results()
    return {
        "schema": "ferric.expected-gpu-nodes/v1",
        "nodes": [
            {
                "hostname": rows[start]["hostname"],
                "boot_id": rows[start]["boot_id"],
                "gpu_uuids": [row["gpu_uuid"] for row in rows[start : start + 4]],
            }
            for start in (0, 4)
        ],
    }


class FourPerNodeTests(unittest.TestCase):
    def verify(self, rows=None, expected=None, gpus_per_node=4):
        return validate_results(
            rows if rows is not None else four_results(),
            run_id=RUN_ID,
            source_sha256=SOURCE,
            expected_nodes=expected if expected is not None else four_claims(),
            expected_network="Socket",
            gpus_per_node=gpus_per_node,
        )

    def test_explicit_four_per_node_passes_and_default_stays_sixteen(self):
        summary = self.verify()
        self.assertEqual(summary["status"], "passed")
        self.assertEqual(summary["rank_count"], 8)
        self.assertEqual(summary["gpus_per_node"], 4)
        self.assertEqual(summary["node_count"], 2)
        self.assertEqual([len(node["gpu_uuids"]) for node in summary["nodes"]], [4, 4])
        with self.assertRaises(ValueError):
            validate_results(four_results(), run_id=RUN_ID, source_sha256=SOURCE)
        with self.assertRaises(ValueError):
            self.verify(gpus_per_node=8)

    def test_four_geometry_missing_duplicate_and_wrong_records_fail(self):
        changes = (
            lambda rows: rows.pop(),
            lambda rows: rows.__setitem__(7, copy.deepcopy(rows[0])),
            lambda rows: rows[1].update(local_rank=4),
            lambda rows: rows[1].update(node_rank=1),
            lambda rows: rows[1].update(world_size=16),
            lambda rows: rows[1].update(local_world_size=8),
            lambda rows: rows[1].update(gpus_per_node=8),
            lambda rows: rows[1].pop("gpus_per_node"),
            lambda rows: rows[1].update(visible_devices=8),
            lambda rows: rows[7].update(gpu_uuid=rows[0]["gpu_uuid"]),
            lambda rows: rows[7].update(boot_id=rows[0]["boot_id"]),
        )
        for index, change in enumerate(changes):
            rows = four_results()
            change(rows)
            with self.subTest(change=index), self.assertRaises(ValueError):
                self.verify(rows)

    def test_four_claims_require_exact_unique_gpu_coverage(self):
        changes = (
            lambda expected: expected["nodes"][0]["gpu_uuids"].pop(),
            lambda expected: expected["nodes"][0]["gpu_uuids"].append(
                f"GPU-{uuid.UUID(int=9999)}"
            ),
            lambda expected: expected["nodes"][1]["gpu_uuids"].__setitem__(
                0, expected["nodes"][1]["gpu_uuids"][1]
            ),
            lambda expected: expected["nodes"][1]["gpu_uuids"].__setitem__(
                0, f"GPU-{uuid.UUID(int=9999)}"
            ),
        )
        for index, change in enumerate(changes):
            expected = four_claims()
            change(expected)
            with self.subTest(change=index), self.assertRaises(ValueError):
                self.verify(expected=expected)

    def test_four_geometry_retains_numerics_provenance_and_teardown(self):
        for operation in OPERATIONS:
            rows = four_results()
            rows[7]["checks"][operation]["checksum"] += 1
            with self.subTest(operation=operation), self.assertRaises(ValueError):
                self.verify(rows)
        for change in (
            {"process_group_destroyed": False},
            {"deadline_watchdog_cancelled": False},
            {"source_sha256": "c" * 64},
            {"status": "failed"},
        ):
            rows = four_results()
            rows[3].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.verify(rows)
        rows = four_results()
        rows[4]["runtime"]["nccl"] = 22700
        with self.assertRaises(ValueError):
            self.verify(rows)

    def test_four_environment_and_independent_checksums(self):
        for row in four_results():
            rank = row["rank"]
            environment = {
                "RANK": str(rank),
                "LOCAL_RANK": str(rank % 4),
                "GROUP_RANK": str(rank // 4),
                "WORLD_SIZE": "8",
                "LOCAL_WORLD_SIZE": "4",
            }
            checked = validate_environment(environment, gpus_per_node=4)
            self.assertEqual(checked["rank"], rank)
            self.assertEqual(checked["gpus_per_node"], 4)
            self.assertEqual(
                expected_checks(rank, 4, gpus_per_node=4),
                {
                    name: {key: value[key] for key in ("elements", "checksum")}
                    for name, value in row["checks"].items()
                },
            )
            with self.assertRaises(ValueError):
                validate_environment(environment)
        environment["WORLD_SIZE"] = "16"
        with self.assertRaises(ValueError):
            validate_environment(environment, gpus_per_node=4)

    def test_unsupported_geometry_is_never_inferred(self):
        for value in (True, False, None, "4", 0, 1, 2, 16):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.verify(gpus_per_node=value)

    def test_report_cli_four_requires_explicit_setting_and_all_ranks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for row in four_results():
                row["source_sha256"] = source_identity()
                (root / f"rank-{row['rank']:02d}.json").write_text(json.dumps(row))
            expected = root / "expected.json"
            expected.write_text(json.dumps(four_claims()))
            command = [
                sys.executable,
                str(Path(__file__).with_name("report.py")),
                "--run-id",
                RUN_ID,
                "--expected-nodes",
                str(expected),
                "--rank-dir",
                str(root),
                "--expected-network",
                "Socket",
            ]
            default = subprocess.run(
                command, capture_output=True, text=True, timeout=10
            )
            self.assertEqual(default.returncode, 1, default.stdout + default.stderr)
            command.extend(["--gpus-per-node", "4"])
            passed = subprocess.run(command, capture_output=True, text=True, timeout=10)
            self.assertEqual(passed.returncode, 0, passed.stdout + passed.stderr)
            summary = json.loads(passed.stdout)
            self.assertEqual((summary["rank_count"], summary["gpus_per_node"]), (8, 4))
            (root / "rank-07.json").unlink()
            failed = subprocess.run(command, capture_output=True, text=True, timeout=10)
            self.assertEqual(failed.returncode, 1, failed.stdout + failed.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
