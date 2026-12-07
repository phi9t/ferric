"""A rank's hard deadline, bound to its parent by Linux pidfd."""

import json
import math
import os
import select
import signal
import sys
import time
from pathlib import Path


def main() -> int:
    descriptor = int(sys.argv[1])
    deadline = int(sys.argv[2])
    path = Path(sys.argv[3])
    failure = json.load(sys.stdin)
    poller = select.poll()
    poller.register(descriptor, select.POLLIN)
    print("READY", flush=True)
    remaining_ms = max(0, math.ceil((deadline - time.monotonic_ns()) / 1_000_000))
    if poller.poll(remaining_ms):
        return 0
    try:
        signal.pidfd_send_signal(descriptor, signal.SIGKILL)
    except ProcessLookupError:
        return 0
    poller.poll(2000)
    temporary = path.with_name(f".{path.name}.deadline-{os.getpid()}")
    with temporary.open("x") as output:
        json.dump(failure, output)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)
    return 124


if __name__ == "__main__":
    sys.exit(main())
