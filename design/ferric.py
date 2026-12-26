"""Native recurrent CUDA update and the boundary between rank-local spans and simulation."""

from dataclasses import dataclass, replace
from typing import Literal

from vignette.language import (
    Entity,
    artifact,
    cover,
    emit,
    invariant,
    require,
    response,
    terminal,
    transition,
)


@dataclass(frozen=True)
class Layout:
    # Row-major offsets in flat FP32 parameter storage.
    q: int
    k: int
    v: int
    o: int
    router: int
    expert0: int
    expert1: int
    classifier: int
    end: int


BANK = Layout(0, 16, 32, 48, 64, 72, 88, 104, 124)
LAYOUTS = (BANK, replace(BANK, expert1=72), replace(BANK, end=248))


@artifact("step", sources=("count", "dtype", "operation"))
@dataclass(frozen=True)
class Launch:
    step: int
    count: int
    dtype: str
    operation: str


class Ferric(Entity):
    """Native kernel, packed gradients, stock NCCL SUM and synchronous CUDA completion."""

    layout: Layout = Layout(0, 16, 32, 48, 64, 72, 88, 104, 124)
    version: int = 0
    sequence: int = 0
    phase: Literal["open", "produce", "enqueued", "fenced", "consume", "release", "closed"] = "open"
    visits: int = 0
    packed: int = 0
    held: bool = False

    @transition(layout=LAYOUTS, world=(1, 2))
    def open(self, layout: Layout, world: int, unique_rendezvous: bool):
        """Bind the rank to one device. A new run owns a fresh communicator and rendezvous."""
        require(self.phase == "open" and unique_rendezvous and world == 2)
        require(layout == self.layout)
        self.phase = "produce"

    @transition(version=(0, 1, 2), visits=(1, 2))
    def forward_backward(self, version: int, visits: int, cleared: bool, valid_tape: bool):
        """Use the same parameter offsets twice. Reverse the two retained visit tapes into one sum."""
        require(self.phase == "produce" and version == self.version)
        require(cleared and visits == 2 and valid_tape)
        self.visits = visits
        self.packed = self.layout.end + 2
        self.phase = "enqueued"

    @transition
    def producer_fence(self, cuda_success: bool, output_distinct: bool):
        """A kernel launch alone cannot establish the 504-byte input's readiness."""
        require(self.phase == "enqueued" and cuda_success and output_distinct)
        self.phase = "fenced"

    @transition(sequence=(0, 1, 2))
    def allreduce(self, sequence: int, cuda_complete: bool):
        """The collector brackets the call with CUDA events. The return must include completion."""
        require(self.phase == "fenced" and self.sequence == sequence and cuda_complete)
        emit(Launch(step=sequence, count=self.packed, dtype="f32", operation="allreduce"))
        self.sequence += 1
        self.phase = "consume"

    @transition(count=(0, 2, 7, 8))
    def commit(self, count: int, finite: bool):
        """Consume [loss, count, gradients] once, divide by seven and subtract grad/16."""
        require(self.phase == "consume" and count == 7 and finite)
        self.version += 1
        self.visits = 0
        self.packed = 0
        self.phase = "release" if self.version == 3 else "produce"

    @transition
    def close(self):
        require(self.phase == "release")
        self.phase = "closed"

    @transition
    def quarantine(self):
        """A failed device call quarantines the run. No subsequent launch reuses these buffers."""
        self.held = True

    @invariant
    def sequence_ownership(self):
        assert 0 <= self.version <= self.sequence <= 3
        assert self.sequence - self.version == (1 if self.phase == "consume" else 0)
        if self.phase in ("enqueued", "fenced", "consume"):
            assert self.visits == 2 and self.packed == 126
        if self.phase == "closed":
            assert self.sequence == self.version == 3 and self.packed == 0

    @invariant
    def immutable_until_sum(self, before):
        if self.version != before.version:
            assert before.phase == "consume" and self.version == before.version + 1

    @invariant
    def wire(self, emitted: Launch):
        assert emitted.step == self.version and emitted.count * 4 == 504
        assert emitted.dtype == "f32" and emitted.operation == "allreduce"

    @cover
    def success(self):
        return self.phase == "closed"

    @cover
    def failed_before_commit(self):
        return self.held and self.phase == "consume"

    @response
    def release_or_hold(self):
        return self.phase == "enqueued", self.phase == "consume" or self.held

    @terminal
    def settled(self):
        return self.held or self.phase == "closed"


@dataclass(frozen=True)
class Sample:
    rank: int
    step: int
    seq: int
    count: int
    generation: int
    event_us: int
    previous_boundary_us: int
    host_gap_us: int


FIRST = Sample(0, 1, 1, 126, 2, 10, 90, 92)
SECOND = Sample(1, 1, 1, 126, 2, 15, 80, 75)
SAMPLES = (
    FIRST,
    SECOND,
    replace(SECOND, previous_boundary_us=-1),
    replace(SECOND, step=0),
    replace(SECOND, seq=0),
    replace(SECOND, count=124),
    replace(SECOND, generation=1),
    replace(SECOND, event_us=-1),
)


@artifact("world", "group_size", sources=("input_world", "interval_ps"))
@dataclass(frozen=True)
class Scenario:
    world: int
    group_size: int
    groups: int
    input_world: int
    interval_ps: int
    fabric: str
    compute_only: bool


class Replay(Entity):
    """A fixed post-warmup sample. Estimate exposed service after the latest producer is ready."""

    rank0: bool = False
    rank1: bool = False
    release_us: int = 0
    end_us: int = 0
    decided: bool = False
    accepted: bool = False
    extra_levels: int = 0

    @transition(sample=SAMPLES)
    def accept(self, sample: Sample):
        """Use rank-local differences. CUDA and host gaps overlap, so take their maximum."""
        require(sample.generation == 2 and sample.step == sample.seq == 1)
        require(sample.count == 126 and sample.event_us > 0 and sample.previous_boundary_us > 0)
        require(sample.host_gap_us >= 0)
        if sample.rank == 0:
            require(not self.rank0)
            self.rank0 = True
        else:
            require(sample.rank == 1 and not self.rank1)
            self.rank1 = True
        self.release_us = max(self.release_us, max(sample.host_gap_us, sample.previous_boundary_us))
        self.end_us = max(
            self.end_us, max(sample.host_gap_us, sample.previous_boundary_us) + sample.event_us
        )

    @transition(group=(2, 430, 220160))
    def project(self, group: int, measured_network: bool):
        """Binary tree, 5 microseconds and 50 decimal GB/s. Each extra level adds 5010080 ps."""
        require(self.rank0 and self.rank1 and not measured_network and group != 2)
        self.decided = True
        self.accepted = True
        # Two directions. The observed pair accounts for one level in each direction.
        self.extra_levels = 16 if group == 430 else 34
        emit(
            Scenario(
                world=220160,
                group_size=group,
                groups=512 if group == 430 else 1,
                input_world=2,
                interval_ps=self.end_us * 1000000 + self.extra_levels * 5010080,
                fabric="unknown",
                compute_only=False,
            )
        )

    @transition
    def withhold(self):
        self.decided = True

    @invariant
    def retain_uncertainty(self, emitted: Scenario):
        assert self.rank0 and self.rank1 and emitted.input_world == 2
        assert emitted.world == 220160 and emitted.fabric == "unknown"
        assert emitted.groups * emitted.group_size == emitted.world and not emitted.compute_only
        assert self.release_us == 92 and self.end_us - self.release_us == 10
        if emitted.group_size == 430:
            assert emitted.interval_ps == 182161280
        else:
            assert emitted.interval_ps == 272342720

    @cover
    def incomplete(self):
        return self.decided and self.rank0 and not self.rank1

    @cover
    def subgroup(self):
        return self.accepted and self.extra_levels == 16

    @cover
    def global_group(self):
        return self.accepted and self.extra_levels == 34

    @response
    def settle(self):
        return self.rank0 or self.rank1, self.decided

    @terminal
    def done(self):
        return self.decided
