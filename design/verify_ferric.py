"""Guard parameter layout and reject mismatched communication records."""

from design.ferric import FIRST, LAYOUTS, SAMPLES, Ferric, Replay
from vignette.execution import verify, walk
from vignette.language import compile_entity, event


def main():
    trainer, replay = compile_entity(Ferric), compile_entity(Replay)
    for ir in trainer, replay:
        proof = verify(ir, termination=True)
        print(proof["name"], proof["states"], "states", proof["edges"], "edges", proof["digest"])
    blocked = set(walk(trainer)["blocked"])
    for layout in LAYOUTS[1:]:
        if event(Ferric.open, layout=layout, world=2, unique_rendezvous=True) not in blocked:
            raise AssertionError("accepted parameter aliasing or untied weights")
    first = event(Replay.accept, sample=FIRST)
    blocked = set(walk(replay, [first])["blocked"])
    if first not in blocked or not all(
        event(Replay.accept, sample=s) in blocked for s in SAMPLES[2:]
    ):
        raise AssertionError("duplicate, stale or malformed sample accepted")
    if event(Replay.project, group=220160, measured_network=False) not in blocked:
        raise AssertionError("one rank was enough to project a paired observation")


if __name__ == "__main__":
    main()
