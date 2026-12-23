import pytest
from cap_harness.execution_audit import ExecutionAudit


def test_zero_probability_never_observes_and_seed_reproduces_schedule():
    for probability in (0, .25, 1):
        traces = []
        for _ in range(2):
            reads = []
            audit = ExecutionAudit(probability, 4)
            for i in range(9):
                audit.after_action(i, lambda: reads.append(i) or i,
                                   lambda expected, actual: ("matched", actual))
            assert reads == [r["expected"] for r in audit.samples]
            traces.append(reads)
        assert traces[0] == traces[1]
        if probability in (0, 1):
            assert len(reads) == 9*probability


def test_mismatch_records_evidence_then_interrupts():
    audit = ExecutionAudit(1, 0)
    with pytest.raises(RuntimeError, match="action 1"):
        audit.after_action("at goal", lambda: "at start", lambda _, actual: ("deviation", actual))
    assert audit.samples[0]["measured"] == "at start"
