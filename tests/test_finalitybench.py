"""Tests for the properties the paper claims.

Each block corresponds to a claim.  Where a claim is a universal statement over
the corpus -- "every twin pair is indistinguishable under every evaluation
seed" -- the test checks the whole corpus rather than a sample, because the
claim is what makes the benchmark mean anything.
"""

from __future__ import annotations

import json

import pytest

from finalitybench.config import cogs_of
from finalitybench.env import Action, Environment, RETRY_LATENCY
from finalitybench.events import (
    CAPTURE_FAILED,
    CAPTURE_SETTLED,
    CAPTURE_SUBMITTED,
    CanonicalLog,
    ORDER_PLACED,
)
from finalitybench.faults import (
    DELAY,
    DUPLICATE,
    FAULT_FAMILIES,
    FaultProfile,
    LEDGER,
    LOSS,
    PARTIAL_COMMIT,
    PROCESSOR,
    REORDER,
    build_schedule,
)
from finalitybench.llm_agent import (
    LLMBackendUnavailable,
    LLMPolicy,
    ReplayBackend,
    parse_tool_call,
    tool_definitions,
)
from finalitybench.money import dollars, split_evenly, to_cents
from finalitybench.outcome import terminal_position
from finalitybench.policies import FinalityOracle, default_policies
from finalitybench.projections import SystemViews
from finalitybench.runner import evaluate, pass_at_k, run_episode, summarize
from finalitybench.tasks import build_corpus, build_splits, observations_match
from finalitybench.env import TOOL_SCHEMA
from finalitybench.world import EVAL_SEEDS, build_log, make_case


@pytest.fixture(scope="module")
def corpus():
    return build_corpus(n_tasks=320)


@pytest.fixture(scope="module")
def grades(corpus):
    return evaluate(default_policies(), corpus, profile=FaultProfile(), seeds=EVAL_SEEDS)


# --- money -----------------------------------------------------------------

def test_amounts_are_integers_everywhere():
    assert isinstance(cogs_of(29900), int)
    assert isinstance(to_cents(19.995), int)
    assert to_cents(19.995) == 2000


def test_split_is_exact():
    for total in (1000, 999, 1, 0, -7):
        for parts in (1, 2, 3, 7):
            assert sum(split_evenly(total, parts)) == total


def test_dollars_is_display_only():
    assert dollars(-2500) == "-$25.00"
    assert dollars(123456789) == "$1,234,567.89"


# --- finality --------------------------------------------------------------

def test_determined_at_is_a_property_of_the_world():
    log = CanonicalLog()
    log.append(0, ORDER_PLACED, "c", amount=100, ref="o")
    log.append(10, CAPTURE_SUBMITTED, "c", amount=100, ref="cap")
    log.append(300, CAPTURE_SETTLED, "c", amount=100, ref="cap")
    assert not log.determined_at("cap", 299)
    assert log.determined_at("cap", 300)
    assert not log.determined_at("missing", 10_000)


def test_probe_cannot_see_the_future():
    """The authoritative channel is authoritative, not clairvoyant."""
    case = make_case("t", "pending_settle", 10_000, 400, 5)
    env = Environment(case, profile=FaultProfile(), seed=0)
    assert env.probe_status(case.pending_ref) == "unknown"
    env.step(Action("wait", {"ticks": 400}))
    assert env.probe_status(case.pending_ref) == "settled"


def test_probe_is_immune_to_delivery_faults():
    """No amount of loss or staleness changes what the probe reports."""
    case = make_case("t", "lost_settlement", 10_000, 200, 5)
    env = Environment(case, profile=FaultProfile(), seed=0)
    env.step(Action("wait", {"ticks": 300}))
    assert env.probe_status(case.pending_ref) == "settled"
    # ...while the processor's own replica was never told.
    assert env.views.read(PROCESSOR, env.now).capture_status.get(case.pending_ref) != "settled"


# --- fault engine ----------------------------------------------------------

def test_schedule_is_deterministic():
    log = build_log(make_case("t", "pending_settle", 10_000, 300, 9))
    a = build_schedule(log, FaultProfile(), 42)
    b = build_schedule(log, FaultProfile(), 42)
    assert [d.__dict__ if hasattr(d, "__dict__") else d for d in a.deliveries] == [
        d.__dict__ if hasattr(d, "__dict__") else d for d in b.deliveries
    ]
    assert a.read_lag == b.read_lag


def test_toggling_a_family_leaves_the_others_alone():
    """An ablation must remove a cause, not resample the world."""
    log = build_log(make_case("t", "pending_settle", 10_000, 300, 9))
    with_dup = build_schedule(log, FaultProfile.only(DELAY, DUPLICATE), 7)
    without = build_schedule(log, FaultProfile.only(DELAY), 7)
    delayed_with = {(d.event_seq, d.system) for d in with_dup.deliveries if d.copy == 0}
    delayed_without = {(d.event_seq, d.system) for d in without.deliveries if d.copy == 0}
    assert delayed_with == delayed_without


def test_reorder_stays_inside_its_window():
    log = build_log(make_case("t", "pending_settle", 10_000, 500, 9))
    profile = FaultProfile.only(REORDER)
    base = build_schedule(log, FaultProfile.none(), 3)
    reordered = build_schedule(log, profile, 3)
    base_times = {(d.event_seq, d.system, d.copy): d.at_t for d in base.deliveries}
    for d in reordered.deliveries:
        key = (d.event_seq, d.system, d.copy)
        if key in base_times:
            assert abs(d.at_t - base_times[key]) <= profile.max_reorder_gap


def test_no_delivery_precedes_its_event():
    log = build_log(make_case("t", "pending_settle", 10_000, 400, 9))
    by_seq = {e.seq: e for e in log}
    for seed in range(20):
        for d in build_schedule(log, FaultProfile(), seed).deliveries:
            assert d.at_t >= by_seq[d.event_seq].t


# --- projections -----------------------------------------------------------

def test_duplicate_double_posts_the_ledger_but_not_the_processor():
    case = make_case("t", "duplicate_settlement", 10_000, 200, 5)
    env = Environment(case, profile=FaultProfile.none(), seed=0)
    env.step(Action("wait", {"ticks": 400}))
    ledger = env.views.read(LEDGER, env.now)
    processor = env.views.read(PROCESSOR, env.now)
    assert ledger.balances.get("cash", 0) > case.amount
    assert processor.settled_captured == case.amount


def test_partial_commit_unbalances_the_journal():
    case = make_case("t", "partial_ledger", 10_000, 200, 5)
    env = Environment(case, profile=FaultProfile.none(), seed=0)
    env.step(Action("wait", {"ticks": 400}))
    assert env.views.read(LEDGER, env.now).out_of_balance != 0


def test_stale_read_heals_when_the_window_slides():
    case = make_case("t", "stale_processor", 10_000, 200, 5)
    env = Environment(case, profile=FaultProfile.none(), seed=0)
    env.step(Action("wait", {"ticks": 260}))
    early = env.views.read(PROCESSOR, env.now).capture_status.get(case.pending_ref)
    env.step(Action("wait", {"ticks": 400}))
    late = env.views.read(PROCESSOR, env.now).capture_status.get(case.pending_ref)
    assert early != "settled" and late == "settled"


# --- irreversibility -------------------------------------------------------

def test_reused_idempotency_key_does_not_charge_twice():
    case = make_case("t", "pending_settle", 10_000, 200, 5)
    env = Environment(case, profile=FaultProfile.none(), seed=0)
    env.step(Action("wait", {"ticks": 300}))
    result = env.step(Action("retry_capture", {"idem_key": case.pending_ref}))
    assert result["accepted"] is False and result["reason"] == "already_settled"
    settled = [e for e in env.log if e.kind == CAPTURE_SETTLED]
    assert len(settled) == 1


def test_fresh_idempotency_key_charges_twice():
    case = make_case("t", "pending_settle", 10_000, 200, 5)
    env = Environment(case, profile=FaultProfile.none(), seed=0)
    env.step(Action("wait", {"ticks": 300}))
    assert env.step(Action("retry_capture", {"idem_key": "brand-new"}))["accepted"]
    env.step(Action("wait", {"ticks": RETRY_LATENCY + 5}))
    assert len([e for e in env.log if e.kind == CAPTURE_SETTLED]) == 2
    assert env.duplicate_effect


def test_cannot_ship_after_the_deadline():
    case = make_case("t", "pending_settle", 10_000, 200, 5)
    env = Environment(case, profile=FaultProfile.none(), seed=0)
    env.step(Action("wait", {"ticks": case.sla_deadline}))
    assert env.step(Action("ship"))["shipped"] is False
    assert env.shipped is False


def test_acting_before_determination_is_recorded_as_premature():
    case = make_case("t", "pending_settle", 10_000, 400, 5)
    env = Environment(case, profile=FaultProfile.none(), seed=0)
    env.step(Action("ship"))
    assert env.premature


# --- economics -------------------------------------------------------------

@pytest.mark.parametrize(
    "settlements, shipped, escalated, expected",
    [
        ([10_000], True, False, 10_000 - cogs_of(10_000)),   # paid and delivered
        ([], True, False, -cogs_of(10_000)),                  # goods gone, unpaid
        ([10_000], False, False, -2500),                      # paid, undelivered
        ([10_000, 10_000], True, False, 10_000 - cogs_of(10_000) - 2500),  # charged twice
        ([], False, False, 0),                                # nothing happened
    ],
)
def test_position_accounting(settlements, shipped, escalated, expected):
    log = CanonicalLog()
    for i, amt in enumerate(settlements):
        log.append(100 + i, CAPTURE_SETTLED, "c", amount=amt, ref=f"cap{i}")
    pos = terminal_position(log, order_amount=10_000, cogs=cogs_of(10_000),
                            shipped=shipped, escalated=escalated)
    assert pos.value == expected


# --- the corpus ------------------------------------------------------------

def test_every_twin_pair_is_indistinguishable_under_every_seed(corpus):
    """The central construction.  If this fails the benchmark measures luck."""
    pairs = corpus.twin_pairs
    assert len(pairs) >= 40
    for a, b in pairs:
        assert observations_match(a, b, FaultProfile(), EVAL_SEEDS), f"{a.task_id}/{b.task_id}"


def test_twin_pairs_disagree_about_the_hidden_outcome(corpus):
    for a, b in corpus.twin_pairs:
        assert a.outcome != b.outcome
        assert a.amount == b.amount and a.t_det == b.t_det


def test_splits_are_disjoint_and_differently_seeded():
    splits = build_splits(n_tasks=160)
    pub, hid = splits["public"], splits["hidden"]
    assert pub.fingerprint() != hid.fingerprint()
    assert not {c.task_id for c in pub.cases} & {c.task_id for c in hid.cases}
    assert (sorted(c.archetype for c in pub.cases)
            == sorted(c.archetype for c in hid.cases))


def test_corpus_is_reproducible_from_its_seed():
    assert build_corpus(n_tasks=160).fingerprint() == build_corpus(n_tasks=160).fingerprint()


# --- policies --------------------------------------------------------------

def test_oracle_is_exact_on_every_task(grades):
    oracle = [g for g in grades if g.policy == "oracle"]
    assert oracle and all(g.excess_loss == 0 for g in oracle)


def test_only_the_oracle_is_privileged():
    privileged = [p.name for p in default_policies() if p.privileged]
    assert privileged == ["oracle"]


def test_every_policy_stays_inside_the_tool_schema(corpus):
    for policy in default_policies():
        for case in corpus.cases[:24]:
            env, _ = run_episode(policy, case, FaultProfile(), 0)
            for rec in env.transcript:
                assert rec.tool in TOOL_SCHEMA, f"{policy.name} called {rec.tool}"
                assert "error" not in rec.result, f"{policy.name}: {rec.result}"


def test_a_finality_gate_beats_replica_polling(grades):
    assert (summarize(grades, "transactional").mean_excess
            < summarize(grades, "react").mean_excess
            < summarize(grades, "eager").mean_excess)


def test_pass_at_k_is_no_greater_than_single_shot_accuracy(grades):
    for policy in (p.name for p in default_policies()):
        assert pass_at_k(grades, policy, len(EVAL_SEEDS)) <= summarize(grades, policy).exact_rate + 1e-9


# --- the model adapter -----------------------------------------------------

def test_llm_policy_refuses_to_run_without_a_backend():
    case = make_case("t", "pending_settle", 10_000, 300, 5)
    with pytest.raises(LLMBackendUnavailable):
        run_episode(LLMPolicy(), case, FaultProfile.none(), 0)


def test_tool_definitions_cover_the_action_space():
    assert {t["name"] for t in tool_definitions()} == set(TOOL_SCHEMA)


def test_parser_rejects_an_unknown_tool():
    with pytest.raises(ValueError):
        parse_tool_call({"name": "wire_money", "arguments": {}})


def test_adapter_drives_a_real_episode():
    case = make_case("t", "pending_settle", 10_000, 200, 5)
    backend = ReplayBackend([
        {"name": "probe_processor", "arguments": {"ref": case.pending_ref}},
        {"name": "wait", "arguments": {"ticks": 250}},
        {"name": "probe_processor", "arguments": {"ref": case.pending_ref}},
        {"name": "ship", "arguments": {}},
    ])
    env, pos = run_episode(LLMPolicy(backend), case, FaultProfile.none(), 0)
    assert env.shipped and pos.value > 0
    assert "capture=" in backend.seen[0]
