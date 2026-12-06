from collections import deque
from dataclasses import asdict, dataclass, field
import json
from typing import Callable, Iterable


@dataclass(frozen=True)
class Candidate:
    tick: int
    entity: str
    episode: int
    cue: str
    signature: str
    priority: float
    changed: bool
    jpeg: bytes

    @property
    def scope(self):
        return self.entity, self.episode


@dataclass(frozen=True)
class Reading:
    fact: str | None = None
    needs: str | None = None
    resolves: str | None = None
    capture_window: tuple[int, int] | None = None


@dataclass(frozen=True)
class Record:
    kind: str
    entity: str
    episode: int
    value: str
    expires: int
    version: int
    active: bool = True
    capture_window: tuple[int, int] | None = None

    @property
    def key(self):
        return self.kind, self.entity, self.episode, self.value

    def includes_capture(self, tick):
        return self.capture_window is None or self.capture_window[0] <= tick <= self.capture_window[1]

    def wire_value(self):
        fields = asdict(self)
        if self.capture_window is None:
            fields.pop("capture_window")
        return fields


@dataclass(frozen=True)
class WindowBudget:
    ticks: int
    bytes: int
    messages: int

    def __post_init__(self):
        if self.ticks < 1 or min(self.bytes, self.messages) < 0:
            raise ValueError("Invalid window duration or budget")


@dataclass(frozen=True)
class Config:
    cache: int = 5
    uplink_period: int = 2
    downlink_period: int = 2
    uplink_delay: int = 1
    downlink_delay: int = 1
    ttl: int = 20
    total_bytes: int = 100_000
    total_messages: int = 100
    batch_records: int = 12
    window_budget: WindowBudget | None = None
    need_before_deadline: bool = False
    need_bonus: float | None = None
    space_retries: bool = False

    def __post_init__(self):
        if min(self.cache, self.uplink_period, self.downlink_period, self.ttl, self.batch_records) < 1:
            raise ValueError("Cache, periods, TTL, and batch capacity must be positive")
        if min(self.uplink_delay, self.downlink_delay, self.total_bytes, self.total_messages) < 0:
            raise ValueError("Delays and budgets must be nonnegative")
        if self.need_bonus is not None and self.need_bonus < 0:
            raise ValueError("Need priority boost must be nonnegative")


@dataclass
class Result:
    uplink_bytes: int = 0
    downlink_bytes: int = 0
    uptimes: list[int] = field(default_factory=list)
    downtimes: list[int] = field(default_factory=list)
    accepted_facts: dict[tuple[str, int, str], int] = field(default_factory=dict)
    evidence: list[Candidate] = field(default_factory=list)
    needs_sent: int = 0
    needs_received: int = 0
    needs_matched: int = 0
    needs_fulfilled: int = 0
    uplinks_in_flight: int = 0
    trace: list[dict] = field(default_factory=list)
    wire: list[tuple[int, int]] = field(default_factory=list)

    @property
    def total_bytes(self):
        return self.uplink_bytes + self.downlink_bytes

    @property
    def total_messages(self):
        return len(self.uptimes) + len(self.downtimes)


def json_bytes(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def uplink_size(candidate: Candidate):
    header = [candidate.tick, candidate.entity, candidate.episode, candidate.cue,
              candidate.signature, len(candidate.jpeg)]
    # A four-byte header length lets the receiver separate the JSON and image.
    return 4 + len(json_bytes(header)) + len(candidate.jpeg)


def replay(
    stream: Iterable[list[Candidate]],
    interpret: Callable[[Candidate], Reading],
    config: Config,
    policy: str,
    *,
    close_tick: int | None = None,
    query_needs: dict[int, list[tuple[str, int, str]]] | None = None,
    edge_priority: Callable[[Candidate], float] | None = None,
    sent: Callable[[Candidate], None] | None = None,
):
    """Replay causal observations; only the cloud call receives uploaded image bytes."""
    if policy not in {"A", "B", "C", "local-need", "query-pull"}:
        raise ValueError(f"Unknown policy: {policy}")
    if query_needs and policy != "query-pull":
        raise ValueError("Scheduled queries are only available to query-pull")
    result = Result()
    buffer = []
    uploads = deque()
    updates = deque()
    cloud_records = {}
    edge_records = {}
    sent_versions = {}
    matched_uploads = set()
    retry_after = {}
    fulfilled = set()
    local_followup = set()
    window_start_bytes = 0
    window_start_messages = 0

    def fits(byte_count):
        if (result.total_messages >= config.total_messages
                or result.total_bytes + byte_count > config.total_bytes):
            return False
        window = config.window_budget
        return (window is None or
                (result.total_messages - window_start_messages < window.messages
                 and result.total_bytes - window_start_bytes + byte_count <= window.bytes))

    def send_record(record):
        previous = cloud_records.get(record.key)
        if previous is None or previous.active != record.active or previous.expires < record.version:
            cloud_records[record.key] = record

    def receive_upload(candidate, tick, matched):
        result.evidence.append(candidate)
        reading = interpret(candidate)
        entity, episode = candidate.scope
        if reading.fact is not None:
            key = (entity, episode, reading.fact)
            if key not in result.accepted_facts:
                result.accepted_facts[key] = candidate.tick
                result.trace.append({"time": tick, "action": "fact", "key": key})
        if policy in {"B", "C", "local-need"} and reading.fact is not None:
            send_record(Record("coverage", entity, episode, candidate.signature,
                               tick + config.ttl, tick))
        if policy == "C" and reading.needs is not None:
            window = reading.capture_window
            expires = tick + config.ttl if window is None else min(tick + config.ttl, window[1] + config.cache)
            need = Record("need", entity, episode, reading.needs, expires, tick, capture_window=window)
            previous_need = cloud_records.get(need.key)
            new_window = window is not None and previous_need is not None and previous_need.expires < tick
            if expires >= tick and (previous_need is None or previous_need.active or new_window):
                send_record(need)
        need_key = ("need", entity, episode, reading.resolves)
        need = cloud_records.get(need_key)
        if (reading.fact is not None and need is not None and need.active
                and need.includes_capture(candidate.tick)):
            if matched is not None and matched.capture_window != need.capture_window:
                return
            send_record(Record("need", entity, episode, need.value, need.expires, tick, False))
            request = (*need_key, need.capture_window)
            if (matched and candidate.cue == reading.resolves and request not in fulfilled
                    and tick <= need.expires + config.uplink_delay):
                fulfilled.add(request)
                result.needs_fulfilled += 1

    def receive_feedback(tick):
        while updates and updates[0][0] <= tick:
            _, records = updates.popleft()
            for record in records:
                previous = edge_records.get(record.key)
                if previous is None or record.version >= previous.version:
                    edge_records[record.key] = record
                    if record.kind == "need" and record.active and tick <= record.expires:
                        result.needs_received += 1
                    result.trace.append({"time": tick, "action": "feedback-delivered", "key": record.key})

    def feedback_batch(tick):
        available = (
            record for record in cloud_records.values()
            if record.expires >= tick + config.downlink_delay
            and sent_versions.get(record.key, -1) < record.version
        )
        # Deliver revisions first, then actionable needs, then coverage.
        available = sorted(available, key=lambda r: (r.active, r.kind != "need", r.version, r.key))
        batch = []
        for record in available:
            if len(batch) == config.batch_records:
                break
            if fits(len(json_bytes([r.wire_value() for r in batch] + [record.wire_value()]))):
                batch.append(record)
        if batch:
            cost = len(json_bytes([r.wire_value() for r in batch]))
            result.downlink_bytes += cost
            result.downtimes.append(tick)
            result.wire.append((tick, cost))
            result.needs_sent += sum(r.kind == "need" and r.active for r in batch)
            for record in batch:
                sent_versions[record.key] = record.version
                result.trace.append({"time": tick, "action": "feedback-sent", "key": record.key})
            updates.append((tick + config.downlink_delay, batch))

    def relevant_record(kind, candidate, value, tick):
        record = edge_records.get((kind, *candidate.scope, value))
        if (record is not None and record.active and record.expires >= tick
                and record.includes_capture(candidate.tick)):
            return record
        return None

    def available_uploads(tick):
        choices = []
        for candidate in buffer:
            matched = relevant_record("need", candidate, candidate.cue, tick)
            need_key = ("need", *candidate.scope, candidate.cue)
            if config.space_retries and tick < retry_after.get(need_key, 0):
                matched = None
            if policy == "query-pull" and not matched:
                continue
            local_match = (policy == "local-need" and candidate.cue == "check"
                           and candidate.scope in local_followup)
            if (not (matched or local_match or candidate.changed)
                    and relevant_record("coverage", candidate, candidate.signature, tick)):
                continue
            expires = candidate.tick + config.cache
            last_chance = expires < tick + config.uplink_period
            no_need = not (matched or local_match)
            priority = edge_priority(candidate) if edge_priority else candidate.priority
            if config.need_bonus is not None:
                order = (not last_chance,)
                priority += config.need_bonus * (not no_need)
            else:
                order = ((no_need, not last_chance) if config.need_before_deadline
                         else (not last_chance, no_need))
            order += (-priority, expires, candidate.entity)
            choices.append((order, candidate, matched))
        return sorted(choices, key=lambda choice: choice[0])

    last_tick = -1
    for tick, samples in enumerate(stream):
        if close_tick is not None and tick > close_tick:
            break
        last_tick = tick
        if config.window_budget and tick % config.window_budget.ticks == 0:
            window_start_bytes = result.total_bytes
            window_start_messages = result.total_messages
        while uploads and uploads[0][0] <= tick:
            _, candidate, matched = uploads.popleft()
            receive_upload(candidate, tick, matched)
        for entity, episode, cue in (query_needs or {}).get(tick, ()):
            send_record(Record("need", entity, episode, cue, tick + config.ttl, tick))
        if policy != "A" and tick % config.downlink_period == 0:
            feedback_batch(tick)
        receive_feedback(tick)
        buffer = [candidate for candidate in buffer if candidate.tick + config.cache >= tick]
        for sample in samples:
            if sample.tick != tick:
                raise ValueError("The stream must provide only candidates captured at the current tick")
            buffer.append(sample)
        if tick % config.uplink_period:
            continue
        for _, candidate, matched in available_uploads(tick):
            cost = uplink_size(candidate)
            if not fits(cost):
                continue
            result.uplink_bytes += cost
            result.uptimes.append(tick)
            result.wire.append((tick, cost))
            result.trace.append({"time": tick, "action": "upload", "captured": candidate.tick,
                                 "key": candidate.scope, "cue": candidate.cue, "matched": matched is not None})
            buffer.remove(candidate)
            if sent:
                sent(candidate)
            if matched:
                key = matched.key
                if config.space_retries:
                    round_trip = config.uplink_delay + config.downlink_period + config.downlink_delay
                    retry_after[key] = tick + max(config.uplink_period, round_trip)
                request = (*key, matched.capture_window)
                if request not in matched_uploads:
                    matched_uploads.add(request)
                    result.needs_matched += 1
            if policy == "local-need" and candidate.cue == "open":
                local_followup.add(candidate.scope)
            if config.uplink_delay == 0:
                receive_upload(candidate, tick, matched)
            else:
                uploads.append((tick + config.uplink_delay, candidate, matched))
            break

    # Retrieval at the query can use only evidence that has arrived by then.
    close_tick = last_tick if close_tick is None else close_tick
    while uploads and uploads[0][0] <= close_tick:
        delivered, candidate, matched = uploads.popleft()
        receive_upload(candidate, delivered, matched)
    receive_feedback(close_tick)
    result.uplinks_in_flight = len(uploads)
    return result
