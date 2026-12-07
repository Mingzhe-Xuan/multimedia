from collections import deque
from dataclasses import dataclass, field
from math import ceil
from struct import Struct

import numpy as np


# One record kind, capture tick, and payload length in an uplink message.
IMAGE_HEADER = Struct("!BII")
# Capture tick, requested fidelity, semantic category, and a quantized priority.
NEED_PACKET = Struct("!IBBB")
PREVIEW_MAX_BYTES = 720


@dataclass(frozen=True)
class Setting:
    stride: float
    cache: int
    rate: int
    delay: int
    uplink_period: float | None = None
    feedback_period: float | None = None
    uplink_latency: float | None = None
    cloud_latency: float = 0

    def __post_init__(self):
        if min(self.stride, self.cache, self.rate) <= 0 or min(self.delay, self.cloud_latency) < 0:
            raise ValueError("Positive sampling, cache, and bandwidth and a nonnegative delay are required")
        periods = (self.uplink_period, self.feedback_period, self.uplink_latency)
        if any(value is not None and value <= 0 for value in periods):
            raise ValueError("Packet periods and uplink latency must be positive")
        if self.uplink_period is not None and ceil(self.uplink_period / self.stride) >= 128:
            raise ValueError("The one-byte packet header supports at most 127 captures per opportunity")

    @property
    def window(self):
        return ceil(20 / self.stride)

    @property
    def cache_ticks(self):
        return ceil(self.cache / self.stride)

    @property
    def downlink_ticks(self):
        return ceil(self.delay / self.stride)

    @property
    def budget(self):
        return int(self.window * self.stride * self.rate)

    @property
    def packet_ticks(self):
        return 1 if self.uplink_period is None else ceil(self.uplink_period / self.stride)

    @property
    def feedback_ticks(self):
        return 2 if self.feedback_period is None else ceil(self.feedback_period / self.stride)

    @property
    def uplink_ticks(self):
        return 1 if self.uplink_latency is None else ceil(self.uplink_latency / self.stride)

    @property
    def cloud_ticks(self):
        return ceil(self.cloud_latency / self.stride)

    def next_uplink(self, tick):
        return tick // self.packet_ticks * self.packet_ticks + self.packet_ticks - 1


@dataclass(frozen=True)
class Policy:
    name: str
    fixed: int | None = None
    local: bool = False
    cloud: bool = False
    oracle: bool = False
    learned: bool = True
    fill: bool = False
    max_fidelity: int = 2
    cloud_history: bool = True
    marginal_need: bool = False
    request_scope: float = 0
    coverage_feedback: bool = False
    local_dedup: bool = False


POLICIES = (
    Policy("preview", fixed=0),
    Policy("uniform-medium", fixed=1),
    Policy("edge-medium", fixed=1, local=True),
    Policy("uniform-full", fixed=2),
    Policy("edge-full", fixed=2, local=True),
    Policy("native-full", fixed=2, local=True, oracle=True),
    Policy("edge-progressive", local=True),
    Policy("edge-progressive-fill", local=True, fill=True),
    Policy("native-progressive", local=True, oracle=True),
    Policy("cloud-progressive", cloud=True),
    Policy("cloud-novelty", cloud=True, learned=False),
    Policy("joint-novelty", local=True, cloud=True, learned=False),
    Policy("joint-progressive", local=True, cloud=True),
)


@dataclass(frozen=True)
class Arrival:
    capture: int
    arrives: int
    fidelity: int
    requested: bool


@dataclass
class History:
    sizes: np.ndarray
    edge_similarity: np.ndarray
    preview_similarity: np.ndarray
    confirmed_similarity: np.ndarray
    native_similarity: np.ndarray
    change: np.ndarray
    edge_gap: np.ndarray
    cloud_gap: np.ndarray
    native_gap: np.ndarray
    categories: np.ndarray
    medium_confidence: np.ndarray | None = None


@dataclass
class Exchange:
    arrivals: list[Arrival]
    uplink: int = 0
    downlink: int = 0
    up_messages: int = 0
    down_messages: int = 0
    sent_needs: int = 0
    matched_needs: int = 0
    wire: list[tuple[int, int]] = field(default_factory=list)
    requested: list[tuple[int, int, int]] = field(default_factory=list)
    scoped_matches: list[tuple[int, int]] = field(default_factory=list)
    sent_coverage: int = 0
    skipped_upgrades: int = 0


def novelty(similarity, capture, recent):
    if not recent:
        return 1.0
    return float(np.clip((1 - similarity[capture, list(recent)].max()) * 2, 0, 1))


def replay(known, setting, policy, *, request_scores=None):
    output = Exchange([])
    released = np.full(known.sizes.shape[1], -1, dtype=int)
    received = released.copy()
    cloud_seen = deque(maxlen=64)
    cloud_confirmed = deque(maxlen=64)
    edge_confirmed = deque(maxlen=48)
    outbound = deque()
    feedback = deque()
    planned = deque()
    planning = set()
    coverage_planning = set()
    sent_coverage = set()
    edge_coverage = deque(maxlen=48)
    coverage_skips = set()
    issued = set()
    requests = {}
    similarity = known.native_similarity if policy.oracle else known.edge_similarity
    scope = ceil(policy.request_scope / setting.stride)
    coverage_ticks = ceil(8 / setting.stride)
    if (scope or policy.coverage_feedback or policy.local_dedup) and setting.packet_ticks == 1:
        raise ValueError("Scoped requests and coverage-aware selection require batched uploads")
    if policy.coverage_feedback and known.medium_confidence is None:
        raise ValueError("Cloud coverage requires the received medium view's confidence features")

    def accept_requests(tick):
        while feedback and feedback[0][0] <= tick:
            _, packet = feedback.popleft()
            capture, fidelity, category, priority = NEED_PACKET.unpack(packet)
            if fidelity == 0:
                edge_coverage.append(capture)
                continue
            if released[capture] < fidelity and tick <= capture + setting.cache_ticks + scope:
                requests[capture] = (fidelity, priority / 255, category)

    def matching_need(i):
        direct = requests.get(i)
        if direct is not None:
            return i, direct[0], direct[1]
        alternatives = [(anchor, level, priority * float(known.edge_similarity[i, anchor]))
                        for anchor, (level, priority, _) in requests.items()
                        if 0 < i - anchor <= scope and known.edge_similarity[i, anchor] >= 0.88]
        return max(alternatives, key=lambda item: item[2], default=None)

    def edge_priority(capture):
        gap = known.native_gap[capture] if policy.oracle else known.edge_gap[capture]
        return (0.52 * novelty(similarity, capture, edge_confirmed)
                + 0.30 * gap + 0.18 * known.change[capture])

    def redundant(capture):
        if not (policy.coverage_feedback or policy.local_dedup) or known.change[capture] > 0.35:
            return False
        references = edge_confirmed if policy.local_dedup else edge_coverage
        return any(0 < capture - i <= coverage_ticks and known.edge_similarity[capture, i] >= 0.93
                   for i in references)

    def cloud_priority(capture):
        if request_scores is not None:
            return float(request_scores[capture])
        gap = known.cloud_gap[capture] if policy.learned else 0.5
        if not policy.cloud_history:
            scene = 0.5
        elif cloud_confirmed:
            last = np.asarray(cloud_confirmed)
            similar = known.confirmed_similarity[received[last] - 1, capture, last].max()
            scene = float(np.clip((1 - similar) * 2, 0, 1))
        else:
            scene = 1.0
        difference = novelty(known.preview_similarity, capture, [i for i in cloud_seen if i != capture])
        return 0.57 * gap + 0.30 * scene + 0.13 * difference

    def marginal_priorities(eligible, tick):
        targets = np.asarray(eligible)
        radius = ceil(4 / setting.stride)
        support = known.preview_similarity[np.ix_(targets, targets)]
        near = np.abs(targets[:, None] - targets[None, :]) <= radius
        support = np.clip((support - 0.72) / 0.28, 0, 1) * near
        covered = np.zeros(len(targets))
        if policy.cloud_history:
            confirmed = np.asarray(sorted(set(cloud_confirmed)), dtype=int)
            if len(confirmed):
                similarity = known.confirmed_similarity[received[confirmed] - 1,
                                                        targets[:, None], confirmed]
                near_confirmed = np.abs(targets[:, None] - confirmed) <= radius
                covered = (np.clip((similarity - 0.72) / 0.28, 0, 1) * near_confirmed).max(axis=1)
            pending = np.asarray(sorted(i for i in issued | planning if received[i] == 0
                                        and tick <= i + setting.cache_ticks + scope), dtype=int)
            if len(pending):
                similarity = known.preview_similarity[np.ix_(targets, pending)]
                near_pending = np.abs(targets[:, None] - pending) <= radius
                expected = (0.45 * np.clip((similarity - 0.72) / 0.28, 0, 1) * near_pending).max(axis=1)
                covered = np.maximum(covered, expected)

        gap = known.cloud_gap[targets]
        weights = 0.5 + 0.5 * gap
        gain = np.maximum(support - covered, 0) @ weights / np.maximum(support @ weights, 1e-9)
        scores = 0.45 * gap + 0.55 * np.clip(gain, 0, 1)
        return zip(eligible, scores, strict=True)

    def cost(capture, fidelity):
        return IMAGE_HEADER.size + int(known.sizes[fidelity, capture])

    def fixed_upload(tick, oldest, spare):
        level = policy.fixed
        candidates = [i for i in range(oldest, tick + 1) if released[i] < level and cost(i, level) + 1 <= spare]
        if not candidates:
            return []
        if policy.local:
            capture = max(candidates, key=lambda i: (edge_priority(i), -i))
        elif level == 0:
            capture = tick if tick in candidates else candidates[-1]
        else:
            expected_bytes = 7500 if level == 2 else 1700
            period = max(1, ceil(expected_bytes / (setting.rate * setting.stride)))
            if tick % period:
                return []
            capture = candidates[-1]
        return [(capture, level, None)]

    def layered_upload(tick, oldest, spare):
        base = cost(tick, 0) + 1
        if base > spare:
            return []
        remaining = setting.window - 1 - tick % setting.window
        reserved = remaining * (PREVIEW_MAX_BYTES + IMAGE_HEADER.size + 1)
        extra = spare - reserved - base
        choices = []
        for capture in range(oldest, tick + 1):
            requested = capture in requests
            if not requested and (released[capture] >= 1 or not policy.local):
                continue
            local = edge_priority(capture) if policy.local else 0.0
            if requested:
                preferred, cloud, _ = requests[capture]
                score = 0.45 * local + 0.55 * cloud + 0.10 if policy.local else cloud
            else:
                preferred, score = (2 if local >= 0.67 else 1), local
            available = extra + (cost(tick, 0) if capture == tick else 0)
            if score < (0.28 if requested else 0.34) and not policy.fill:
                continue
            level = next((q for q in range(min(preferred, policy.max_fidelity), max(0, released[capture]), -1)
                          if cost(capture, q) <= available), None)
            if level is not None:
                # A local transfer can still start while a need is in flight or has expired.
                urgency = 1 - (capture - oldest) / max(1, setting.cache_ticks)
                choices.append((score + 0.09 * urgency, capture, level, requested))
        if not choices:
            return [(tick, 0, None)]
        _, capture, level, requested = max(choices, key=lambda row: (row[0], -row[1]))
        enhanced = [(capture, level, capture if requested else None)]
        if capture != tick:
            enhanced.append((tick, 0, None))
        return enhanced

    def batched_fixed_upload(tick, oldest, spare):
        level = policy.fixed
        period = setting.packet_ticks
        recent = range(max(oldest, tick + 1 - period), tick + 1)
        candidates = [i for i in (range(oldest, tick + 1) if policy.local else recent)
                      if released[i] < level]
        if policy.local:
            candidates.sort(key=lambda i: (edge_priority(i), -i), reverse=True)
        elif level:
            expected = 7500 if level == 2 else 1700
            pace = max(1, ceil(expected / (setting.rate * setting.stride)))
            candidates = [i for i in candidates if i % pace == 0]
        allowance = min(spare, int(setting.rate * setting.stride * (tick % setting.window + 1))
                        - (setting.budget - spare))
        packet = []
        available = (spare if level == 0 else allowance) - 1
        for i in candidates:
            count = cost(i, level)
            if count <= available:
                packet.append((i, level, None))
                available -= count
                if len(packet) == period:
                    break
        return packet

    def batched_layered_upload(tick, oldest, spare):
        period = setting.packet_ticks
        available = spare - 1
        previews = {}
        for i in range(max(oldest, tick + 1 - period), tick + 1):
            count = cost(i, 0)
            if released[i] < 0 and count <= available:
                previews[i] = (i, 0, None)
                available -= count

        remaining = setting.window - 1 - tick % setting.window
        available -= remaining * (PREVIEW_MAX_BYTES + IMAGE_HEADER.size + 1)
        choices = []
        for i in range(oldest, tick + 1):
            need = matching_need(i)
            if need is None and (released[i] >= 1 or not policy.local):
                continue
            if need is None and redundant(i):
                coverage_skips.add(i)
                continue
            local = edge_priority(i) if policy.local else 0.0
            if need is None:
                preferred, score = (2 if local >= 0.67 else 1), local
                if score < 0.34 and not policy.fill:
                    continue
            else:
                anchor, preferred, cloud = need
                score = 0.45 * local + 0.55 * cloud + 0.10 if policy.local else cloud
                if anchor != i:
                    score -= 0.08
                if score < 0.28:
                    continue
            urgency = 1 - (i - oldest) / setting.cache_ticks
            choices.append((score + 0.09 * urgency, i, min(preferred, policy.max_fidelity),
                            None if need is None else need[0]))

        enhanced = []
        covered_needs = set()
        for _, i, preferred, anchor in sorted(choices, key=lambda row: (-row[0], row[1])):
            if anchor in covered_needs:
                continue
            credit = cost(i, 0) if i in previews else 0
            level = next((q for q in range(preferred, max(0, released[i]), -1)
                          if cost(i, q) - credit <= available), None)
            if level is None:
                continue
            previews.pop(i, None)
            enhanced.append((i, level, anchor))
            if anchor is not None:
                covered_needs.add(anchor)
            available -= cost(i, level) - credit
            if len(enhanced) == period:
                break
        return enhanced + list(previews.values())

    for tick in range(len(released)):
        if tick % setting.window == 0:
            spare = setting.budget
        while outbound and outbound[0].arrives <= tick:
            arrival = outbound.popleft()
            received[arrival.capture] = max(received[arrival.capture], arrival.fidelity)
            if arrival.fidelity == 0:
                cloud_seen.append(arrival.capture)
            else:
                cloud_confirmed.append(arrival.capture)
        if (policy.cloud or policy.coverage_feedback) and tick % setting.feedback_ticks == 0:
            reply = tick + setting.cloud_ticks + setting.downlink_ticks
            eligible = ([i for i in cloud_seen if i not in issued and i not in planning and received[i] == 0
                         and setting.next_uplink(reply) <= i + setting.cache_ticks + scope] if policy.cloud else [])
            if eligible:
                ranked = (marginal_priorities(eligible, tick) if policy.marginal_need and request_scores is None
                          else ((i, cloud_priority(i)) for i in eligible))
                capture, score = max(ranked, key=lambda item: item[1])
                if score >= 0.36:
                    level = min(2 if score >= 0.67 else 1, policy.max_fidelity)
                    packet = NEED_PACKET.pack(capture, level, int(known.categories[capture]), round(255 * score))
                    planned.append((tick + setting.cloud_ticks, capture, level, packet))
                    planning.add(capture)
            if policy.coverage_feedback:
                confirmed = next((i for i in reversed(cloud_confirmed) if i not in sent_coverage
                                  and i not in coverage_planning and received[i] == 1
                                  and setting.next_uplink(reply) <= i + coverage_ticks + setting.cache_ticks
                                  and known.medium_confidence[i] >= 0.025), None)
                if confirmed is not None:
                    packet = NEED_PACKET.pack(confirmed, 0, 0, 0)
                    planned.append((tick + setting.cloud_ticks, confirmed, 0, packet))
                    coverage_planning.add(confirmed)
        down_size = 0
        while planned and planned[0][0] <= tick:
            _, capture, level, packet = planned.popleft()
            if level == 0:
                coverage_planning.remove(capture)
            else:
                planning.remove(capture)
            if spare < len(packet) or (level > 0 and received[capture] >= level):
                continue
            feedback.append((tick + setting.downlink_ticks, packet))
            if level == 0:
                sent_coverage.add(capture)
                output.sent_coverage += 1
            else:
                issued.add(capture)
                output.sent_needs += 1
                output.requested.append((tick, capture, level))
            down_size += len(packet)
            spare -= len(packet)
        if down_size:
            output.downlink += down_size
            output.down_messages += 1
            output.wire.append((tick, down_size))
        accept_requests(tick)
        if setting.next_uplink(tick) != tick:
            continue
        oldest = max(0, tick - setting.cache_ticks)
        requests = {capture: record for capture, record in requests.items() if capture + scope >= oldest}
        if setting.packet_ticks > 1:
            select = batched_fixed_upload if policy.fixed is not None else batched_layered_upload
        else:
            select = fixed_upload if policy.fixed is not None else layered_upload
        uploads = select(tick, oldest, spare)
        if not uploads:
            continue
        size = 1 + sum(cost(capture, level) for capture, level, _ in uploads)
        if size > spare:
            raise ValueError("The selected packet exceeds the remaining window budget")
        for capture, level, anchor in uploads:
            requested = anchor is not None
            arrival = Arrival(capture, tick + setting.uplink_ticks, level, requested)
            outbound.append(arrival)
            output.arrivals.append(arrival)
            released[capture] = level
            if level >= 1:
                edge_confirmed.append(capture)
                requests.pop(capture, None)
                if requested and anchor != capture:
                    requests.pop(anchor, None)
                    output.scoped_matches.append((anchor, capture))
            output.matched_needs += requested
        output.uplink += size
        output.up_messages += 1
        output.wire.append((tick, size))
        spare -= size
    output.skipped_upgrades = len(coverage_skips)
    return output


def latest_versions(exchange, times, stride, query, include_needs=True, *, window_start=0):
    kept = {}
    for item in exchange.arrivals:
        if item.arrives * stride > query:
            break
        if window_start <= times[item.capture] <= query and (include_needs or not item.requested):
            kept[item.capture] = max(kept.get(item.capture, -1), item.fidelity)
    return sorted(kept.items())
