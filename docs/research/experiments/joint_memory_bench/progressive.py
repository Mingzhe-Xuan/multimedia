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

    def __post_init__(self):
        if min(self.stride, self.cache, self.rate) <= 0 or self.delay < 0:
            raise ValueError("Positive sampling, cache, and bandwidth and a nonnegative delay are required")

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


@dataclass(frozen=True)
class Policy:
    name: str
    fixed: int | None = None
    local: bool = False
    cloud: bool = False
    oracle: bool = False
    learned: bool = True
    fill: bool = False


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
    issued = set()
    requests = {}
    similarity = known.native_similarity if policy.oracle else known.edge_similarity

    def accept_requests(tick):
        while feedback and feedback[0][0] <= tick:
            _, packet = feedback.popleft()
            capture, fidelity, category, priority = NEED_PACKET.unpack(packet)
            if released[capture] < fidelity and tick <= capture + setting.cache_ticks:
                requests[capture] = (fidelity, priority / 255, category)

    def edge_priority(capture):
        gap = known.native_gap[capture] if policy.oracle else known.edge_gap[capture]
        return (0.52 * novelty(similarity, capture, edge_confirmed)
                + 0.30 * gap + 0.18 * known.change[capture])

    def cloud_priority(capture):
        if request_scores is not None:
            return float(request_scores[capture])
        gap = known.cloud_gap[capture] if policy.learned else 0.5
        if cloud_confirmed:
            last = np.asarray(cloud_confirmed)
            similar = known.confirmed_similarity[received[last] - 1, capture, last].max()
            scene = float(np.clip((1 - similar) * 2, 0, 1))
        else:
            scene = 1.0
        difference = novelty(known.preview_similarity, capture, [i for i in cloud_seen if i != capture])
        return 0.57 * gap + 0.30 * scene + 0.13 * difference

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
        return [(capture, level, False)]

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
            level = next((q for q in range(preferred, max(0, released[capture]), -1)
                          if cost(capture, q) <= available), None)
            if level is not None:
                # A local transfer can still start while a need is in flight or has expired.
                urgency = 1 - (capture - oldest) / max(1, setting.cache_ticks)
                choices.append((score + 0.09 * urgency, capture, level, requested))
        if not choices:
            return [(tick, 0, False)]
        _, capture, level, requested = max(choices, key=lambda row: (row[0], -row[1]))
        enhanced = [(capture, level, requested)]
        if capture != tick:
            enhanced.append((tick, 0, False))
        return enhanced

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
        if policy.cloud and tick % 2 == 0 and spare >= NEED_PACKET.size:
            eligible = [i for i in cloud_seen if i not in issued and received[i] == 0
                        and tick + setting.downlink_ticks <= i + setting.cache_ticks]
            if eligible:
                capture = max(eligible, key=cloud_priority)
                score = cloud_priority(capture)
                if score >= 0.36:
                    level = 2 if score >= 0.67 else 1
                    packet = NEED_PACKET.pack(capture, level, int(known.categories[capture]), round(255 * score))
                    feedback.append((tick + setting.downlink_ticks, packet))
                    issued.add(capture)
                    output.sent_needs += 1
                    output.downlink += len(packet)
                    output.down_messages += 1
                    output.wire.append((tick, len(packet)))
                    spare -= len(packet)
        accept_requests(tick)
        oldest = max(0, tick - setting.cache_ticks)
        requests = {capture: record for capture, record in requests.items() if capture >= oldest}
        uploads = (fixed_upload(tick, oldest, spare) if policy.fixed is not None
                   else layered_upload(tick, oldest, spare))
        if not uploads:
            continue
        size = 1 + sum(cost(capture, level) for capture, level, _ in uploads)
        if size > spare:
            raise ValueError("The selected packet exceeds the remaining window budget")
        for capture, level, requested in uploads:
            arrival = Arrival(capture, tick + 1, level, requested)
            outbound.append(arrival)
            output.arrivals.append(arrival)
            released[capture] = level
            if level >= 1:
                edge_confirmed.append(capture)
                requests.pop(capture, None)
            output.matched_needs += requested
        output.uplink += size
        output.up_messages += 1
        output.wire.append((tick, size))
        spare -= size
    return output


def latest_versions(exchange, times, stride, query, include_needs=True):
    kept = {}
    for item in exchange.arrivals:
        if item.arrives * stride > query:
            break
        if times[item.capture] <= query and (include_needs or not item.requested):
            kept[item.capture] = max(kept.get(item.capture, -1), item.fidelity)
    return sorted(kept.items())
