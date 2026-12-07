import numpy as np


ROUTING_THRESHOLD = 0.15
QUERY_FRAME_BUDGET = 16
DPP_VARIATION_SIMILARITY = 0.99


def first_token_entropy(logits):
    shifted = np.asarray(logits, dtype=float)
    if shifted.ndim != 1 or not shifted.size or not np.isfinite(shifted.max()) or np.isnan(shifted).any():
        raise ValueError("Expected one vocabulary vector with at least one finite logit")
    shifted = shifted - shifted.max()
    weights = np.exp(shifted)
    samples = weights > 0
    return float(np.log(weights.sum()) - (weights[samples] @ shifted[samples]) / weights.sum())


class EntropyRouter:
    def __init__(self, entropy, changed, *, seed=0):
        from sklearn.mixture import GaussianMixture

        entropy = np.asarray(entropy, dtype=float).reshape(-1, 1)
        changed = np.asarray(changed, dtype=bool)
        if (changed.shape != (len(entropy),) or len(entropy) < 4
                or min(changed.sum(), (~changed).sum()) < 2):
            raise ValueError("Calibration needs at least two observations in each answer-change class")
        self.consistent = GaussianMixture(2, random_state=seed).fit(entropy[~changed])
        self.inconsistent = GaussianMixture(1, random_state=seed).fit(entropy[changed])
        self.prior = changed.mean()

    def needs_evidence(self, entropy, threshold=ROUTING_THRESHOLD):
        h = [[entropy]]
        consistent = self.consistent.score_samples(h)[0] + np.log1p(-self.prior)
        inconsistent = self.inconsistent.score_samples(h)[0] + np.log(self.prior)
        probability = np.exp(inconsistent - np.logaddexp(consistent, inconsistent))
        return bool(probability >= threshold)


def normalize(features):
    features = np.asarray(features, dtype=float)
    norms = np.linalg.norm(features, axis=-1, keepdims=True)
    return np.divide(features, norms, out=np.zeros_like(features), where=norms > 0)


def candidate_scenes(cloud_scene_embeddings, cues, top_k):
    """Union of each posterior cue's top cloud-memory scene IDs."""
    if not cloud_scene_embeddings or not len(cues) or top_k <= 0:
        return set()
    scenes = sorted(cloud_scene_embeddings)
    similarities = normalize(cues) @ normalize([cloud_scene_embeddings[i] for i in scenes]).T
    best = np.argsort(-similarities, axis=1, kind="stable")[:, :top_k]
    return {scenes[index] for index in best.ravel()}


def warmup_frames(available, query_embedding, slots, random):
    """Choose one available frame per scene, limited to realized warm-up slots."""
    if slots <= 0 or not available:
        return []
    scenes = sorted(available)
    similarities = normalize([available[i][0] for i in scenes]) @ normalize(query_embedding)
    best = np.argsort(-similarities, kind="stable")
    return [(scenes[i], random.choice(available[scenes[i]][1])) for i in best[:slots]]


def cue_frames(available, cues, candidates, warmup, budget, copies_per_scene, random):
    """Greedy DPP continuation with at most one item per available raw frame."""
    if budget < 1 or copies_per_scene < 1 or len(warmup) > budget:
        raise ValueError("Invalid DPP frame budget or expansion")
    if len(warmup) == budget or not len(cues):
        return list(warmup)
    seed_scenes = {scene for scene, _ in warmup}
    protected = set(warmup)
    eligible = sorted((set(candidates) | seed_scenes) & available.keys())
    items, embeddings, seeds = [], [], []
    for scene in eligible:
        embedding, frames = available[scene]
        already_uploaded = [pair for pair in warmup if pair[0] == scene]
        remaining = [tick for tick in frames if (scene, tick) not in protected]
        count = min(len(remaining), copies_per_scene - len(already_uploaded))
        seeds.extend(range(len(items), len(items) + len(already_uploaded)))
        chosen = already_uploaded + [(scene, tick) for tick in random.sample(remaining, max(0, count))]
        for slot, pair in enumerate(chosen):
            items.append((*pair, slot))
            embeddings.append(embedding)
    if not items:
        return list(warmup)

    features = normalize(embeddings)
    quality = np.maximum(0, (features @ normalize(cues).T).max(axis=1))
    slots = np.asarray([slot for _, _, slot in items])
    variation = np.where(slots[:, None] == slots[None, :], 1.0, DPP_VARIATION_SIMILARITY)
    kernel = (features @ features.T) * variation * (quality[:, None] * quality[None, :])
    gains = np.diag(kernel).copy()
    factor = []

    def consume(index):
        gain = gains[index]
        if gain > 1e-12:
            correction = sum((row[index] * row for row in factor), start=np.zeros_like(gains))
            row = (kernel[index] - correction) / np.sqrt(gain)
            factor.append(row)
            gains[:] -= row * row
        gains[index] = -np.inf

    for index in seeds:
        consume(index)
    result = list(warmup)
    while len(result) < budget:
        index = int(gains.argmax())
        if gains[index] <= 1e-12:
            break
        scene, tick, _ = items[index]
        result.append((scene, tick))
        consume(index)
    return result
