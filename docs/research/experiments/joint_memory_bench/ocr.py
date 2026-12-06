from dataclasses import dataclass
from math import hypot
import re
from time import perf_counter
import unicodedata

import av
import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from ..joint_memory_pilot.replay import Candidate, Reading


def normalize(text):
    value = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"[^\W_]+", value, flags=re.UNICODE))


def intersection(first, second):
    x0, y0 = np.maximum(first[:2], second[:2])
    x1, y1 = np.minimum(first[2:], second[2:])
    area = max(0, x1 - x0) * max(0, y1 - y0)
    total = np.prod(first[2:] - first[:2]) + np.prod(second[2:] - second[:2]) - area
    return float(area / total) if total else 0.0


def quadrangle_crop(image, corners):
    width = round(max(np.linalg.norm(corners[0] - corners[1]), np.linalg.norm(corners[2] - corners[3])))
    height = round(max(np.linalg.norm(corners[0] - corners[3]), np.linalg.norm(corners[1] - corners[2])))
    if min(width, height) < 5:
        return None
    target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    transform = cv2.getPerspectiveTransform(corners.astype(np.float32), target)
    crop = cv2.warpPerspective(image, transform, (width, height), borderMode=cv2.BORDER_REPLICATE)
    return cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE) if height > 1.5 * width else crop


def resize(image, scale):
    h, w = image.shape[:2]
    return cv2.resize(image, (max(3, round(w * scale)), max(3, round(h * scale))),
                      interpolation=cv2.INTER_AREA)


def jpeg_bytes(image):
    for scale, quality in ((1, 83), (0.8, 76), (0.65, 64), (0.5, 56)):
        thumbnail = image if scale == 1 else resize(image, scale)
        ok, data = cv2.imencode(".jpg", thumbnail, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok and len(data) <= 6500:
            return data.tobytes()
    return None


def read_frames(path, stride, horizon):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        start = (stream.start_time or 0) * float(stream.time_base)
        tick = 0
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            time = float(frame.time) - start
            if time > horizon + 1e-6:
                break
            if time + 0.001 < tick * stride:
                continue
            yield time, frame.to_ndarray(format="bgr24")
            tick += 1


@dataclass
class Region:
    box: np.ndarray
    crop: np.ndarray
    appearance: np.ndarray
    quality: float


@dataclass
class Track:
    seen: int
    region: Region
    local_tokens: str = ""


class Ocr:
    def __init__(self, threads, detector_size=384):
        cv2.setNumThreads(1)
        self.detector_size = detector_size
        self.model = RapidOCR(intra_op_num_threads=threads, inter_op_num_threads=1,
                              det_limit_side_len=detector_size, det_limit_type="max")
        self.seconds = {"detection": 0.0, "local_recognition": 0.0, "cloud_recognition": 0.0}

    def regions(self, image):
        height, width = image.shape[:2]
        scale = min(1.0, self.detector_size / max(width, height))
        miniature = resize(image, scale) if scale < 1.0 else image
        started = perf_counter()
        boxes, _ = self.model.text_det(miniature)
        self.seconds["detection"] += perf_counter() - started
        if boxes is None:
            return [], scale
        rows = []
        for quad in boxes:
            full = np.asarray(quad, dtype=np.float32) / scale
            crop = quadrangle_crop(image, full)
            if crop is None:
                continue
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            appearance = cv2.resize(gray, (12, 6), interpolation=cv2.INTER_AREA).astype(np.float32)
            appearance -= appearance.mean()
            appearance /= max(float(np.linalg.norm(appearance)), 1.0)
            lo, hi = full.min(axis=0), full.max(axis=0)
            box = np.concatenate((lo, hi)) / [width, height, width, height]
            sharpness = min(1, float(cv2.Laplacian(gray, cv2.CV_32F).var()) / 1800)
            quality = float(0.65 * min(1, gray.shape[0] / 35) + 0.35 * sharpness)
            rows.append(Region(box, crop, appearance, quality))
        return sorted(rows, key=lambda row: row.quality, reverse=True)[:18], scale

    def recognize(self, crops, timing_key):
        if not crops:
            return []
        started = perf_counter()
        records, _ = self.model.text_rec(crops)
        self.seconds[timing_key] += perf_counter() - started
        return [(normalize(text), float(score)) for text, score in records]

    def read(self, jpeg):
        image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Invalid uploaded JPEG")
        return self.recognize([image], "cloud_recognition")[0]


def assign(regions, tracks):
    possibilities = []
    for index, region in enumerate(regions):
        for key, track in tracks.items():
            overlap = intersection(region.box, track.region.box)
            center = (region.box[:2] + region.box[2:] - track.region.box[:2] - track.region.box[2:]) / 2
            similarity = float(np.sum(region.appearance * track.region.appearance))
            if overlap >= 0.18 or (hypot(*center) <= 0.065 and similarity >= 0.72):
                possibilities.append((overlap + 0.2 * similarity, index, key))
    mapping = {}
    used = set()
    for _, index, key in sorted(possibilities, reverse=True):
        if index not in mapping and key not in used:
            mapping[index] = key
            used.add(key)
    return mapping


def observe(path, horizon, stride, ocr):
    streams, low_recognition, times = [], {}, []
    tracks = {}
    next_key = 0
    for tick, (time, image) in enumerate(read_frames(path, stride, horizon)):
        tracks = {key: row for key, row in tracks.items() if tick - row.seen <= 3}
        regions, scale = ocr.regions(image)
        mapping = assign(regions, tracks)
        local = ocr.recognize([resize(region.crop, max(0.2, scale)) for region in regions],
                              "local_recognition")
        candidates = []
        for index, (region, prediction) in enumerate(zip(regions, local, strict=True)):
            jpeg = jpeg_bytes(region.crop)
            if jpeg is None:
                continue
            key = mapping.get(index)
            previous = tracks.get(key)
            if key is None:
                key = next_key
                next_key += 1
            word, confidence = prediction
            changed = previous is None or (
                region.quality >= previous.region.quality + 0.12
                or (confidence >= 0.65 and word != previous.local_tokens)
            )
            tracks[key] = Track(tick, region, word if confidence >= 0.65 else "")
            candidate = Candidate(
                tick, str(key), 0, "open" if previous is None else "check",
                str(round(region.quality * 4)), region.quality, changed, jpeg,
            )
            candidates.append(candidate)
            low_recognition[candidate.scope, tick] = prediction
        streams.append(candidates)
        times.append(time)
    return streams, low_recognition, times


def cloud_read(candidate, read, verify, request):
    text, confidence = read(candidate.jpeg)
    if len(text.replace(" ", "")) >= 2 and confidence >= verify:
        return Reading(fact=text, resolves="check")
    if confidence >= request:
        return Reading(needs="check")
    return Reading()
