"""Frozen design shared by driver, auditor and analysis."""
from dataclasses import dataclass
from pathlib import Path
import os

from packetization.network import PRIMARY, PAIRED, CONTROLS, STEADY

VERSION = "v1"
GRACE_VERSION = "14f1721663acd5d16ca776ce61b4a5860167d24d"
RESICOMP_VERSION = "4db1d6ef7f429a7e06c5e506f961b8fd015800fa"
REPEATS = {"dev": 3, "val": 5, "test": 10}
CHANNELS = PRIMARY + tuple(PAIRED) + CONTROLS + tuple(STEADY)


def root():
    return Path(os.environ.get("PACKET_ROOT", ".packetlab")).resolve()


def split_video(index):
    if type(index) is not int or not 0 <= index <= 60:
        raise ValueError("invalid GraceVideos ID")
    return ("dev", "dev", "val", "test", "test")[index % 5]


@dataclass(frozen=True)
class Design:
    codec: str
    split: str
    packets: int
    model: str
    repeats: int
    channels: tuple[str, ...]
    run: str = "primary"

    def check(self):
        if self.split not in REPEATS or self.codec not in ("resicomp", "grace"):
            raise ValueError("invalid split/codec")
        if self.run not in ("primary", "diagnostic", "smoke"):
            raise ValueError("invalid run type")
        if not self.channels or len(set(self.channels)) != len(self.channels):
            raise ValueError("empty or duplicate channel")
        if self.packets < 1 or self.repeats < 1 or set(self.channels) - set(CHANNELS):
            raise ValueError("invalid matrix")
        if self.codec == "grace" and self.model not in ("2048", "512"):
            raise ValueError("invalid video model")
        if self.codec == "resicomp" and self.model != "0.0017":
            raise ValueError("invalid image model")
        if self.run == "primary" and (
            self.packets != 10 or self.channels != PRIMARY or self.repeats != REPEATS[self.split]
            or self.model == "512"
        ):
            raise ValueError("primary protocol mismatch")
        if self.run != "primary" and self.split == "test":
            raise ValueError("held-out split is locked")
