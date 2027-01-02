"""Indexed access to the public Kaggle Vimeo-90K septuplet ZIP64."""
import hashlib
import os
from pathlib import Path
import random
import re
import struct
import sys
import zlib

URL = "https://www.kaggle.com/api/v1/datasets/download/wangyifeifei/vimeoooooo"
LIST_SHA = "bf4b60d728fc1af9454ca6c9c475918c3d2309d3b35c6b7eb7d002079576e0e4"
INDEX_SHA = "d7efe99d5184342fd675a316a31069963deee42d65ee598b00db6c428539c7f4"
COUNT = {"512": 512, "2048": 2048}[os.environ.get("VIMEO_COUNT", "512")]


def check(flag):
    if not flag:
        raise ValueError("Vimeo archive mismatch")


def member(buf, pos, name):
    magic, _, flags, method, _, _, crc, _, _, n, x = struct.unpack_from("<4s5H3I2H", buf, pos)
    p = pos+30
    check(magic == b"PK\x03\x04" and flags == 0 and method == 8 and
          buf[p:p+n].decode() == "vimeo_septuplet/"+name and x == 20)
    raw, size = struct.unpack_from("<QQ", buf, p+n+4)
    start = p+n+x
    check(start+size <= len(buf) and raw < 1000000)
    data = zlib.decompress(buf[start:start+size], -15)
    check(len(data) == raw and zlib.crc32(data) == crc)
    return data, start+size


def selection(lists, count=COUNT):
    check(hashlib.sha256(lists).hexdigest() == LIST_SHA)
    _, p = member(lists, 0, "readme.txt")
    test, p = member(lists, p, "sep_testlist.txt")
    train, p = member(lists, p, "sep_trainlist.txt")
    pool, held = train.decode().splitlines(), test.decode().splitlines()
    check(p == len(lists) and len(pool) == len(set(pool)) == 64612
          and len(held) == len(set(held)) == 7824 and set(pool).isdisjoint(held))
    return subset(pool, count)


def subset(pool, count):
    check(count in (512, 2048))
    ids = random.Random(73177).sample(pool, 2048)
    check(ids[:512] == random.Random(73177).sample(pool, 512))
    return ids[:count]


def ranges(lists, index):
    chosen = selection(lists)
    check(hashlib.sha256(index).hexdigest() == INDEX_SHA)
    needed = {f"vimeo_septuplet/sequences/{s}/im{i}.png".encode()
              for s in chosen for i in (1, 7)}
    offsets = {}
    for m in re.finditer(rb"vimeo_septuplet/sequences/\d{5}/\d{4}/im[17]\.png", index):
        if m[0] not in needed:
            continue
        offset, = struct.unpack_from("<I", index, m.start()-4)
        size, = struct.unpack_from("<Q", index, m.end()+12)
        if offset == 0xffffffff:
            offset, = struct.unpack_from("<Q", index, m.end()+20)
        offsets[m[0]] = offset, offset+94+size-1
    check(offsets.keys() == needed)
    for i, key in enumerate(chosen):
        path = f"vimeo_septuplet/sequences/{key}/im"
        lo = offsets[(path+"1.png").encode()][0]
        hi = offsets[(path+"7.png").encode()][1]
        check(0 < lo < hi < 87794501744)
        yield f"{i:04d} {lo} {hi}"


def read_clip(buf, key):
    p = 0
    frames = []
    for i in range(1, 8):
        data, p = member(buf, p, f"sequences/{key}/im{i}.png")
        frames.append(data)
    check(p == len(buf))
    return frames


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    files = [(folder/("vimeo."+k)).read_bytes() for k in ("lists", "index")]
    name = "ranges.txt" if COUNT == 512 else "ranges2048.txt"
    (folder/name).write_bytes(("\n".join(ranges(*files))+"\n").encode())
