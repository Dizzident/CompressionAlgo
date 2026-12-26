"""Lossless video: the fast engine against the lossless modes of the video formats.

    uv run python video.py fetch                # the first frames of each clip, into corpus/video (about 1 GB)
    uv run python video.py run [--only NAME]    # sizes and frames per second, one job after the other. Every result is restored and compared
    uv run python video.py report               # results/VIDEO.md, and the table in the README

The input is raw: uncompressed frames, and for some clips uncompressed sound in the same file. Clips marked "scored" were chosen before anything was built for video. They are only
measured, and never tuned on or looked into. The SHA-256 of each clip is pinned in video.lock.
"""

import argparse
import hashlib
import json
import lzma
import os
import re
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

from fetch_corpus import tls_context

HERE = Path(__file__).resolve().parent
CLIPS_IN = HERE / "corpus" / "video"
LOCK = HERE / "video.lock"
RESULTS = HERE / "results" / "video.json"
REPORT = HERE / "results" / "VIDEO.md"
README = HERE.parent / "README.md"
ENGINE = HERE / "fast" / "fast"
LIM = HERE / "fast" / "lib" / "bin" / "lim.sh"
XIPH = "https://media.xiph.org/"
DERF = XIPH + "video/derf/y4m/"

# Name: tuned on or only scored, what it shows, where, the first frame and how many, and the sound if there is any
CLIPS = {
    "foreman": ("tuned", "a face, 288p", DERF + "foreman_cif.y4m", 0, 150, None),
    "park_joy-720": ("tuned", "people running by a river, 720p", DERF + "park_joy_420_720p50.y4m", 0, 40, None),
    "park_joy-1080": ("tuned", "the same, 1080p", DERF + "park_joy_1080p50.y4m", 0, 20, None),
    "park_joy-2160": ("tuned", "the same, 4K", DERF + "park_joy_2160p50.y4m", 0, 8, None),
    "old_town-720": ("tuned", "a city from the air, 720p", DERF + "old_town_cross_420_720p50.y4m", 0, 40, None),
    "old_town-1080": ("tuned", "the same, 1080p", DERF + "old_town_cross_1080p50.y4m", 0, 20, None),
    "old_town-2160": ("tuned", "the same, 4K", DERF + "old_town_cross_2160p50.y4m", 0, 8, None),
    "sintel": ("tuned", "drawn film with stereo sound, 545p", XIPH + "sintel/sintel-1280.y4m", 2400, 72, XIPH + "sintel/sintel-master-st.flac"),
    "akiyo": ("scored", "a newsreader, 288p", DERF + "akiyo_cif.y4m", 0, 150, None),
    "bus": ("scored", "a bus in traffic, 288p", DERF + "bus_cif.y4m", 0, 150, None),
    "harbour": ("scored", "boats, 576p", DERF + "harbour_4cif.y4m", 0, 90, None),
    "mobcal": ("scored", "a toy train and a calendar, 720p", DERF + "720p50_mobcal_ter.y4m", 0, 40, None),
    "four_people": ("scored", "a video call, 720p", DERF + "FourPeople_1280x720_60.y4m", 0, 40, None),
    "ducks-422": ("scored", "ducks on water, 720p, 4:2:2", DERF + "ducks_take_off_422_720p50.y4m", 0, 30, None),
    "blue_sky": ("scored", "trees against the sky, 1080p", DERF + "blue_sky_1080p25.y4m", 0, 20, None),
    "crowd_run": ("scored", "a crowd running, 1080p", DERF + "crowd_run_1080p50.y4m", 0, 20, None),
    "in_to_tree": ("scored", "a flight towards a tree, 1080p", DERF + "in_to_tree_1080p50.y4m", 0, 20, None),
    "minecraft": ("scored", "a computer game, 1080p", XIPH + "video/derf/twitch/y4m/MINECRAFT.y4m", 1200, 20, None),
    "ducks-2160": ("scored", "ducks on water, 4K", DERF + "ducks_take_off_2160p50.y4m", 0, 8, None),
    "boat-10bit": ("scored", "a boat, 4K, 10 bits", XIPH + "video/derf/ElFuente/Netflix_Boat_4096x2160_60fps_10bit_420.y4m", 0, 4, None),
    "bunny": ("scored", "drawn film with stereo sound, 360p", DERF + "big_buck_bunny_360p24.y4m.xz", 1200, 240, XIPH + "BBB/BigBuckBunny-stereo.flac"),
}

# How ffmpeg is asked for each format. The sound goes beside it as FLAC. x265 (from its preset "slow" on) and libaom take noise out of some frames before they code them, even if asked
# for lossless, so that is switched off: `no-mcstf` and `arnr-maxframes`.
FORMATS = {
    "FFV1": "-c:v ffv1 -level 3 -coder 2 -context 1 -g 300 -slices 16",
    "H.264": "-c:v libx264 -qp 0 -preset veryslow",
    "H.265": "-c:v libx265 -preset veryslow -x265-params lossless=1:no-mcstf=1:log-level=none",
    "VP9": "-c:v libvpx-vp9 -lossless 1 -cpu-used 1 -row-mt 1",
    "AV1": "-c:v libaom-av1 -crf 0 -aom-params lossless=1:arnr-maxframes=0 -cpu-used 4 -row-mt 1",
}
THREADS = 8


def get(url: str, start: int | None = None, length: int = 0):
    headers = {"User-Agent": "compression-prototype"} | ({} if start is None else {"Range": f"bytes={start}-{start + length - 1}"})
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120, context=tls_context())


def frame_size(header: str) -> int:
    w, h = (int(re.search(rf" {k}(\d+)", header)[1]) for k in "WH")
    c = m[1] if (m := re.search(r" C(\w+)", header)) else "420jpeg"
    chroma = {"420": 2 * ((w + 1) // 2) * ((h + 1) // 2), "422": 2 * ((w + 1) // 2) * h, "444": 2 * w * h}[c[:3]]
    return (w * h + chroma) * (2 if "p1" in c else 1)


def frames(url: str, first: int, count: int) -> bytes:
    """These frames of a Y4M file, with its header."""
    if url.endswith(".xz"):
        with get(url) as r, lzma.open(r) as f:
            header = f.readline()
            one = 6 + frame_size(header.decode())
            for _ in range(first):
                f.read(one)
            data = f.read(one * count)
    else:
        with get(url, 0, 200) as r:
            header = r.read().split(b"\n")[0] + b"\n"
        one = 6 + frame_size(header.decode())
        with get(url, len(header) + first * one, count * one) as r:
            data = r.read()
    if len(data) != count * one or any(data[i * one : i * one + 6] != b"FRAME\n" for i in range(count)):
        raise ValueError(f"{url}: not {count} whole frames")
    return header + data


def fetch() -> None:
    lock = dict(line.split()[::-1] for line in LOCK.read_text().splitlines()) if LOCK.exists() else {}
    for name, (_, _, url, first, count, sound) in CLIPS.items():
        folder = CLIPS_IN / name
        folder.mkdir(parents=True, exist_ok=True)
        target = place(name)
        if not target.exists():
            data = frames(url, first, count)
            if not sound:
                target.write_bytes(data)
            else:           # both uncompressed, in one file
                (folder / "video.y4m").write_bytes(data)
                rate = re.search(rb" F(\d+):(\d+)", data[:200])
                at, long = first * int(rate[2]) / int(rate[1]), count * int(rate[2]) / int(rate[1])
                with get(sound) as r:
                    (folder / "sound.flac").write_bytes(r.read())
                ffmpeg("-i", folder / "video.y4m", "-ss", f"{at:.6f}", "-t", f"{long:.6f}", "-i", folder / "sound.flac", "-map", "0:v", "-map", "1:a", "-c:v", "rawvideo", "-c:a",
                       "pcm_s16le", "-bitexact", target)
                (folder / "video.y4m").unlink()
                (folder / "sound.flac").unlink()
        have = hashlib.sha256(target.read_bytes()).hexdigest()
        if lock.setdefault(name, have) != have:
            raise SystemExit(f"{name}: another SHA-256 than in video.lock")
        print(f"{name:16} {target.stat().st_size:>12,}", flush=True)
    LOCK.write_text("".join(f"{h}  {n}\n" for n, h in lock.items()))


def place(name: str) -> Path:
    return CLIPS_IN / name / ("clip.avi" if CLIPS[name][5] else "clip.y4m")


def ffmpeg(*args, capture: bool = False) -> bytes:
    return subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", str(THREADS), *map(str, args)], check=True, stdout=subprocess.PIPE if capture else None,
                          stderr=subprocess.DEVNULL).stdout


def content(file: Path, sound: bool) -> list[str]:
    """What each frame and the sound decode to. Time stamps are left out, as some containers round them."""
    out = [ffmpeg("-i", file, "-map", "0:v", "-fps_mode", "passthrough", "-f", "framemd5", "-", capture=True).decode()]
    if sound:
        out.append(ffmpeg("-i", file, "-map", "0:a", "-c:a", "pcm_s16le", "-f", "md5", "-", capture=True).decode())
    return [line.split(",")[-1].strip() for text in out for line in text.splitlines() if not line.startswith("#")]


def fastest(runs: int, *command) -> float:
    best = 1e9
    for _ in range(runs):
        t = time.perf_counter()
        subprocess.run([str(c) for c in command], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=dict(os.environ, OMP_NUM_THREADS=str(THREADS)))
        best = min(best, time.perf_counter() - t)
    return best


def measure(name: str, tool: str, runs: int) -> dict:
    clip, sound, count = place(name), bool(CLIPS[name][5]), CLIPS[name][4]
    limit = [LIM, "-m", "6G"] if LIM.exists() else []
    with tempfile.TemporaryDirectory(dir=CLIPS_IN) as d:
        packed, back = Path(d) / "packed.mkv", Path(d) / "back"
        if tool == "fast":
            pack = fastest(1, *limit, ENGINE, "c", clip, packed)
            restore = fastest(runs, *limit, ENGINE, "d", packed, back)
            exact = back.read_bytes() == clip.read_bytes()
        else:
            base = [*limit, "ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", THREADS]
            pack = fastest(1, *base, "-i", clip, *FORMATS[tool].split(), *(["-c:a", "flac", "-compression_level", "12"] if sound else []), packed)
            restore = fastest(runs, *base, "-i", packed, "-fps_mode", "passthrough", "-f", "null", "-")
            exact = content(packed, sound) == content(clip, sound)
        return {"size": packed.stat().st_size, "exact": exact, "pack_fps": round(count / pack, 1), "restore_fps": round(count / restore, 1)}


def run(only: str | None, runs: int) -> None:
    for name in CLIPS:
        for tool in ["fast", *FORMATS]:
            if only in (None, tool, name):
                r = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
                try:
                    row = measure(name, tool, runs)
                except subprocess.CalledProcessError as e:
                    row = {"failed": e.returncode}
                r.setdefault(name, {"input": place(name).stat().st_size})[tool] = row | {"load": round(os.getloadavg()[0])}
                RESULTS.write_text(json.dumps(r, indent=1) + "\n")
                print(f"{name:16} {tool:6}", row, flush=True)


def table(r: dict, which: str) -> list[str]:
    md = ["| Clip | What it shows | Raw, MB | Ours | " + " | ".join(FORMATS) + " | Ours against the best | Frames/s: needed | Ours restores |", "|---|---|---:|---:|" + "---:|" * len(FORMATS) + "---:|---:|---:|"]
    total = dict.fromkeys(["input", "fast", "best", *FORMATS], 0)
    for name, (kind, what, *_) in CLIPS.items():
        if kind != which or name not in r:
            continue
        v = r[name]
        good = {t: v[t]["size"] for t in FORMATS if v.get(t, {}).get("exact")}
        best, ours, rate = min(good.values()), v["fast"]["size"], fps(name)
        cells = [f"{100 * good[t] / v['input']:.1f}%" if t in good else "not exact" if "size" in v.get(t, {}) else "–" for t in FORMATS]
        md.append(f"| {name} | {what} | {v['input'] / 1e6:.0f} | **{100 * ours / v['input']:.1f}%** | " + " | ".join(cells) + f" | {100 * (ours / best - 1):+.1f}% | {rate:.0f} | {brief(v['fast']['restore_fps'])} |")
        total["input"] += v["input"]
        total["fast"] += ours
        total["best"] += best
        for t in FORMATS:
            total[t] = total[t] + good[t] if t in good and total[t] is not None else None
    cells = [f"{100 * total[t] / total['input']:.1f}%" if total[t] else "–" for t in FORMATS]
    md.append(f"| **All** | | {total['input'] / 1e6:.0f} | **{100 * total['fast'] / total['input']:.1f}%** | " + " | ".join(cells) + f" | **{100 * (total['fast'] / total['best'] - 1):+.1f}%** | | |")
    return md + [""]


def brief(x: float) -> str:
    return f"{x:.0f}" if x >= 10 else f"{x:.1f}"


def fps(name: str) -> float:
    a, b = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", place(name)], check=True, capture_output=True,
                          text=True).stdout.strip().strip(",").split("/")
    return int(a) / int(b)


def report() -> None:
    r = json.loads(RESULTS.read_text())
    for name, v in r.items():
        if not v["fast"].get("exact"):
            raise SystemExit(f"{name}: ours isn't exact, or wasn't measured")
    loads = [v[t]["load"] for v in r.values() for t in v if t != "input"]
    text = ["Sizes in percent of the raw clip, so less is better. All of them are lossless, and every frame was compared. "
            f"Speeds are on {THREADS} threads of a Ryzen 7 9800X3D, whose load from other programs too was {min(loads)} to {max(loads)}.", "",
            "Clips that were only scored, and never tuned on:", "", *table(r, "scored"), "Clips that it may be tuned on:", "", *table(r, "tuned"),
            '"Not exact": the format was asked for lossless, but some frames came out changed, so its size doesn\'t count. "–": it can\'t take the clip, as H.264 and H.265 want an even height, or a total would lack a clip. '
            "[`VIDEO.md`](prototype/results/VIDEO.md) has the speeds of all formats."]
    more = ["## Speeds", "", "Frames per second, packing / restoring.", "", "| Clip | Ours | " + " | ".join(FORMATS) + " |", "|---|" + "---:|" * (len(FORMATS) + 1)]
    for name, v in r.items():
        more.append(f"| {name} | " + " | ".join(f"{brief(v[t]['pack_fps'])} / {brief(v[t]['restore_fps'])}" if "size" in v.get(t, {}) else "–" for t in ["fast", *FORMATS]) + " |")
    asked = ["", "## What the formats were asked for", ""] + [f"- {t}: `{o}`" for t, o in FORMATS.items()] + ["", "Sound is FLAC there, at level 12 of ffmpeg."]
    REPORT.write_text("\n".join(["# Lossless video", "", "Generated by `video.py`.", "", *text[:-1], text[-1].split(" [`VIDEO")[0], "", *more, *asked]) + "\n")
    page, start, end = README.read_text(), "<!-- video: written by prototype/video.py report -->\n", "<!-- end of video -->"
    if start in page:
        README.write_text(page[: page.index(start) + len(start)] + "\n" + "\n".join(text) + "\n" + page[page.index(end):])
    print("\n".join(text))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["fetch", "run", "report"])
    p.add_argument("--only", help="a clip, a format, or `fast` for ours")
    p.add_argument("--runs", type=int, default=3, help="of restoring. The fastest counts")
    a = p.parse_args()
    if a.what == "fetch":
        fetch()
    elif a.what == "run":
        run(a.only, a.runs)
    else:
        report()


if __name__ == "__main__":
    main()
