"""Files of kinds that the older development files lack: offices, cameras, 3D, medicine, games, measurements. These are for tuning, unlike the wide set, which only scores.

    uv run python dev_list.py fetch      # into corpus/dev2/NAME/data, which git ignores
    uv run python dev_list.py overlap    # what they share with the wide set; such a file has to leave this list

How: "" as it is; "gz", "bz2", "zst" unpacked; "zip:END" the member whose name ends so; "sample" a few files of each kind from a zip; "series" all files under an address of a bucket, as a tar.
"""

import bz2
import gzip
import hashlib
import io
import random
import re
import subprocess
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

import wide

HERE = Path(__file__).parent
DEV = HERE / "corpus" / "dev2"
LOCK = HERE / "dev_list.lock"
LONGEST = 64 << 20                  # of one file, what is behind it is left out
MOST = 400 << 20                    # of one download
IN_ALL = 2 << 30                    # of all downloads

GH = "https://github.com/"
RAW = "https://raw.pixls.us/getfile.php/"
IDC = "https://idc-open-data.s3.amazonaws.com/?list-type=2&max-keys=60&prefix="

FILES = [
    # offices: what a crawl of .gov pages found, picked at random (doc, xls, ppt, pdf, ps, html, jpg, ...)
    ("gov", "office", "https://digitalcorpora.s3.amazonaws.com/corpora/files/govdocs1/zipfiles/500.zip", "sample"),
    ("census.xlsx", "office: workbook", "https://www2.census.gov/programs-surveys/popest/tables/2020-2023/state/totals/NST-EST2023-POP.xlsx", ""),
    ("novel.epub", "office: book with pictures", "https://www.gutenberg.org/ebooks/1342.epub3.images", ""),
    ("letters.mbox", "text: mailing list", "https://stat.ethz.ch/pipermail/r-help/2023-January.txt.gz", "gz"),
    # cameras
    ("canon.cr2", "camera raw: Canon PowerShot G9 X Mark II", RAW + "1575/nice/Canon - PowerShot G9 X Mark II - RAW (3:2).CR2", ""),
    ("olympus.orf", "camera raw: Olympus E-400", RAW + "2151/nice/Olympus - E-400 - 16bit (4:3).ORF", ""),
    ("panasonic.rw2", "camera raw: Panasonic DC-FZ45", RAW + "2580/nice/Panasonic - DC-FZ45 - 4:3.RW2", ""),
    ("nikon.nef", "camera raw: Nikon Z 7", RAW + "2795/nice/Nikon - Z 7 - 12bit 12bit compressed (3:2).NEF", ""),
    ("leica.dng", "camera raw: Leica M9", RAW + "753/nice/Leica - M9 - 8bit 8bit compressed (3:2).DNG", ""),
    ("sony.arw", "camera raw: Sony ILCE-6600", RAW + "3590/nice/Sony - ILCE-6600 - 14bit 14bit compressed (3:2).ARW", ""),
    ("pentax.dng", "camera raw: Pentax Q", RAW + "1610/nice/Pentax - Q - 12bit (4:3).DNG", ""),
    ("pentax.pef", "camera raw: Pentax K10D", RAW + "2239/nice/Pentax - K10D - 12bit 12bit compressed (3:2).PEF", ""),
    ("fujifilm.raf", "camera raw: Fujifilm FinePix S200EXR", RAW + "3425/nice/Fujifilm - FinePix S200EXR - 4:3.RAF", ""),
    ("samsung.srw", "camera raw: Samsung NX mini", RAW + "3765/nice/Samsung - NX mini - 12bit (3:2).SRW", ""),
    ("dji.dng", "camera raw: DJI FC7303", RAW + "4785/nice/DJI - FC7303 - 16bit (4:3).DNG", ""),
    ("google.dng", "camera raw: Google Pixel 2 XL", RAW + "2206/nice/Google - Pixel 2 XL - 16bit (4:3).dng", ""),
    ("canon.cr3", "camera raw: Canon EOS R", RAW + "4668/nice/Canon - EOS R - 3:2.CR3", ""),
    ("phase.iiq", "camera raw: Phase P65+", RAW + "2766/nice/Phase One - P65+ - IIQ L (4:3).IIQ", ""),
    ("desk.exr", "picture: half floats", GH + "AcademySoftwareFoundation/openexr-images/raw/main/ScanLines/Desk.exr", ""),
    # 3D and CAD
    ("dragon.ply", "3D shape: scan", "https://graphics.stanford.edu/pub/3Dscanrep/dragon/dragon_recon.tar.gz", "gz"),
    ("toycar.glb", "3D shape: glTF", GH + "KhronosGroup/glTF-Sample-Assets/raw/main/Models/ToyCar/glTF-Binary/ToyCar.glb", ""),
    ("brainstem.glb", "3D shape: animated glTF", GH + "KhronosGroup/glTF-Sample-Assets/raw/main/Models/BrainStem/glTF-Binary/BrainStem.glb", ""),
    ("ldraw.zip", "CAD: parts as text", "https://library.ldraw.org/library/updates/complete.zip", ""),
    ("printer.zip", "CAD: parts to print (STL)", GH + "prusa3d/Original-Prusa-i3/archive/refs/heads/MK3S.zip", ""),
    ("buildings.zip", "CAD: buildings (IFC)", GH + "buildingSMART/Sample-Test-Files/archive/refs/heads/main.zip", ""),
    ("chip.step", "CAD: STEP", "https://gitlab.com/kicad/libraries/kicad-packages3D/-/raw/master/Package_QFP.3dshapes/LQFP-100_14x14mm_P0.5mm.step", ""),
    # medicine
    ("scan-0.tar", "medical: series of slices", IDC + "000009a8-6fb2-479f-bc17-d5bfe559703d/", "series"),
    ("scan-8.tar", "medical: series of slices", IDC + "80000d54-2773-49a5-a103-779966f790c4/", "series"),
    ("mni152.nii", "medical: MRI volume", GH + "neurolabusc/niivue-images/raw/main/mni152.nii.gz", "gz"),
    ("abdomen.nii", "medical: CT volume", GH + "neurolabusc/niivue-images/raw/main/CT_Abdo.nii.gz", "gz"),
    ("sleep.edf", "signal: a night's sleep", "https://physionet.org/files/sleep-edfx/1.0.0/sleep-cassette/SC4001E0-PSG.edf", ""),
    # games
    ("freedoom.wad", "game: levels, pictures and sound", GH + "freedoom/freedoom/releases/download/v0.13.0/freedoom-0.13.0.zip", "zip:freedoom2.wad"),
    ("dungeon.apk", "game: phone application", GH + "00-Evan/shattered-pixel-dungeon/releases/download/v2.3.2/ShatteredPD-v2.3.2-Android.apk", ""),
    ("trains.zip", "game: pictures", "https://cdn.openttd.org/opengfx-releases/7.1/opengfx-7.1-all.zip", ""),
    ("trains-sound.zip", "game: sound", "https://cdn.openttd.org/opensfx-releases/1.0.3/opensfx-1.0.3-all.zip", ""),
    ("chess.pgn", "game: chess, as text", "https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst", "zst"),
    # measurements
    ("weather.grib2", "weather: forecast, packed", "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.20261220/00/atmos/gfs.t00z.pgrb2.1p00.f000", ""),
    ("radar", "weather: radar", "https://unidata-nexrad-level2.s3.amazonaws.com/2023/05/20/KTLX/KTLX20230520_000153_V06", ""),
    ("goes.nc", "satellite: weather, HDF5", "https://noaa-goes16.s3.amazonaws.com/ABI-L2-CMIPC/2023/140/18/OR_ABI-L2-CMIPC-M6C01_G16_s20231401801173_e20231401803552_c20231401804055.nc", ""),
    ("waves.hdf5", "signal: gravity waves", "https://gwosc.org/eventapi/html/GWTC-1-confident/GW150914/v3/H-H1_GWOSC_4KHZ_R1-1126259447-32.hdf5", ""),
    ("sky.fits", "telescope: 32-bit floats", "https://data.sdss.org/sas/dr17/eboss/photoObj/frames/301/1000/1/frame-r-001000-1-0027.fits.bz2", "bz2"),
    ("star.fits", "telescope: table over time", "https://archive.stsci.edu/missions/kepler/lightcurves/0084/008462852/kplr008462852-2013098041711_llc.fits", ""),
    ("quake.mseed", "signal: earthquake",
     "https://service.iris.edu/fdsnws/dataselect/1/query?net=IU&sta=ANMO&loc=00&cha=BHZ&start=2010-02-27T06:30:00&end=2010-02-28T06:30:00", ""),
    ("quakes.geojson", "JSON: earthquakes", "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_month.geojson", ""),
    # maps, tables, networks, systems
    ("liechtenstein.pbf", "map: packed", "https://download.geofabrik.de/europe/liechtenstein-latest.osm.pbf", ""),
    ("countries.shp", "map: outlines", "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_0_countries.zip", "zip:.shp"),
    ("table.orc", "table: ORC", GH + "apache/orc/raw/main/examples/TestOrcFile.testSeek.orc", ""),
    ("wiki.sql", "database: dump as text", "https://dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-category.sql.gz", "gz"),
    ("traffic.pcap", "network: captured traffic", "https://s3.amazonaws.com/tcpreplay-pcap-files/smallFlows.pcap", ""),
    ("squeezenet.onnx", "neural network: float32 weights", GH + "onnx/models/raw/main/validated/vision/classification/squeezenet/model/squeezenet1.0-12.onnx", ""),
    ("stories.gguf", "neural network: 4-bit weights", "https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories15M-q4_0.gguf", ""),
    ("cirros.qcow2", "system: disk of a virtual machine", "https://download.cirros-cloud.net/0.6.2/cirros-0.6.2-x86_64-disk.img", ""),
    ("router.bin", "system: firmware",
     "https://downloads.openwrt.org/releases/23.05.3/targets/ath79/generic/openwrt-23.05.3-ath79-generic-tplink_archer-c7-v2-squashfs-sysupgrade.bin", ""),
    ("core.iso", "system: disc image", "http://tinycorelinux.net/15.x/x86/release/Core-current.iso", ""),
]


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(urllib.parse.quote(url, safe=":/?&=%+,@"), headers={"User-Agent": "compression-prototype"}), timeout=90, context=wide.tls_context()) as r:
        raw = r.read(MOST + 1)
    if len(raw) > MOST:
        raise ValueError("too long")
    return raw


def sample(raw: bytes) -> dict[str, bytes]:
    """Up to 8 files of each kind from 20 KB on, as an even choice by a fixed seed."""
    out = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        kinds: dict[str, list] = {}
        for m in z.infolist():
            if 20_000 <= m.file_size <= 20_000_000 and (e := re.search(r"\.([a-z0-9]{1,5})$", m.filename.lower())):
                kinds.setdefault(e[1], []).append(m)
        for kind, members in sorted(kinds.items()):
            for k, m in enumerate(random.Random(1).sample(members, min(8, len(members)))):
                out[f"{k}.{kind}"] = z.read(m)
    return out


def series(listing: str) -> tuple[bytes, int]:
    keys = sorted(re.findall(r"<Key>([^<&]+)</Key>", get(listing).decode()))
    base, out, took = listing.split("?")[0], io.BytesIO(), 0
    with tarfile.open(fileobj=out, mode="w", format=tarfile.USTAR_FORMAT) as t:
        for k in keys:
            data = get(base + urllib.parse.quote(k))
            info = tarfile.TarInfo(k.rsplit("/", 1)[-1])
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
            took += len(data)
    return out.getvalue(), took


def take(raw: bytes, how: str) -> bytes:
    if how == "gz":
        return gzip.GzipFile(fileobj=io.BytesIO(raw)).read(LONGEST)
    if how == "bz2":
        return bz2.BZ2File(io.BytesIO(raw)).read(LONGEST)
    if how == "zst":
        with tempfile.TemporaryFile(dir=DEV) as f:
            f.write(raw)
            f.seek(0)
            p = subprocess.Popen(["zstd", "-dcq"], stdin=f, stdout=subprocess.PIPE)
            data = p.stdout.read(LONGEST)
            p.kill()
            p.wait()
            return data
    if how.startswith("zip:"):
        with zipfile.ZipFile(io.BytesIO(raw)) as z, z.open(next(m for m in z.namelist() if m.lower().endswith(how[4:]))) as f:
            return f.read(LONGEST)
    return raw[:LONGEST]


def fetch() -> None:
    DEV.mkdir(parents=True, exist_ok=True)
    lock = dict(line.split()[::-1] for line in LOCK.read_text().splitlines()) if LOCK.exists() else {}
    loaded, failed = 0, []

    def keep(name: str, data: bytes) -> None:
        if not data or data[:15].lower().startswith((b"<!doctype html", b"<html")) and not name.endswith("html"):
            raise ValueError("nothing, or a page that says why")
        (DEV / name).mkdir(exist_ok=True)
        (DEV / name / "data").write_bytes(data)

    for name, _, url, how in FILES:
        if loaded >= IN_ALL:
            failed.append(f"{name}: 2 GB are used up")
        elif not any(p.name == name or how == "sample" and p.name.startswith(name + "-") for p in DEV.iterdir()):
            try:
                if how == "series":
                    data, took = series(url)
                    loaded += took
                    keep(name, data)
                    continue
                raw = get(url)
                loaded += len(raw)
                if how == "sample":
                    for k, data in sample(raw).items():
                        (DEV / f"{name}-{k}").mkdir(exist_ok=True)
                        (DEV / f"{name}-{k}" / "data").write_bytes(data)
                else:
                    keep(name, take(raw, how))
            except (OSError, StopIteration, ValueError, zipfile.BadZipFile, EOFError) as e:
                failed.append(f"{name}: {type(e).__name__} {str(e)[:80]}")
    for p in sorted(DEV.glob("*/data")):
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        if lock.setdefault(p.parent.name, digest) != digest:
            print(f"{p.parent.name}: isn't the file of dev_list.lock")
    LOCK.write_text("".join(f"{lock[n]}  {n}\n" for n in sorted(lock)))
    files = list(DEV.glob("*/data"))
    print(f"{len(files)} files, {sum(p.stat().st_size for p in files):,} bytes; {loaded:,} bytes fetched now")
    for f in failed:
        print("  not fetched:", f)


def mixed(words) -> np.ndarray:
    """One number for each four words of 8 bytes in a row, so equal strings of 32 bytes give equal ones."""
    return sum((w ^ w >> np.uint64(29)) * np.uint64(f) for w, f in zip(words, (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0xD6E8FEB86659FD93)))


def overlap() -> None:
    """Which share of each wide file's 32-byte strings, taken every 32 bytes, stands anywhere in one of these."""
    names, keys, owner = wide.names(), [], []
    for k, n in enumerate(names):
        a = np.frombuffer(wide.place(n).read_bytes(), np.uint8)
        a = a[:len(a) // 32 * 32].reshape(-1, 32)
        a = a[(np.diff(np.sort(a, axis=1), axis=1) > 0).sum(axis=1) >= 8]          # of at least nine different bytes
        keys.append(np.unique(mixed(a.copy().view("<u8").T)))
        owner.append(np.full(len(keys[-1]), k))
    count = [len(o) for o in owner]
    keys, owner = np.concatenate(keys), np.concatenate(owner)
    clean = True
    for p in sorted(DEV.glob("*/data")):
        b, seen = np.frombuffer(p.read_bytes(), np.uint8), []
        for o in range(8):
            v = b[o:o + (len(b) - o) // 8 * 8].view("<u8")
            if len(v) >= 4:
                seen.append(np.intersect1d(mixed((v[:-3], v[1:-2], v[2:-1], v[3:])), keys))
        shared = np.bincount(owner[np.isin(keys, np.concatenate(seen))], minlength=len(names)) if seen else np.zeros(len(names), int)
        for k in np.flatnonzero(shared):
            if shared[k] > max(3, 0.002 * count[k]):
                clean = False
                print(f"{p.parent.name:22} holds {shared[k]:7,} strings, {shared[k] / count[k]:6.2%} of {names[k]}", flush=True)
    print("nothing else is shared" if not clean else "nothing is shared")


if __name__ == "__main__":
    {"fetch": fetch, "overlap": overlap}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
