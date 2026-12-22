"""Downloads the public test data into corpus/downloads, and pins each file's SHA-256 in corpus.lock.

The first download of a file records its hash. Later runs refuse a file whose hash differs.
"""

import hashlib
import ssl
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOWNLOADS = HERE / "corpus" / "downloads"
LOCK = HERE / "corpus.lock"

SILESIA = "https://raw.githubusercontent.com/MiloszKrajewski/SilesiaCorpus/master/{}.zip"
ESC50 = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/{}"

SOURCES = {
    **{f"silesia-{name}.zip": SILESIA.format(name) for name in
       ["dickens", "mozilla", "mr", "nci", "ooffice", "osdb", "reymont", "samba", "sao", "webster", "xml", "x-ray"]},
    "canterbury.zip": "https://github.com/kim-em/lean-zip-benchmark/archive/c0a635509312a94642fe616f8a750cae8ead3052.zip",
    "ecoli.fasta": "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_000913.3&rettype=fasta",
    "kodim23.png": "http://r0k.us/graphics/kodak/kodak/kodim23.png",
    "kodim01.png": "http://r0k.us/graphics/kodak/kodak/kodim01.png",
    # Held out: used only to check that tuning on the images above carries over.
    **{f"kodim{i:02}.png": f"http://r0k.us/graphics/kodak/kodak/kodim{i:02}.png" for i in (2, 3, 5)},
    "jena_climate.csv.zip": "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip",
    **{f"esc50-{name}": ESC50.format(name) for name in [
        "1-13571-A-46.wav", "1-31482-A-42.wav", "1-100038-A-14.wav",  # church bells, siren, birds
        "1-17367-A-10.wav", "1-17150-A-12.wav", "1-28135-A-11.wav",   # rain, fire, sea waves
    ]},
}


def tls_context() -> ssl.SSLContext:
    # Some Python builds (such as conda's) do not see the system's certificates, so add them.
    context = ssl.create_default_context()
    for bundle in ["/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt"]:
        if Path(bundle).exists():
            context.load_verify_locations(bundle)
    return context


def read_lock() -> dict[str, str]:
    if not LOCK.exists():
        return {}
    return dict(line.split()[::-1] for line in LOCK.read_text().splitlines() if line.strip())


def main() -> None:
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    lock = read_lock()
    context = tls_context()
    for name, url in SOURCES.items():
        target = DOWNLOADS / name
        if not target.exists():
            print(f"fetching {name}", flush=True)
            request = urllib.request.Request(url, headers={"User-Agent": "compression-prototype"})
            with urllib.request.urlopen(request, timeout=120, context=context) as response:
                data = response.read()
            partial = target.with_suffix(target.suffix + ".part")
            partial.write_bytes(data)
            partial.replace(target)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        if name in lock and lock[name] != digest:
            sys.exit(f"{name}: SHA-256 {digest} does not match corpus.lock")
        lock[name] = digest
    LOCK.write_text("".join(f"{lock[name]}  {name}\n" for name in sorted(lock)))
    print(f"{len(SOURCES)} files in {DOWNLOADS}")


if __name__ == "__main__":
    main()
