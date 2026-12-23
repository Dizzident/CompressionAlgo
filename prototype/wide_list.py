"""The files of the wide set: name, kind, address, and how to get the file out of what is fetched.

They were chosen by kind, before any was measured, to check that the engine isn't fitted to the 25 files it was built on. None was used to
tune, train or test it before. **Never tune on them.** A file may only leave the list if it can't be fetched any more, or if `wide.py overlap`
finds that it shares text with older data; both are decided before measuring.

How: "" as it is; "zip:NAME" a member; "gz" unpacked; "book" without the publisher's license; "tar.gz" unpacked to the tar; "ppm" a PNG as a PPM; "pgm" the same in gray.
"""

GH = "https://raw.githubusercontent.com/"
NPM = "https://cdn.jsdelivr.net/npm/"
BOOK = "https://www.gutenberg.org/cache/epub/{0}/pg{0}.txt"
NCBI = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db={}&id={}&rettype={}&retmode=text"
KODAK = "http://r0k.us/graphics/kodak/kodak/kodim{:02}.png"
BUSYBOX = "https://busybox.net/downloads/binaries/1.31.0-defconfig-multiarch-musl/busybox-{}"
JQ = "https://github.com/jqlang/jq/releases/download/jq-1.7.1/jq-{}"

FILES = [
    # text in natural languages
    ("quijote", "text: Spanish", BOOK.format(2000), "book"),
    ("miserables", "text: French", BOOK.format(17489), "book"),
    ("faust", "text: German verse", BOOK.format(2229), "book"),
    ("commedia", "text: Italian verse", BOOK.format(1012), "book"),
    ("honglou", "text: Chinese", BOOK.format(24264), "book"),
    ("kalevala", "text: Finnish verse", BOOK.format(7000), "book"),
    ("shakespeare", "text: English plays", BOOK.format(100), "book"),
    ("bible", "text: English Bible", BOOK.format(10), "book"),
    ("world192", "text: CIA fact book", BOOK.format(48), "book"),
    ("enwik", "text: Wikipedia XML", "http://mattmahoney.net/dc/enwik8.zip", "zip:enwik8"),
    # the Calgary corpus, but for pic, which is ptt5 of the benchmark
    *[(f"calgary-{n}", f"Calgary: {k}", "https://mattmahoney.net/dc/calgary.zip", f"zip:{n}") for n, k in [
        ("bib", "bibliography"), ("book1", "novel"), ("book2", "troff book"), ("geo", "seismic floats"), ("news", "Usenet"),
        ("obj1", "VAX object"), ("obj2", "Mac object"), ("paper1", "troff paper"), ("progc", "C"), ("progl", "Lisp"),
        ("progp", "Pascal"), ("trans", "terminal session")]],
    # source code and markup
    ("typescript", "code: TypeScript compiler", NPM + "typescript@5.4.5/lib/typescript.js", ""),
    ("three.min", "code: minified JavaScript", NPM + "three@0.158.0/build/three.min.js", ""),
    ("bootstrap", "code: CSS", NPM + "bootstrap@5.3.0/dist/css/bootstrap.css", ""),
    ("redis.tar", "code: C project (tar)", "https://github.com/redis/redis/archive/refs/tags/7.2.4.tar.gz", "tar.gz"),
    ("flask.tar", "code: Python project (tar)", "https://github.com/pallets/flask/archive/refs/tags/3.0.0.tar.gz", "tar.gz"),
    ("gson.tar", "code: Java project (tar)", "https://github.com/google/gson/archive/refs/tags/gson-parent-2.10.1.tar.gz", "tar.gz"),
    ("ripgrep.tar", "code: Rust project (tar)", "https://github.com/BurntSushi/ripgrep/archive/refs/tags/14.1.0.tar.gz", "tar.gz"),
    ("twitter.json", "JSON: tweets", GH + "simdjson/simdjson-data/master/jsonexamples/twitter.json", ""),
    ("canada.json", "JSON: map outlines", GH + "simdjson/simdjson-data/master/jsonexamples/canada.json", ""),
    ("citm.json", "JSON: concert catalog", GH + "simdjson/simdjson-data/master/jsonexamples/citm_catalog.json", ""),
    ("github-api.yaml", "YAML: API description", GH + "github/rest-api-description/main/descriptions/api.github.com/api.github.com.yaml", ""),
    ("chinook.sql", "SQL script", GH + "lerocha/chinook-database/v1.4.5/ChinookDatabase/DataSources/Chinook_Sqlite.sql", ""),
    ("tiger.svg", "SVG drawing", "https://upload.wikimedia.org/wikipedia/commons/f/fd/Ghostscript_Tiger.svg", ""),
    ("cacert.pem", "base64: certificates", "https://curl.se/ca/cacert-2024-07-02.pem", ""),
    # logs
    *[(f"log-{n}", f"log: {k}", GH + f"logpai/loghub/master/{n}/{n}_2k.log", "") for n, k in [
        ("Apache", "web server"), ("HDFS", "Hadoop"), ("Linux", "syslog"), ("Android", "phone"), ("BGL", "supercomputer"), ("Windows", "Windows")]],
    # tables as text
    ("adult.csv", "CSV: census", "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data", ""),
    ("covtype.csv", "CSV: forest cover, whole numbers", "https://archive.ics.uci.edu/ml/machine-learning-databases/covtype/covtype.data.gz", "gz"),
    ("wine.csv", "CSV: measurements", "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv", ""),
    ("diamonds.csv", "CSV: prices", GH + "mwaskom/seaborn-data/master/diamonds.csv", ""),
    ("routes.csv", "CSV: flight routes", GH + "jpatokal/openflights/master/data/routes.dat", ""),
    ("airports.csv", "CSV: airports", GH + "jpatokal/openflights/master/data/airports.dat", ""),
    ("quakes.csv", "CSV: earthquakes", GH + "plotly/datasets/master/earthquakes-23k.csv", ""),
    ("covid.csv", "CSV: cases by day", GH + "CSSEGISandData/COVID-19/master/csse_covid_19_data/csse_covid_19_time_series/time_series_covid19_deaths_global.csv", ""),
    ("unicode.txt", "table: Unicode characters", "https://www.unicode.org/Public/15.0.0/ucd/UnicodeData.txt", ""),
    ("words.txt", "sorted word list", GH + "dwyl/english-words/master/words_alpha.txt", ""),
    # databases and office files
    ("chinook.sqlite", "database: SQLite", "https://github.com/lerocha/chinook-database/raw/v1.4.5/ChinookDatabase/DataSources/Chinook_Sqlite.sqlite", ""),
    ("northwind.sqlite", "database: SQLite", "https://github.com/jpwhite3/northwind-SQLite3/raw/main/dist/northwind.db", ""),
    ("taxi.parquet", "table: Parquet", "https://d37ci6vzurychx.cloudfront.net/trip-data/green_tripdata_2023-01.parquet", ""),
    ("air.nc", "grid: netCDF air temperature", "https://github.com/pydata/xarray-data/raw/master/air_temperature.nc", ""),
    # programs
    *[(f"busybox-{a}", f"program: ELF {a}", BUSYBOX.format(a), "") for a in ["x86_64", "i686", "armv7l", "mips", "powerpc", "sh4"]],
    ("jq-macos-arm64", "program: Mach-O ARM64", JQ.format("macos-arm64"), ""),
    ("jq-windows", "program: Windows x64", JQ.format("windows-amd64.exe"), ""),
    ("7zr.exe", "program: Windows x86", "https://github.com/ip7z/7zip/releases/download/23.01/7zr.exe", ""),
    ("sql.wasm", "program: WebAssembly", NPM + "sql.js@1.8.0/dist/sql-wasm.wasm", ""),
    ("guava.jar", "program: Java archive", "https://repo1.maven.org/maven2/com/google/guava/guava/31.1-jre/guava-31.1-jre.jar", ""),
    # pictures
    *[(f"kodim{i:02}.ppm", "picture: photo", KODAK.format(i), "ppm") for i in (7, 13, 19)],
    ("kodim20.pgm", "picture: gray photo", KODAK.format(20), "pgm"),
    ("mnist", "pictures: digits", "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz", "gz"),
    ("fashion", "pictures: clothes", GH + "zalandoresearch/fashion-mnist/master/data/fashion/t10k-images-idx3-ubyte.gz", "gz"),
    ("srtm.hgt", "heights: SRTM, 16-bit", "https://s3.amazonaws.com/elevation-tiles-prod/skadi/N37/N37W122.hgt.gz", "gz"),
    ("rgb.tif", "satellite: GeoTIFF", "https://github.com/rasterio/rasterio/raw/main/tests/data/RGB.byte.tif", ""),
    ("hubble.fits", "telescope: FITS floats", "https://fits.gsfc.nasa.gov/samples/WFPC2u5780205r_c0fx.fits", ""),
    ("euve.fits", "telescope: FITS", "https://fits.gsfc.nasa.gov/samples/EUVEngc4151imgx.fits", ""),
    ("ct.dcm", "medical: CT slice", "https://github.com/pydicom/pydicom/raw/v2.4.4/pydicom/data/test_files/CT_small.dcm", ""),
    ("anatomy.nii", "medical: MRI volume", "https://github.com/nipy/nibabel/raw/master/nibabel/tests/data/anatomical.nii", ""),
    ("example4d.nii", "medical: functional MRI", "https://github.com/nipy/nibabel/raw/master/nibabel/tests/data/example4d.nii.gz", "gz"),
    # sound and signals
    ("speech.wav", "sound: speech, 8 kHz", "https://www.voiptroubleshooter.com/open_speech/american/OSR_us_000_0010_8k.wav", ""),
    ("piano.wav", "sound: piano", "https://www.kozco.com/tech/piano2.wav", ""),
    ("organ.wav", "sound: organ", "https://www.kozco.com/tech/organfinale.wav", ""),
    ("esc50-dog.wav", "sound: dog", GH + "karolpiczak/ESC-50/master/audio/1-100032-A-0.wav", ""),
    ("esc50-engine.wav", "sound: engine", GH + "karolpiczak/ESC-50/master/audio/1-18527-A-44.wav", ""),
    ("ecg.dat", "signal: heart, packed 12-bit", "https://physionet.org/files/mitdb/1.0.0/100.dat", ""),
    ("eeg.edf", "signal: brain waves", "https://physionet.org/files/eegmmidb/1.0.0/S001/S001R01.edf", ""),
    # biology and chemistry
    ("yeast.fasta", "DNA: yeast chromosome IV", NCBI.format("nuccore", "NC_001136.10", "fasta"), ""),
    ("yeast.gb", "gene record: GenBank", NCBI.format("nuccore", "NC_001133.9", "gb"), ""),
    ("groel.pdb", "protein structure: PDB", "https://files.rcsb.org/download/1AON.pdb", ""),
    ("spike.cif", "protein structure: mmCIF", "https://files.rcsb.org/download/6VXX.cif", ""),
    # shapes, fonts, models
    ("bunny.obj", "3D shape: text", GH + "alecjacobson/common-3d-test-models/master/data/stanford-bunny.obj", ""),
    ("helmet.bin", "3D shape: glTF floats", GH + "KhronosGroup/glTF-Sample-Models/main/2.0/DamagedHelmet/glTF/DamagedHelmet.bin", ""),
    ("simple.las", "laser scan: LAS", "https://github.com/laspy/laspy/raw/master/tests/data/simple.las", ""),
    ("roboto.ttf", "font: TrueType", "https://github.com/googlefonts/roboto/raw/main/src/hinted/Roboto-Regular.ttf", ""),
    ("minilm", "neural network: float32 weights", "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/model.safetensors", ""),
    # already compressed
    ("kodim04.png", "compressed: PNG", KODAK.format(4), ""),
    ("photo.jpg", "compressed: JPEG", "https://upload.wikimedia.org/wikipedia/commons/a/a9/Example.jpg", ""),
    ("paper.pdf", "compressed: PDF paper", "https://arxiv.org/pdf/1706.03762v5", ""),
    ("lua.tar.gz", "compressed: tar.gz", "https://www.lua.org/ftp/lua-5.4.6.tar.gz", ""),
    ("requests.whl", "compressed: Python wheel", "https://files.pythonhosted.org/packages/py3/r/requests/requests-2.31.0-py3-none-any.whl", ""),
]
