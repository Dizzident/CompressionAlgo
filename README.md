# CompressionAlgo

An exploration of building a compression engine in
[Rattle](https://github.com/anthropics/rattle), Anthropic's Rust-like language
with machine-checked contracts and proofs.

## The engine

There are three parts, all lossless:

| Part | What it is | State |
|---|---|---|
| **The fast engine**, [`prototype/fast/`](prototype/FINDINGS.md#a-fast-engine) | C, built for 100 MB/s each way. All results below are its | Works, and is well tested, but isn't proved |
| **The Python engine**, [`prototype/`](prototype/README.md) | Slow, for trying predictors quickly | Works. It met the first goal, below |
| **The Rattle engine**, [`engine/`](engine/README.md) | The final application: it is to do what the prototype does, with proofs | Started: a proved coder, a small proved compressor, and an application that packs and restores as the Python engine does, to the same size |

Most compressors use one method for everything. This one looks for the process that made the data:

1. **It tries ways to read the data** on small samples: as text, as tables of records, as columns of numbers, as rows of a picture, as sound, as
   program code, or as streams that were already zipped or packed as JPEG. It never looks at a file's name, type or header.
2. **It keeps the one that codes smallest**, with its settings: a row's length, a table's columns, a wave's recurrence, a formula between
   columns, or the habits of the program that zipped a stream.
3. **It codes only what that doesn't predict**, with adaptive arithmetic coding.
4. **It adds a checksum.** The decoder writes nothing if the result doesn't match.

Files of more than 48 MiB are cut into blocks of 32 MiB, and each goes through this by itself.

[The findings](prototype/FINDINGS.md) say which ideas worked on which data, and which didn't.

To use it, on Linux with gcc, libzstd and [uv](https://docs.astral.sh/uv/):

```sh
cd prototype
sh fast/fetch.sh                  # one library, at a fixed commit
uv run python fetch_corpus.py     # the 25 datasets that the benchmark needs
uv run python fast/bench.py       # builds fast/fast, and measures it
fast/fast c FILE PACKED           # compress
fast/fast c FILE PACKED 700M      # the same into parts of that size: PACKED.001, PACKED.002, ...
fast/fast d PACKED FILE           # restore, also from the parts
```

A file may be of any size. Restoring one needs room for it on the disk and no more than 2 GB of memory. If a part is missing or anything is damaged, it says so and leaves no file behind.

**There is no release yet, and the format still changes: an archive can only be restored by the version that made it.** So don't use it to keep anything. Versions up to commit cfc401f also have
faults by which some files don't come back at all ([what happened](prototype/FINDINGS.md#faults-that-the-benchmark-could-not-show)).

## How well it compresses

**New files are the fair test.** The engine was tuned on 25 datasets. So 101 other files were picked by kind, before any was measured, and are
only scored, never tuned on. There it makes files 30% smaller than bsc, the best of the fast compressors, and 37% smaller than zstd. That is about
two thirds of its lead on the 25. paq8px, the strongest compressor that we could run, takes about two minutes for each MiB, each way, and 4 GB of memory.
Against it:

- **In total ours are 0.6% larger, but that figure flatters us.** Two of the 100 files carry it: `kodim04.png`, a photo that is zipped inside, and `taxi.parquet`,
  whose columns are. paq8px gained next to nothing on either. Without those two, ours are 6.1% larger. The photo is also from the same series as two of the 25, and `taxi.parquet`
  once showed us a wrong choice of the engine, which was then mended, so neither is as new to the engine as the others.
- **A typical file is larger**: by 13% for the one in the middle, and 85 of 100 are.

**On whole files** (13 of them, 255 MB) it is 37% smaller than bsc and 10.2% larger than paq8px. It is far ahead on numbers (a star catalog 45% smaller, weather data 23%, MRI pictures 16%) and
far behind on programs and source code (up to 61% larger), where paq8px goes on learning for much longer ([the table](prototype/FINDINGS.md#whole-files-not-slices)).

- Each file is its first MiB at most. Ours and every fast compressor restored every file exactly. Of paq8px's, only those of the 25 datasets were restored.
- On one file, paper.pdf, paq8px was stopped after 52 minutes with 24 KB written. The file counts in every comparison but that one. The last change made it 17% smaller, which the comparison with paq8px therefore doesn't show
  ([how](prototype/FINDINGS.md#a-choice-that-is-checked-afterwards)).
- Sizes are with one thread for each file. With several, long files are coded in parts side by side: with 16 threads 20 of the 101 files get larger, and all of them together 0.6%.
- In the grids, bsc is the better of its two settings here, and "the best fast one" is the smallest of the five for that file.
- **Speed**: the [table below](#speed-for-each-kind-of-file) has it for each kind of file. It was measured while other programs kept the machine busy, and this machine has done twice as much in quieter minutes: 74 to 86 MB/s compressing and
  123 to 153 decompressing over all files, 16 threads at once. Compared at the same moment, the version before this one packs about 19% slower than commit cfc401f and unpacks 4% slower: that is the price of smaller files. This one takes another 2.5% of work to pack the 25 datasets, and none to unpack
  ([where the time goes](prototype/FINDINGS.md#what-the-smaller-files-cost-in-packing-time)). Files with zipped pictures in them take about twice as long as in that version, both ways.
- **Memory**: 2 GB are enough to restore a file of any size ([how](prototype/FINDINGS.md#files-of-any-size-in-2-gb-of-memory)). Where more is free, up to three quarters of it are used, both ways, to work on more blocks of a large file at once.
  A file of 1 MiB takes 14 to 75 MiB to compress on one thread and 13 to 30 to restore, and one PDF full of packed streams 230 and 161. The 13 whole files of 5 to 51 MB take up to 333 MiB to compress and 226 to restore on one thread, and 771 and 551 on 16.
  zstd and xz restore in much less, 14 and 53 MiB on the largest of them ([the tables](prototype/results/FAST.md#memory)).
- **JPEG pictures** get smaller by about a fifth: 21% over 50 larger ones. On 38 small ones of a system's manuals ours are 8.5% larger than paq8px's, which has a coder made for them; on 39 that load in several passes, for which it has none, ours are 18.9% smaller
  ([how](prototype/FINDINGS.md#pictures-from-cameras-and-the-web)).
- [`WIDE.md`](prototype/results/WIDE.md) has the new files by kind, [`FAST.md`](prototype/results/FAST.md) the speed on each dataset, and
  [`OPPONENTS.md`](prototype/results/OPPONENTS.md) the Python engine against paq8px.

<!-- grid: written by prototype/wide.py report -->

| | 101 new files, bytes | Ours against it | The 25 it was built on, bytes | Ours against it | Compress, MB/s | Decompress, MB/s |
|---|---:|---:|---:|---:|---:|---:|
| Original | 72,370,629 | | 24,442,398 | | | |
| **Ours** (fast engine) | **16,558,014** | | **4,896,157** | | 74-86 | 123-153 |
| paq8px -9L | 16,217,162 (without paper.pdf) | +0.6% | 5,917,203 | -17.3% | 0.008 | 0.008 |
| bsc -e2 -r -s | 23,582,179 | -29.8% | 8,807,352 | -44.4% | 142 | 192 |
| bsc -e2 | 23,830,819 | -30.5% | 8,945,396 | -45.3% | 175 | 197 |
| xz -9e | 24,713,660 | -33.0% | 9,532,108 | -48.6% | 41 | 742 |
| brotli -q 11 | 25,087,229 | -34.0% | 9,590,220 | -48.9% | 7 | 1,323 |
| bzip2 -9 | 25,446,547 | -34.9% | 9,530,876 | -48.6% | 165 | 348 |
| zstd -19 | 26,473,008 | -37.5% | 10,243,311 | -52.2% | 56 | 2,631 |

### Speed for each kind of file

In MB/s (millions of bytes of the original for each second), for the 126 files of the tables below, of up to 1 MiB each. "One at a time" is on one thread, "many at once" on 16. Measured by `wide.py speed` on a Ryzen 7 9800X3D, while other programs used it too (its load was 18 before and 34 at the end; ours alone make it 16).

| Kind of file | Files | Packed to | Compress, one at a time | Restore, one at a time | Compress, many at once | Restore, many at once |
|---|---:|---:|---:|---:|---:|---:|
| Text, books | 19 | 21% | 11 | 14 | 75 | 107 |
| Source code | 12 | 13% | 4.0 | 6.0 | 26 | 36 |
| JSON, YAML, XML, SVG | 7 | 8% | 13 | 30 | 83 | 211 |
| Logs | 6 | 5% | 10 | 16 | 64 | 105 |
| CSV and other tables as text | 10 | 8% | 7.7 | 9.7 | 53 | 71 |
| Databases, spreadsheets | 7 | 22% | 5.9 | 9.2 | 41 | 64 |
| Programs | 16 | 34% | 4.1 | 4.4 | 30 | 32 |
| Photos and pictures, not packed | 18 | 24% | 7.1 | 12 | 52 | 103 |
| Pictures, packed (PNG, JPEG) | 2 | 35% | 2.1 | 3.0 | 15 | 23 |
| Archives, documents (zip, tar.gz, PDF) | 5 | 36% | 1.8 | 3.7 | 11 | 26 |
| Sound | 7 | 34% | 7.6 | 13 | 54 | 85 |
| Measurements, signals | 8 | 24% | 12 | 24 | 75 | 169 |
| DNA, genes, proteins | 5 | 16% | 10 | 14 | 64 | 87 |
| 3D shapes, fonts, neural weights | 4 | 33% | 5.1 | 7.3 | 36 | 53 |
| **All** | 126 | 22% | 5.9 | 8.3 | 36 | 54 |

One large file, on 16 threads:

| File | What it is | Size, MB | Packed to | Compress, MB/s | Restore, MB/s |
|---|---|---:|---:|---:|---:|
| mozilla | executables (tar) | 51 | 18% | 18 | 22 |
| jena_climate.csv | table: weather CSV | 43 | 6% | 23 | 69 |
| webster | text: dictionary | 41 | 14% | 33 | 65 |
| nci | database: chemistry text | 34 | 3% | 32 | 107 |
| samba | source code (tar) | 22 | 12% | 15 | 19 |
| dickens | text: English | 10 | 20% | 22 | 47 |
| osdb | database: MySQL binary | 10 | 18% | 15 | 33 |
| mr | image: 16-bit MRI (DICOM) | 10 | 15% | 29 | 57 |
| x-ray | image: 12-bit X-ray | 8 | 41% | 36 | 47 |
| sao | floats: star catalog | 7 | 29% | 33 | 60 |
| reymont | document: PDF | 7 | 13% | 18 | 59 |
| ooffice | executable: DLL | 6 | 28% | 14 | 14 |
| xml | markup: XML | 5 | 6% | 18 | 21 |

### New files: 101 that the engine never saw while it was built

| File | What it is | Original | **Ours** | zstd | brotli | xz | bzip2 | bsc | paq8px | Ours against the best fast one | Ours against paq8px |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| kodim04.png | compressed: PNG | 637,432 | **217,045** | 637,463 | 637,437 | 635,660 | 637,432 | 630,604 | 617,261 | -65.6% | -64.8% |
| lua.tar.gz | compressed: tar.gz | 363,329 | **198,260** | 363,351 | 363,334 | 363,404 | 365,347 | 363,375 | 362,683 | -45.4% | -45.3% |
| taxi.parquet | table: Parquet | 1,048,576 | **644,675** | 1,045,566 | 1,048,581 | 1,047,804 | 1,052,637 | 1,047,270 | 1,024,836 | -38.3% | -37.1% |
| flask.tar | code: Python project (tar) | 1,048,576 | **303,894** | 510,128 | 502,966 | 509,004 | 518,571 | 497,304 | 444,046 | -38.9% | -31.6% |
| kodim19.ppm | picture: photo | 1,048,576 | **209,833** | 556,299 | 568,223 | 535,284 | 483,216 | 457,696 | 305,138 | -54.2% | -31.2% |
| kodim13.ppm | picture: photo | 1,048,576 | **298,570** | 727,573 | 750,808 | 708,444 | 665,729 | 628,164 | 428,243 | -52.5% | -30.3% |
| kodim07.ppm | picture: photo | 1,048,576 | **168,965** | 497,480 | 479,521 | 473,440 | 425,260 | 394,208 | 241,744 | -57.1% | -30.1% |
| piano.wav | sound: piano | 1,048,576 | **304,615** | 869,998 | 795,630 | 790,620 | 775,900 | 566,016 | 418,983 | -46.2% | -27.3% |
| air.nc | grid: netCDF air temperature | 1,048,576 | **297,532** | 596,979 | 570,992 | 542,092 | 419,803 | 400,730 | 336,131 | -25.8% | -11.5% |
| photo.jpg | compressed: JPEG | 9,022 | **7,753** | 8,782 | 8,731 | 8,868 | 9,220 | 9,058 | 8,579 | -11.2% | -9.6% |
| cacert.pem | base64: certificates | 228,633 | **109,236** | 124,016 | 122,090 | 124,420 | 130,152 | 126,972 | 114,233 | -10.5% | -4.4% |
| ripgrep.tar | code: Rust project (tar) | 1,048,576 | **73,269** | 126,979 | 116,542 | 120,660 | 124,619 | 115,470 | 76,548 | -36.5% | -4.3% |
| calgary-paper1 | Calgary: troff paper | 53,161 | **11,964** | 17,622 | 15,457 | 17,292 | 16,558 | 15,772 | 12,286 | -22.6% | -2.6% |
| example4d.nii | medical: functional MRI | 1,048,576 | **197,045** | 288,446 | 250,688 | 247,480 | 233,121 | 223,578 | 200,674 | -11.9% | -1.8% |
| anatomy.nii | medical: MRI volume | 68,002 | **51,549** | 61,856 | 56,793 | 58,856 | 58,432 | 57,730 | 52,380 | -9.2% | -1.6% |
| esc50-engine.wav | sound: engine | 441,044 | **182,909** | 358,611 | 309,805 | 326,344 | 292,008 | 261,226 | 179,343 | -30.0% | +2.0% |
| hubble.fits | telescope: FITS floats | 699,840 | **520,678** | 592,568 | 582,653 | 584,488 | 612,723 | 580,230 | 510,231 | -10.3% | +2.0% |
| speech.wav | sound: speech, 8 kHz | 538,014 | **269,905** | 412,990 | 347,603 | 367,152 | 352,923 | 317,614 | 264,429 | -15.0% | +2.1% |
| eeg.edf | signal: brain waves | 1,048,576 | **346,379** | 531,669 | 477,526 | 471,740 | 435,116 | 410,762 | 339,207 | -15.7% | +2.1% |
| minilm | neural network: float32 weights | 1,048,576 | **521,807** | 647,291 | 585,483 | 581,320 | 600,350 | 543,270 | 510,364 | -4.0% | +2.2% |
| calgary-progc | Calgary: C | 39,611 | **9,024** | 12,794 | 11,619 | 12,572 | 12,544 | 11,992 | 8,746 | -22.3% | +3.2% |
| busybox-armv7l | program: ELF armv7l | 1,048,576 | **405,759** | 569,028 | 520,948 | 497,872 | 577,973 | 529,332 | 391,205 | -18.5% | +3.7% |
| calgary-obj1 | Calgary: VAX object | 21,504 | **7,176** | 9,833 | 9,341 | 9,456 | 10,787 | 10,402 | 6,911 | -23.2% | +3.8% |
| simple.las | laser scan: LAS | 36,437 | **16,283** | 25,746 | 21,909 | 21,748 | 25,133 | 23,364 | 15,677 | -25.1% | +3.9% |
| calgary-bib | Calgary: bibliography | 111,261 | **20,447** | 31,940 | 28,380 | 30,604 | 27,467 | 26,002 | 19,506 | -21.4% | +4.8% |
| ct.dcm | medical: CT slice | 39,206 | **15,787** | 23,086 | 19,983 | 20,156 | 19,893 | 19,174 | 15,043 | -17.7% | +4.9% |
| yeast.fasta | DNA: yeast chromosome IV | 1,048,576 | **256,358** | 282,771 | 279,564 | 283,140 | 297,975 | 269,408 | 244,224 | -4.8% | +5.0% |
| wine.csv | CSV: measurements | 264,426 | **36,921** | 62,007 | 58,396 | 57,328 | 52,098 | 47,940 | 35,027 | -23.0% | +5.4% |
| euve.fits | telescope: FITS | 1,048,576 | **62,244** | 79,745 | 77,506 | 72,812 | 77,909 | 63,894 | 58,838 | -2.6% | +5.8% |
| calgary-book1 | Calgary: novel | 768,771 | **192,658** | 264,769 | 256,323 | 261,376 | 232,598 | 212,598 | 181,179 | -9.4% | +6.3% |
| kodim20.pgm | picture: gray photo | 393,231 | **140,974** | 196,004 | 179,612 | 173,020 | 177,541 | 163,516 | 132,502 | -13.8% | +6.4% |
| calgary-geo | Calgary: seismic floats | 102,400 | **44,443** | 63,055 | 52,915 | 53,168 | 56,921 | 53,954 | 41,759 | -16.0% | +6.4% |
| diamonds.csv | CSV: prices | 1,048,576 | **89,781** | 191,416 | 185,271 | 179,400 | 152,242 | 140,992 | 83,343 | -36.3% | +7.7% |
| organ.wav | sound: organ | 1,048,576 | **625,067** | 873,870 | 815,483 | 754,728 | 818,543 | 775,428 | 579,332 | -17.2% | +7.9% |
| quakes.csv | CSV: earthquakes | 833,523 | **125,630** | 223,050 | 215,706 | 213,836 | 188,156 | 176,638 | 116,177 | -28.9% | +8.1% |
| jq-macos-arm64 | program: Mach-O ARM64 | 807,984 | **160,750** | 248,030 | 228,283 | 214,852 | 305,256 | 248,046 | 148,442 | -25.2% | +8.3% |
| northwind.sqlite | database: SQLite | 1,048,576 | **286,635** | 364,394 | 342,190 | 341,772 | 363,576 | 341,842 | 264,135 | -16.1% | +8.5% |
| requests.whl | compressed: Python wheel | 62,574 | **33,038** | 60,778 | 60,577 | 61,500 | 61,698 | 61,434 | 30,352 | -45.5% | +8.8% |
| yeast.gb | gene record: GenBank | 294,650 | **42,424** | 58,847 | 52,196 | 53,708 | 53,334 | 50,402 | 38,765 | -15.8% | +9.4% |
| calgary-trans | Calgary: terminal session | 93,695 | **11,958** | 17,298 | 15,402 | 16,692 | 17,899 | 16,214 | 10,922 | -22.4% | +9.5% |
| fashion | pictures: clothes | 1,048,576 | **445,151** | 576,281 | 515,141 | 508,984 | 545,616 | 508,068 | 405,981 | -12.4% | +9.6% |
| covtype.csv | CSV: forest cover, whole numbers | 1,048,576 | **81,767** | 134,788 | 126,216 | 126,092 | 115,863 | 109,178 | 73,797 | -25.1% | +10.8% |
| calgary-news | Calgary: Usenet | 377,109 | **91,326** | 122,704 | 112,968 | 118,908 | 118,600 | 110,410 | 82,407 | -17.3% | +10.8% |
| log-BGL | log: supercomputer | 317,150 | **23,599** | 43,627 | 40,058 | 39,324 | 44,779 | 41,982 | 21,251 | -40.0% | +11.0% |
| adult.csv | CSV: census | 1,048,576 | **51,087** | 84,950 | 82,820 | 82,732 | 63,531 | 56,102 | 45,990 | -8.9% | +11.1% |
| calgary-progl | Calgary: Lisp | 71,646 | **10,378** | 15,157 | 14,003 | 14,968 | 15,579 | 14,682 | 9,327 | -25.9% | +11.3% |
| busybox-powerpc | program: ELF powerpc | 1,048,576 | **373,396** | 543,711 | 502,999 | 469,248 | 528,072 | 477,408 | 334,904 | -20.4% | +11.5% |
| calgary-book2 | Calgary: troff book | 610,856 | **125,886** | 173,853 | 165,262 | 169,864 | 157,443 | 145,334 | 112,695 | -13.4% | +11.7% |
| shakespeare | text: English plays | 1,048,576 | **249,586** | 333,818 | 327,153 | 330,280 | 296,209 | 264,862 | 223,094 | -5.8% | +11.9% |
| tiger.svg | SVG drawing | 68,630 | **14,853** | 20,670 | 19,658 | 19,972 | 20,453 | 18,854 | 13,228 | -21.2% | +12.3% |
| airports.csv | CSV: airports | 1,048,576 | **145,303** | 267,967 | 241,001 | 239,680 | 242,988 | 219,146 | 128,880 | -33.7% | +12.7% |
| log-HDFS | log: Hadoop | 287,848 | **28,892** | 42,811 | 41,027 | 42,348 | 42,132 | 40,324 | 25,620 | -28.4% | +12.8% |
| chinook.sql | SQL script | 611,447 | **62,369** | 117,435 | 105,065 | 102,088 | 131,209 | 109,440 | 55,130 | -38.9% | +13.1% |
| bunny.obj | 3D shape: text | 1,048,576 | **175,964** | 258,451 | 237,338 | 244,808 | 288,989 | 265,572 | 154,956 | -25.9% | +13.6% |
| quijote | text: Spanish | 1,048,576 | **242,547** | 313,611 | 309,513 | 310,888 | 286,572 | 252,628 | 213,465 | -4.0% | +13.6% |
| rgb.tif | satellite: GeoTIFF | 1,048,576 | **328,101** | 493,379 | 447,167 | 440,512 | 436,171 | 408,676 | 288,072 | -19.7% | +13.9% |
| busybox-sh4 | program: ELF sh4 | 1,048,576 | **546,822** | 680,626 | 645,655 | 634,832 | 670,826 | 625,345 | 477,999 | -12.6% | +14.4% |
| mnist | pictures: digits | 1,048,576 | **151,702** | 191,022 | 178,541 | 182,452 | 186,489 | 170,384 | 132,348 | -11.0% | +14.6% |
| enwik | text: Wikipedia XML | 1,048,576 | **229,833** | 312,752 | 293,057 | 302,792 | 294,143 | 265,536 | 200,390 | -13.4% | +14.7% |
| miserables | text: French | 690,645 | **166,915** | 216,212 | 212,953 | 213,860 | 191,608 | 174,208 | 144,820 | -4.2% | +15.3% |
| groel.pdb | protein structure: PDB | 1,048,576 | **80,582** | 167,010 | 154,455 | 141,516 | 168,356 | 147,524 | 69,868 | -43.1% | +15.3% |
| commedia | text: Italian verse | 606,220 | **156,140** | 195,017 | 192,403 | 192,760 | 169,179 | 156,126 | 135,170 | +0.0% | +15.5% |
| honglou | text: Chinese | 1,048,576 | **308,957** | 376,811 | 373,330 | 371,360 | 336,980 | 308,840 | 267,226 | +0.0% | +15.6% |
| faust | text: German verse | 198,615 | **56,859** | 70,658 | 69,298 | 69,664 | 61,280 | 56,826 | 48,943 | +0.1% | +16.2% |
| log-Linux | log: syslog | 216,485 | **6,039** | 11,330 | 10,253 | 10,004 | 14,236 | 12,228 | 5,150 | -39.6% | +17.3% |
| ecg.dat | signal: heart, packed 12-bit | 1,048,576 | **317,242** | 532,720 | 480,007 | 451,364 | 373,017 | 314,986 | 269,290 | +0.7% | +17.8% |
| redis.tar | code: C project (tar) | 1,048,576 | **125,918** | 182,872 | 174,024 | 177,536 | 181,849 | 165,732 | 106,857 | -24.0% | +17.8% |
| busybox-x86_64 | program: ELF x86_64 | 1,048,576 | **445,834** | 609,329 | 595,600 | 588,112 | 626,026 | 568,257 | 376,693 | -21.5% | +18.4% |
| busybox-i686 | program: ELF i686 | 996,488 | **428,387** | 584,760 | 569,220 | 560,968 | 608,365 | 545,842 | 361,539 | -21.5% | +18.5% |
| sql.wasm | program: WebAssembly | 613,426 | **215,818** | 272,824 | 262,591 | 258,080 | 273,370 | 243,302 | 179,763 | -11.3% | +20.1% |
| calgary-progp | Calgary: Pascal | 49,379 | **7,472** | 10,454 | 9,880 | 10,348 | 10,710 | 9,890 | 6,206 | -24.4% | +20.4% |
| roboto.ttf | font: TrueType | 515,100 | **166,307** | 223,645 | 206,888 | 202,272 | 239,448 | 208,652 | 137,889 | -17.8% | +20.6% |
| log-Windows | log: Windows | 285,433 | **5,150** | 9,147 | 7,533 | 8,524 | 9,798 | 9,126 | 4,227 | -31.6% | +21.8% |
| helmet.bin | 3D shape: glTF floats | 558,504 | **167,316** | 244,009 | 215,578 | 199,848 | 335,891 | 296,074 | 137,168 | -16.3% | +22.0% |
| spike.cif | protein structure: mmCIF | 1,048,576 | **64,799** | 155,624 | 137,133 | 129,016 | 186,710 | 150,916 | 52,899 | -49.8% | +22.5% |
| 7zr.exe | program: Windows x86 | 584,704 | **204,180** | 299,293 | 285,361 | 280,176 | 317,926 | 285,356 | 165,453 | -27.1% | +23.4% |
| bible | text: English Bible | 1,048,576 | **172,147** | 247,202 | 239,702 | 240,348 | 222,312 | 197,274 | 139,481 | -12.7% | +23.4% |
| busybox-mips | program: ELF mips | 1,048,576 | **316,172** | 436,556 | 406,674 | 375,880 | 432,243 | 383,186 | 255,618 | -15.9% | +23.7% |
| log-Android | log: phone | 279,076 | **9,053** | 16,430 | 15,300 | 15,384 | 16,701 | 16,256 | 7,304 | -40.8% | +23.9% |
| calgary-obj2 | Calgary: Mac object | 246,814 | **49,264** | 70,228 | 65,203 | 61,456 | 76,441 | 70,568 | 39,620 | -19.8% | +24.3% |
| log-Apache | log: web server | 171,239 | **3,074** | 7,165 | 6,705 | 6,744 | 7,119 | 6,886 | 2,455 | -54.2% | +25.2% |
| jq-windows | program: Windows x64 | 985,088 | **223,413** | 339,146 | 321,604 | 311,760 | 387,016 | 319,152 | 178,137 | -28.3% | +25.4% |
| gson.tar | code: Java project (tar) | 1,048,576 | **102,233** | 152,165 | 144,784 | 148,848 | 148,315 | 134,740 | 81,362 | -24.1% | +25.7% |
| words.txt | sorted word list | 1,048,576 | **126,956** | 234,158 | 227,309 | 225,800 | 322,669 | 285,056 | 100,580 | -43.8% | +26.2% |
| twitter.json | JSON: tweets | 631,515 | **24,909** | 37,707 | 33,339 | 34,100 | 34,267 | 31,814 | 19,573 | -21.7% | +27.3% |
| routes.csv | CSV: flight routes | 1,048,576 | **57,098** | 130,756 | 129,498 | 122,740 | 133,924 | 126,132 | 44,497 | -53.5% | +28.3% |
| bootstrap | code: CSS | 280,812 | **13,509** | 27,221 | 24,374 | 25,884 | 26,150 | 23,438 | 10,523 | -42.4% | +28.4% |
| srtm.hgt | heights: SRTM, 16-bit | 1,048,576 | **100,087** | 160,429 | 139,137 | 129,760 | 111,336 | 99,054 | 77,363 | +1.0% | +29.4% |
| world192 | text: CIA fact book | 1,048,576 | **162,492** | 230,722 | 214,105 | 221,136 | 212,627 | 184,738 | 125,445 | -12.0% | +29.5% |
| chinook.sqlite | database: SQLite | 1,048,576 | **141,736** | 317,567 | 262,206 | 238,812 | 368,119 | 293,550 | 109,012 | -40.6% | +30.0% |
| github-api.yaml | YAML: API description | 1,048,576 | **13,896** | 24,093 | 22,041 | 23,340 | 24,606 | 22,102 | 10,657 | -37.0% | +30.4% |
| kalevala | text: Finnish verse | 638,579 | **144,467** | 167,142 | 164,606 | 165,620 | 154,965 | 143,652 | 109,803 | +0.6% | +31.6% |
| three.min | code: minified JavaScript | 651,651 | **97,695** | 138,759 | 131,420 | 131,944 | 140,036 | 130,314 | 73,349 | -25.0% | +33.2% |
| covid.csv | CSV: cases by day | 1,048,576 | **90,198** | 150,293 | 126,089 | 125,620 | 196,341 | 178,636 | 66,335 | -28.2% | +36.0% |
| unicode.txt | table: Unicode characters | 1,048,576 | **50,154** | 123,946 | 112,879 | 108,264 | 144,829 | 120,866 | 36,636 | -53.7% | +36.9% |
| esc50-dog.wav | sound: dog | 441,044 | **18,357** | 25,494 | 22,027 | 24,568 | 25,770 | 23,330 | 13,278 | -16.7% | +38.3% |
| typescript | code: TypeScript compiler | 1,048,576 | **84,675** | 154,618 | 144,926 | 144,552 | 156,013 | 139,726 | 59,390 | -39.4% | +42.6% |
| guava.jar | program: Java archive | 1,048,576 | **336,472** | 986,060 | 981,802 | 993,652 | 991,425 | 984,964 | 219,380 | -65.7% | +53.4% |
| canada.json | JSON: map outlines | 1,048,576 | **157,789** | 208,683 | 209,927 | 186,380 | 192,239 | 176,470 | 96,290 | -10.6% | +63.9% |
| citm.json | JSON: concert catalog | 1,048,576 | **4,981** | 7,657 | 7,119 | 7,268 | 7,102 | 8,260 | 2,955 | -29.9% | +68.6% |
| paper.pdf | compressed: PDF paper | 1,048,576 | **235,470** | 555,355 | 550,837 | 553,508 | 584,909 | 569,312 | too slow | -57.3% |  |
| **All** | 101 files | 72,370,629 | **16,558,014** | 26,473,008 | 25,087,229 | 24,713,660 | 25,446,547 | 23,316,913 | 16,217,162 (without paper.pdf) | -27.4% | +0.6% |

### The 25 datasets that it was built on

| File | What it is | Original | **Ours** | zstd | brotli | xz | bzip2 | bsc | paq8px | Ours against the best fast one | Ours against paq8px |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| audio-noisy | audio: rain, fire, sea | 1,048,576 | **222,949** | 885,288 | 770,698 | 830,280 | 810,376 | 704,636 | 457,026 | -68.4% | -51.2% |
| sao | floats: star catalog | 1,048,576 | **299,762** | 732,079 | 674,615 | 650,276 | 717,160 | 679,014 | 541,232 | -53.9% | -44.6% |
| audio-tonal | audio: bells, siren, birds | 1,048,576 | **269,879** | 963,620 | 842,893 | 913,348 | 860,465 | 688,322 | 452,875 | -60.8% | -40.4% |
| dickens.zip | already compressed | 1,048,576 | **627,481** | 1,048,613 | 1,048,581 | 1,048,688 | 1,053,665 | 1,048,622 | 1,048,528 | -40.2% | -40.2% |
| weather-14ch | sensor: 14 int32 channels | 1,048,576 | **105,782** | 341,031 | 321,711 | 286,320 | 399,226 | 324,664 | 172,482 | -63.1% | -38.7% |
| jena.csv | table: weather CSV | 1,048,576 | **59,487** | 234,345 | 205,829 | 197,820 | 234,820 | 216,408 | 80,181 | -69.9% | -25.8% |
| kodim23 | image: RGB photo | 1,048,576 | **169,265** | 611,884 | 563,524 | 560,120 | 563,550 | 530,866 | 217,251 | -68.1% | -22.1% |
| kodim01 | image: RGB photo | 1,048,576 | **244,126** | 596,896 | 626,858 | 577,328 | 528,008 | 495,072 | 280,082 | -50.7% | -12.8% |
| osdb | database: MySQL binary | 1,048,576 | **194,276** | 343,458 | 312,387 | 314,072 | 300,815 | 259,964 | 216,998 | -25.3% | -10.5% |
| mr | image: 16-bit MRI (DICOM) | 1,048,576 | **161,590** | 302,150 | 271,989 | 264,592 | 229,405 | 217,434 | 179,744 | -25.7% | -10.1% |
| pressure-f64 | floats: measured, f64 | 1,048,576 | **78,712** | 203,705 | 175,935 | 160,556 | 117,382 | 103,474 | 82,609 | -23.9% | -4.7% |
| x-ray | image: 12-bit X-ray | 1,048,576 | **422,944** | 630,303 | 576,209 | 536,956 | 487,012 | 465,840 | 423,152 | -9.2% | -0.0% |
| temperature | sensor: int16 series | 841,102 | **312,080** | 533,394 | 463,417 | 435,268 | 384,902 | 357,762 | 308,801 | -12.8% | +1.1% |
| ecoli | DNA: E. coli genome | 1,048,576 | **253,738** | 261,596 | 258,569 | 273,716 | 282,604 | 256,754 | 246,578 | -1.2% | +2.9% |
| dickens | text: English | 1,048,576 | **219,872** | 313,519 | 305,265 | 310,240 | 285,604 | 252,422 | 201,434 | -12.9% | +9.2% |
| mozilla | executables (tar) | 1,048,576 | **275,809** | 640,566 | 635,440 | 641,444 | 664,085 | 650,096 | 244,176 | -56.6% | +13.0% |
| reymont | document: PDF | 1,048,576 | **144,100** | 231,506 | 228,207 | 226,704 | 196,068 | 171,036 | 119,263 | -15.7% | +20.8% |
| xml | markup: XML | 1,048,576 | **89,627** | 124,864 | 119,727 | 122,044 | 108,056 | 97,172 | 73,154 | -7.8% | +22.5% |
| sum | executable: SPARC | 38,240 | **8,235** | 11,111 | 10,144 | 9,500 | 12,909 | 11,748 | 6,469 | -13.3% | +27.3% |
| nci | database: chemistry text | 1,048,576 | **41,489** | 70,522 | 65,459 | 64,580 | 64,824 | 56,222 | 32,528 | -26.2% | +27.5% |
| samba | source code (tar) | 1,048,576 | **145,631** | 296,625 | 282,533 | 288,656 | 309,227 | 287,836 | 113,955 | -48.5% | +27.8% |
| ooffice | executable: DLL | 1,048,576 | **334,559** | 507,986 | 488,479 | 481,080 | 518,883 | 469,010 | 258,824 | -28.7% | +29.3% |
| ptt5 | image: 1-bit fax | 513,216 | **22,061** | 43,644 | 40,939 | 39,860 | 49,759 | 46,642 | 16,907 | -44.7% | +30.5% |
| webster | text: dictionary | 1,048,576 | **179,755** | 249,777 | 239,314 | 246,792 | 221,791 | 197,826 | 135,273 | -9.1% | +32.9% |
| kennedy.xls | spreadsheet: Excel | 1,029,744 | **12,948** | 64,829 | 61,498 | 51,868 | 130,280 | 72,902 | 7,681 | -75.0% | +68.6% |
| **All** | 25 files | 24,442,398 | **4,896,157** | 10,243,311 | 9,590,220 | 9,532,108 | 9,530,876 | 8,661,744 | 5,917,203 | -42.6% | -17.3% |
<!-- end of grid -->

## Lossless video

Goal 5 is new, and this is where it starts from. The engine codes a clip as one tall picture so far, and learns nothing from the frame before. That is enough to be the smallest on five of the 21 clips: three of the four in 4K, boats in a harbour, and trees against the sky.
Where little moves, as with a newsreader or in one of the drawn films, the best video format takes less than half of what ours takes. Ours is also too slow to deliver video of 576p and more. For scale: H.265 and AV1 at the quality of streaming services
took 0.4% to 4% of the raw size on five of these clips, but they aren't lossless then.

<!-- video: written by prototype/video.py report -->

Sizes in percent of the raw clip, so less is better. All of them are lossless, and every frame was compared. Speeds are on 8 threads of a Ryzen 7 9800X3D, whose load from other programs too was 17 to 36.

Clips that were only scored, and never tuned on:

| Clip | What it shows | Raw, MB | Ours | FFV1 | H.264 | H.265 | VP9 | AV1 | Ours against the best | Frames/s: needed | Ours restores |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| akiyo | a newsreader, 288p | 23 | **31.0%** | 27.4% | 12.5% | 12.2% | 13.6% | 12.7% | +154.3% | 30 | 254 |
| bus | a bus in traffic, 288p | 23 | **46.1%** | 49.0% | 42.4% | 41.2% | 41.4% | 40.0% | +15.3% | 30 | 186 |
| harbour | boats, 576p | 55 | **37.0%** | 39.0% | 43.8% | 44.6% | 42.5% | 41.2% | -5.1% | 60 | 48 |
| mobcal | a toy train and a calendar, 720p | 55 | **54.1%** | 56.6% | 46.8% | 46.1% | 48.6% | 44.9% | +20.7% | 50 | 24 |
| four_people | a video call, 720p | 55 | **31.4%** | 31.3% | 29.6% | 30.5% | 32.8% | 29.5% | +6.6% | 60 | 25 |
| ducks-422 | ducks on water, 720p, 4:2:2 | 55 | **52.0%** | 53.2% | 53.1% | 53.1% | 54.9% | 50.8% | +2.5% | 50 | 19 |
| blue_sky | trees against the sky, 1080p | 62 | **27.6%** | 29.5% | 29.9% | 29.8% | 35.4% | 28.5% | -2.9% | 25 | 9.9 |
| crowd_run | a crowd running, 1080p | 62 | **53.4%** | 55.5% | 51.1% | 51.3% | 57.1% | 50.6% | +5.4% | 50 | 15 |
| in_to_tree | a flight towards a tree, 1080p | 62 | **48.8%** | 51.2% | 47.6% | 47.5% | 51.5% | 46.0% | +6.1% | 50 | 16 |
| minecraft | a computer game, 1080p | 62 | **24.4%** | 21.3% | 20.9% | 23.1% | 31.0% | 27.5% | +16.5% | 60 | 13 |
| ducks-2160 | ducks on water, 4K | 100 | **56.9%** | 59.4% | 61.6% | 62.0% | 60.1% | 59.7% | -4.1% | 50 | 3.2 |
| boat-10bit | a boat, 4K, 10 bits | 106 | **29.7%** | 28.1% | 29.1% | 29.6% | 30.2% | not exact | +5.5% | 60 | 1.9 |
| bunny | drawn film with stereo sound, 360p | 85 | **36.0%** | 33.4% | 16.0% | 15.5% | 19.4% | 18.2% | +133.2% | 24 | 78 |
| **All** | | 806 | **40.8%** | 41.2% | 38.1% | 38.3% | 40.8% | – | **+11.3%** | | |

Clips that it may be tuned on:

| Clip | What it shows | Raw, MB | Ours | FFV1 | H.264 | H.265 | VP9 | AV1 | Ours against the best | Frames/s: needed | Ours restores |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| foreman | a face, 288p | 23 | **38.8%** | 38.7% | 33.8% | 33.5% | 35.0% | 33.7% | +15.7% | 30 | 207 |
| park_joy-720 | people running by a river, 720p | 55 | **49.3%** | 51.5% | 46.0% | 45.5% | 54.7% | 45.5% | +8.4% | 50 | 34 |
| park_joy-1080 | the same, 1080p | 62 | **46.3%** | 48.8% | 46.5% | 46.7% | 51.4% | 45.6% | +1.6% | 50 | 11 |
| park_joy-2160 | the same, 4K | 100 | **44.5%** | 45.9% | 47.3% | 48.2% | 48.6% | 45.9% | -3.0% | 50 | 2.5 |
| old_town-720 | a city from the air, 720p | 55 | **48.3%** | 50.2% | 44.7% | 44.5% | 50.0% | 43.2% | +11.6% | 50 | 25 |
| old_town-1080 | the same, 1080p | 62 | **50.8%** | 53.1% | 50.7% | 50.9% | 53.4% | 49.3% | +3.0% | 50 | 9.4 |
| old_town-2160 | the same, 4K | 100 | **55.3%** | 57.3% | 58.3% | 58.9% | 57.6% | 56.9% | -2.8% | 50 | 2.1 |
| sintel | drawn film with stereo sound, 545p | 76 | **7.8%** | 15.3% | – | – | 5.8% | not exact | +35.4% | 24 | 120 |
| **All** | | 533 | **42.9%** | 45.6% | – | – | 45.3% | – | **+2.7%** | | |

"Not exact": the format was asked for lossless, but some frames came out changed, so its size doesn't count. "–": it can't take the clip, as H.264 and H.265 want an even height, or a total would lack a clip. [`VIDEO.md`](prototype/results/VIDEO.md) has the speeds of all formats.
<!-- end of video -->

## How Rattle helped

Rattle refuses code that could misuse memory, and checks arithmetic that C lets overflow in silence. The first real piece to move there was the code
that restores zip-style streams (ZIP, gzip, PNG and PDF files hold them), because that is where new test files had just shown two bugs. The port,
1,350 lines of Rattle, found two more, which all tests and 92,000 made-up inputs had missed. Moving the arithmetic coder found a third, porting the last predictors of the Python engine another two there, and moving what reads large archives three more in the fast engine:

| What the port showed | How it was found | What fixing it did |
|---|---|---|
| The search for the nearest earlier match could find **the very string that it started from**, and took that for "no match". | On the port's first run on real files, Rattle stopped at a subtraction below zero. In C the same code went on in silence. | Streams of a packer that starts afresh now and then: 57,062 to 43,362 bytes, **24% smaller**. One PDF: 4.7% smaller. |
| The C code for new processors (AVX-512) and the one for others **made different choices** near the end of some blocks. | The port and the C decoder were compared on made-up streams. Where they differed, the C code was wrong. | A file packed on one kind of processor **couldn't be restored on the other**. Now it can. |
| Nobody knew **how many bytes the arithmetic coder can write**, so each caller left as much room as had always been enough. For the notes on pictures in zip-style streams it wasn't. | Porting the coder raised the question, and a file of 21 KB made for it answered it. | Such a file **crashed the packer**. Now every buffer gets longer when it has to. |
| In the Python engine's coder for pictures, all twelve predictions can be so far off that none counts, and the next line **divides by zero**. | By reading the C code line by line to write it in Rattle. | Packing such data (32-bit numbers with a few wild ones side by side) **crashed**. Now it works. |
| Two predictors used `cos`, `sin` and `pow`, which **round differently from one machine to another**. | Rattle's library makes no promise about their last bit, so the port had to do without them. | Such a file could have come back changed on another computer. Now both sides use sums and products alone. |
| A large archive says how much memory each of its blocks takes, and **no checksum covered that number**. | The port had to say what happens for every value that a field may have. | With a damaged one, restoring **could need more than the 2 GB** that we promise. Now it is refused. |
| Some ways of packing may hold another one, and **nothing counted how deep**. | By reading the C code to write it in Rattle. | A made-up file of 15 KB **crashed the program that restores**. Now there is one limit for all. |
| Restoring believed **any length up to 2^40 bytes**, though nothing over 1 GiB is ever packed at once. | The port had to give a limit for everything that it writes. | A made-up file of 1 MB **filled the memory** until the system stopped the program. Now it is refused at once. |

What Rattle guarantees by now:

- **The restoring code can't misuse memory, whatever it is given.** The build proves it. That rules out both of the bugs that the new files had
  shown: a write outside of a buffer, and a choice by memory that was never filled in, which had made some files impossible to restore.
- **The small order-1 compressor gives back every input.** `engine/order1` has the theorem.
- **The fast engine's arithmetic coder gives back what it was given,** whatever the predictor says, as long as both sides use the same one. That is
  proved for the Rattle version of it (`engine/coder64`), for any mix of its steps, and for whole numbers by themselves. The C version wrote the same bytes
  as the Rattle one in each of 1.8 billion made-up steps.
- **In a large archive, the blocks cover the file exactly once,** and no number in it leads outside of the data. A cut archive is always refused. That is proved for the Rattle version of the part that reads the archive (`engine/blocks`), which agrees
  with the C version on 100,000 made-up archives. What stands inside the blocks is being ported now.

What it doesn't:

- The fast engine is still C, so its predictors have no proof, and for its coder there is only the comparison. It gains the fixes. In a part that isn't ported, a C build with memory checks found one more
  fault on the same day: some small files of a rare kind didn't come back. That is fixed too, and is one more reason to port the rest.
- The restoring code can still stop with an error, and isn't yet proved to give the right bytes. It gives the same bytes as the C decoder on all 1,519
  zip-style streams in the 126 files above, and on thousands of made-up ones.
- Nothing is proved about speed, and proofs don't make files smaller. They only show where the code isn't doing what we meant.

## Goals

**Critical, before all others: whoever has the disk space for a file can restore it, in 2 GB of memory.** That holds for a file of any size, whole or split into parts. A change that breaks it isn't published.
Met by the fast engine, on Linux ([how](prototype/FINDINGS.md#files-of-any-size-in-2-gb-of-memory)): a file of 6.1 GB came back from five parts with 0.9 GB.

1. **Beat zip** on every kind of data. Met.
2. **One generic engine within 0.5% of the best specialist** (xz, zstd, brotli, 7-Zip's PPMd, FLAC, lossless JPEG XL) on every real-world dataset of
   the benchmark. Met by the Python engine, on 25 of 25 ([`SPECIALISTS.md`](prototype/results/SPECIALISTS.md)).
3. **100 MB/s each way, and 8% smaller than paq8px.** **Not met.** On the 25 datasets it is 17% smaller, though most of its lead is one zip file, a star
   catalog and two sound clips: without those it is 1.7% larger. On new files it is larger, as the tables above show. Unpacking many files at once is above 100 MB/s, and packing is at 74 to 86 while the machine is shared.
4. **The final application in Rattle**, which does what the prototype does. Started.
5. **The best lossless video compressor, fast enough to deliver video.** Uncompressed frames and sound go in as one file, and come back exactly and in real time. The marks are the lossless modes of FFV1, H.264, H.265, VP9 and AV1,
   with FLAC for the sound. Started: so far each frame is coded without a look at the one before ([where it stands](#lossless-video)).

No predictor may depend on a file's type, extension or format headers. Predictors describe general structure, such as grids, recurrences and records,
and the engine finds it.

## Setup

```sh
git clone --recurse-submodules --shallow-submodules <this repo>
```

The Rattle checkout takes about 1 GB of disk. The compiler has no prebuilt
release that we use here; it is bootstrapped from source:

- x86-64 Linux with AVX2, 32 GiB of memory, gcc, rustup
- [Bazelisk](https://bazel.build/install/bazelisk) installed as `bazel`
- four to six hours on 12 cores, according to Rattle's README

```sh
cd third_party/rattle/rattle
(cd ../antt && rustup target add x86_64-unknown-linux-musl)
./bootstrap.sh        # result: build/rattle
```

## Layout

| Path | Contents |
|---|---|
| `.claude/skills/rattle`, `.claude/skills/antt` | Agent skills copied unmodified from Rattle (Apache-2.0) |
| `third_party/rattle` | Rattle, as a pinned submodule |
| `engine/` | The engine in Rattle, with its proofs |
| `prototype/` | The Python and C engines, the benchmarks, and what we learned |

## Prior art to start from

Rattle ships a [verified zlib](third_party/rattle/rattle/examples/zlib/README.md)
whose contracts prove that decompressing a compressed stream returns the
original bytes.

Rattle is an unmaintained research preview and has not been security audited.

## Updating Rattle

```sh
git -C third_party/rattle fetch --depth 1 origin main
git -C third_party/rattle checkout FETCH_HEAD
rm -r .claude/skills/rattle .claude/skills/antt
cp -r third_party/rattle/skills/rattle third_party/rattle/skills/antt .claude/skills/
```

Commit the submodule and the skills together, so that they stay in step.
