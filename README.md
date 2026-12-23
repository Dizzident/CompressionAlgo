# CompressionAlgo

An exploration of building a compression engine in
[Rattle](https://github.com/anthropics/rattle), Anthropic's Rust-like language
with machine-checked contracts and proofs.

## The engine

There are three parts, all lossless:

| Part | What it is | State |
|---|---|---|
| **The fast engine**, [`prototype/fast/`](prototype/FINDINGS.md#a-fast-engine) | C, built for 100 MB/s each way. All results below are its | Works, and is well tested, but isn't proved |
| **The Python engine**, [`prototype/`](prototype/README.md) | Slow, for trying models quickly | Works. It met the first goal, below |
| **The Rattle engine**, [`engine/`](engine/README.md) | The final application: it is to do what the prototype does, with proofs | Started: a proved coder, a small proved compressor, and an application that restores what the Python engine packed with 13 of its 16 models |

Most compressors use one method for everything. This one looks for the process that made the data:

1. **It tries ways to read the data** on small samples: as text, as tables of records, as columns of numbers, as rows of a picture, as sound, as
   program code, or as streams that were already zipped. It never looks at a file's name, type or header.
2. **It keeps the one that codes smallest**, with its settings: a row's length, a table's columns, a wave's recurrence, a formula between
   columns, or the habits of the program that zipped a stream.
3. **It codes only what that doesn't predict**, with adaptive arithmetic coding.
4. **It adds a checksum.** The decoder writes nothing if the result doesn't match.

[The findings](prototype/FINDINGS.md) say which ideas worked on which data, and which didn't.

To use it, on Linux with gcc, libzstd and [uv](https://docs.astral.sh/uv/):

```sh
cd prototype
sh fast/fetch.sh                  # one library, at a fixed commit
uv run python fetch_corpus.py     # the 25 datasets that the benchmark needs
uv run python fast/bench.py       # builds fast/fast, and measures it
fast/fast c FILE PACKED           # compress
fast/fast d PACKED FILE           # restore
```

Don't use versions up to commit 61cd26c: some files don't come back from them
([what happened](prototype/FINDINGS.md#faults-that-the-benchmark-could-not-show)). This one can't read what they wrote.

## How well it compresses

**New files are the fair test.** The engine was tuned on 25 datasets. So 101 other files were picked by kind, before any was measured, and are
only scored, never tuned on. There it makes files 20% smaller than bsc, the best of the fast compressors, and 29% smaller than zstd. That is about half
of its lead on the 25. And paq8px, the strongest compressor that we could run, is ahead: ours are 14.7% larger, and larger on 92 of 100 files. paq8px takes about two
minutes for each MiB, each way, and 4 GB of memory.

- Each file is its first MiB at most. Ours and every fast compressor restored every file exactly. Of paq8px's, only those of the 25 datasets were restored.
- On one file, paper.pdf, paq8px was stopped after 52 minutes with 24 KB written. The file counts in every comparison but that one.
- In the grids, bsc is the better of its two settings here, and "the best fast one" is the smallest of the five for that file.
- Speeds are for many files at once on 16 threads of a Ryzen 7 9800X3D, while other programs took about a third of it. With three quarters
  of the machine or more, ours reaches 103 to 118 MB/s compressing and 156 to 172 decompressing. One file on one thread runs at 5 to 50 MB/s.
- [`WIDE.md`](prototype/results/WIDE.md) has the new files by kind, [`FAST.md`](prototype/results/FAST.md) the speed on each dataset, and
  [`OPPONENTS.md`](prototype/results/OPPONENTS.md) the Python engine against paq8px.

<!-- grid: written by prototype/wide.py report -->

| | 101 new files, bytes | Ours against it | The 25 it was built on, bytes | Ours against it | Compress, MB/s | Decompress, MB/s |
|---|---:|---:|---:|---:|---:|---:|
| Original | 72,370,629 | | 24,442,398 | | | |
| **Ours** (fast engine) | **18,896,788** | | **4,978,251** | | 82-88 | 118-120 |
| paq8px -9L | 16,217,162 (without paper.pdf) | +14.7% | 5,917,203 | -15.9% | 0.008 | 0.008 |
| bsc -e2 -r -s | 23,582,179 | -19.9% | 8,807,352 | -43.5% | 142 | 192 |
| bsc -e2 | 23,830,819 | -20.7% | 8,945,396 | -44.3% | 175 | 197 |
| xz -9e | 24,713,660 | -23.5% | 9,532,108 | -47.8% | 41 | 742 |
| brotli -q 11 | 25,087,229 | -24.7% | 9,590,220 | -48.1% | 7 | 1,323 |
| bzip2 -9 | 25,446,547 | -25.7% | 9,530,876 | -47.8% | 165 | 348 |
| zstd -19 | 26,473,008 | -28.6% | 10,243,311 | -51.4% | 56 | 2,631 |

### New files: 101 that the engine never saw while it was built

| File | What it is | Original | **Ours** | zstd | brotli | xz | bzip2 | bsc | paq8px | Ours against the best fast one | Ours against paq8px |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lua.tar.gz | compressed: tar.gz | 363,329 | **220,378** | 363,351 | 363,334 | 363,404 | 365,347 | 363,375 | 362,683 | -39.3% | -39.2% |
| kodim19.ppm | picture: photo | 1,048,576 | **211,129** | 556,299 | 568,223 | 535,284 | 483,216 | 457,696 | 305,138 | -53.9% | -30.8% |
| taxi.parquet | table: Parquet | 1,048,576 | **711,323** | 1,045,566 | 1,048,581 | 1,047,804 | 1,052,637 | 1,047,270 | 1,024,836 | -32.0% | -30.6% |
| kodim07.ppm | picture: photo | 1,048,576 | **168,860** | 497,480 | 479,521 | 473,440 | 425,260 | 394,208 | 241,744 | -57.2% | -30.1% |
| kodim13.ppm | picture: photo | 1,048,576 | **302,756** | 727,573 | 750,808 | 708,444 | 665,729 | 628,164 | 428,243 | -51.8% | -29.3% |
| piano.wav | sound: piano | 1,048,576 | **304,989** | 869,998 | 795,630 | 790,620 | 775,900 | 566,016 | 418,983 | -46.1% | -27.2% |
| kodim04.png | compressed: PNG | 637,432 | **559,751** | 637,463 | 637,437 | 635,660 | 637,432 | 630,604 | 617,261 | -11.2% | -9.3% |
| flask.tar | code: Python project (tar) | 1,048,576 | **439,732** | 510,128 | 502,966 | 509,004 | 518,571 | 497,304 | 444,046 | -11.6% | -1.0% |
| example4d.nii | medical: functional MRI | 1,048,576 | **202,257** | 288,446 | 250,688 | 247,480 | 233,121 | 223,578 | 200,674 | -9.5% | +0.8% |
| calgary-paper1 | Calgary: troff paper | 53,161 | **12,444** | 17,622 | 15,457 | 17,292 | 16,558 | 15,772 | 12,286 | -19.5% | +1.3% |
| speech.wav | sound: speech, 8 kHz | 538,014 | **269,897** | 412,990 | 347,603 | 367,152 | 352,923 | 317,614 | 264,429 | -15.0% | +2.1% |
| esc50-engine.wav | sound: engine | 441,044 | **183,179** | 358,611 | 309,805 | 326,344 | 292,008 | 261,226 | 179,343 | -29.9% | +2.1% |
| photo.jpg | compressed: JPEG | 9,022 | **8,874** | 8,782 | 8,731 | 8,868 | 9,220 | 9,058 | 8,579 | +1.6% | +3.4% |
| ct.dcm | medical: CT slice | 39,206 | **15,696** | 23,086 | 19,983 | 20,156 | 19,893 | 19,174 | 15,043 | -18.1% | +4.3% |
| anatomy.nii | medical: MRI volume | 68,002 | **54,748** | 61,856 | 56,793 | 58,856 | 58,432 | 57,730 | 52,380 | -3.6% | +4.5% |
| eeg.edf | signal: brain waves | 1,048,576 | **355,032** | 531,669 | 477,526 | 471,740 | 435,116 | 410,762 | 339,207 | -13.6% | +4.7% |
| yeast.fasta | DNA: yeast chromosome IV | 1,048,576 | **256,358** | 282,771 | 279,564 | 283,140 | 297,975 | 269,408 | 244,224 | -4.8% | +5.0% |
| calgary-book1 | Calgary: novel | 768,771 | **192,658** | 264,769 | 256,323 | 261,376 | 232,598 | 212,598 | 181,179 | -9.4% | +6.3% |
| calgary-obj1 | Calgary: VAX object | 21,504 | **7,391** | 9,833 | 9,341 | 9,456 | 10,787 | 10,402 | 6,911 | -20.9% | +6.9% |
| euve.fits | telescope: FITS | 1,048,576 | **62,999** | 79,745 | 77,506 | 72,812 | 77,909 | 63,894 | 58,838 | -1.4% | +7.1% |
| hubble.fits | telescope: FITS floats | 699,840 | **547,637** | 592,568 | 582,653 | 584,488 | 612,723 | 580,230 | 510,231 | -5.6% | +7.3% |
| cacert.pem | base64: certificates | 228,633 | **124,875** | 124,016 | 122,090 | 124,420 | 130,152 | 126,972 | 114,233 | +2.3% | +9.3% |
| simple.las | laser scan: LAS | 36,437 | **17,158** | 25,746 | 21,909 | 21,748 | 25,133 | 23,364 | 15,677 | -21.1% | +9.4% |
| minilm | neural network: float32 weights | 1,048,576 | **564,572** | 647,291 | 585,483 | 581,320 | 600,350 | 543,270 | 510,364 | +3.9% | +10.6% |
| calgary-geo | Calgary: seismic floats | 102,400 | **46,637** | 63,055 | 52,915 | 53,168 | 56,921 | 53,954 | 41,759 | -11.9% | +11.7% |
| shakespeare | text: English plays | 1,048,576 | **249,586** | 333,818 | 327,153 | 330,280 | 296,209 | 264,862 | 223,094 | -5.8% | +11.9% |
| calgary-bib | Calgary: bibliography | 111,261 | **21,890** | 31,940 | 28,380 | 30,604 | 27,467 | 26,002 | 19,506 | -15.8% | +12.2% |
| calgary-progc | Calgary: C | 39,611 | **9,832** | 12,794 | 11,619 | 12,572 | 12,544 | 11,992 | 8,746 | -15.4% | +12.4% |
| quijote | text: Spanish | 1,048,576 | **242,547** | 313,611 | 309,513 | 310,888 | 286,572 | 252,628 | 213,465 | -4.0% | +13.6% |
| organ.wav | sound: organ | 1,048,576 | **663,057** | 873,870 | 815,483 | 754,728 | 818,543 | 775,428 | 579,332 | -12.1% | +14.5% |
| kodim20.pgm | picture: gray photo | 393,231 | **152,608** | 196,004 | 179,612 | 173,020 | 177,541 | 163,516 | 132,502 | -6.7% | +15.2% |
| miserables | text: French | 690,645 | **166,915** | 216,212 | 212,953 | 213,860 | 191,608 | 174,208 | 144,820 | -4.2% | +15.3% |
| commedia | text: Italian verse | 606,220 | **156,140** | 195,017 | 192,403 | 192,760 | 169,179 | 156,126 | 135,170 | +0.0% | +15.5% |
| honglou | text: Chinese | 1,048,576 | **308,957** | 376,811 | 373,330 | 371,360 | 336,980 | 308,840 | 267,226 | +0.0% | +15.6% |
| calgary-book2 | Calgary: troff book | 610,856 | **130,716** | 173,853 | 165,262 | 169,864 | 157,443 | 145,334 | 112,695 | -10.1% | +16.0% |
| faust | text: German verse | 198,615 | **56,859** | 70,658 | 69,298 | 69,664 | 61,280 | 56,826 | 48,943 | +0.1% | +16.2% |
| calgary-news | Calgary: Usenet | 377,109 | **96,146** | 122,704 | 112,968 | 118,908 | 118,600 | 110,410 | 82,407 | -12.9% | +16.7% |
| fashion | pictures: clothes | 1,048,576 | **479,799** | 576,281 | 515,141 | 508,984 | 545,616 | 508,068 | 405,981 | -5.6% | +18.2% |
| ecg.dat | signal: heart, packed 12-bit | 1,048,576 | **319,962** | 532,720 | 480,007 | 451,364 | 373,017 | 314,986 | 269,290 | +1.6% | +18.8% |
| yeast.gb | gene record: GenBank | 294,650 | **46,452** | 58,847 | 52,196 | 53,708 | 53,334 | 50,402 | 38,765 | -7.8% | +19.8% |
| calgary-trans | Calgary: terminal session | 93,695 | **13,099** | 17,298 | 15,402 | 16,692 | 17,899 | 16,214 | 10,922 | -15.0% | +19.9% |
| requests.whl | compressed: Python wheel | 62,574 | **36,427** | 60,778 | 60,577 | 61,500 | 61,698 | 61,434 | 30,352 | -39.9% | +20.0% |
| tiger.svg | SVG drawing | 68,630 | **15,995** | 20,670 | 19,658 | 19,972 | 20,453 | 18,854 | 13,228 | -15.2% | +20.9% |
| busybox-i686 | program: ELF i686 | 996,488 | **438,152** | 584,760 | 569,220 | 560,968 | 608,365 | 545,842 | 361,539 | -19.7% | +21.2% |
| busybox-x86_64 | program: ELF x86_64 | 1,048,576 | **456,901** | 609,329 | 595,600 | 588,112 | 626,026 | 568,257 | 376,693 | -19.6% | +21.3% |
| bible | text: English Bible | 1,048,576 | **172,147** | 247,202 | 239,702 | 240,348 | 222,312 | 197,274 | 139,481 | -12.7% | +23.4% |
| bunny.obj | 3D shape: text | 1,048,576 | **191,711** | 258,451 | 237,338 | 244,808 | 288,989 | 265,572 | 154,956 | -19.2% | +23.7% |
| calgary-progl | Calgary: Lisp | 71,646 | **11,663** | 15,157 | 14,003 | 14,968 | 15,579 | 14,682 | 9,327 | -16.7% | +25.0% |
| roboto.ttf | font: TrueType | 515,100 | **174,182** | 223,645 | 206,888 | 202,272 | 239,448 | 208,652 | 137,889 | -13.9% | +26.3% |
| enwik | text: Wikipedia XML | 1,048,576 | **253,863** | 312,752 | 293,057 | 302,792 | 294,143 | 265,536 | 200,390 | -4.4% | +26.7% |
| 7zr.exe | program: Windows x86 | 584,704 | **210,131** | 299,293 | 285,361 | 280,176 | 317,926 | 285,356 | 165,453 | -25.0% | +27.0% |
| mnist | pictures: digits | 1,048,576 | **168,579** | 191,022 | 178,541 | 182,452 | 186,489 | 170,384 | 132,348 | -1.1% | +27.4% |
| adult.csv | CSV: census | 1,048,576 | **58,964** | 84,950 | 82,820 | 82,732 | 63,531 | 56,102 | 45,990 | +5.1% | +28.2% |
| ripgrep.tar | code: Rust project (tar) | 1,048,576 | **98,725** | 126,979 | 116,542 | 120,660 | 124,619 | 115,470 | 76,548 | -14.5% | +29.0% |
| northwind.sqlite | database: SQLite | 1,048,576 | **341,656** | 364,394 | 342,190 | 341,772 | 363,576 | 341,842 | 264,135 | -0.0% | +29.3% |
| srtm.hgt | heights: SRTM, 16-bit | 1,048,576 | **100,087** | 160,429 | 139,137 | 129,760 | 111,336 | 99,054 | 77,363 | +1.0% | +29.4% |
| redis.tar | code: C project (tar) | 1,048,576 | **138,447** | 182,872 | 174,024 | 177,536 | 181,849 | 165,732 | 106,857 | -16.5% | +29.6% |
| wine.csv | CSV: measurements | 264,426 | **45,642** | 62,007 | 58,396 | 57,328 | 52,098 | 47,940 | 35,027 | -4.8% | +30.3% |
| jq-macos-arm64 | program: Mach-O ARM64 | 807,984 | **193,702** | 248,030 | 228,283 | 214,852 | 305,256 | 248,046 | 148,442 | -9.8% | +30.5% |
| jq-windows | program: Windows x64 | 985,088 | **233,018** | 339,146 | 321,604 | 311,760 | 387,016 | 319,152 | 178,137 | -25.3% | +30.8% |
| kalevala | text: Finnish verse | 638,579 | **144,467** | 167,142 | 164,606 | 165,620 | 154,965 | 143,652 | 109,803 | +0.6% | +31.6% |
| busybox-armv7l | program: ELF armv7l | 1,048,576 | **515,195** | 569,028 | 520,948 | 497,872 | 577,973 | 529,332 | 391,205 | +3.5% | +31.7% |
| log-HDFS | log: Hadoop | 287,848 | **33,959** | 42,811 | 41,027 | 42,348 | 42,132 | 40,324 | 25,620 | -15.8% | +32.5% |
| busybox-sh4 | program: ELF sh4 | 1,048,576 | **635,870** | 680,626 | 645,655 | 634,832 | 670,826 | 625,345 | 477,999 | +1.7% | +33.0% |
| calgary-progp | Calgary: Pascal | 49,379 | **8,385** | 10,454 | 9,880 | 10,348 | 10,710 | 9,890 | 6,206 | -15.1% | +35.1% |
| diamonds.csv | CSV: prices | 1,048,576 | **113,164** | 191,416 | 185,271 | 179,400 | 152,242 | 140,992 | 83,343 | -19.7% | +35.8% |
| calgary-obj2 | Calgary: Mac object | 246,814 | **53,828** | 70,228 | 65,203 | 61,456 | 76,441 | 70,568 | 39,620 | -12.4% | +35.9% |
| quakes.csv | CSV: earthquakes | 833,523 | **158,183** | 223,050 | 215,706 | 213,836 | 188,156 | 176,638 | 116,177 | -10.4% | +36.2% |
| sql.wasm | program: WebAssembly | 613,426 | **247,363** | 272,824 | 262,591 | 258,080 | 273,370 | 243,302 | 179,763 | +1.7% | +37.6% |
| groel.pdb | protein structure: PDB | 1,048,576 | **96,373** | 167,010 | 154,455 | 141,516 | 168,356 | 147,524 | 69,868 | -31.9% | +37.9% |
| log-BGL | log: supercomputer | 317,150 | **29,582** | 43,627 | 40,058 | 39,324 | 44,779 | 41,982 | 21,251 | -24.8% | +39.2% |
| rgb.tif | satellite: GeoTIFF | 1,048,576 | **402,554** | 493,379 | 447,167 | 440,512 | 436,171 | 408,676 | 288,072 | -1.5% | +39.7% |
| gson.tar | code: Java project (tar) | 1,048,576 | **115,238** | 152,165 | 144,784 | 148,848 | 148,315 | 134,740 | 81,362 | -14.5% | +41.6% |
| world192 | text: CIA fact book | 1,048,576 | **178,166** | 230,722 | 214,105 | 221,136 | 212,627 | 184,738 | 125,445 | -3.6% | +42.0% |
| air.nc | grid: netCDF air temperature | 1,048,576 | **480,921** | 596,979 | 570,992 | 542,092 | 419,803 | 400,730 | 336,131 | +20.0% | +43.1% |
| covtype.csv | CSV: forest cover, whole numbers | 1,048,576 | **106,647** | 134,788 | 126,216 | 126,092 | 115,863 | 109,178 | 73,797 | -2.3% | +44.5% |
| busybox-powerpc | program: ELF powerpc | 1,048,576 | **492,130** | 543,711 | 502,999 | 469,248 | 528,072 | 477,408 | 334,904 | +4.9% | +46.9% |
| airports.csv | CSV: airports | 1,048,576 | **192,146** | 267,967 | 241,001 | 239,680 | 242,988 | 219,146 | 128,880 | -12.3% | +49.1% |
| helmet.bin | 3D shape: glTF floats | 558,504 | **205,618** | 244,009 | 215,578 | 199,848 | 335,891 | 296,074 | 137,168 | +2.9% | +49.9% |
| busybox-mips | program: ELF mips | 1,048,576 | **383,458** | 436,556 | 406,674 | 375,880 | 432,243 | 383,186 | 255,618 | +2.0% | +50.0% |
| words.txt | sorted word list | 1,048,576 | **151,421** | 234,158 | 227,309 | 225,800 | 322,669 | 285,056 | 100,580 | -32.9% | +50.5% |
| log-Windows | log: Windows | 285,433 | **6,364** | 9,147 | 7,533 | 8,524 | 9,798 | 9,126 | 4,227 | -15.5% | +50.6% |
| three.min | code: minified JavaScript | 651,651 | **111,098** | 138,759 | 131,420 | 131,944 | 140,036 | 130,314 | 73,349 | -14.7% | +51.5% |
| log-Linux | log: syslog | 216,485 | **8,068** | 11,330 | 10,253 | 10,004 | 14,236 | 12,228 | 5,150 | -19.4% | +56.7% |
| log-Android | log: phone | 279,076 | **11,734** | 16,430 | 15,300 | 15,384 | 16,701 | 16,256 | 7,304 | -23.3% | +60.7% |
| canada.json | JSON: map outlines | 1,048,576 | **155,410** | 208,683 | 209,927 | 186,380 | 192,239 | 176,470 | 96,290 | -11.9% | +61.4% |
| github-api.yaml | YAML: API description | 1,048,576 | **17,329** | 24,093 | 22,041 | 23,340 | 24,606 | 22,102 | 10,657 | -21.4% | +62.6% |
| log-Apache | log: web server | 171,239 | **3,998** | 7,165 | 6,705 | 6,744 | 7,119 | 6,886 | 2,455 | -40.4% | +62.9% |
| chinook.sqlite | database: SQLite | 1,048,576 | **179,338** | 317,567 | 262,206 | 238,812 | 368,119 | 293,550 | 109,012 | -24.9% | +64.5% |
| twitter.json | JSON: tweets | 631,515 | **32,476** | 37,707 | 33,339 | 34,100 | 34,267 | 31,814 | 19,573 | +2.1% | +65.9% |
| bootstrap | code: CSS | 280,812 | **17,533** | 27,221 | 24,374 | 25,884 | 26,150 | 23,438 | 10,523 | -25.2% | +66.6% |
| covid.csv | CSV: cases by day | 1,048,576 | **110,583** | 150,293 | 126,089 | 125,620 | 196,341 | 178,636 | 66,335 | -12.0% | +66.7% |
| esc50-dog.wav | sound: dog | 441,044 | **22,765** | 25,494 | 22,027 | 24,568 | 25,770 | 23,330 | 13,278 | +3.4% | +71.4% |
| routes.csv | CSV: flight routes | 1,048,576 | **78,785** | 130,756 | 129,498 | 122,740 | 133,924 | 126,132 | 44,497 | -35.8% | +77.1% |
| typescript | code: TypeScript compiler | 1,048,576 | **106,175** | 154,618 | 144,926 | 144,552 | 156,013 | 139,726 | 59,390 | -24.0% | +78.8% |
| guava.jar | program: Java archive | 1,048,576 | **394,693** | 986,060 | 981,802 | 993,652 | 991,425 | 984,964 | 219,380 | -59.8% | +79.9% |
| chinook.sql | SQL script | 611,447 | **108,456** | 117,435 | 105,065 | 102,088 | 131,209 | 109,440 | 55,130 | +6.2% | +96.7% |
| spike.cif | protein structure: mmCIF | 1,048,576 | **106,292** | 155,624 | 137,133 | 129,016 | 186,710 | 150,916 | 52,899 | -17.6% | +100.9% |
| citm.json | JSON: concert catalog | 1,048,576 | **6,311** | 7,657 | 7,119 | 7,268 | 7,102 | 8,260 | 2,955 | -11.1% | +113.6% |
| unicode.txt | table: Unicode characters | 1,048,576 | **79,919** | 123,946 | 112,879 | 108,264 | 144,829 | 120,866 | 36,636 | -26.2% | +118.1% |
| paper.pdf | compressed: PDF paper | 1,048,576 | **298,906** | 555,355 | 550,837 | 553,508 | 584,909 | 569,312 | too slow | -45.7% |  |
| **All** | 101 files | 72,370,629 | **18,896,788** | 26,473,008 | 25,087,229 | 24,713,660 | 25,446,547 | 23,316,913 | 16,217,162 (without paper.pdf) | -17.1% | +14.7% |

### The 25 datasets that it was built on

| File | What it is | Original | **Ours** | zstd | brotli | xz | bzip2 | bsc | paq8px | Ours against the best fast one | Ours against paq8px |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| audio-noisy | audio: rain, fire, sea | 1,048,576 | **222,977** | 885,288 | 770,698 | 830,280 | 810,376 | 704,636 | 457,026 | -68.4% | -51.2% |
| sao | floats: star catalog | 1,048,576 | **299,762** | 732,079 | 674,615 | 650,276 | 717,160 | 679,014 | 541,232 | -53.9% | -44.6% |
| audio-tonal | audio: bells, siren, birds | 1,048,576 | **269,881** | 963,620 | 842,893 | 913,348 | 860,465 | 688,322 | 452,875 | -60.8% | -40.4% |
| dickens.zip | already compressed | 1,048,576 | **627,479** | 1,048,613 | 1,048,581 | 1,048,688 | 1,053,665 | 1,048,622 | 1,048,528 | -40.2% | -40.2% |
| weather-14ch | sensor: 14 int32 channels | 1,048,576 | **106,595** | 341,031 | 321,711 | 286,320 | 399,226 | 324,664 | 172,482 | -62.8% | -38.2% |
| jena.csv | table: weather CSV | 1,048,576 | **59,428** | 234,345 | 205,829 | 197,820 | 234,820 | 216,408 | 80,181 | -70.0% | -25.9% |
| kodim23 | image: RGB photo | 1,048,576 | **172,096** | 611,884 | 563,524 | 560,120 | 563,550 | 530,866 | 217,251 | -67.6% | -20.8% |
| kodim01 | image: RGB photo | 1,048,576 | **246,112** | 596,896 | 626,858 | 577,328 | 528,008 | 495,072 | 280,082 | -50.3% | -12.1% |
| osdb | database: MySQL binary | 1,048,576 | **194,718** | 343,458 | 312,387 | 314,072 | 300,815 | 259,964 | 216,998 | -25.1% | -10.3% |
| mr | image: 16-bit MRI (DICOM) | 1,048,576 | **162,791** | 302,150 | 271,989 | 264,592 | 229,405 | 217,434 | 179,744 | -25.1% | -9.4% |
| pressure-f64 | floats: measured, f64 | 1,048,576 | **78,712** | 203,705 | 175,935 | 160,556 | 117,382 | 103,474 | 82,609 | -23.9% | -4.7% |
| temperature | sensor: int16 series | 841,102 | **312,080** | 533,394 | 463,417 | 435,268 | 384,902 | 357,762 | 308,801 | -12.8% | +1.1% |
| x-ray | image: 12-bit X-ray | 1,048,576 | **428,679** | 630,303 | 576,209 | 536,956 | 487,012 | 465,840 | 423,152 | -8.0% | +1.3% |
| ecoli | DNA: E. coli genome | 1,048,576 | **253,738** | 261,596 | 258,569 | 273,716 | 282,604 | 256,754 | 246,578 | -1.2% | +2.9% |
| dickens | text: English | 1,048,576 | **219,872** | 313,519 | 305,265 | 310,240 | 285,604 | 252,422 | 201,434 | -12.9% | +9.2% |
| reymont | document: PDF | 1,048,576 | **144,100** | 231,506 | 228,207 | 226,704 | 196,068 | 171,036 | 119,263 | -15.7% | +20.8% |
| xml | markup: XML | 1,048,576 | **89,627** | 124,864 | 119,727 | 122,044 | 108,056 | 97,172 | 73,154 | -7.8% | +22.5% |
| mozilla | executables (tar) | 1,048,576 | **316,310** | 640,566 | 635,440 | 641,444 | 664,085 | 650,096 | 244,176 | -50.2% | +29.5% |
| ptt5 | image: 1-bit fax | 513,216 | **22,061** | 43,644 | 40,939 | 39,860 | 49,759 | 46,642 | 16,907 | -44.7% | +30.5% |
| ooffice | executable: DLL | 1,048,576 | **340,573** | 507,986 | 488,479 | 481,080 | 518,883 | 469,010 | 258,824 | -27.4% | +31.6% |
| webster | text: dictionary | 1,048,576 | **179,755** | 249,777 | 239,314 | 246,792 | 221,791 | 197,826 | 135,273 | -9.1% | +32.9% |
| nci | database: chemistry text | 1,048,576 | **44,709** | 70,522 | 65,459 | 64,580 | 64,824 | 56,222 | 32,528 | -20.5% | +37.4% |
| sum | executable: SPARC | 38,240 | **9,222** | 11,111 | 10,144 | 9,500 | 12,909 | 11,748 | 6,469 | -2.9% | +42.6% |
| samba | source code (tar) | 1,048,576 | **163,447** | 296,625 | 282,533 | 288,656 | 309,227 | 287,836 | 113,955 | -42.1% | +43.4% |
| kennedy.xls | spreadsheet: Excel | 1,029,744 | **13,527** | 64,829 | 61,498 | 51,868 | 130,280 | 72,902 | 7,681 | -73.9% | +76.1% |
| **All** | 25 files | 24,442,398 | **4,978,251** | 10,243,311 | 9,590,220 | 9,532,108 | 9,530,876 | 8,661,744 | 5,917,203 | -41.6% | -15.9% |
<!-- end of grid -->

## How Rattle helped

Rattle refuses code that could misuse memory, and checks arithmetic that C lets overflow in silence. The first real piece to move there was the code
that restores zip-style streams (ZIP, gzip, PNG and PDF files hold them), because that is where new test files had just shown two bugs. The port,
1,350 lines of Rattle, found two more, which all tests and 92,000 made-up inputs had missed:

| What the port showed | How it was found | What fixing it did |
|---|---|---|
| The search for the nearest earlier match could find **the very string that it started from**, and took that for "no match". | On the port's first run on real files, Rattle stopped at a subtraction below zero. In C the same code went on in silence. | Streams of a packer that starts afresh now and then: 57,062 to 43,362 bytes, **24% smaller**. One PDF: 4.7% smaller. |
| The C code for new processors (AVX-512) and the one for others **made different choices** near the end of some blocks. | The port and the C decoder were compared on made-up streams. Where they differed, the C code was wrong. | A file packed on one kind of processor **couldn't be restored on the other**. Now it can. |

What Rattle guarantees by now:

- **The restoring code can't misuse memory, whatever it is given.** The build proves it. That rules out both of the bugs that the new files had
  shown: a write outside of a buffer, and a choice by memory that was never filled in, which had made some files impossible to restore.
- **The small order-1 compressor gives back every input.** `engine/order1` has the theorem.

What it doesn't:

- The fast engine is still C, so none of this covers it. It gains only the fixes. In a part that isn't ported, a C build with memory checks found one more
  fault on the same day: some small files of a rare kind didn't come back. That is fixed too, and is one more reason to port the rest.
- The restoring code can still stop with an error, and isn't yet proved to give the right bytes. It gives the same bytes as the C decoder on all 1,519
  zip-style streams in the 126 files above, and on thousands of made-up ones.
- Nothing is proved about speed, and proofs don't make files smaller. They only show where the code isn't doing what we meant.

## Goals

1. **Beat zip** on every kind of data. Met.
2. **One generic engine within 0.5% of the best specialist** (xz, zstd, brotli, 7-Zip's PPMd, FLAC, lossless JPEG XL) on every real-world dataset of
   the benchmark. Met by the Python engine, on 25 of 25 ([`SPECIALISTS.md`](prototype/results/SPECIALISTS.md)).
3. **100 MB/s each way, and 8% smaller than paq8px.** The fast engine does both on the 25 datasets, though most of its lead is one zip file, a star
   catalog and two sound clips: without those it is 4.1% larger. **On new files it is not met**, as the tables above show.
4. **The final application in Rattle**, which does what the prototype does. Started.

No model may depend on a file's type, extension or format headers. Models describe general structure, such as grids, recurrences and records,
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
