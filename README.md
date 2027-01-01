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
| **The Rattle engine**, [`engine/`](engine/README.md) | The proof that what goes in comes out: a second program that restores, whose code is checked by a machine, to verify what the fast engine packed | It has all of the fast engine's 35 ways to pack, each with a proof that what was written comes back ([what the proofs ask for](#how-rattle-helped)). All of 158 real files that this version packed come back with it, whole and as pieces, and it can check an archive against the original |

Most compressors use one method for everything. This one looks for the process that made the data, and never at a file's name, type or header: [how it works](#how-it-works).

[The findings](prototype/FINDINGS.md) say which ideas worked on which data, and which didn't.

To use it, on Linux with gcc, libzstd and [uv](https://docs.astral.sh/uv/). If Clang is there too, one file is compiled with it, which makes the program about 5% faster and changes nothing in what it writes:

```sh
cd prototype
sh fast/fetch.sh                  # one library, at a fixed commit
uv run python fetch_corpus.py     # the 25 datasets that the benchmark needs
uv run python fast/bench.py       # builds fast/fast, and measures it
fast/fast c FILE PACKED           # compress
fast/fast c FILE PACKED 700M      # the same into parts of that size: PACKED.001, PACKED.002, ...
fast/fast c --check FILE PACKED   # the same, and it is restored and compared with FILE before it is kept. Takes about 60% longer
fast/fast d PACKED FILE           # restore, also from the parts
```

A file may be of any size. Restoring one needs room for it on the disk and no more than 2 GB of memory. If a part is missing or anything is damaged, it says so and leaves no file behind.

**There is no release yet, and the format still changes: an archive can only be restored by the version that made it.** So don't use it to keep anything. Versions up to commit f9c6af5 also have
faults by which some files don't come back on another kind of processor, and **up to 33a82ec a few rare kinds of files don't come back at all**, though we know of no real file among them
([what happened](prototype/FINDINGS.md#what-the-port-to-rattle-found)). Up to a1b3f43, some blocks can take more memory than they say, by up to 14 MB in what we measured, so a file made for it may need more than the 2 GB. `c --check` finds such a file while you still have the original. Up to bca3825, a rare kind of picture with very long rows can crash the program while it packs, before there is an archive; we only know made-up ones.

## How it works

What can be foretold needn't be stored. So a compressor needs a good predictor, which says what probably comes next, and a coder, which stores only how that differs from what really comes.
The program that restores makes the same predictions, corrects them with what was stored, and so gets every byte back.

How well that goes depends on finding out what the data is. This is what happens to a file:

```mermaid
flowchart TD
    file(["A file"]) --> cut["<b>1. Cut</b><br/>Large files: into blocks<br/>of about 32 MiB"]
    cut --> hidden{"Is something<br/>packed inside, or<br/>spelled out?"}
    hidden -- "yes" --> undo["<b>2. Undo</b><br/>Unpack it, and look<br/>at what comes out"]
    undo --> hidden
    hidden -- "no" ---> trial["<b>3. Try</b><br/>Code small samples in<br/>each way that fits, and<br/>keep the smallest"]
    trial --> text["<b>Text, code, logs</b><br/>What followed<br/>here before?"]
    trial --> numbers["<b>Numbers, sound</b><br/>How does the<br/>curve go on?"]
    trial --> pictures["<b>Pictures</b><br/>What do the pixels<br/>around it say?"]
    trial --> tables["<b>Tables, records</b><br/>What stands above it,<br/>and in other columns?"]
    trial --> noise["<b>Noise</b><br/>Has this stretch<br/>been here before?"]
    text & numbers & pictures & tables & noise --> code["<b>4. Code</b><br/>Store only what<br/>wasn't foretold"]
    code --> check["<b>5. Check</b><br/>Add a checksum"]
    check --> packed(["The packed file"])
```

**Step 1: cut.** Files of more than 48 MiB become blocks, and each is packed by itself. That is why 2 GB of memory are enough to restore a file of any size. Raw video is cut where a frame begins, into blocks of about 256 MiB.

**Step 2: undo.** Data often hides what would be easy to foretell. The engine finds such places by trying and by statistics, and keeps what it needs to make exactly the same bytes again:

| Found in the data | What is coded instead |
|---|---|
| Zipped streams, as in ZIP, gzip, PNG and PDF files | What is inside, and notes of where the program that zipped it chose something unexpected |
| JPEG pictures | The numbers that the picture is made of, without JPEG's own packing. Where it holds a drawing, such as a scanned plan, those numbers are foretold from two levels, ink and paper |
| Streams of bzip2, as in `.tar.bz2` | What is inside |
| Scanned pages in black and white, packed as fax machines do or not at all | The points, each foretold from those around it |
| Bytes spelled in base64 or hexadecimal digits | The bytes |
| Calls in programs, which say how far away their target is | Where the target is, which is the same for every call of it |
| Line breaks that a program put in where the next word didn't fit | The width of the lines |

**Step 3: try.** There are 35 ways to pack, most of them for something special. These do most of the work:

| Data | How the next value is foretold |
|---|---|
| Text, source code, logs, programs | Eight contexts, such as the word so far or what stood above in the line before, remember which byte came after them and how often that was right. Often one question settles a byte: "is it this one?" In rows of numbers, the last rows, sums of columns and what followed the same values before have a say too. Numbers that go on by a rule for their place, such as the same as before or one more, are first turned into how far they are from it. For short data, a second list of contexts gives its opinion. Some data is sorted instead, so that bytes with the same surroundings stand together (the Burrows-Wheeler transform) |
| Numbers, measurements, sound | From the last values and the other channels, by a weighted sum whose weights are fitted again as the data goes on |
| Pictures | From the pixels to the left and above, by several predictors. The ones that were right nearby count for more. In raw photos, from pixels of the same color |
| Floats that were counts, as in pictures of the sky or fields of temperature | The step between the counts, and the background that was taken off, are found from neighbors. Then the whole numbers behind the floats are packed as a picture |
| Raw video | From the pixels around it, and from those of the frame before at the place that this part of the picture came from |
| Tables and records | From the same column in the rows before and from the other columns, sometimes by a formula that the engine finds |
| Surfaces and directions in 3D files | Triangles from the edges that they share with earlier ones, and the last number of a direction from the others, since its length is 1 |
| DNA and other data of at most four letters | From the last 2, 5 and 9 letters |
| Noise, and what can't be opened | Not at all. Only stretches that come again are left out |

**Step 4: code.** An arithmetic coder turns predictions into bits. The surer a prediction was, the less it costs when it comes true: a byte that was 95% certain takes 0.07 bits instead of 8,
and one that was given 5% takes 4.3. The predictor learns from each byte. As both sides learn the same, nothing of that has to be stored.

**Restoring** tries nothing, since the packed file says which way was taken and with what settings. It foretells, corrects, and then does step 2 backward. If the checksum doesn't match, it says so and leaves no file.

This is the fast engine. [The findings](prototype/FINDINGS.md#a-fast-engine) describe each way in detail, with what it gained and what didn't work.

## How well it compresses

**New files are the fair test.** The engine was tuned on 25 datasets, and since this version on [158 public files of other kinds](prototype/FINDINGS.md#what-158-files-of-other-kinds-showed) as well. So 101 other files were picked by kind, before any was measured, and are
only scored, never tuned on. The 158 share nothing with them. There it makes files 31% smaller than bsc, the best of the fast compressors, and 38% smaller than zstd. That is about
two thirds of its lead on the 25. paq8px, the strongest compressor that we could run, takes about two minutes for each MiB, each way, and 4 GB of memory.
Against it:

- **In total ours take about as much (0.5% less), but that figure flatters us.** Two of the 100 files carry it: `kodim04.png`, a photo that is zipped inside, and `taxi.parquet`,
  whose columns are. paq8px gained next to nothing on either. Without those two, ours are 4.8% larger. The photo is also from the same series as two of the 25, and `taxi.parquet`
  once showed us a wrong choice of the engine, which was then mended, so neither is as new to the engine as the others.
- **A typical file is larger**: by 10% for the one in the middle, and 84 of 100 are.
- On the first 600 KB of each of the 158, on which it was tuned, ours are 1.5% larger on average (the geometric mean).

**On whole files** (13 of them, 255 MB) it is 38% smaller than bsc and 8.5% larger than paq8px. It is far ahead on numbers (a star catalog 45% smaller, weather data 23%, MRI pictures 17%) and
far behind on programs and source code (up to 44% larger), where paq8px goes on learning for much longer ([the table](prototype/FINDINGS.md#whole-files-not-slices)).

- Each file is its first MiB at most. Ours and every fast compressor restored every file exactly. Of paq8px's, only those of the 25 datasets were restored.
- On one file, paper.pdf, paq8px was stopped after 52 minutes with 24 KB written. The file counts in every comparison but that one. Changes since then made it 24% smaller, which the comparison with paq8px therefore doesn't show
  ([how](prototype/FINDINGS.md#a-choice-that-is-checked-afterwards)).
- Sizes are with one thread for each file. With several, long files are coded in parts side by side: with 16 threads 17 of the 101 files get larger, and all of them together 0.6%. For whole files it is 0.8%, and most for `xml`, 10%.
  Large archives took up to 28% more that way. Now each part is told what others have too, which makes them 5% to 6% smaller ([how](prototype/FINDINGS.md#one-file-on-many-threads)).
- In the grids, bsc is the better of its two settings here, and "the best fast one" is the smallest of the five for that file.
- The speeds in the first grid are for the 25 datasets, many at once on 16 threads, with a process for each file (`wide.py race`), except paq8px's, which is for one file at a time. On one thread each, it takes about 700 times as long as ours.
- **Speed**: the [table below](#speed-for-each-kind-of-file) has it for each kind of file, measured while other programs used next to nothing of the machine. It is from the version before this one, bca3825, as are the speeds in the first grid. There only text reaches 100 MB/s both ways. Eight of the 14 kinds do when they are restored. Programs, source code and archives are far from it.
  **This version against that one**, in turns on the same quiet machine, with many files at once on 16 threads: it compresses all 126 files at 53 MB/s and restores them at 102, where bca3825 takes 49 and 95. On the 25 datasets that the engine was built on it is 86 and 171, where bca3825 takes 81 and 154.
  That is with Clang for one file; with gcc alone it is 51 and 97, and 83 and 164 ([where the time goes](prototype/FINDINGS.md#what-the-smaller-files-cost-in-packing-time)). Large files gained more when the parts of an archive came to be packed side by side: 33 files of 2 to 20 MB, one after the other, took 21% less time to pack and 23% less to restore than before that.
- **Speed on other processors**: the numbers here come from a processor with AVX-512. A build for AVX2 only, which most computers have, was measured on the same machine: it takes 1.25 times as long to pack the 25 datasets and
  1.15 times to restore them, and 1.20 and 1.18 times on the 101 new files. The packed files are the same, but for one of the 25, whose fit differs in its last digits. An actual processor of that kind hasn't been tried.
- **Memory**: 2 GB are enough to restore a file of any size ([how](prototype/FINDINGS.md#files-of-any-size-in-2-gb-of-memory)). Where more is free, up to three quarters of it are used, both ways, to work on more blocks of a large file at once.
  A file of 1 MiB takes 11 to 100 MiB to compress on one thread and 8 to 37 to restore, and one PDF full of packed streams 210 and 69. The 13 whole files of 5 to 51 MB take up to 292 MiB to compress and 208 to restore on one thread, and 804 and 482 on 16 (bca3825).
  zstd and xz restore in much less, 13 and 53 MiB on the largest of them ([the tables](prototype/results/FAST.md#memory)).
- **JPEG pictures** get smaller by about a fifth: 21% over 50 larger ones. On 38 small ones of a system's manuals ours are 8.5% larger than paq8px's, which has a coder made for them; on 39 that load in several passes, for which it has none, ours are 18.9% smaller
  ([how](prototype/FINDINGS.md#pictures-from-cameras-and-the-web)).
- [`WIDE.md`](prototype/results/WIDE.md) has the new files by kind, [`FAST.md`](prototype/results/FAST.md) the speed on each dataset, and
  [`OPPONENTS.md`](prototype/results/OPPONENTS.md) the Python engine against paq8px.

<!-- grid: written by prototype/wide.py report -->

| | 101 new files, bytes | Ours against it | The 25 it was built on, bytes | Ours against it | Compress, MB/s | Decompress, MB/s |
|---|---:|---:|---:|---:|---:|---:|
| Original | 72,370,629 | | 24,442,398 | | | |
| **Ours** (fast engine) | **16,347,188** | | **4,872,206** | | 83 | 155 |
| paq8px -9L | 16,217,162 (without paper.pdf) | -0.5% | 5,917,203 | -17.7% | 0.008 | 0.008 |
| bsc -e2 -r -s | 23,582,179 | -30.7% | 8,807,352 | -44.7% | 219 | 308 |
| bsc -e2 | 23,830,819 | -31.4% | 8,945,396 | -45.5% | 268 | 303 |
| xz -9e | 24,713,660 | -33.9% | 9,532,108 | -48.9% | 63 | 1,478 |
| brotli -q 11 | 25,087,229 | -34.8% | 9,590,220 | -49.2% | 10 | 3,468 |
| bzip2 -9 | 25,446,547 | -35.8% | 9,530,876 | -48.9% | 261 | 623 |
| zstd -19 | 26,473,008 | -38.2% | 10,243,311 | -52.4% | 89 | 5,206 |

### Speed for each kind of file

In MB/s (millions of bytes of the original for each second), for the 126 files of the tables below, of up to 1 MiB each. "One at a time" is on one thread, "many at once" on 16. Measured by `wide.py speed` on a Ryzen 7 9800X3D, the fastest of 5 runs. Other programs used up to 3% of the processor meanwhile. **Both tables are from commit bca3825**, not from the present version.

| Kind of file | Files | Packed to | Compress, one at a time | Restore, one at a time | Compress, many at once | Restore, many at once |
|---|---:|---:|---:|---:|---:|---:|
| Text, books | 19 | 21% | 11 | 16 | 107 | 154 |
| Source code | 12 | 13% | 3.0 | 7.5 | 23 | 61 |
| JSON, YAML, XML, SVG | 7 | 8% | 9.9 | 20 | 87 | 163 |
| Logs | 6 | 5% | 7.9 | 14 | 69 | 120 |
| CSV and other tables as text | 10 | 8% | 6.9 | 11 | 64 | 106 |
| Databases, spreadsheets | 7 | 22% | 5.8 | 9.7 | 52 | 84 |
| Programs | 16 | 34% | 3.9 | 5.1 | 36 | 47 |
| Photos and pictures, not packed | 18 | 24% | 6.5 | 12 | 60 | 133 |
| Pictures, packed (PNG, JPEG) | 2 | 35% | 3.5 | 5.4 | 34 | 58 |
| Archives, documents (zip, tar.gz, PDF) | 5 | 34% | 1.9 | 3.6 | 16 | 31 |
| Sound | 7 | 34% | 7.9 | 15 | 72 | 134 |
| Measurements, signals | 8 | 24% | 9.1 | 22 | 76 | 210 |
| DNA, genes, proteins | 5 | 15% | 9.7 | 15 | 93 | 141 |
| 3D shapes, fonts, neural weights | 4 | 32% | 4.7 | 7.4 | 44 | 75 |
| **All** | 126 | 22% | 5.6 | 9.5 | 52 | 96 |

One large file, on 16 threads:

| File | What it is | Size, MB | Packed to | Compress, MB/s | Restore, MB/s |
|---|---|---:|---:|---:|---:|
| mozilla | executables (tar) | 51 | 18% | 30 | 43 |
| jena_climate.csv | table: weather CSV | 43 | 6% | 39 | 102 |
| webster | text: dictionary | 41 | 14% | 79 | 139 |
| nci | database: chemistry text | 34 | 3% | 52 | 275 |
| samba | source code (tar) | 22 | 10% | 28 | 30 |
| dickens | text: English | 10 | 20% | 60 | 74 |
| osdb | database: MySQL binary | 10 | 18% | 19 | 47 |
| mr | image: 16-bit MRI (DICOM) | 10 | 15% | 41 | 123 |
| x-ray | image: 12-bit X-ray | 8 | 41% | 44 | 115 |
| sao | floats: star catalog | 7 | 29% | 59 | 142 |
| reymont | document: PDF | 7 | 13% | 40 | 130 |
| ooffice | executable: DLL | 6 | 28% | 23 | 30 |
| xml | markup: XML | 5 | 6% | 32 | 40 |

### New files: 101 that the engine never saw while it was built

| File | What it is | Original | **Ours** | zstd | brotli | xz | bzip2 | bsc | paq8px | Ours against the best fast one | Ours against paq8px |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| kodim04.png | compressed: PNG | 637,432 | **217,036** | 637,463 | 637,437 | 635,660 | 637,432 | 630,604 | 617,261 | -65.6% | -64.8% |
| lua.tar.gz | compressed: tar.gz | 363,329 | **197,141** | 363,351 | 363,334 | 363,404 | 365,347 | 363,375 | 362,683 | -45.7% | -45.6% |
| taxi.parquet | table: Parquet | 1,048,576 | **644,656** | 1,045,566 | 1,048,581 | 1,047,804 | 1,052,637 | 1,047,270 | 1,024,836 | -38.3% | -37.1% |
| flask.tar | code: Python project (tar) | 1,048,576 | **280,982** | 510,128 | 502,966 | 509,004 | 518,571 | 497,304 | 444,046 | -43.5% | -36.7% |
| kodim19.ppm | picture: photo | 1,048,576 | **209,636** | 556,299 | 568,223 | 535,284 | 483,216 | 457,696 | 305,138 | -54.2% | -31.3% |
| kodim13.ppm | picture: photo | 1,048,576 | **298,517** | 727,573 | 750,808 | 708,444 | 665,729 | 628,164 | 428,243 | -52.5% | -30.3% |
| kodim07.ppm | picture: photo | 1,048,576 | **168,918** | 497,480 | 479,521 | 473,440 | 425,260 | 394,208 | 241,744 | -57.2% | -30.1% |
| piano.wav | sound: piano | 1,048,576 | **300,667** | 869,998 | 795,630 | 790,620 | 775,900 | 566,016 | 418,983 | -46.9% | -28.2% |
| air.nc | grid: netCDF air temperature | 1,048,576 | **274,024** | 596,979 | 570,992 | 542,092 | 419,803 | 400,730 | 336,131 | -31.6% | -18.5% |
| photo.jpg | compressed: JPEG | 9,022 | **7,019** | 8,782 | 8,731 | 8,868 | 9,220 | 9,058 | 8,579 | -19.6% | -18.2% |
| ripgrep.tar | code: Rust project (tar) | 1,048,576 | **72,548** | 126,979 | 116,542 | 120,660 | 124,619 | 115,470 | 76,548 | -37.2% | -5.2% |
| cacert.pem | base64: certificates | 228,633 | **109,100** | 124,016 | 122,090 | 124,420 | 130,152 | 126,972 | 114,233 | -10.6% | -4.5% |
| calgary-paper1 | Calgary: troff paper | 53,161 | **11,737** | 17,622 | 15,457 | 17,292 | 16,558 | 15,772 | 12,286 | -24.1% | -4.5% |
| example4d.nii | medical: functional MRI | 1,048,576 | **197,036** | 288,446 | 250,688 | 247,480 | 233,121 | 223,578 | 200,674 | -11.9% | -1.8% |
| anatomy.nii | medical: MRI volume | 68,002 | **51,540** | 61,856 | 56,793 | 58,856 | 58,432 | 57,730 | 52,380 | -9.2% | -1.6% |
| calgary-obj1 | Calgary: VAX object | 21,504 | **6,834** | 9,833 | 9,341 | 9,456 | 10,787 | 10,402 | 6,911 | -26.8% | -1.1% |
| ct.dcm | medical: CT slice | 39,206 | **15,158** | 23,086 | 19,983 | 20,156 | 19,893 | 19,174 | 15,043 | -20.9% | +0.8% |
| calgary-progc | Calgary: C | 39,611 | **8,822** | 12,794 | 11,619 | 12,572 | 12,544 | 11,992 | 8,746 | -24.1% | +0.9% |
| busybox-armv7l | program: ELF armv7l | 1,048,576 | **395,092** | 569,028 | 520,948 | 497,872 | 577,973 | 529,332 | 391,205 | -20.6% | +1.0% |
| esc50-engine.wav | sound: engine | 441,044 | **182,900** | 358,611 | 309,805 | 326,344 | 292,008 | 261,226 | 179,343 | -30.0% | +2.0% |
| hubble.fits | telescope: FITS floats | 699,840 | **520,589** | 592,568 | 582,653 | 584,488 | 612,723 | 580,230 | 510,231 | -10.3% | +2.0% |
| speech.wav | sound: speech, 8 kHz | 538,014 | **269,896** | 412,990 | 347,603 | 367,152 | 352,923 | 317,614 | 264,429 | -15.0% | +2.1% |
| eeg.edf | signal: brain waves | 1,048,576 | **346,370** | 531,669 | 477,526 | 471,740 | 435,116 | 410,762 | 339,207 | -15.7% | +2.1% |
| minilm | neural network: float32 weights | 1,048,576 | **521,568** | 647,291 | 585,483 | 581,320 | 600,350 | 543,270 | 510,364 | -4.0% | +2.2% |
| simple.las | laser scan: LAS | 36,437 | **16,136** | 25,746 | 21,909 | 21,748 | 25,133 | 23,364 | 15,677 | -25.8% | +2.9% |
| calgary-bib | Calgary: bibliography | 111,261 | **20,158** | 31,940 | 28,380 | 30,604 | 27,467 | 26,002 | 19,506 | -22.5% | +3.3% |
| srtm.hgt | heights: SRTM, 16-bit | 1,048,576 | **80,556** | 160,429 | 139,137 | 129,760 | 111,336 | 99,054 | 77,363 | -18.7% | +4.1% |
| wine.csv | CSV: measurements | 264,426 | **36,713** | 62,007 | 58,396 | 57,328 | 52,098 | 47,940 | 35,027 | -23.4% | +4.8% |
| yeast.fasta | DNA: yeast chromosome IV | 1,048,576 | **256,312** | 282,771 | 279,564 | 283,140 | 297,975 | 269,408 | 244,224 | -4.9% | +4.9% |
| calgary-geo | Calgary: seismic floats | 102,400 | **44,279** | 63,055 | 52,915 | 53,168 | 56,921 | 53,954 | 41,759 | -16.3% | +6.0% |
| calgary-book1 | Calgary: novel | 768,771 | **192,599** | 264,769 | 256,323 | 261,376 | 232,598 | 212,598 | 181,179 | -9.4% | +6.3% |
| kodim20.pgm | picture: gray photo | 393,231 | **140,973** | 196,004 | 179,612 | 173,020 | 177,541 | 163,516 | 132,502 | -13.8% | +6.4% |
| euve.fits | telescope: FITS | 1,048,576 | **62,759** | 79,745 | 77,506 | 72,812 | 77,909 | 63,894 | 58,838 | -1.8% | +6.7% |
| calgary-trans | Calgary: terminal session | 93,695 | **11,676** | 17,298 | 15,402 | 16,692 | 17,899 | 16,214 | 10,922 | -24.2% | +6.9% |
| diamonds.csv | CSV: prices | 1,048,576 | **89,310** | 191,416 | 185,271 | 179,400 | 152,242 | 140,992 | 83,343 | -36.7% | +7.2% |
| fashion | pictures: clothes | 1,048,576 | **436,065** | 576,281 | 515,141 | 508,984 | 545,616 | 508,068 | 405,981 | -14.2% | +7.4% |
| tiger.svg | SVG drawing | 68,630 | **14,220** | 20,670 | 19,658 | 19,972 | 20,453 | 18,854 | 13,228 | -24.6% | +7.5% |
| log-HDFS | log: Hadoop | 287,848 | **27,566** | 42,811 | 41,027 | 42,348 | 42,132 | 40,324 | 25,620 | -31.6% | +7.6% |
| northwind.sqlite | database: SQLite | 1,048,576 | **284,896** | 364,394 | 342,190 | 341,772 | 363,576 | 341,842 | 264,135 | -16.6% | +7.9% |
| organ.wav | sound: organ | 1,048,576 | **625,071** | 873,870 | 815,483 | 754,728 | 818,543 | 775,428 | 579,332 | -17.2% | +7.9% |
| jq-macos-arm64 | program: Mach-O ARM64 | 807,984 | **160,381** | 248,030 | 228,283 | 214,852 | 305,256 | 248,046 | 148,442 | -25.4% | +8.0% |
| quakes.csv | CSV: earthquakes | 833,523 | **125,624** | 223,050 | 215,706 | 213,836 | 188,156 | 176,638 | 116,177 | -28.9% | +8.1% |
| requests.whl | compressed: Python wheel | 62,574 | **32,872** | 60,778 | 60,577 | 61,500 | 61,698 | 61,434 | 30,352 | -45.7% | +8.3% |
| calgary-progl | Calgary: Lisp | 71,646 | **10,142** | 15,157 | 14,003 | 14,968 | 15,579 | 14,682 | 9,327 | -27.6% | +8.7% |
| yeast.gb | gene record: GenBank | 294,650 | **42,210** | 58,847 | 52,196 | 53,708 | 53,334 | 50,402 | 38,765 | -16.3% | +8.9% |
| adult.csv | CSV: census | 1,048,576 | **50,202** | 84,950 | 82,820 | 82,732 | 63,531 | 56,102 | 45,990 | -10.5% | +9.2% |
| log-BGL | log: supercomputer | 317,150 | **23,225** | 43,627 | 40,058 | 39,324 | 44,779 | 41,982 | 21,251 | -40.9% | +9.3% |
| chinook.sql | SQL script | 611,447 | **60,343** | 117,435 | 105,065 | 102,088 | 131,209 | 109,440 | 55,130 | -40.9% | +9.5% |
| calgary-news | Calgary: Usenet | 377,109 | **90,780** | 122,704 | 112,968 | 118,908 | 118,600 | 110,410 | 82,407 | -17.8% | +10.2% |
| airports.csv | CSV: airports | 1,048,576 | **142,327** | 267,967 | 241,001 | 239,680 | 242,988 | 219,146 | 128,880 | -35.1% | +10.4% |
| covtype.csv | CSV: forest cover, whole numbers | 1,048,576 | **81,497** | 134,788 | 126,216 | 126,092 | 115,863 | 109,178 | 73,797 | -25.4% | +10.4% |
| log-Linux | log: syslog | 216,485 | **5,714** | 11,330 | 10,253 | 10,004 | 14,236 | 12,228 | 5,150 | -42.9% | +11.0% |
| busybox-powerpc | program: ELF powerpc | 1,048,576 | **373,348** | 543,711 | 502,999 | 469,248 | 528,072 | 477,408 | 334,904 | -20.4% | +11.5% |
| calgary-book2 | Calgary: troff book | 610,856 | **125,855** | 173,853 | 165,262 | 169,864 | 157,443 | 145,334 | 112,695 | -13.4% | +11.7% |
| shakespeare | text: English plays | 1,048,576 | **249,553** | 333,818 | 327,153 | 330,280 | 296,209 | 264,862 | 223,094 | -5.8% | +11.9% |
| groel.pdb | protein structure: PDB | 1,048,576 | **78,252** | 167,010 | 154,455 | 141,516 | 168,356 | 147,524 | 69,868 | -44.7% | +12.0% |
| busybox-sh4 | program: ELF sh4 | 1,048,576 | **535,438** | 680,626 | 645,655 | 634,832 | 670,826 | 625,345 | 477,999 | -14.4% | +12.0% |
| helmet.bin | 3D shape: glTF floats | 558,504 | **153,965** | 244,009 | 215,578 | 199,848 | 335,891 | 296,074 | 137,168 | -23.0% | +12.2% |
| rgb.tif | satellite: GeoTIFF | 1,048,576 | **326,794** | 493,379 | 447,167 | 440,512 | 436,171 | 408,676 | 288,072 | -20.0% | +13.4% |
| quijote | text: Spanish | 1,048,576 | **242,502** | 313,611 | 309,513 | 310,888 | 286,572 | 252,628 | 213,465 | -4.0% | +13.6% |
| mnist | pictures: digits | 1,048,576 | **151,407** | 191,022 | 178,541 | 182,452 | 186,489 | 170,384 | 132,348 | -11.1% | +14.4% |
| enwik | text: Wikipedia XML | 1,048,576 | **229,552** | 312,752 | 293,057 | 302,792 | 294,143 | 265,536 | 200,390 | -13.6% | +14.6% |
| bunny.obj | 3D shape: text | 1,048,576 | **177,898** | 258,451 | 237,338 | 244,808 | 288,989 | 265,572 | 154,956 | -25.0% | +14.8% |
| covid.csv | CSV: cases by day | 1,048,576 | **76,210** | 150,293 | 126,089 | 125,620 | 196,341 | 178,636 | 66,335 | -39.3% | +14.9% |
| miserables | text: French | 690,645 | **166,884** | 216,212 | 212,953 | 213,860 | 191,608 | 174,208 | 144,820 | -4.2% | +15.2% |
| busybox-x86_64 | program: ELF x86_64 | 1,048,576 | **434,129** | 609,329 | 595,600 | 588,112 | 626,026 | 568,257 | 376,693 | -23.6% | +15.2% |
| commedia | text: Italian verse | 606,220 | **156,114** | 195,017 | 192,403 | 192,760 | 169,179 | 156,126 | 135,170 | -0.0% | +15.5% |
| honglou | text: Chinese | 1,048,576 | **308,911** | 376,811 | 373,330 | 371,360 | 336,980 | 308,840 | 267,226 | +0.0% | +15.6% |
| busybox-i686 | program: ELF i686 | 996,488 | **418,150** | 584,760 | 569,220 | 560,968 | 608,365 | 545,842 | 361,539 | -23.4% | +15.7% |
| faust | text: German verse | 198,615 | **56,823** | 70,658 | 69,298 | 69,664 | 61,280 | 56,826 | 48,943 | -0.0% | +16.1% |
| calgary-progp | Calgary: Pascal | 49,379 | **7,213** | 10,454 | 9,880 | 10,348 | 10,710 | 9,890 | 6,206 | -27.0% | +16.2% |
| log-Windows | log: Windows | 285,433 | **4,930** | 9,147 | 7,533 | 8,524 | 9,798 | 9,126 | 4,227 | -34.6% | +16.6% |
| redis.tar | code: C project (tar) | 1,048,576 | **125,311** | 182,872 | 174,024 | 177,536 | 181,849 | 165,732 | 106,857 | -24.4% | +17.3% |
| ecg.dat | signal: heart, packed 12-bit | 1,048,576 | **317,233** | 532,720 | 480,007 | 451,364 | 373,017 | 314,986 | 269,290 | +0.7% | +17.8% |
| log-Apache | log: web server | 171,239 | **2,897** | 7,165 | 6,705 | 6,744 | 7,119 | 6,886 | 2,455 | -56.8% | +18.0% |
| log-Android | log: phone | 279,076 | **8,686** | 16,430 | 15,300 | 15,384 | 16,701 | 16,256 | 7,304 | -43.2% | +18.9% |
| sql.wasm | program: WebAssembly | 613,426 | **215,644** | 272,824 | 262,591 | 258,080 | 273,370 | 243,302 | 179,763 | -11.4% | +20.0% |
| roboto.ttf | font: TrueType | 515,100 | **165,967** | 223,645 | 206,888 | 202,272 | 239,448 | 208,652 | 137,889 | -17.9% | +20.4% |
| spike.cif | protein structure: mmCIF | 1,048,576 | **64,301** | 155,624 | 137,133 | 129,016 | 186,710 | 150,916 | 52,899 | -50.2% | +21.6% |
| words.txt | sorted word list | 1,048,576 | **123,226** | 234,158 | 227,309 | 225,800 | 322,669 | 285,056 | 100,580 | -45.4% | +22.5% |
| twitter.json | JSON: tweets | 631,515 | **23,996** | 37,707 | 33,339 | 34,100 | 34,267 | 31,814 | 19,573 | -24.6% | +22.6% |
| 7zr.exe | program: Windows x86 | 584,704 | **203,892** | 299,293 | 285,361 | 280,176 | 317,926 | 285,356 | 165,453 | -27.2% | +23.2% |
| bible | text: English Bible | 1,048,576 | **172,116** | 247,202 | 239,702 | 240,348 | 222,312 | 197,274 | 139,481 | -12.8% | +23.4% |
| jq-windows | program: Windows x64 | 985,088 | **220,176** | 339,146 | 321,604 | 311,760 | 387,016 | 319,152 | 178,137 | -29.4% | +23.6% |
| busybox-mips | program: ELF mips | 1,048,576 | **316,062** | 436,556 | 406,674 | 375,880 | 432,243 | 383,186 | 255,618 | -15.9% | +23.6% |
| calgary-obj2 | Calgary: Mac object | 246,814 | **49,222** | 70,228 | 65,203 | 61,456 | 76,441 | 70,568 | 39,620 | -19.9% | +24.2% |
| gson.tar | code: Java project (tar) | 1,048,576 | **101,404** | 152,165 | 144,784 | 148,848 | 148,315 | 134,740 | 81,362 | -24.7% | +24.6% |
| routes.csv | CSV: flight routes | 1,048,576 | **56,364** | 130,756 | 129,498 | 122,740 | 133,924 | 126,132 | 44,497 | -54.1% | +26.7% |
| bootstrap | code: CSS | 280,812 | **13,368** | 27,221 | 24,374 | 25,884 | 26,150 | 23,438 | 10,523 | -43.0% | +27.0% |
| world192 | text: CIA fact book | 1,048,576 | **161,325** | 230,722 | 214,105 | 221,136 | 212,627 | 184,738 | 125,445 | -12.7% | +28.6% |
| github-api.yaml | YAML: API description | 1,048,576 | **13,729** | 24,093 | 22,041 | 23,340 | 24,606 | 22,102 | 10,657 | -37.7% | +28.8% |
| chinook.sqlite | database: SQLite | 1,048,576 | **141,643** | 317,567 | 262,206 | 238,812 | 368,119 | 293,550 | 109,012 | -40.7% | +29.9% |
| kalevala | text: Finnish verse | 638,579 | **144,439** | 167,142 | 164,606 | 165,620 | 154,965 | 143,652 | 109,803 | +0.5% | +31.5% |
| three.min | code: minified JavaScript | 651,651 | **97,234** | 138,759 | 131,420 | 131,944 | 140,036 | 130,314 | 73,349 | -25.4% | +32.6% |
| unicode.txt | table: Unicode characters | 1,048,576 | **49,208** | 123,946 | 112,879 | 108,264 | 144,829 | 120,866 | 36,636 | -54.5% | +34.3% |
| esc50-dog.wav | sound: dog | 441,044 | **18,344** | 25,494 | 22,027 | 24,568 | 25,770 | 23,330 | 13,278 | -16.7% | +38.2% |
| typescript | code: TypeScript compiler | 1,048,576 | **84,652** | 154,618 | 144,926 | 144,552 | 156,013 | 139,726 | 59,390 | -39.4% | +42.5% |
| citm.json | JSON: concert catalog | 1,048,576 | **4,254** | 7,657 | 7,119 | 7,268 | 7,102 | 8,260 | 2,955 | -40.1% | +44.0% |
| guava.jar | program: Java archive | 1,048,576 | **332,359** | 986,060 | 981,802 | 993,652 | 991,425 | 984,964 | 219,380 | -66.1% | +51.5% |
| canada.json | JSON: map outlines | 1,048,576 | **157,746** | 208,683 | 209,927 | 186,380 | 192,239 | 176,470 | 96,290 | -10.6% | +63.8% |
| paper.pdf | compressed: PDF paper | 1,048,576 | **216,070** | 555,355 | 550,837 | 553,508 | 584,909 | 569,312 | too slow | -60.8% |  |
| **All** | 101 files | 72,370,629 | **16,347,188** | 26,473,008 | 25,087,229 | 24,713,660 | 25,446,547 | 23,316,913 | 16,217,162 (without paper.pdf) | -28.3% | -0.5% |

### The 25 datasets that it was built on

| File | What it is | Original | **Ours** | zstd | brotli | xz | bzip2 | bsc | paq8px | Ours against the best fast one | Ours against paq8px |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| audio-noisy | audio: rain, fire, sea | 1,048,576 | **222,922** | 885,288 | 770,698 | 830,280 | 810,376 | 704,636 | 457,026 | -68.4% | -51.2% |
| sao | floats: star catalog | 1,048,576 | **299,762** | 732,079 | 674,615 | 650,276 | 717,160 | 679,014 | 541,232 | -53.9% | -44.6% |
| audio-tonal | audio: bells, siren, birds | 1,048,576 | **269,739** | 963,620 | 842,893 | 913,348 | 860,465 | 688,322 | 452,875 | -60.8% | -40.4% |
| dickens.zip | already compressed | 1,048,576 | **627,440** | 1,048,613 | 1,048,581 | 1,048,688 | 1,053,665 | 1,048,622 | 1,048,528 | -40.2% | -40.2% |
| weather-14ch | sensor: 14 int32 channels | 1,048,576 | **105,787** | 341,031 | 321,711 | 286,320 | 399,226 | 324,664 | 172,482 | -63.1% | -38.7% |
| jena.csv | table: weather CSV | 1,048,576 | **59,213** | 234,345 | 205,829 | 197,820 | 234,820 | 216,408 | 80,181 | -70.1% | -26.2% |
| kodim23 | image: RGB photo | 1,048,576 | **169,161** | 611,884 | 563,524 | 560,120 | 563,550 | 530,866 | 217,251 | -68.1% | -22.1% |
| kodim01 | image: RGB photo | 1,048,576 | **244,068** | 596,896 | 626,858 | 577,328 | 528,008 | 495,072 | 280,082 | -50.7% | -12.9% |
| mr | image: 16-bit MRI (DICOM) | 1,048,576 | **158,293** | 302,150 | 271,989 | 264,592 | 229,405 | 217,434 | 179,744 | -27.2% | -11.9% |
| osdb | database: MySQL binary | 1,048,576 | **194,093** | 343,458 | 312,387 | 314,072 | 300,815 | 259,964 | 216,998 | -25.3% | -10.6% |
| pressure-f64 | floats: measured, f64 | 1,048,576 | **78,703** | 203,705 | 175,935 | 160,556 | 117,382 | 103,474 | 82,609 | -23.9% | -4.7% |
| x-ray | image: 12-bit X-ray | 1,048,576 | **419,017** | 630,303 | 576,209 | 536,956 | 487,012 | 465,840 | 423,152 | -10.1% | -1.0% |
| temperature | sensor: int16 series | 841,102 | **312,071** | 533,394 | 463,417 | 435,268 | 384,902 | 357,762 | 308,801 | -12.8% | +1.1% |
| ecoli | DNA: E. coli genome | 1,048,576 | **253,738** | 261,596 | 258,569 | 273,716 | 282,604 | 256,754 | 246,578 | -1.2% | +2.9% |
| dickens | text: English | 1,048,576 | **219,845** | 313,519 | 305,265 | 310,240 | 285,604 | 252,422 | 201,434 | -12.9% | +9.1% |
| xml | markup: XML | 1,048,576 | **81,669** | 124,864 | 119,727 | 122,044 | 108,056 | 97,172 | 73,154 | -16.0% | +11.6% |
| mozilla | executables (tar) | 1,048,576 | **272,781** | 640,566 | 635,440 | 641,444 | 664,085 | 650,096 | 244,176 | -57.1% | +11.7% |
| sum | executable: SPARC | 38,240 | **7,655** | 11,111 | 10,144 | 9,500 | 12,909 | 11,748 | 6,469 | -19.4% | +18.3% |
| reymont | document: PDF | 1,048,576 | **144,058** | 231,506 | 228,207 | 226,704 | 196,068 | 171,036 | 119,263 | -15.8% | +20.8% |
| nci | database: chemistry text | 1,048,576 | **39,461** | 70,522 | 65,459 | 64,580 | 64,824 | 56,222 | 32,528 | -29.8% | +21.3% |
| samba | source code (tar) | 1,048,576 | **144,795** | 296,625 | 282,533 | 288,656 | 309,227 | 287,836 | 113,955 | -48.8% | +27.1% |
| ptt5 | image: 1-bit fax | 513,216 | **21,590** | 43,644 | 40,939 | 39,860 | 49,759 | 46,642 | 16,907 | -45.8% | +27.7% |
| ooffice | executable: DLL | 1,048,576 | **334,098** | 507,986 | 488,479 | 481,080 | 518,883 | 469,010 | 258,824 | -28.8% | +29.1% |
| webster | text: dictionary | 1,048,576 | **179,699** | 249,777 | 239,314 | 246,792 | 221,791 | 197,826 | 135,273 | -9.2% | +32.8% |
| kennedy.xls | spreadsheet: Excel | 1,029,744 | **12,548** | 64,829 | 61,498 | 51,868 | 130,280 | 72,902 | 7,681 | -75.8% | +63.4% |
| **All** | 25 files | 24,442,398 | **4,872,206** | 10,243,311 | 9,590,220 | 9,532,108 | 9,530,876 | 8,661,744 | 5,917,203 | -42.9% | -17.7% |
<!-- end of grid -->

## Lossless video

Uncompressed video goes in as one file, with its sound if it has any, and comes back exactly. Each frame is told from the one before it, and nothing in the file has to say that it is a video ([how](prototype/FINDINGS.md#films-a-look-at-the-frame-before)).

- **Size**: on 21 clips that were only scored, 48 GB of raw video, ours is 14.9% smaller than the best of five other lossless formats for each clip. It is the smallest on all of them. The lead is 15% to 37% on six clips
  in 4K and 10 bits by Swedish television, and 4% on a computer game.
- **Against the original files**: the two camera masters are published as lossless JPEG 2000. The same 125 frames take 2.75 and 2.78 GB there, and 1.82 and 2.17 GB in ours: 34% and 22% less.
- **Speed**: up to 1080p, clips restore 8 to 149 times as fast as they play. 4K restores at 92 to 189 frames per second, and needs 50 or 60. Of the two camera masters with 12 bits and all colors in full, one keeps up now, at 67 frames per second, and the other
  doesn't: 43 instead of 50. **Packing is slower**: 55 to 97 frames per second in 1080p, 16 to 22 in 4K, and 5 to 10 for the masters, so it can't record 4K in real time.
- **Exact**: every result, ours and theirs, was restored and compared frame by frame. One of the two camera masters wasn't recognized as video at first. That was mended on other clips, but we knew of it from this table.
- **Against the version before** (bca3825), in turns: the two camera masters restore at 67 and 43 frames per second, 18 and 33 before. The other 19 clips are as fast as they were, within 10%, and no clip's size changes by more than 0.06%. **The table below is from bca3825**, and so are the other speeds here.
- **Single raw photos** are packed by the same way: five of six get 3% to 14% smaller than before ([how](prototype/FINDINGS.md#photos-as-the-cameras-sensor-saw-them)).
- **Forms of capture cards**, with three samples of 10 bits in a word (v210, r210), are recognized too, and take no more than 0.13% above the same picture in plain form ([how](prototype/FINDINGS.md#films-the-second-time)).

For scale: H.265 and AV1 at the quality of streaming services took 0.4% to 4% of the raw size on five of these clips, but they aren't lossless then.

<!-- video: written by prototype/video.py report -->

Sizes in percent of the raw clip, so less is better. All of them are lossless, and every frame was compared. Speeds are on 8 threads of a Ryzen 7 9800X3D. Other programs used up to 9% of it while ours was measured, and more with the other formats: the system's load was 0 to 70.

Clips that were only scored, and never tuned on:

| Clip | What it shows | Raw, MB | Ours | FFV1 | H.264 | H.265 | VP9 | AV1 | Ours against the best | Frames/s: needed | Ours restores |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| akiyo | a newsreader, 288p | 46 | **9.8%** | 27.1% | 12.5% | 12.1% | 13.5% | 12.6% | -19.5% | 30 | 4471 |
| bus | a bus in traffic, 288p | 23 | **35.3%** | 49.0% | 42.4% | 41.2% | 41.4% | 40.0% | -11.6% | 30 | 3977 |
| harbour | boats, 576p | 182 | **31.0%** | 39.1% | 43.7% | 44.4% | 42.3% | 41.1% | -20.6% | 60 | 3532 |
| mobcal | a toy train and a calendar, 720p | 346 | **41.1%** | 53.7% | 46.7% | 45.8% | 55.0% | 44.6% | -8.0% | 50 | 1964 |
| four_people | a video call, 720p | 415 | **25.5%** | 31.0% | 30.5% | 31.6% | 33.8% | 30.4% | -16.1% | 60 | 2284 |
| ducks-422 | ducks on water, 720p, 4:2:2 | 461 | **48.4%** | 56.1% | 56.7% | 56.5% | 58.1% | 54.5% | -11.1% | 50 | 1518 |
| blue_sky | trees against the sky, 1080p | 675 | **26.1%** | 34.0% | 34.7% | 34.4% | 41.7% | 32.6% | -19.8% | 25 | 746 |
| crowd_run | a crowd running, 1080p | 778 | **45.5%** | 54.4% | 50.3% | 50.4% | 57.0% | 49.5% | -8.2% | 50 | 703 |
| in_to_tree | a flight towards a tree, 1080p | 778 | **42.9%** | 51.4% | 47.1% | 46.8% | 52.4% | 45.6% | -5.9% | 50 | 714 |
| minecraft | a computer game, 1080p | 933 | **12.6%** | 13.0% | 14.1% | 14.6% | 19.4% | 17.1% | -3.5% | 60 | 471 |
| ducks-2160 | ducks on water, 4K | 3110 | **55.9%** | 59.6% | 62.9% | 63.3% | 61.2% | 61.0% | -6.3% | 50 | 176 |
| boat-10bit | a boat, 4K, 10 bits | 7963 | **23.7%** | 28.3% | 28.5% | 28.3% | 30.6% | 29.7% | -16.3% | 60 | 137 |
| svt-smithy | a smith at work, 4K, 10 bits | 3235 | **14.7%** | 30.8% | 17.7% | 17.3% | 18.8% | 18.4% | -14.8% | 50 | 186 |
| svt-sauna | smoke, 4K, 10 bits | 3235 | **10.5%** | 15.8% | 13.7% | 13.6% | 15.2% | 13.6% | -22.6% | 50 | 189 |
| svt-waterfall | a waterfall, 4K, 10 bits | 3235 | **18.7%** | 28.0% | 23.9% | 24.7% | 25.4% | 24.8% | -21.6% | 50 | 179 |
| svt-forest | a forest by a lake, 4K, 10 bits | 3235 | **15.5%** | 22.6% | 20.3% | 21.4% | 23.2% | 22.5% | -23.9% | 50 | 92 |
| svt-sun | low sun, 4K, 10 bits | 3235 | **16.4%** | 21.9% | 21.7% | 21.7% | 24.2% | 23.6% | -24.3% | 50 | 174 |
| svt-flyover | a flight over water, 4K, 10 bits | 3235 | **11.4%** | 18.1% | 18.8% | 18.5% | 23.8% | 19.8% | -36.8% | 50 | 183 |
| master-smithy | a smith at work, 4K camera master, 12 bits, 4:4:4 | 6221 | **29.2%** | 43.6% | – | 32.9% | 32.2% | 33.7% | -9.3% | 50 | 32 |
| master-waterfall | a waterfall, 4K camera master, 12 bits, 4:4:4 | 6221 | **34.8%** | 43.3% | – | 43.0% | 40.4% | 44.8% | -13.9% | 50 | 18 |
| bunny | drawn film with stereo sound, 360p | 85 | **11.8%** | 33.4% | 16.0% | 15.5% | 19.4% | 18.2% | -23.8% | 24 | 2439 |
| **All** | | 47644 | **25.1%** | 33.2% | – | 30.5% | 31.7% | 31.2% | **-14.9%** | | |

Clips that it may be tuned on:

| Clip | What it shows | Raw, MB | Ours | FFV1 | H.264 | H.265 | VP9 | AV1 | Ours against the best | Frames/s: needed | Ours restores |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| foreman | a face, 288p | 23 | **29.3%** | 38.7% | 33.8% | 33.5% | 35.0% | 33.7% | -12.5% | 30 | 3703 |
| park_joy-720 | people running by a river, 720p | 55 | **40.9%** | 51.5% | 46.0% | 45.5% | 54.7% | 45.5% | -10.0% | 50 | 1214 |
| park_joy-1080 | the same, 1080p | 62 | **41.2%** | 48.8% | 46.5% | 46.7% | 51.4% | 45.6% | -9.6% | 50 | 461 |
| park_joy-2160 | the same, 4K | 100 | **41.9%** | 45.9% | 47.3% | 48.2% | 48.6% | 45.9% | -8.8% | 50 | 114 |
| old_town-720 | a city from the air, 720p | 55 | **41.4%** | 50.2% | 44.7% | 44.5% | 50.0% | 43.2% | -4.3% | 50 | 1214 |
| old_town-1080 | the same, 1080p | 62 | **46.8%** | 53.1% | 50.7% | 50.9% | 53.4% | 49.3% | -5.1% | 50 | 481 |
| old_town-2160 | the same, 4K | 100 | **53.9%** | 57.3% | 58.3% | 58.9% | 57.6% | 56.9% | -5.2% | 50 | 119 |
| sintel | drawn film with stereo sound, 545p | 76 | **3.4%** | 15.4% | 4.2% | 4.5% | 5.7% | 5.2% | -18.3% | 24 | 1426 |
| **All** | | 533 | **38.5%** | 45.6% | 42.5% | 42.8% | 45.3% | 41.7% | **-7.4%** | | |

"Not exact": the format was asked for lossless, but some frames came out changed, so its size doesn't count. "–": it can't take the clip, or a total would lack a clip. [`VIDEO.md`](prototype/results/VIDEO.md) has the speeds of all formats.
<!-- end of video -->

## How Rattle helped

Rattle refuses code that could misuse memory, and checks arithmetic that C lets overflow in silence. The first real piece to move there was the code
that restores zip-style streams (ZIP, gzip, PNG and PDF files hold them), because that is where new test files had just shown two bugs. The port,
1,350 lines of Rattle, found two more, which all tests and 92,000 made-up inputs had missed. Moving the arithmetic coder found a third, porting the last predictors of the Python engine another two there, moving what reads large archives three more in the fast engine, moving tables and pictures another six there, moving sound, sorting and the last bytes seven more, moving numbers in text, word codes and linked records another six, reading and moving the last ones another twelve, the video code and the packing half two more, the proof for archives one, the last ways and measuring what they take another two, and the newest way one. These are the ones that say most:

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
| For `a * b + c` the C compiler uses an instruction that **rounds once instead of twice**, where the processor has one. | Rattle's floats round after each step, so the port asked which of the two was meant. | A table with a column that follows from others **couldn't be restored** by a build for other processors. Now all of them round alike. |
| Limits on memory were kept for each layer, but **not for all of them together**, not for lists of values, and not for the width of a row. | The port had to state one limit for a whole block, and prove that it is kept. | Made-up files of 490 bytes to 214 KB **took 3 to more than 7 GB**. Now they are refused with 75 MB at most. |
| A sorted block named 17 places of its text, and **with some numbers of threads a wrong one went unseen**. | The library that sorts was tried with damaged blocks on 1 to 8 threads, before anything was ported. | A file could have passed the check on one computer and **failed to come back on another**. Now one place is named, and all agree. |
| The bytes around a table **could be a table again**, 60 levels deep, and a table could name **more exceptions than it has values**. | The port had to say how much memory each layer takes at most. | It took a made-up file, and more memory than we promise. Now both are refused. |
| Each thread that restores begins with a copy of what the first part of the data taught, and **that part could be as long as the data**. One predictor also remembered every field of a table for good. | The port had to say how much memory a block takes at most, whatever is in it. | A made-up block of 48 MB **took 3 GB**. Now it is refused, and only the last million fields are kept. |
| Threads go on from what the first part of long data taught. The packer learned **the last byte of that part a moment later** than the decoder, after a table had been copied. | C and the port were compared on 1,000s of made-up pieces, and one of 2 MB didn't come back. | Of 1,000 pieces of 2 to 5 MiB, **3 were lost, without a word** from the packer. Now all come back. This was found before it was published. A new test compares all that both sides have learned. |
| In the coder that follows sorting, a weight **grows with every decision that was certain**, without an end. | The port had to show that the sum stays in range. | It took a made-up file, and 93 million equal decisions. Now such a file is refused. |
| The numbers in a text make a table, and **a single line with 64 numbers made it that wide for every line**, however short. | The port had to say how much memory each way of packing takes at most. | A text of 2 MB **took 237 MiB to restore**, and a large one could have needed more than the 2 GB that we promise, without being made for it. Now the table can't get larger than twice the text. |
| Text that is wrapped to a width loses its line breaks, by a rule for each 64 KiB. The packer kept to one rule for a whole word, and **the decoder changed to the next one within it**. | By reading the C code to write it in Rattle, and asking whether both halves decide by the same thing. | Some texts with accents, followed by plain text, **couldn't be restored, without a word** from the packer. Now they can, also those that older versions packed. |
| An archive is opened until 192 MiB of text have come out, and a piece of it may end there. The packer had gone by the length of the whole file, and **the decoder by that of the piece**. | By the same question, after the one before had been found. | Some large archives of files that repeat a lot **couldn't be restored either**. Now they can, also those that older versions packed. |
| The packer and the decoder both look for the cheapest way through **a whole block of a zip-style stream at once**, however long it is. | By reading the C code, with the question how much memory each step takes. | A gzip file of 294 KB **took 2.2 GB to restore**, more than we promise. Now it takes 0.24. |
| A JPEG picture may store its colors in passes of their own. **The packer counted the first color against a limit, and the decoder all three.** | By reading the C code to write it in Rattle, with the same question. | Large scanned pages with little on them **couldn't be restored, without a word** from the packer. Now they can. |
| A block said how much memory its layers hold, or how much they work with, **whichever is larger**. Restoring needs both. | The port measured one path that took more than its block said. | Many such blocks at once could have needed **more than the 2 GB** that we promise. Now a block says the sum, and restoring keeps to it. |
| PNG files may leave the rows of a picture as they are, instead of changing them first. The packer took that for "nothing to undo" and **never saw that it had a picture**. | The port gave a size that looked odd for a photo. | One such photo: 726,182 to 297,452 bytes, **59% smaller**. Of the 2,695 PNG files on one system, half are made like that, though most are drawings, which this doesn't help. |
| Checksums that follow from an archive's streams are left out, and put back last. But one byte can be **the end of a checksum and also the one that says how to read the LZW data behind it**, and then the decoder needs it first. | By writing down a theorem. It says that archives come back, but only under a condition, and whoever read it saw that C didn't check that. | Such an archive **couldn't be restored, without a word** from the packer. Now it can. No real file is known to be like it, and GIFs aren't, since they bring that byte along. 88 of 200 made ones were lost. |
| In a film, a number says which of a few sets of counts comes next, and **nothing checked that it is one of them**. | By reading the video code, before it was moved. | A damaged film could have made the program that restores **write outside of its memory**. It was found before the video code was published. |
| Notes on the LZW streams of an archive say how many they are, and **nothing counted the memory for them**. | By reading the C code to write it in Rattle. | A made-up file of 53 KB **took 767 MB to restore**. Now it is refused. |
| The place for the numbers of a text grew by doubling, and **what it left behind stayed with the program**. | What short blocks take was measured, in both programs, and compared with what they say. | A text made for it **took 14 MB more than its block said**. None of 469 blocks of real files did. Now the place is made once, at its full size, and each block says 8 MiB more. |

What Rattle guarantees by now:

- **The restoring code can't misuse memory, whatever it is given.** The build proves it. That rules out both of the bugs that the new files had
  shown: a write outside of a buffer, and a choice by memory that was never filled in, which had made some files impossible to restore.
- **The small order-1 compressor gives back every input.** `engine/order1` has the theorem.
- **The fast engine's arithmetic coder gives back what it was given,** whatever the predictor says, as long as both sides use the same one. That is
  proved for the Rattle version of it (`engine/coder64`), for any mix of its steps, and for whole numbers by themselves. The C version wrote the same bytes
  as the Rattle one in each of 1.8 billion made-up steps.
- **In a large archive, the blocks cover the file exactly once,** and no number in it leads outside of the data. A cut archive is always refused. That is proved for the Rattle version of the part that reads the archive (`engine/blocks`), which agrees
  with the C version on 100,000 made-up archives.
- **A whole file comes back from its blocks, or is refused** (`engine/whole`), if each block comes back within the memory that it may take. The program built on this (`engine/fast`) restored all 126 files of the tables above and 9 more, as the C engine had
  packed them. On 7,400 archives, most of them damaged, it came to the same result as C. How it opens and writes files isn't proved, and on one thread it takes up to 6.5 times the cycles of C so far.
- **For all 35 ways to pack a block, what was written comes back** (`engine/inside`), archives with zip-style streams, tables of numbers, pictures, films, text and sorted data among them. Whatever is in such a block, restoring it reads nothing outside of the data, ends, and
  keeps to a limit for what its layers hold. Two theorems ask for something that only a comparison with the file can tell. For JPEG pictures it is that writing the numbers again gives the picture's bytes. For films in some rarer layouts (samples of 10 to 14 bits
  without gaps, or three in 4 bytes, values from a table, lowest bits kept apart, frames that stand again) it is that the frames and what lies around them give the data. For films with one or two bytes a sample and none of that, any bytes come back.
- **What the Rattle engine packs, it can restore.** It packs by 28 of the 35 ways so far, all but scanned pages, video and the five newest, and one theorem covers them all: if packing says that all went well, then the proved restorer makes the file of what was written, within the memory that
  each block states. Where nothing is proved of how a way of packing works, the packer restores what it wrote and compares, which can cost size but not data.
- **If it says that an archive is right, it is.** `fast_check PACKED ORIGINAL` restores what the fast engine packed, without writing anything, and compares it with the original. That a yes means that the format gives just these bytes for the archive is proved. That the two files are read rightly isn't.

**What it can restore of the fast engine's files** is what counts for using it as a check. All of the 158 development files that this version of the fast engine packed **come back**, whole (952 MB) and as pieces of 600 KB, and the port follows its present form only: of the same pieces packed by the version before
(bca3825) all come back too, since only one way is new, but of those of a1b3f43 only 23, and the rest are refused. It takes up to 6.5 times the cycles of C, so checking a file takes longer than packing it: 27 seconds for 201 MB of programs on six threads, where packing takes 6, measured before the check's latest speedup ([more of these](engine/README.md#checking-what-was-packed)). A faster check comes next.

What it doesn't:

- The fast engine is still C, and stays C, since that is the fastest. It gains the fixes. That it writes what the proofs are about is only tested, so whoever wants to be sure of a file has it checked.
- That the memory really taken stays within what a block says is measured, not proved. So is that both programs agree: on real files, and on thousands of made-up blocks for each part, whole and damaged.
- Nothing is proved about speed, and proofs don't make files smaller. They only show where the code isn't doing what we meant.

## Goals

**Critical, before all others: whoever has the disk space for a file can restore it, in 2 GB of memory.** That holds for a file of any size, whole or split into parts. A change that breaks it isn't published.
Met by the fast engine, on Linux ([how](prototype/FINDINGS.md#files-of-any-size-in-2-gb-of-memory)): a file of 6.1 GB came back from five parts with 0.9 GB.

1. **Beat zip** on every kind of data. Met.
2. **One generic engine within 0.5% of the best specialist** (xz, zstd, brotli, 7-Zip's PPMd, FLAC, lossless JPEG XL) on every real-world dataset of
   the benchmark. Met by the Python engine, on 25 of 25 ([`SPECIALISTS.md`](prototype/results/SPECIALISTS.md)).
3. **100 MB/s each way, and 8% smaller than paq8px.** **Not met.** On the 25 datasets it is 18% smaller, though most of its lead is one zip file, a star
   catalog and two sound clips: without those it is 1.0% larger. On new files it is about as large in total, and larger for most files, as the tables above show. With many files at once, the 25 datasets reach 86 MB/s packing and 171 restoring, and all 126 files 53 and 102.
4. **A proof that what goes in comes out.** C is what runs, since it is the fastest, and the proved restorer in Rattle checks what C has packed (`engine/fast_check`). It knows all of the fast engine's ways to pack now. What is left: that check takes 2 to 8 times as long as packing,
   and for JPEG pictures and some layouts of films the proofs lean on the comparison ([where it stands](engine/README.md)).
5. **The best lossless video compressor, fast enough to deliver video.** Uncompressed frames and sound go in as one file, and come back exactly and in real time. The marks are the lossless modes of FFV1, H.264, H.265, VP9 and AV1,
   with FLAC for the sound. The smallest on all 21 scored clips; restoring keeps up in 4K with 10 bits, but for only one of the two camera masters with 12 ([where it stands](#lossless-video)).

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
| [`papers/`](papers/README.md) | Drafts of two papers: what the port to Rattle found, and how the engine works and compares |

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
