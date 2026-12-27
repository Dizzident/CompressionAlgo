# Papers

Two drafts, kept in step with the engine:

| Draft | What it is about | Aimed at |
|---|---|---|
| [proofs/paper.tex](proofs/paper.tex) | The faults that the port to Rattle found in the C engine, and how the proof is divided | CPP (Certified Programs and Proofs). The deadline for 2027 was in September 2026 |
| [compression/paper.tex](compression/paper.tex) | How the engine finds the process that made the data, and how it compares | DCC (Data Compression Conference). The deadline for 2027 was in October 2026 |

## They can't be submitted as they are

The drafts were written mostly by Claude, an AI system. Both places have rules about that (read on 2026-12-27):

- [CPP](https://discourse.rocq-prover.org/t/cfp-cpp-2027-certified-programs-and-proofs/3063) follows ACM: the work must represent the authors' own contributions and may not be "primarily the result of the tool's generative capabilities". The authors answer
  for all of it.
- [IEEE's Signal Processing Society](https://signalprocessingsociety.org/publications-resources/publication-guidelines/policy-on-using-large-language-models-llms), which lists DCC, calls it unacceptable to have such a tool write most of a manuscript, or all of any section. DCC's own pages say nothing about it.

So these are reports for whoever reads the repository, and material for an author who writes the submission, has checked each claim, and says what the AI's part was. Whether the engine and the proofs themselves count as the author's contribution is a question for the chairs, best asked early.

## Before every push to main

1. `python3 papers/figures.py` writes every number and table again, from the result files, `FINDINGS.md`, `engine/README.md` and [faults.csv](faults.csv). It stops if a paper uses something that isn't there.
2. Add new faults to `faults.csv`: what it does, whether ordinary data triggers it, and whether it was published.
3. Read the numbers that are typed into the papers. Each has a comment that says where it is from.
4. Read the claims: what is proved, what isn't, and what the engine loses.

`python3 papers/figures.py --check` says whether step 1 was forgotten.

## To build them

They need a LaTeX system, with BibTeX. `cd papers/proofs && latexmk -pdf paper.tex`. Both use LaTeX's plain article class for now, and get the conference's template when one is chosen: 12 pages without references for CPP, 10 pages with everything for DCC.
**They haven't been built yet**, since the machine that they were written on has no LaTeX. `figures.py` only checks names, references and brackets.

## What is missing

- A comparison with kanzi, bzip3, zpaq, mcm and OpenZL, for the second one.
- Speeds on a second processor, and on one without AVX-512.
- A real search for related work. So far there are a few quick ones, and what they found was checked on the pages of the papers or at Crossref.
- For the first one: how often the packer's trial fails, and how many of the faults a port without contracts would have found.
