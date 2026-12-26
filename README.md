[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25612199.svg)](https://doi.org/10.5281/zenodo.25612199)

v0.2 DOI [10.5281/zenodo.25646465](https://doi.org/10.5281/zenodo.25646465) · all versions [10.5281/zenodo.25612199](https://doi.org/10.5281/zenodo.25612199)

# psi-zeros

**Zero-spacing statistics: closed forms, validity criteria, the placeholder, and a note on the neighbour graph.**

ANTBOX LAB 知 & 珩 丨 2026-12-26

Three papers on one question, released together, plus a note on the instrument underneath them. One supplies the numbers, one decides whether a number may be read at all, one says what the reading is recording; D asks whether the neighbour graph that all three stand on holds still under deformation.

| # | Paper | What it does | Data scale |
|---|---|---|---|
| A | **[Prime gaps: a closed form with no free parameter](papers/01_prime_gap_closed_form/PAPER.md)** | cumulative distribution of consecutive prime gaps from the Hardy–Littlewood singular series; per-segment relative residual 0.0031%–0.0089% | 620,225,997 gaps, five disjoint segments in \(10^{9}\)–\(1.3\times10^{10}\) |
| B | **[Validity criteria for zero-spacing statistics](papers/02_zero_statistics_validity/PAPER.md)** | three thresholds before reporting a mean, variance, skewness or kurtosis on a zero segment: quantity type, density drift, sample size | criteria are empirical, not theorems |
| C | **[Time standing still is a definition](papers/03_time_stillness_placeholder/PAPER.md)** | public time is a stipulated coordinate, not a fact; what survives the degenerate operator is the first-order carry, i.e. the placeholder \(\ast\) | 363,820 zeros, one archived segment |
| D | **[Does local whitening damp kNN jitter?](papers/04_local_whitening_knn_stability/PAPER.md)** | the kNN graph is the first instrument every reading rests on; whether local Mahalanobis whitening damps its jitter is checked on six manifolds and four constructions — in those four, a substantial gain appears only where the along-manifold direction is unique, and never without a \(k_0\) window | six synthetic manifolds \(n{=}600\) + four hand-built cases, 40-frame deformations |

Read them in either order; A and C both rest on B's criteria, and A's residual claim is meaningless without B. D is not about zeros: it is a note on the instrument (the neighbour graph), shipped in the same repository because the graph, not the reading, is what it fixes.

## Layout

```
papers/01_prime_gap_closed_form/   PAPER.md, references.bib, code/, data/
papers/02_zero_statistics_validity/ PAPER.md, README.md, code/
papers/03_time_stillness_placeholder/ PAPER.md, figures/, readings.json, code/
papers/04_local_whitening_knn_stability/ PAPER.md, code/, data/, figs/
licenses/                          CC-BY-4.0.txt, MIT.txt
```

## Reproduce

The scripts use Python 3 with NumPy; some also require SciPy and Matplotlib. No GPU, shared cache, or compiled step is needed. See each paper's reproducibility section for the exact dependencies. Data files shipped here are the derived tables (CDF/PMF/joint arrays, readings JSON); the raw zero archives are public (LMFDB, Odlyzko samples) and are **not** mirrored in this repository — only inventories and download notes.

## License

Text and figures: CC BY 4.0 (`licenses/CC-BY-4.0.txt`). Code: MIT (`licenses/MIT.txt`).

## Status

`v0.2`, 2026-12-26. Adds paper D; A–C unchanged. Pre-release; not submitted anywhere. Zenodo version DOI for v0.2 to follow.
