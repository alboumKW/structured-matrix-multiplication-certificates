# Verified Integer Bilinear Decompositions for 5x5 Structured Matrix Multiplication (v1.0.0)

Standalone mathematical certificates over the integers `Z` for two `5x5` structured matrix multiplication tensors, formatted in exact `khoruzhii/flip-cpd` `.txt` and `.npy` formats (recursion suffix `rec-0-0-0`, verified against `khoruzhii/flip-cpd` revision `9eeb17f487f14103d7128cf290ae61535d8983b1`).

- **`sk-555` (rank 49 over `Z`):** Improves the characteristic-0 upper bound from **50 to 49** relative to Khoruzhii, Gelß, and Pokutta (ISSAC '26 / arXiv:2511.10786v2); no earlier characteristic-0 bound of 49 or lower was located in Marszałek's `v1.6.0` archive or public records checked through Dec 1, 2026.
- **`sw-555` (rank 62 over `Z`, 541 additions):** Improves the **pure-integer `Z`** upper bound from **64 (605 adds) to 62 (541 adds)** relative to Khoruzhii, Gelß, and Pokutta (2025/2026). Over dyadic rationals `Z[1/2]`, Andrzej Marszałek's `v1.6.0` archive (`sw5_r60_q`) achieves rank 60.

## Summary of Certificates

| Problem | Operation | 2025 Paper Bound (ISSAC '26) | Best Earlier Char-0 Bound (Dec 1, 2026) | New Certificate | Claim | NNZ / Additions | Unique Nonzero Scalars | Files |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :--- | :--- |
| `sk-555` | 5x5 Symmetric x Skew-Symmetric -> General | 50 (Z, 486 adds) | 50 (Z, Khoruzhii et al.) | **49** (Z, `den=1, num=5`) | Strict new characteristic-0 and integer rank bound (-1) | 841 / **718** | `{-4, -3, -2, -1, 1, 2, 3, 5}` | `sk-555-rank49-rec-0-0-0-z.{txt,npy}` |
| `sw-555` | 5x5 Symmetric x (Skew+Diagonal) -> General | 64 (Z, 605 adds) | 60 (Z[1/2], Marszałek v1.6.0) | **62** (Z, `den=1, num=4`) | Strict new pure-integer Z rank bound (-2 vs. 2025 Z; -64 adds) | 690 / **541** | `{-2, -1, 1, 2, 4}` | `sw-555-rank62-rec-0-0-0-z.{txt,npy}` |

Addition counts reflect unoptimized per-form term counts `sum max(0, nnz - 1)` summed over the rows of `U`, rows of `V`, and outputs `c1..c25`. These certificates establish certified upper bounds on bilinear tensor rank; minimality requires separate lower bounds.

## Conventions and Packing

Parameterizations match `khoruzhii/flip-cpd/scripts/generator.py` (`9eeb17f487f14103d7128cf290ae61535d8983b1`) for `5x5` matrices:

- **`s` (Symmetric, dim 15):** Parameters `a1..a15` (or `b1..b15`) ordered upper-triangularly `(i <= j)` with `M[i, j] = M[j, i]`.
- **`k` (Skew-symmetric, dim 10):** Zero diagonal (`M[i, i] = 0`); parameters ordered strictly upper-triangularly `(i < j)` with `M[i, j] = -M[j, i]`.
- **`w` (Skew + Independent Diagonal, dim 15):** Parameters ordered upper-triangularly `(i <= j)` with `M[j, i] = -M[i, j]` for `i < j` and independent diagonal entries `M[i, i]`.
- **`g` (General, dim 25):** Row-major outputs `c_{5i + j + 1} = (A * B)[i, j]` for `i, j in 0..4`.

## Independent Verification

Both verification scripts enforce strict release checks:

- Exact default 2-pair release inventory in `schemes/` (rejecting missing, orphan, or unexpected files; `--dir` allows external scheme directories).
- Strict non-eval linear-form grammar (`m1..mR` strictly preceding `c1..c25`, no adjacent unsigned terms, no duplicate `m_i`/`c_j` lines, contiguous indices, exact variable prefix enforcement).
- Live product checks (no zero left/right factor and no unused product in `c1..c25`).
- Exact upstream `rec-a-b-c` classification check matching `khoruzhii/flip-cpd/src/core/select.h`.
- Full binary `.npy` validation in both scripts (NPY v1/v2 header, C-order `int64`, exact shape `(1, 2 * R * (n_u + n_v + n_w))`, exact payload byte count, positive reduced denominators, `(0, 1)` canonical zeros, unit denominators on `-z`, and entry-by-entry `(U, V, W)` equality with `.txt`).

### 1. Pure-Stdlib Basis Verification (Zero Third-Party Dependencies)

```bash
python verify_stdlib.py
```

Checks all `(E_i, E_j)` basis matrix pairs in exact Python `fractions.Fraction` arithmetic (`150` pairs for `sk-555`, `225` pairs for `sw-555`).

### 2. Symbolic Polynomial Verification (`sympy`, `numpy`)

```bash
python verify_sympy.py
```

Expands `A * B - scheme(A, B)` identically across all `25` polynomial coordinates using exact `sympy.Rational` coefficients derived directly from the strict parser and cross-checks `.npy` coefficients.

### 3. Checksum Verification

```bash
sha256sum -c SHA256SUMS.txt
```

All text files use LF (`\n`) line endings enforced by `.gitattributes`.

## References and License

- Kirill Khoruzhii, Patrick Gelß, Sebastian Pokutta, *Faster Algorithms for Structured Matrix Multiplication via Flip Graph Search*, arXiv:2511.10786v2 / ISSAC '26 (DOI: `10.1145/3815436.3815455`), upstream repository `khoruzhii/flip-cpd` at commit `9eeb17f487f14103d7128cf290ae61535d8983b1` (MIT License, Copyright (c) 2025 Kirill Khoruzhii). No upstream code is redistributed in this bundle.
- Andrzej Marszałek, *Machina Mathematica: computer-assisted and formally verified results on open problems in mathematics*, `hipotures/conjectures` `v1.6.0` (including `results/structured-matrix-products-n4-10`, DOI: `10.5281/zenodo.24688884`, Nov 30, 2026).

Author: Mohammad Arab (`alboumkw`, ORCID `0009-0003-8770-6355`).

Released under the [MIT License](LICENSE). Citation metadata is provided in [CITATION.cff](CITATION.cff).
