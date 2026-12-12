# Interactive Paper: Ray-Tracing Propagation Modeling Based on Homogeneous Geometric Algebra

An interactive, executable merge of three papers — all by **Ahmad H. Eid, Sherif M. Abuelenin, Heba Y. Soliman** (Port-Said University):

1. *Ray-Tracing Propagation Modeling Based on Homogeneous Geometric Algebra* — IEEE Access (2019)
2. *Efficient ray-tracing procedure for radio wave propagation modeling using homogeneous geometric algebra* — Electromagnetics 42:8 (2020), DOI 10.1080/02726343.2020.1811937
3. *Using Geometric Algebra for Formulating Electromagnetic Propagation Ray-Tracing Preprocessing* — Recent Advances in Engineering Mathematics and Physics, Springer (2020), DOI 10.1007/978-3-030-39847-7_19

reformulated with the **NuGApy** library using **quadratic spaces, subspaces (blades), bivectors, and similitudes (the factorized/Cartan and Lie representations)** — with **no full multivectors and no general k-vectors anywhere**: every geometric product of vectors is evaluated through its blade-grade parts (outer product + contractions), every versor is either a factorized reflection-product or a bivector exponential.

## Contents

| file | what it is |
|---|---|
| `nuga_hga_interactive_paper.ipynb` | the interactive paper (Jupyter): full merged paper text, all derivations, all code, all figures, all validation results — executed top to bottom with zero errors |
| `interactive_paper.html` | self-contained HTML export: the same paper with embedded figures/outputs, collapsible code cells, floating table of contents, full-text search, figure lightbox, and a validation dashboard |
| `hga_rt.py` | the ray-tracing engine (the paper's Algorithm I and all formulas of its Tables II–III), built purely on NuGApy blades/similitudes; also the GMac-style "compiled" kernels |
| `hga_bench.py` | the GA-vs-VA benchmark harness (papers' Figs 4/6/7 & Table IV setting) |
| `nuga/` | the NuGApy library (spaces, subspaces, bivectors, similitudes, converters, geometry, validations) |

## Running

```bash
pip install numpy scipy matplotlib ipykernel nbformat   # (Python ≥ 3.13 for math.fma)
jupyter lab nuga_hga_interactive_paper.ipynb            # or VS Code / nbconvert
# re-execute everything:
python -m jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=900 nuga_hga_interactive_paper.ipynb
```

The notebook imports `nuga` and `hga_rt` from this directory, so run it in place.

## Validations performed (all executed live, seeded RNG)

- **Geometric product table (paper Table I)** — reconstructed canonically, cross-checked on NuGApy blade products.
- **Tables II–III primitives** (points/lines/planes as blades, reflections, signed distances) — agree with the papers' own VA formulas to machine precision.
- **Algorithm I** (image-method ray tracing, 2D and 3D, with the lit-region surface-inclusion optimization of Fig. 2/Table IV) — exact path-set and path-length agreement with two independent hand-written VA reference implementations for m = 1, 2, 3 reflections (14 paths in 2D; 2/7/19 in 3D).
- **Law of reflection** at every bounce of every path: violation ≤ 1e-13 degrees.
- **E-field (Eq. 1)** and 61×61 coverage heatmap on the validated path set.
- **Performance tiers** reproducing the papers' GMac lesson: general blade runtime vs hand-coded VA vs compiled (inline-expanded) blade formulas.
- **Future-work structures**: CGA sphere blades + translation versors, PGA motors (NuGApy's richer geometric spaces on the same substrate).

All original results belong to the cited authors; this artifact is a faithful reimplementation for reproducibility.
