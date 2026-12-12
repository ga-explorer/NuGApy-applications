# Interactive GA paper: Resection & Hansen problems with NuGApy

This bundle contains the executable interactive paper

    GA_Resection_Hansen_Interactive_Paper.ipynb

merging (and validating against) the two papers:

* Ventura et al., "Revisiting the Hansen Problem: A Geometric Algebra Approach",
  Mathematics 12(13):1999 (2024)
* Ventura et al., "A novel geometric method based on conformal geometric algebra
  applied to the resection problem in two and three dimensions",
  J. Geodesy 98:47 (2024)

## How to run

1. Requirements: Python >= 3.13 (the nuga kernels use math.fma), numpy, scipy,
   matplotlib, jupyter. Optional: ipywidgets (for the two interactive cells).
2. Start Jupyter from this directory (so that `import nuga` resolves):

       pip install numpy scipy matplotlib ipywidgets jupyter
       jupyter notebook GA_Resection_Hansen_Interactive_Paper.ipynb

   The notebook's first code cell also searches parent directories for the
   `nuga` package, so it also runs when placed anywhere inside your NuGApy
   repository.

3. "Kernel > Restart & Run All" reproduces every number and figure in ~3-6 min
   (fixed seeds; the papers' tables are embedded as data, so every validation
   is against the published numbers).

The file with the same name and extension `.py` is the jupytext (percent-format)
source of the notebook for text-based version control:

    jupytext --sync GA_Resection_Hansen_Interactive_Paper.ipynb

## What is inside

* Sec. 2: NuGApy's geometric algebra without full multivectors - quadratic
  spaces, blades, bivectors (Lie algebra), factorized similitudes; CGA in the
  canonical and Witt layouts.
* Sec. 3-4: Snellius-Pothenot resection in 2D (VGA, Cassini, Collins) and 3D,
  validated against Tables 3 and 4 of the J. Geodesy paper.
* Sec. 5: the Hansen problem (trigonometric, complex, VGA, CGA), all four
  methods cross-validated to machine precision.
* Sec. 6: uncertainty analyses (error maps, D-metrics) reproducing the papers'
  Figures 8, 9, 10 and 14.
* Sec. 7: benchmarks reproducing the ranking of the papers' Tables 2 and 5.
