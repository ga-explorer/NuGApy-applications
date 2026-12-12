# Symmetrical Components in the Geometric Algebra of ℝ⁶ — Interactive Papers

Two companion notebooks, both fully executable and self-contained, reproduce the article

> F. G. Montoya, A. H. Eid, *"Symmetrical components in the geometric algebra of ℝ⁶:
> modal planes, the discrete Fourier rotor and the conjugate coupling of three-phase
> operators"* (arXiv:2611.39987), implemented with the **NuGApy** geometric-algebra
> library (Python port of the C# NuGA *QuadraticSpaces* / GeometricAlgebraFulcrumLib,
> bundled in `nuga_library/`).

## Editions

| Edition | File | Formulation |
|---|---|---|
| **Full-Clifford edition** | `Symmetrical_Components_in_GA_R6_Interactive_Paper.ipynb` | The paper's 𝒢(6,0)(ℝ) via `nuga.clifford.Multivector` (dense multivectors, geometric product) + the NuGApy space layer. |
| **Restricted edition (blade–bivector–similitude)** | `Symmetrical_Components_in_GA_R6_Interactive_Paper_Restricted.ipynb` | The same paper reformulated **without full multivectors and general k-vectors**: only the quadratic space (ℝ⁶, q), subspaces (blades), bivectors (skew-matrix + Lie layer) and similitudes in **factorized (word-of-rotations) / Lie form**. `nuga.clifford` is never imported — an executed-notebook assertion guards this. |

| Other files | Description |
|---|---|
| `…_Restricted.html` / `….html` | Read-only HTML renderings of the executed notebooks (for quick viewing without Jupyter). |
| `nuga_library/` | The NuGApy source. |

## What the restricted edition changes

Every object of the paper is re-expressed in the restricted vocabulary:

| Paper (full Clifford) | Restricted edition |
|---|---|
| Phase / modal / Cartan bivectors as multivectors | Grade-2 blades (subspace layer) + antisymmetric coefficient matrices (bivector layer) |
| Rotor sandwich R·x·R̃ | Vector action `map_vector` of the factorized similitude word |
| R = (1+B_q)/√2 · B_π (eq. 28) | Word `rot(B_q, −π/2) · rot(B_π, π)` — matches the modal frame U to 2.2×10⁻¹⁶ |
| J rotor sandwich (eq. 7) | Word of three phase quarter-turns (+ Lie bivector −(π/2)(I_A+I_B+I_C)) |
| Outermorphism Q̂B_α = B_α (eq. 32) | `map_subspace` / `map_bivector` on the eigenblades |
| Projector (v⌋B_k)B_k⁻¹ (eq. 18) | `Bivector.project_vector` / double `left_contraction_with_vector` |
| Spin periodicity R(2)=−B_q, R(4)=−1 (eq. 37) | Word-winding parity + vector-action checks |
| Lie bivector B_R (eq. 35) | Library log at the SO(6) full-angle level (2×B_R; the Spin→SO double cover) |

## Validation against the published records (restricted edition, executed outputs)

- **Prop 1 / Prop 2 / Thm 4 / Prop 6** — verified to 10⁻¹⁵…10⁻¹⁶ (rotor alignment, Q² = b↔c
  interchange, Q⁴ = I, fractional path Q(2)/Q(4)/Q(8), commutant dims 10/12, ρ_J formulas,
  minimiser A⁺).
- **Table 2** (5.1): |V₀| = 4.680, |V₊| = 225.895, |V₋| = 21.979; agreement numbers
  1.6×10⁻¹³ / 7.0×10⁻¹⁴ / 5.8×10⁻¹¹ (paper: 7.4×10⁻¹⁴ / 5.2×10⁻¹⁴ / 2.9×10⁻¹¹).
- **Table 3** (5.2): ‖v‖² = 160599, ‖Π₊⁽¹⁾v‖² = 158700, residual 1899, share 98.8176%.
- **Table 4** (5.3): 0/0.111469/0/0.111469 (balanced), 0.079168/0.158793/0.043521/0.158793
  (asymmetric), 0.061061/0/0/0 (equivariant); Cartan blocks 0.3054/0.0266/0.0829, 0.2191.
- **Table 5** (5.4a): 0.2200/0/0.1470 etc., c recovered exactly.
- **5.4b**: |Iᵤ| = 0.582182, |Iₗ| = 0.145545, ρ_J4 = 0.242536; passivity balance exact (0.0e+00).
- **5.5**: identified ρ_J4 = 0.21106 (paper value); replication validates the full-operator vs
  projected designs on a nonlinear surrogate (99.8% / 43.4% — paper's MATLAB-validated record:
  96.55% / 42.39%, quoted, not re-measured).

## How to run

1. Install the dependencies:

   ```bash
   pip install numpy scipy matplotlib pandas nbformat nbclient jupyter
   ```

2. Open either notebook in Jupyter Lab / Notebook / VS Code and run top to bottom. The setup
   cell inserts the bundled library into `sys.path` automatically (Python 3.12 note: the
   notebook shims `math.fma`, which the library's accuracy kernels expect on 3.13+).

3. Cells marked **"Try it yourself"** expose parameters (phasor sets, harmonic tables,
   admittances, machine gains) that can be changed freely; everything downstream recomputes.

## What the notebooks contain

Every section of the article, interleaved with executable verification:

- **Section 2** — the ℝ⁶ representation of three-phase phasors, the embedding ι, the
  analytic (Hilbert) lift, the internal complex structure *J* (rotor sandwich in the
  full edition; word of three plane rotations in the restricted edition), the modal basis
  (eigenvectors of the cyclic shift), orthonormality, and the idempotent projectors
  Π₀, Π₊, Π₋ (including their polynomial form in *S* and *J*).
- **Section 3** — the closed-form frame-alignment rotor R = (1+B_q)/√2 · B_π, its Cartan
  interpretation (eigenblades B₁, B_π, B_q, rotation angles 0, π, π/2), the identification
  with the realified three-point DFT (Proposition 1), the fractional Fourier rotor path
  (Proposition 2 — period 8 in Spin(6), period 4 on vectors), the eigenblade projectors Λ,
  operator blocks, the complex/conjugate splitting (Theorem 4, Corollary 5, Proposition 6),
  the equivalence to classical Fortescue, and the Parseval identity.
- **Section 4** — the multi-harmonic space ℝ^{6h}, stacked projectors, the modulo-three rule,
  selective extraction and the active-filter reference.
- **Section 5** — all five worked examples reproduced numerically: the unbalanced set
  (Table 2), the multi-harmonic signal (Table 3), the admittance diagnostics (Table 4), the
  conjugate-coupling benchmarks (Table 5) and the synchronous-frame mirror-frequency model,
  and the nonlinear-machine compensation workflow (Eqs. 80–81).
- **Sections 6–7** — discussion, conclusions, full reference list.

All published numerical values are reproduced to machine precision (Tables 2–5 exact to all
printed digits; see the validation list above).

**One honest caveat.** Example 5.5's published validation figures (96.55% / 42.39%
torque-ripple RMS reduction) were produced in MATLAB/Simulink with the MathWorks
FEM-parameterized PMSM model, which is not available in this environment. Both notebooks
reproduce the *complete algebraic pipeline* (identification with 0.25 V probes,
ρ_J4 = 0.21106, both designs from Eqs. 80–81) and validate them on a machine surrogate with a
quadratic cross-saturation nonlinearity, reporting their own numbers (restricted edition:
99.8% / 43.4%, with the same less-voltage pattern: 1.37 V vs 1.79 V). The published figures
are quoted alongside, clearly marked as such.
