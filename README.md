# DLU

Sparse square matrices stored as **diagonal + off-diagonal**, `A = Diagonal(d) + R`,
for building and solving strictly diagonally dominant systems with iterative
methods (Jacobi, Gauss-Seidel, SOR), on the CPU or the GPU.

- `d` is a dense vector.
- `R = L + U` is a [StaticSparse](https://github.com/MayEcon/StaticSparse)
  `SharedSparseMatrix` on an off-diagonal pattern (no diagonal positions).
- **All matrices of a problem share one off-diagonal pattern.** Sums, scalar
  multiples, `Diagonal(c) * A`, `A * Diagonal(c)` and `λI ± A` are then plain
  vector operations on `d` and on `R`'s values, and the result points at the same
  pattern object.

The target use is the finite-difference (upwind) discretisation of an HJB
equation, `ρv = u + A(α) v`, where the generator `A(α)` is a sum of fixed
difference operators scaled row-wise by policy-dependent coefficients.

## Install

Neither package is registered. In the environment where you use DLU:

```julia
] add https://github.com/MayEcon/StaticSparse
] add https://github.com/MayEcon/DLU
```

To work on DLU itself, `Project.toml` already points Pkg at StaticSparse
(`[sources]`, Julia ≥ 1.11), so from a clone:

```
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

## Quick start: an HJB system

```julia
using DLU, SparseArrays, LinearAlgebra

N = 500; x = range(0, 1; length=N); h = step(x)
Dfwd = spdiagm(0 => [-ones(N-1); 0.0], 1 => ones(N-1)) / h      # forward difference
Dbwd = spdiagm(0 => [0.0; ones(N-1)], -1 => -ones(N-1)) / h     # backward difference
Dxx  = spdiagm(-1 => ones(N-1), 0 => [-1; -2ones(N-2); -1], 1 => ones(N-1)) / h^2

# Fixed operators on ONE shared off-diagonal pattern
B = DLUBatch([Dfwd, Dbwd, Dxx])
ρ = 1.0; σ²½ = fill(0.002, N); u = log.(1 .+ x)
μ = 0.3 .* (0.5 .- x)                                            # policy-dependent drift

# 1) Operator syntax (allocates, keeps the shared pattern)
Df, Db, Dx = collect(B)
M = ρ*I - (Diagonal(max.(μ, 0))*Df + Diagonal(min.(μ, 0))*Db + Diagonal(σ²½)*Dx)

# 2) In place, no allocation: M = shift*I + Σₖ Diagonal(cₖ) * B[k]
assemble!(M, (-max.(μ, 0), -min.(μ, 0), -σ²½), B; shift = ρ)

isdiagdominant(M)        # true
dominance_ratio(M)       # ‖D⁻¹R‖∞ < 1, the Jacobi contraction factor

v, info = jacobi(M, u; tol = 1e-10)                  # CPU or GPU
v, info = gauss_seidel!(zeros(N), M, u; direction = :symmetric)   # CPU
```

Inside policy iteration, keep `M`, `v` and a workspace and reuse them:

```julia
work = (similar(u), similar(u), similar(u))
for iter in 1:maxit
    μ = drift(policy(v))
    assemble!(M, (-max.(μ, 0), -min.(μ, 0), -σ²½), B; shift = ρ)
    jacobi!(v, M, u; work = work)           # warm start from the previous v
end
```

## Example: consumption-savings problem

[`examples/consumption_savings.jl`](examples/consumption_savings.jl) solves the
continuous-time income-fluctuation problem (CRRA utility, two income states, a
borrowing limit) by implicit upwind policy iteration, in the style of Achdou,
Han, Lasry, Lions & Moll. The difference operators and the income switching
matrix form a `DLUBatch`; each iteration re-assembles the system in place and
solves it with Jacobi or Gauss-Seidel, and the result is checked against a
direct sparse solve.

```
julia --project=examples -e 'using Pkg; Pkg.instantiate()'
julia --project=examples examples/consumption_savings.jl          # CPU
julia --project=examples examples/consumption_savings.jl --gpu    # GPU (add CUDA to examples/ first)
```

CI runs the CPU version.

## API

| | |
|---|---|
| `DLUMatrix(S)`, `DLUMatrix(P, S)`, `DLUMatrix(d, R)` | from a `SparseMatrixCSC` (new pattern / given pattern) or from parts |
| `share_offdiag(mats)`, `offdiag_pattern(mats)` | put several sparse matrices on one off-diagonal pattern |
| `DLUBatch(mats)`, `B[k]` | `K` components on one pattern (`n×K` diagonals + `nnz×K` values) |
| `assemble!(A, coeffs, B; shift)`, `assemble` | `A = shift*I + Σₖ Diagonal(cₖ) B[k]`, no allocation |
| `A ± B`, `α*A`, `D*A`, `A*D`, `λI ± A`, `A ± D` | pattern-preserving arithmetic |
| `lmul!`, `rmul!`, `axpy!`, `axpby!`, `add_diagonal!` | in-place versions |
| `A*x`, `mul!(y, A, x, α, β)`, `residual!(r, A, x, b)` | products |
| `offdiag_rowsums`, `dominance_ratio`, `isdiagdominant`, `checkdominance` | dominance checks |
| `jacobi!`, `jacobi` | (damped) Jacobi, CPU and GPU |
| `gauss_seidel!`, `sor!` | Gauss-Seidel / SOR, forward, backward or symmetric sweeps, CPU |
| `diag(A)`, `offdiag(A)`, `pattern(A)`, `Matrix(A)`, `SparseMatrixCSC(A)` | access and conversion |

Solvers return `(x, info::SolveInfo)` with `converged`, `iterations`, `change`
(last update, ∞-norm) and `residual` (`‖b - Ax‖∞`). By default they first call
`checkdominance` (one pass over the values); pass `check=false` to skip it.

## Convergence notes

- Strict row diagonal dominance guarantees convergence of Jacobi and
  Gauss-Seidel (and SOR with `0 < ω ≤ 1`) from any starting point.
- Jacobi's ∞-norm contraction factor is `dominance_ratio(M)`. For
  `ρI - A` this is `s/(ρ + s)` with `s ≈ σ²/h² + |μ|/h`, so it gets close to 1
  when ρ is small relative to the diffusion on a fine grid. An implicit time
  step (`shift = ρ + 1/Δ`, right-hand side `u + v/Δ`) improves it a lot.
- Gauss-Seidel is never slower than Jacobi for these M-matrices, and sweeping
  in the direction of the drift helps: try `direction = :symmetric`.
- The stopping rule is on the update size. With contraction `q`, the error is
  at most `q/(1-q)` times the last change.

## GPU

```julia
using CUDA, DLU
Bg = adapt(CuArray, convert_indices(Int32, B))      # cuSPARSE prefers Int32 indices
Mg = assemble((-max.(μg, 0), -min.(μg, 0), -σ²½g), Bg; shift = ρ)
vg, info = jacobi(Mg, CuArray(u); checkevery = 10)
```

(`adapt` is `Adapt.adapt`, also available as `DLU.Adapt.adapt`.) Assembly,
arithmetic, dominance checks and Jacobi run on the GPU; the off-diagonal
product goes through StaticSparse's cuSPARSE extension. `checkevery` sets how
often the convergence test (a GPU reduction) runs. Gauss-Seidel/SOR are
sequential and CPU only. Use `adapt_shared(CuArray, mats)` to move several
`DLUMatrix`es while keeping one copy of the pattern on the device.

## Tests

```
julia --project=. -e 'using Pkg; Pkg.test()'
```

GPU tests need an NVIDIA GPU:

```
julia --project=test/gpuenv -e 'using Pkg; Pkg.add(url="https://github.com/MayEcon/StaticSparse"); Pkg.develop(path="."); Pkg.add("CUDA")'
julia --project=test/gpuenv test/gpu.jl
```
