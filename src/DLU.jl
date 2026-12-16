"""
    DLU

Square sparse matrices stored as `A = Diagonal(d) + R`: the diagonal `d` as a
dense vector and the off-diagonal part `R = L + U` as a StaticSparse
`SharedSparseMatrix`. Every matrix of a family shares ONE off-diagonal
pattern, so sums, scalar multiples and diagonal scalings (`Diagonal(c) * A`)
are vector operations on `d` and on `R`'s stored values.

The intended use is building finite-difference systems such as the HJB system
`(ρI - Σₖ Diagonal(cₖ) Aₖ) v = u` and solving them with Jacobi (CPU or GPU) or
Gauss-Seidel / SOR (CPU), which converge for strictly diagonally dominant
matrices.

Storage is generic: with `using CUDA`, `adapt(CuArray, A)` moves a matrix to
the GPU, and assembly, products, the dominance check and Jacobi run there.
"""
module DLU

using LinearAlgebra
using SparseArrays
using SparseArrays: getcolptr
using StaticSparse
using StaticSparse: SharedSparseMatrix, SharedSparseBatch, SparsePattern
import StaticSparse: pattern, samepattern, checkpattern, batchsize, adapt_shared, convert_indices
import Adapt

export DLUMatrix, DLUBatch, offdiag_pattern, share_offdiag,
       offdiag, assemble, assemble!, add_diagonal!,
       offdiag_rowsums, dominance_ratio, isdiagdominant, checkdominance,
       jacobi, jacobi!, gauss_seidel!, sor!, residual!, SolveInfo,
       # re-exported from StaticSparse
       SparsePattern, pattern, samepattern, checkpattern, batchsize, adapt_shared, convert_indices

include("pattern.jl")
include("matrix.jl")
include("arithmetic.jl")
include("batch.jl")
include("dominance.jl")
include("solvers.jl")

end # module
