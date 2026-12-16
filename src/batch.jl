"""
    DLUBatch(mats)                    # DLUMatrix values on one pattern, or SparseMatrixCSCs
    DLUBatch(diag::AbstractMatrix, off::SharedSparseBatch)

`K` component matrices on one shared off-diagonal pattern, stored as an
`n × K` diagonal matrix (column `k` = diagonal of component `k`) and a
StaticSparse `SharedSparseBatch` (`nnz × K` off-diagonal values).

This is the natural container for the fixed finite-difference operators of an
HJB problem (forward and backward differences, second differences, ...). The
system for a given policy is then assembled with [`assemble!`](@ref) without
allocating. `B[k]` is component `k` as a `DLUMatrix` of views (no copy).
"""
struct DLUBatch{T,M<:AbstractMatrix{T},B<:SharedSparseBatch{T}}
    diag::M
    off::B
    function DLUBatch(diag::AbstractMatrix{T}, off::SharedSparseBatch{T}) where {T}
        m, n = matsize(off)
        m == n || throw(DimensionMismatch("components must be square, got $m×$n"))
        size(diag) == (n, batchsize(off)) ||
            throw(DimensionMismatch("diagonal matrix must be $n×$(batchsize(off)), got $(size(diag))"))
        new{T,typeof(diag),typeof(off)}(diag, off)
    end
end

function DLUBatch(mats::AbstractVector{<:DLUMatrix})
    isempty(mats) && throw(ArgumentError("need at least one matrix"))
    A1 = first(mats)
    for A in mats
        _checkdlu(A1, A)
    end
    T = mapreduce(eltype, promote_type, mats)
    n, K = size(A1, 1), length(mats)
    Dg = similar(A1.d, T, n, K)
    for (k, A) in enumerate(mats)
        copyto!(view(Dg, :, k), A.d)
    end
    return DLUBatch(Dg, SharedSparseBatch([with_values(A.R, convert(AbstractVector{T}, nonzeros(A.R))) for A in mats]))
end
DLUBatch(mats::AbstractVector{<:SparseMatrixCSC}) = DLUBatch(share_offdiag(mats))
DLUBatch(mats::Tuple) = DLUBatch(collect(mats))

StaticSparse.pattern(B::DLUBatch) = pattern(B.off)
StaticSparse._pat(B::DLUBatch) = pattern(B.off)
StaticSparse.batchsize(B::DLUBatch) = size(B.diag, 2)
Base.length(B::DLUBatch) = batchsize(B)
Base.size(B::DLUBatch) = (batchsize(B),)
Base.firstindex(B::DLUBatch) = 1
Base.lastindex(B::DLUBatch) = batchsize(B)
Base.keys(B::DLUBatch) = Base.OneTo(batchsize(B))
Base.getindex(B::DLUBatch, k::Integer) = DLUMatrix(view(B.diag, :, k), B.off[k])
Base.iterate(B::DLUBatch, k::Int=1) = k > batchsize(B) ? nothing : (B[k], k + 1)
Base.eltype(::Type{<:DLUBatch}) = DLUMatrix
Base.copy(B::DLUBatch) = DLUBatch(copy(B.diag), copy(B.off))

function Base.show(io::IO, B::DLUBatch{T}) where {T}
    n = size(B.diag, 1)
    print(io, "DLUBatch{", T, "}: ", batchsize(B), " components of size ", n, "×", n,
          " with ", nnz(pattern(B)), " off-diagonal entries each")
end

"""
    convert_indices(::Type{Ti}, A::DLUMatrix)
    convert_indices(::Type{Ti}, B::DLUBatch)

Copy with index type `Ti` for the off-diagonal pattern (e.g. `Int32`, which
cuSPARSE prefers). Convert a batch (one pattern) rather than its matrices one
by one, so the pattern stays shared.
"""
function StaticSparse.convert_indices(::Type{Ti}, A::DLUMatrix) where {Ti<:Integer}
    P = convert_indices(Ti, pattern(A))
    return DLUMatrix(A.d, with_values(P, nonzeros(A.R)))
end
function StaticSparse.convert_indices(::Type{Ti}, B::DLUBatch) where {Ti<:Integer}
    P = convert_indices(Ti, pattern(B))
    return DLUBatch(B.diag, SharedSparseBatch(P, B.off.values))
end

Adapt.adapt_structure(to, B::DLUBatch) = DLUBatch(Adapt.adapt(to, B.diag), Adapt.adapt(to, B.off))

"""
    adapt_shared(to, mats::AbstractVector{<:DLUMatrix}) -> (P_dev, mats_dev)

Move matrices that share one off-diagonal pattern (e.g. to `CuArray`) and
keep ONE copy of the pattern on the device.
"""
function StaticSparse.adapt_shared(to, mats::AbstractVector{<:DLUMatrix})
    P, Rs = adapt_shared(to, [A.R for A in mats])
    return P, [DLUMatrix(Adapt.adapt(to, A.d), R) for (A, R) in zip(mats, Rs)]
end

# --- assembly -------------------------------------------------------------------------
"""
    assemble!(A::DLUMatrix, coeffs, B::DLUBatch; shift=0)

Overwrite `A` with

    A = shift*I + Σₖ Diagonal(cₖ) * B[k]

where `cₖ` is column `k` of the `n × K` matrix `coeffs`, or the `k`-th entry of
a collection of `K` coefficients (each a length-`n` vector or a scalar).
`shift` is a scalar or a length-`n` vector added to the diagonal. `A` must be
on `B`'s pattern. Nothing is allocated, and the same broadcasts run on the GPU.

Typical HJB use (upwind finite differences, `ρv = u + μ v' + ½σ² v''`):

    B = DLUBatch([Dfwd, Dbwd, Dxx])              # fixed operators
    assemble!(M, (-max.(μ, 0), -min.(μ, 0), -σ.^2 ./ 2), B; shift = ρ)
    jacobi!(v, M, u)                           # solves (ρI - A(μ)) v = u
"""
function assemble!(A::DLUMatrix, coeffs, B::DLUBatch; shift=false)
    checkpattern(A.R, B.off)
    K = batchsize(B)
    cs = _coefcols(coeffs, K)
    rows = pattern(B).rowval
    n = size(A, 1)
    if shift isa AbstractVector
        length(shift) == n || throw(DimensionMismatch("shift has length $(length(shift)) but the matrix is $n×$n"))
    end
    A.d .= shift
    fill!(nonzeros(A.R), zero(eltype(A)))
    V, Dg, Rv = B.off.values, B.diag, nonzeros(A.R)
    for (k, c) in enumerate(cs)
        _checkcoef(c, n)
        A.d .+= c .* view(Dg, :, k)
        Rv .+= _rowcoef(c, rows) .* view(V, :, k)
    end
    return A
end

"""
    assemble(coeffs, B::DLUBatch; shift=0) -> DLUMatrix

Out-of-place [`assemble!`](@ref).
"""
function assemble(coeffs, B::DLUBatch; shift=false)
    cs = _coefcols(coeffs, batchsize(B))
    T = promote_type(eltype(B.diag), mapreduce(eltype, promote_type, cs), eltype(shift))
    n = size(B.diag, 1)
    A = DLUMatrix(similar(B.diag, T, n), with_values(pattern(B), similar(B.off.values, T, nnz(pattern(B)))))
    return assemble!(A, cs, B; shift=shift)
end

_coefcols(C::AbstractMatrix, K) =
    (size(C, 2) == K || throw(DimensionMismatch("coefficient matrix needs $K columns, got $(size(C, 2))"));
     [view(C, :, k) for k in 1:K])
function _coefcols(cs, K)
    length(cs) == K || throw(DimensionMismatch("need $K coefficients, got $(length(cs))"))
    return cs
end
_checkcoef(c::Number, n) = nothing
_checkcoef(c::AbstractVector, n) =
    (length(c) == n || throw(DimensionMismatch("coefficient vector has length $(length(c)), expected $n")); nothing)
_rowcoef(c::Number, rows) = c
_rowcoef(c::AbstractVector, rows) = view(c, rows)
