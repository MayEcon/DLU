# The shared off-diagonal pattern: the union of the matrices' structures with
# the diagonal positions removed. Explicitly stored zeros count as structure.

"""
    offdiag_pattern(S::SparseMatrixCSC)
    offdiag_pattern(mats)

`SparsePattern` of the off-diagonal stored positions of a square matrix, or
of the union of the structures of several equally sized square matrices.
Diagonal positions are never part of the pattern (the diagonal is stored
densely in a [`DLUMatrix`](@ref)).
"""
offdiag_pattern(S::SparseMatrixCSC) = offdiag_pattern((S,))

function offdiag_pattern(mats)
    isempty(mats) && throw(ArgumentError("need at least one matrix"))
    S1 = first(mats)
    n = _checksquare(S1)
    for S in mats
        size(S) == (n, n) || throw(DimensionMismatch("all matrices must be $n×$n, got $(size(S))"))
    end
    colptr = Vector{Int}(undef, n + 1)
    rowval = Int[]
    colptr[1] = 1
    buf = Int[]
    for j in 1:n
        empty!(buf)
        for S in mats
            Sc, Sr = getcolptr(S), rowvals(S)
            for k in Sc[j]:(Sc[j+1]-1)
                Sr[k] != j && push!(buf, Sr[k])
            end
        end
        sort!(buf)
        unique!(buf)
        append!(rowval, buf)
        colptr[j+1] = length(rowval) + 1
    end
    return SparsePattern(n, n, colptr, rowval)
end

function _checksquare(S)
    m, n = size(S)
    m == n || throw(DimensionMismatch("matrix must be square, got $m×$n"))
    return n
end

# CPU storage (a plain Array, or a view into one)?
_oncpu(v) = v isa Array || (v isa SubArray && parent(v) isa Array)

# CPU column index of every stored slot (nnz vector), used by the CPU kernels.
function _colindex(P::SparsePattern)
    colptr = collect(P.colptr)
    cols = Vector{Int}(undef, nnz(P))
    for j in 1:P.n, p in colptr[j]:(colptr[j+1]-1)
        cols[p] = j
    end
    return cols
end
