"""
    DLUMatrix(d::AbstractVector, R::SharedSparseMatrix)
    DLUMatrix(S::SparseMatrixCSC)                  # new off-diagonal pattern from S
    DLUMatrix(P::SparsePattern, S::SparseMatrixCSC) # S's off-diagonal part put on pattern P

Square matrix `Diagonal(d) + R`. `d` is the dense diagonal and `R` the
off-diagonal part (`L + U`) on an off-diagonal [`SparsePattern`](@ref)
(no diagonal positions). Matrices that are combined must point at the same
pattern; use [`share_offdiag`](@ref) to put several matrices on one.

`DLUMatrix <: AbstractMatrix`, so `A[i, j]`, `Matrix(A)` and printing work on
the CPU. `SparseMatrixCSC(A)` converts back.
"""
struct DLUMatrix{T,V<:AbstractVector{T},M<:SharedSparseMatrix{T}} <: AbstractMatrix{T}
    d::V
    R::M
    function DLUMatrix(d::AbstractVector{T}, R::SharedSparseMatrix{T}) where {T}
        m, n = size(R)
        m == n || throw(DimensionMismatch("off-diagonal part must be square, got $m×$n"))
        length(d) == n || throw(DimensionMismatch("diagonal has length $(length(d)) but the matrix is $n×$n"))
        new{T,typeof(d),typeof(R)}(d, R)
    end
end

function DLUMatrix(d::AbstractVector, R::SharedSparseMatrix)
    T = promote_type(eltype(d), eltype(R))
    return DLUMatrix(convert(AbstractVector{T}, d), with_values(R, convert(AbstractVector{T}, nonzeros(R))))
end

DLUMatrix(S::SparseMatrixCSC) = DLUMatrix(offdiag_pattern(S), S)

function DLUMatrix(P::SparsePattern, S::SparseMatrixCSC{Tv}) where {Tv}
    n = _checksquare(S)
    size(P) == (n, n) || throw(DimensionMismatch("matrix is $(size(S)), pattern is $(size(P))"))
    d = Vector{Tv}(diag(S))
    # Off-diagonal part of S with explicit zeros kept, then projected onto P.
    I, J, V = findnz(S)
    keep = I .!= J
    Soff = sparse(I[keep], J[keep], V[keep], n, n)
    return DLUMatrix(d, project(P, Soff))
end

"""
    DLUMatrix(P::SparsePattern, d)          # zero off-diagonal values
    zero(A), similar(A), copy(A)

A matrix on pattern `P` with diagonal `d` and all off-diagonal values zero.
"""
DLUMatrix(P::SparsePattern, d::AbstractVector) =
    DLUMatrix(d, with_values(P, fill!(similar(d, nnz(P)), zero(eltype(d)))))

"""
    share_offdiag(mats) -> Vector{DLUMatrix}

Convert equally sized square `SparseMatrixCSC`s to `DLUMatrix`es that all
point at one off-diagonal pattern: the union of their off-diagonal structures.
"""
function share_offdiag(mats)
    P = offdiag_pattern(mats)
    return [DLUMatrix(P, S) for S in mats]
end

"""
    offdiag(A::DLUMatrix)

The off-diagonal part `R` (a `SharedSparseMatrix`, not a copy).
"""
offdiag(A::DLUMatrix) = A.R
LinearAlgebra.diag(A::DLUMatrix) = A.d
StaticSparse.pattern(A::DLUMatrix) = pattern(A.R)
StaticSparse._pat(A::DLUMatrix) = pattern(A.R)    # samepattern / checkpattern work on DLUMatrix
_checkdlu(A::DLUMatrix, B::DLUMatrix) = checkpattern(A.R, B.R)

Base.size(A::DLUMatrix) = size(A.R)
SparseArrays.nnz(A::DLUMatrix) = length(A.d) + nnz(A.R)

# CPU scalar indexing (slow on GPU storage, as for any GPU array).
function Base.getindex(A::DLUMatrix, i::Int, j::Int)
    @boundscheck checkbounds(A, i, j)
    return i == j ? A.d[i] : A.R[i, j]
end
function Base.setindex!(A::DLUMatrix, v, i::Int, j::Int)
    @boundscheck checkbounds(A, i, j)
    i == j ? (A.d[i] = v) : (A.R[i, j] = v)
    return A
end

Base.copy(A::DLUMatrix) = DLUMatrix(copy(A.d), copy(A.R))
Base.similar(A::DLUMatrix) = DLUMatrix(similar(A.d), similar(A.R))
Base.similar(A::DLUMatrix, ::Type{T}) where {T} = DLUMatrix(similar(A.d, T), similar(A.R, T))
Base.zero(A::DLUMatrix) = DLUMatrix(zero(A.d), zero(A.R))
function Base.copyto!(B::DLUMatrix, A::DLUMatrix)
    _checkdlu(A, B)
    copyto!(B.d, A.d)
    copyto!(B.R, A.R)
    return B
end
Base.fill!(A::DLUMatrix, x) = (fill!(A.d, x); fill!(A.R, x); A)

Base.:(==)(A::DLUMatrix, B::DLUMatrix) = size(A) == size(B) && A.d == B.d && A.R == B.R

function SparseArrays.SparseMatrixCSC(A::DLUMatrix)
    n = size(A, 1)
    return SparseMatrixCSC(A.R) + spdiagm(n, n, 0 => collect(A.d))
end
SparseArrays.sparse(A::DLUMatrix) = SparseMatrixCSC(A)
Base.Matrix(A::DLUMatrix) = Matrix(SparseMatrixCSC(A))

function Base.show(io::IO, ::MIME"text/plain", A::DLUMatrix{T,V}) where {T,V}
    n = size(A, 1)
    print(io, n, "×", n, " DLUMatrix{", T, "} (diagonal + ", nnz(A.R), " off-diagonal entries")
    V <: Array || print(io, ", on ", nameof(V))
    print(io, ")")
    if V <: Array && n <= 20
        println(io, ":")
        Base.print_matrix(io, Matrix(A))
    end
end

Adapt.adapt_structure(to, A::DLUMatrix) = DLUMatrix(Adapt.adapt(to, A.d), Adapt.adapt(to, A.R))
