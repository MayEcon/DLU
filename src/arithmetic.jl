# Operations that keep the shared off-diagonal pattern. Each one is a
# broadcast over the diagonal vector and the off-diagonal values, so it runs
# unchanged on GPU arrays.
#
#   A + B, A - B, -A, α*A, A/α            (A, B on the same pattern)
#   Diagonal(c) * A                        row scaling:    d .* c, R[i,j] * c[i]
#   A * Diagonal(c)                        column scaling: d .* c, R[i,j] * c[j]
#   A ± λI, λI ± A, A ± Diagonal(c), ...   changes only the diagonal
#   lmul!(Diagonal(c), A), rmul!(A, Diagonal(c)), lmul!(α, A), rmul!(A, α)
#   axpy!(α, X, Y), axpby!(α, X, β, Y), add_diagonal!(A, c)

const DLUM = DLUMatrix

Base.:+(A::DLUM, B::DLUM) = (_checkdlu(A, B); DLUMatrix(A.d .+ B.d, A.R + B.R))
Base.:-(A::DLUM, B::DLUM) = (_checkdlu(A, B); DLUMatrix(A.d .- B.d, A.R - B.R))
Base.:-(A::DLUM) = DLUMatrix(.-A.d, -A.R)
Base.:+(A::DLUM) = copy(A)
Base.:*(α::Number, A::DLUM) = DLUMatrix(α .* A.d, α * A.R)
Base.:*(A::DLUM, α::Number) = DLUMatrix(A.d .* α, A.R * α)
Base.:/(A::DLUM, α::Number) = DLUMatrix(A.d ./ α, A.R / α)

LinearAlgebra.lmul!(α::Number, A::DLUM) = (A.d .= α .* A.d; lmul!(α, A.R); A)
LinearAlgebra.rmul!(A::DLUM, α::Number) = (A.d .*= α; rmul!(A.R, α); A)

function LinearAlgebra.axpy!(α::Number, X::DLUM, Y::DLUM)
    _checkdlu(X, Y)
    Y.d .+= α .* X.d
    axpy!(α, X.R, Y.R)
    return Y
end
function LinearAlgebra.axpby!(α::Number, X::DLUM, β::Number, Y::DLUM)
    _checkdlu(X, Y)
    Y.d .= α .* X.d .+ β .* Y.d
    axpby!(α, X.R, β, Y.R)
    return Y
end

# --- diagonal scaling --------------------------------------------------------------
function _checkdiag(D::Diagonal, A::DLUM)
    length(D.diag) == size(A, 1) ||
        throw(DimensionMismatch("diagonal has length $(length(D.diag)) but the matrix is $(size(A, 1))×$(size(A, 1))"))
    return nothing
end

Base.:*(D::Diagonal, A::DLUM) = (_checkdiag(D, A); DLUMatrix(D.diag .* A.d, D * A.R))
Base.:*(A::DLUM, D::Diagonal) = (_checkdiag(D, A); DLUMatrix(A.d .* D.diag, A.R * D))

"""
    lmul!(D::Diagonal, A::DLUMatrix)

`A ← D * A` in place (row `i` scaled by `D[i, i]`).
"""
LinearAlgebra.lmul!(D::Diagonal, A::DLUM) = (_checkdiag(D, A); A.d .*= D.diag; lmul!(D, A.R); A)

"""
    rmul!(A::DLUMatrix, D::Diagonal)

`A ← A * D` in place (column `j` scaled by `D[j, j]`).
"""
LinearAlgebra.rmul!(A::DLUM, D::Diagonal) = (_checkdiag(D, A); A.d .*= D.diag; rmul!(A.R, D); A)

# --- adding to the diagonal ------------------------------------------------------------
_diagvals(J::UniformScaling, A) = J.λ
_diagvals(D::Diagonal, A) = (_checkdiag(D, A); D.diag)

for Dt in (:UniformScaling, :Diagonal)
    @eval begin
        Base.:+(A::DLUM, J::$Dt) = DLUMatrix(A.d .+ _diagvals(J, A), copy(A.R))
        Base.:+(J::$Dt, A::DLUM) = DLUMatrix(_diagvals(J, A) .+ A.d, copy(A.R))
        Base.:-(A::DLUM, J::$Dt) = DLUMatrix(A.d .- _diagvals(J, A), copy(A.R))
        Base.:-(J::$Dt, A::DLUM) = DLUMatrix(_diagvals(J, A) .- A.d, -A.R)
    end
end

"""
    add_diagonal!(A::DLUMatrix, c)

`A ← A + Diagonal(c)` (vector `c`) or `A + c*I` (scalar `c`), in place.
"""
add_diagonal!(A::DLUM, c::Number) = (A.d .+= c; A)
add_diagonal!(A::DLUM, c::AbstractVector) = (_checkdiag(Diagonal(c), A); A.d .+= c; A)

# --- products with vectors -----------------------------------------------------------
"""
    mul!(y, A::DLUMatrix, x, α=true, β=false)

`y ← α A x + β y`: one sparse product with the off-diagonal part (SparseArrays
on the CPU, cuSPARSE on the GPU) plus a broadcast with the diagonal.
"""
# DenseVector covers Vector and CuVector and avoids ambiguities with the
# sparse-vector methods of SparseArrays.
function LinearAlgebra.mul!(y::DenseVector, A::DLUM, x::DenseVector, α::Number, β::Number)
    mul!(y, A.R, x, α, β)
    y .+= α .* A.d .* x
    return y
end

Base.:*(A::DLUM, x::DenseVector) =
    mul!(similar(x, promote_type(eltype(A), eltype(x)), size(A, 1)), A, x, true, false)
