# Diagonal dominance. Jacobi and Gauss-Seidel converge for any starting point
# when A is strictly (row) diagonally dominant: |dᵢ| > Σⱼ|Rᵢⱼ| for every row.
# The ratio max_i Σⱼ|Rᵢⱼ| / |dᵢ| = ‖D⁻¹R‖∞ is then < 1 and is the contraction
# factor of Jacobi in the ∞-norm.

"""
    offdiag_rowsums(A::DLUMatrix) -> vector

`sᵢ = Σⱼ |Rᵢⱼ|`, the absolute row sums of the off-diagonal part.
"""
function offdiag_rowsums(A::DLUMatrix)
    T = real(eltype(A))
    R = A.R
    P = pattern(R)
    s = fill!(similar(A.d, T), zero(T))
    if _oncpu(s) && _oncpu(nonzeros(R)) && _oncpu(P.rowval)
        rv, v = P.rowval, nonzeros(R)
        @inbounds for p in eachindex(rv)
            s[rv[p]] += abs(v[p])
        end
    else
        # Device storage: |R| * 1 with the sparse product (cuSPARSE).
        absR = with_values(R, abs.(nonzeros(R)))
        mul!(s, absR, fill!(similar(s), one(T)))
    end
    return s
end

"""
    dominance_ratio(A::DLUMatrix) -> real

`maxᵢ Σⱼ|Rᵢⱼ| / |dᵢ|` (= `‖D⁻¹R‖∞`). `A` is strictly diagonally dominant iff
this is `< 1`; it is then the ∞-norm contraction factor of Jacobi, so after
`k` iterations the error has shrunk by at least `ratio^k`. `Inf` if some
`dᵢ = 0`.
"""
dominance_ratio(A::DLUMatrix) = maximum(offdiag_rowsums(A) ./ abs.(A.d))

"""
    isdiagdominant(A::DLUMatrix; strict=true) -> Bool

Row diagonal dominance: `|dᵢ| > Σⱼ|Rᵢⱼ|` for all rows (`strict=true`), or
`≥` with `strict=false`.
"""
function isdiagdominant(A::DLUMatrix; strict::Bool=true)
    s = offdiag_rowsums(A)
    a = abs.(A.d)
    return strict ? all(a .> s) : all(a .>= s)
end

"""
    checkdominance(A::DLUMatrix)

Throw an `ArgumentError` naming the worst row unless `A` is strictly
diagonally dominant.
"""
function checkdominance(A::DLUMatrix)
    margin = abs.(A.d) .- offdiag_rowsums(A)
    worst, i = findmin(Array(margin))
    worst > 0 || throw(ArgumentError(
        "matrix is not strictly diagonally dominant: row $i has |d| - Σ|offdiag| = $worst; " *
        "Jacobi / Gauss-Seidel may not converge (pass check=false to try anyway)"))
    return nothing
end
