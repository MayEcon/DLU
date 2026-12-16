"""
    SolveInfo

Result of an iterative solve: `converged`, `iterations`, `change` (∞-norm of
the last update `x_new - x_old`) and `residual` (∞-norm of `b - A x` at exit).
"""
struct SolveInfo{T}
    converged::Bool
    iterations::Int
    change::T
    residual::T
end
SolveInfo(converged::Bool, iterations::Integer, change::Real, residual::Real) =
    SolveInfo(converged, Int(iterations), promote(float(change), float(residual))...)

function Base.show(io::IO, s::SolveInfo)
    print(io, s.converged ? "converged" : "NOT converged", " after ", s.iterations,
          " iterations (last change ", s.change, ", residual ", s.residual, ")")
end

"""
    residual!(r, A::DLUMatrix, x, b) -> r

`r ← b - A x` (no allocation).
"""
function residual!(r::AbstractVector, A::DLUMatrix, x::AbstractVector, b::AbstractVector)
    copyto!(r, b)
    mul!(r, A.R, x, -1, true)
    r .-= A.d .* x
    return r
end

function _checksolve(A, x, b)
    n = size(A, 1)
    length(x) == n || throw(DimensionMismatch("x has length $(length(x)), expected $n"))
    length(b) == n || throw(DimensionMismatch("b has length $(length(b)), expected $n"))
    return nothing
end

_converged(Δ, x, tol, reltol) = Δ <= tol || (reltol > 0 && Δ <= tol + reltol * norm(x, Inf))

# --- Jacobi (CPU and GPU) --------------------------------------------------------------
"""
    jacobi!(x, A::DLUMatrix, b; tol=1e-10, reltol=0, maxiter=10_000, ω=1,
            check=true, checkevery=1, work=nothing) -> (x, info::SolveInfo)

Solve `A x = b` by (damped) Jacobi iteration, starting from the given `x`:

    x ← (1-ω) x + ω D⁻¹ (b - R x)

Each iteration is one sparse product with the off-diagonal part plus
broadcasts, so it runs on the GPU when `A`, `x` and `b` are GPU arrays. It
stops when `‖x_new - x_old‖∞ ≤ tol + reltol‖x_new‖∞` (tested every
`checkevery` iterations; larger values save GPU synchronisations).

With `check=true` it first verifies strict diagonal dominance
([`checkdominance`](@ref)), which guarantees convergence for `0 < ω ≤ 1`.
Pass `work = (similar(x), similar(x), similar(x))` to avoid allocating when
solving many times (e.g. inside policy iteration).
"""
function jacobi!(x::AbstractVector, A::DLUMatrix, b::AbstractVector;
                 tol::Real=1e-10, reltol::Real=0, maxiter::Integer=10_000, ω::Real=1,
                 check::Bool=true, checkevery::Integer=1, work=nothing)
    _checksolve(A, x, b)
    check && checkdominance(A)
    y, z, r = work === nothing ? (similar(x), similar(x), similar(x)) : work
    xk, yk = x, y
    d, R = A.d, A.R
    Δ = oftype(real(float(zero(eltype(x)))), Inf)
    converged = false
    it = 0
    while it < maxiter
        it += 1
        mul!(yk, R, xk)                                   # yk = R xk
        if isone(ω)
            yk .= (b .- yk) ./ d
        else
            yk .= (1 - ω) .* xk .+ ω .* (b .- yk) ./ d
        end
        if it % checkevery == 0 || it == maxiter
            z .= yk .- xk
            Δ = norm(z, Inf)
            xk, yk = yk, xk
            if _converged(Δ, xk, tol, reltol)
                converged = true
                break
            end
        else
            xk, yk = yk, xk
        end
    end
    xk === x || copyto!(x, xk)
    res = norm(residual!(r, A, x, b), Inf)
    return x, SolveInfo(converged, it, Δ, res)
end

"""
    jacobi(A::DLUMatrix, b; x0 = b ./ diag(A), kwargs...) -> (x, info)

Out-of-place [`jacobi!`](@ref).
"""
jacobi(A::DLUMatrix, b::AbstractVector; x0=b ./ A.d, kwargs...) = jacobi!(copy(x0), A, b; kwargs...)

# --- Gauss-Seidel / SOR (CPU) -----------------------------------------------------------
"""
    sor!(x, A::DLUMatrix, b; ω=1, direction=:forward, tol=1e-10, reltol=0,
         maxiter=10_000, check=true, work=nothing) -> (x, info::SolveInfo)

Successive over-relaxation (`ω = 1` is Gauss-Seidel), starting from `x`.
`direction` is the order unknowns are updated in: `:forward` (1 → n),
`:backward` (n → 1) or `:symmetric` (forward then backward each iteration).
For an upwind HJB discretisation, sweeping in the direction of the drift
converges much faster.

Strict diagonal dominance guarantees convergence for `0 < ω ≤ 1`; `ω > 1` may
speed things up but is not covered by that guarantee. CPU only: Gauss-Seidel
is sequential, so on the GPU use [`jacobi!`](@ref).

Works on the column-stored off-diagonal part directly (two passes over its
values per sweep, no transpose needed).
"""
function sor!(x::AbstractVector, A::DLUMatrix, b::AbstractVector;
              ω::Real=1, direction::Symbol=:forward, tol::Real=1e-10, reltol::Real=0,
              maxiter::Integer=10_000, check::Bool=true, work=nothing)
    _checksolve(A, x, b)
    direction in (:forward, :backward, :symmetric) ||
        throw(ArgumentError("direction must be :forward, :backward or :symmetric, got :$direction"))
    (_oncpu(x) && _oncpu(b) && _oncpu(A.d) && _oncpu(nonzeros(A.R))) ||
        throw(ArgumentError("Gauss-Seidel / SOR run on the CPU only; use jacobi! for GPU arrays"))
    0 < ω < 2 || throw(ArgumentError("SOR needs 0 < ω < 2, got $ω"))
    check && checkdominance(A)
    r = work === nothing ? similar(x) : work
    Δ = oftype(real(float(zero(eltype(x)))), Inf)
    converged = false
    it = 0
    while it < maxiter
        it += 1
        Δ = if direction === :forward
            _sweep!(x, r, A, b, ω, true)
        elseif direction === :backward
            _sweep!(x, r, A, b, ω, false)
        else
            max(_sweep!(x, r, A, b, ω, true), _sweep!(x, r, A, b, ω, false))
        end
        if _converged(Δ, x, tol, reltol)
            converged = true
            break
        end
    end
    res = norm(residual!(r, A, x, b), Inf)
    return x, SolveInfo(converged, it, Δ, res)
end

"""
    gauss_seidel!(x, A::DLUMatrix, b; direction=:forward, kwargs...) -> (x, info)

Gauss-Seidel iteration: [`sor!`](@ref) with `ω = 1`.
"""
gauss_seidel!(x::AbstractVector, A::DLUMatrix, b::AbstractVector; kwargs...) = sor!(x, A, b; ω=1, kwargs...)

# One SOR sweep in place; returns the ∞-norm of the change.
#
# Forward: r starts as b - U x_old. Visiting columns j = 1..n, r[j] then equals
# b_j - Σ_{k>j} U_jk x_old_k - Σ_{k<j} L_jk x_new_k, so x_j can be updated; the
# new x_j is then pushed into the rows below it (r[i] -= L_ij x_j, i > j).
# Backward is the mirror image (start from b - L x_old, visit j = n..1).
function _sweep!(x, r, A::DLUMatrix, b, ω, forward::Bool)
    d, v = A.d, nonzeros(A.R)
    P = pattern(A.R)
    cp, rv = P.colptr, P.rowval
    n = length(x)
    copyto!(r, b)
    @inbounds for j in 1:n
        xj = x[j]
        for p in cp[j]:(cp[j+1]-1)
            i = rv[p]
            if (i < j) == forward
                r[i] -= v[p] * xj
            end
        end
    end
    Δ = zero(real(eltype(x)))
    @inbounds for j in (forward ? (1:n) : (n:-1:1))
        xold = x[j]
        xnew = (1 - ω) * xold + ω * r[j] / d[j]
        x[j] = xnew
        Δ = max(Δ, abs(xnew - xold))
        for p in cp[j]:(cp[j+1]-1)
            i = rv[p]
            if (i > j) == forward
                r[i] -= v[p] * xnew
            end
        end
    end
    return Δ
end
