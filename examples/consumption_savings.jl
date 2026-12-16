# Consumption-savings (income fluctuation) problem in continuous time, solved
# with DLU. This is the household problem of Huggett/Aiyagari models in the
# finite-difference style of Achdou, Han, Lasry, Lions & Moll (2022):
#
#     ρ v_j(a) = max_c u(c) + v_j'(a) (z_j + r a - c) + λ_j (v_{-j}(a) - v_j(a))
#     u(c) = c^(1-γ) / (1-γ),   a ≥ a_min,   income z_j ∈ {z₁, z₂} switches at rate λ_j
#
# Upwind finite differences on an asset grid turn this into
#
#     ρ V = u(V) + A(V) V,   A(V) = Diag(s⁺) Dfwd + Diag(s⁻) Dbwd + Λ
#
# where Dfwd / Dbwd are forward / backward differences, s± the upwinded
# savings and Λ the income switching matrix. Dfwd, Dbwd and Λ are fixed, so they
# go in a DLUBatch on one shared off-diagonal pattern; each policy iteration
# only re-assembles the values with `assemble!`, then solves the implicit step
#
#     ((ρ + 1/Δ) I - A(Vⁿ)) Vⁿ⁺¹ = u(Vⁿ) + Vⁿ / Δ
#
# with Jacobi (CPU or GPU) or Gauss-Seidel (CPU). The matrix is strictly
# diagonally dominant because A's rows sum to zero with nonnegative
# off-diagonals, and ρ + 1/Δ > 0 sits on the diagonal.
#
# Run (from the repository root):
#     julia --project=examples -e 'using Pkg; Pkg.instantiate()'
#     julia --project=examples examples/consumption_savings.jl          # CPU
#     julia --project=examples examples/consumption_savings.jl --gpu    # CUDA (add CUDA to the env first)

using DLU, SparseArrays, LinearAlgebra

fmt(x, d=4) = lpad(string(round(x; digits=d)), 9)     # simple fixed-width number

const USE_GPU = "--gpu" in ARGS
USE_GPU && @eval using CUDA

const params = (
    γ = 2.0,             # CRRA coefficient
    r = 0.03,            # interest rate
    ρ = 0.05,            # discount rate
    z = (0.1, 0.2),      # income in the two states
    λ = (1.5, 1.0),      # switching intensities 1→2 and 2→1
    amin = -0.02,        # borrowing limit
    amax = 2.0,
    na = 500,            # asset grid points
)

# --- fixed operators, on one shared off-diagonal pattern -----------------------------
function operators(p)
    a = collect(range(p.amin, p.amax; length=p.na))
    da = a[2] - a[1]
    n = p.na
    # Forward difference (last row 0: no saving at a_max) and backward difference
    # (first row 0: no dissaving at a_min). The state constraints make the
    # corresponding drifts vanish, so these rows never matter.
    Dfwd = spdiagm(0 => [-ones(n - 1); 0.0], 1 => ones(n - 1)) / da
    Dbwd = spdiagm(0 => [0.0; ones(n - 1)], -1 => -ones(n - 1)) / da
    Id = sparse(1.0I, n, n)
    Λ = [-p.λ[1]*Id  p.λ[1]*Id;
          p.λ[2]*Id -p.λ[2]*Id]
    # Stack the two income states: V = [V(:, z₁); V(:, z₂)].
    B = DLUBatch([blockdiag(Dfwd, Dfwd), blockdiag(Dbwd, Dbwd), Λ])
    return a, da, B
end

# --- upwind derivative, consumption and savings (broadcasts only: runs on the GPU) ----
function upwind(V, inc, da, p)
    γ = p.γ
    Vm = reshape(V, p.na, 2)
    dVf = similar(Vm)
    dVb = similar(Vm)
    @views dVf[1:end-1, :] .= (Vm[2:end, :] .- Vm[1:end-1, :]) ./ da
    @views dVf[end:end, :] .= inc[end:end, :] .^ (-γ)     # state constraint at a_max
    @views dVb[2:end, :] .= (Vm[2:end, :] .- Vm[1:end-1, :]) ./ da
    @views dVb[1:1, :] .= inc[1:1, :] .^ (-γ)             # state constraint at a_min
    sf = inc .- dVf .^ (-1 / γ)                           # savings with forward derivative
    sb = inc .- dVb .^ (-1 / γ)                           # savings with backward derivative
    If = sf .> 0
    Ib = (sb .< 0) .& .!If
    dV = If .* dVf .+ Ib .* dVb .+ (1 .- If .- Ib) .* inc .^ (-γ)   # zero savings otherwise
    c = dV .^ (-1 / γ)
    u = c .^ (1 - γ) ./ (1 - γ)
    return (; sf=vec(max.(sf, 0)), sb=vec(min.(sb, 0)), c=vec(c), u=vec(u))
end

# --- implicit policy iteration ----------------------------------------------------------
function solve_household(p; solver=:jacobi, Δ=1000.0, maxit=100, crit=1e-6, tol=1e-10)
    a, da, Bcpu = operators(p)
    inc_cpu = [p.z[j] + p.r * a[i] for i in 1:p.na, j in 1:2]           # z + r a
    if USE_GPU
        dev = x -> CuArray(x)
        B = DLU.Adapt.adapt(CuArray, convert_indices(Int32, Bcpu))     # Int32 for cuSPARSE
    else
        dev = identity
        B = Bcpu
    end
    inc = dev(inc_cpu)
    V = vec(inc .^ (1 - p.γ) ./ (1 - p.γ) ./ p.ρ)                       # consume income forever
    Vnew = similar(V)
    rhs = similar(V)
    work = (similar(V), similar(V), similar(V))
    pol = upwind(V, inc, da, p)
    M = assemble((.-pol.sf, .-pol.sb, -1.0), B; shift=p.ρ + 1 / Δ)

    inner = 0
    for n in 1:maxit
        pol = upwind(V, inc, da, p)
        # M = (ρ + 1/Δ) I - (Diag(s⁺) Dfwd + Diag(s⁻) Dbwd + Λ), in place, same pattern
        assemble!(M, (.-pol.sf, .-pol.sb, -1.0), B; shift=p.ρ + 1 / Δ)
        rhs .= pol.u .+ V ./ Δ
        copyto!(Vnew, V)                                                 # warm start
        _, info = if solver === :jacobi
            jacobi!(Vnew, M, rhs; tol=tol, maxiter=200_000, work=work, checkevery=USE_GPU ? 50 : 1)
        else
            gauss_seidel!(Vnew, M, rhs; tol=tol, maxiter=200_000, direction=:symmetric)
        end
        info.converged || error("inner solve did not converge at outer iteration $n: $info")
        inner += info.iterations
        dist = maximum(abs.(Vnew .- V))
        V, Vnew = Vnew, V
        if dist < crit
            return (; a, V, pol=upwind(V, inc, da, p), B, outer=n, inner, ratio=dominance_ratio(M))
        end
    end
    error("policy iteration did not converge in $maxit iterations")
end

# --- run ---------------------------------------------------------------------------------
cpu(x) = DLU.Adapt.adapt(Array, x)
p = params
solvers = USE_GPU ? (:jacobi,) : (:jacobi, :gauss_seidel)
results = Dict{Symbol,Any}()
for s in solvers
    solve_household(p; solver=s)                          # compile
    t = @elapsed res = solve_household(p; solver=s)
    results[s] = res
    println(rpad(string(s), 13), USE_GPU ? " GPU: " : " CPU: ", res.outer, " policy iterations, ",
            res.inner, " inner iterations, ", round(t; digits=3), " s (dominance ratio ",
            round(res.ratio; digits=5), ")")
end

res = results[:jacobi]
V, c, a = Array(res.V), Array(res.pol.c), res.a

# Check: V solves the stationary HJB ρV = u + A V for the final policy, compared
# with a direct sparse solve of the same DLU system.
Mstat = cpu(assemble((.-res.pol.sf, .-res.pol.sb, -1.0), res.B; shift=p.ρ))
Vdirect = SparseMatrixCSC(Mstat) \ Array(res.pol.u)
err = maximum(abs.(V .- Vdirect)) / maximum(abs.(Vdirect))
println("relative difference to a direct sparse solve: ", err)
@assert err < 1e-5
if haskey(results, :gauss_seidel)
    errgs = maximum(abs.(Array(results[:gauss_seidel].V) .- V)) / maximum(abs.(V))
    println("Jacobi vs Gauss-Seidel solution: ", errgs)
    @assert errgs < 1e-5
end

# Policy functions
na = p.na
s = vcat(p.z[1] .+ p.r .* a, p.z[2] .+ p.r .* a) .- c
println("\n        a  c(a, z₁)  s(a, z₁)   c(a, z₂)  s(a, z₂)")
for i in round.(Int, range(1, na; length=8))
    println(fmt(a[i], 3), fmt(c[i]), fmt(s[i]), "  ", fmt(c[na+i]), fmt(s[na+i]))
end
# Economics sanity checks: households at the borrowing limit cannot dissave,
# consumption is higher with high income and richer households consume more.
@assert s[1] > -1e-8 && s[na+1] > -1e-8
@assert all(c[na+1:end] .> c[1:na])
@assert c[na] > c[1] && c[end] > c[na+1]
println("\nAll checks passed.")
