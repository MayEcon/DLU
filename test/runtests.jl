using DLU
using StaticSparse
using SparseArrays, LinearAlgebra
using Random
using Test

Random.seed!(4321)

# Square sparse matrix with a nonzero diagonal.
randsq(n, p) = sprand(n, n, p) + spdiagm(0 => 1 .+ rand(n))

# Upwind finite-difference operators on a uniform 1-D grid (reflecting boundaries).
function fd_operators(N, h)
    Dfwd = spdiagm(0 => [-ones(N - 1); 0.0], 1 => ones(N - 1)) / h
    Dbwd = spdiagm(0 => [0.0; ones(N - 1)], -1 => -ones(N - 1)) / h
    Dxx = spdiagm(-1 => ones(N - 1), 0 => [-1.0; -2ones(N - 2); -1.0], 1 => ones(N - 1)) / h^2
    return Dfwd, Dbwd, Dxx
end

# HJB-type system ρI - A(μ), A = Diag(μ⁺) Dfwd + Diag(μ⁻) Dbwd + Diag(σ²/2) Dxx.
# ρ and σ are chosen so Jacobi converges in a few hundred iterations; its rate is
# dominance_ratio = Σ|offdiag| / (ρ + Σ|offdiag|), which → 1 as ρh² / σ² → 0.
function hjb_system(N; ρ=1.0)
    x = range(0, 1; length=N)
    h = step(x)
    Dfwd, Dbwd, Dxx = fd_operators(N, h)
    μ = 0.3 .* (0.5 .- x)               # drift changes sign at x = 0.5
    s2 = fill(0.002, N)                 # σ²/2
    Aop = Diagonal(max.(μ, 0)) * Dfwd + Diagonal(min.(μ, 0)) * Dbwd + Diagonal(s2) * Dxx
    return (; x, μ, s2, ρ, Dfwd, Dbwd, Dxx, M=ρ * I - Aop, u=log.(1 .+ x))
end

@testset "DLU" begin

@testset "construction and conversion" begin
    S = randsq(30, 0.1)
    A = DLUMatrix(S)
    @test size(A) == (30, 30)
    @test A.d == diag(S)
    @test Matrix(A) ≈ Matrix(S)
    @test SparseMatrixCSC(A) ≈ S
    @test A[3, 3] == S[3, 3]
    # no diagonal positions in the off-diagonal pattern
    P = pattern(A)
    @test all(P.rowval[p] != j for j in 1:30 for p in P.colptr[j]:(P.colptr[j+1]-1))
    @test nnz(A) == 30 + nnz(P)
    @test_throws DimensionMismatch DLUMatrix(sprand(3, 4, 0.5))
    # setindex! inside the pattern only
    B = copy(A)
    B[5, 5] = 7.0
    @test B[5, 5] == 7.0 && A[5, 5] != 7.0
    k = findfirst(t -> t[1] != t[2], collect(zip(findnz(S)[1], findnz(S)[2])))
    rr, cc = findnz(S)[1][k], findnz(S)[2][k]
    B[rr, cc] = 3.0
    @test B[rr, cc] == 3.0
    # zero matrix on a pattern
    Z = DLUMatrix(P, ones(30))
    @test Matrix(Z) == Matrix(I, 30, 30)
    @test sprint(show, MIME"text/plain"(), A) isa String
end

@testset "shared pattern" begin
    Ss = [randsq(25, 0.08) for _ in 1:3]
    As = share_offdiag(Ss)
    @test all(pattern(A) === pattern(As[1]) for A in As)
    @test all(Matrix(A) ≈ Matrix(S) for (A, S) in zip(As, Ss))
    @test samepattern(As[1], As[2])
    other = DLUMatrix(randsq(25, 0.08))
    @test_throws DimensionMismatch As[1] + other
    @test_throws ArgumentError DLUMatrix(pattern(As[1]), sparse([1, 2], [3, 1], [1.0, 1.0], 25, 25) + sprand(25, 25, 0.5))
end

@testset "arithmetic" begin
    Ss = [randsq(20, 0.15) for _ in 1:2]
    A, B = share_offdiag(Ss)
    MA, MB = Matrix(A), Matrix(B)
    c = randn(20)
    D = Diagonal(c)
    @test Matrix(A + B) ≈ MA + MB
    @test Matrix(A - B) ≈ MA - MB
    @test Matrix(-A) ≈ -MA
    @test Matrix(2.5 * A) ≈ 2.5 * MA
    @test Matrix(A * 2.5) ≈ 2.5 * MA
    @test Matrix(A / 2) ≈ MA / 2
    @test Matrix(D * A) ≈ D * MA
    @test Matrix(A * D) ≈ MA * D
    @test Matrix(0.3I - A) ≈ 0.3I - MA
    @test Matrix(A + 0.3I) ≈ MA + 0.3I
    @test Matrix(A - D) ≈ MA - D
    @test Matrix(D + A) ≈ D + MA
    @test Matrix(D - A) ≈ D - MA
    # results keep the shared pattern object
    @test pattern(D * A + B) === pattern(A)
    # in place
    C = copy(A); lmul!(D, C); @test Matrix(C) ≈ D * MA
    C = copy(A); rmul!(C, D); @test Matrix(C) ≈ MA * D
    C = copy(A); lmul!(2.0, C); @test Matrix(C) ≈ 2MA
    C = copy(A); rmul!(C, 2.0); @test Matrix(C) ≈ 2MA
    C = copy(B); axpy!(0.5, A, C); @test Matrix(C) ≈ MB + 0.5MA
    C = copy(B); axpby!(0.5, A, 2.0, C); @test Matrix(C) ≈ 2MB + 0.5MA
    C = copy(A); add_diagonal!(C, 1.0); @test Matrix(C) ≈ MA + I
    C = copy(A); add_diagonal!(C, c); @test Matrix(C) ≈ MA + D
    @test_throws DimensionMismatch Diagonal(ones(3)) * A
    # products with vectors
    x = randn(20)
    @test A * x ≈ MA * x
    y = randn(20); y0 = copy(y)
    mul!(y, A, x, 2.0, -1.0)
    @test y ≈ 2MA * x - y0
    # the HJB-style expression from the README
    @test Matrix(0.05I - (D * A + Diagonal(abs.(c)) * B)) ≈ 0.05I - (D * MA + Diagonal(abs.(c)) * MB)
end

@testset "DLUBatch and assemble" begin
    p = hjb_system(40)
    B = DLUBatch([p.Dfwd, p.Dbwd, p.Dxx])
    @test batchsize(B) == 3 && length(B) == 3
    @test Matrix(B[2]) ≈ Matrix(p.Dbwd)
    @test sprint(show, B) isa String
    B32 = convert_indices(Int32, B)
    @test pattern(B32).rowval isa Vector{Int32}
    @test Matrix(B32[3]) ≈ Matrix(p.Dxx)
    @test convert_indices(Int32, B[1]).R.pattern.colptr isa Vector{Int32}
    coeffs = (-max.(p.μ, 0), -min.(p.μ, 0), -p.s2)
    M = assemble(coeffs, B; shift=p.ρ)
    @test Matrix(M) ≈ Matrix(p.M)
    @test pattern(M) === pattern(B)
    # matrix of coefficients, scalar coefficients, vector shift
    C = hcat(coeffs...)
    M2 = similar(M)
    assemble!(M2, C, B; shift=fill(p.ρ, 40))
    @test M2 ≈ M
    assemble!(M2, (1.0, 0.0, 2.0), B)
    @test Matrix(M2) ≈ Matrix(p.Dfwd + 2p.Dxx)
    # same as the operator expression
    As = collect(B)
    M3 = p.ρ * I - (Diagonal(max.(p.μ, 0)) * As[1] + Diagonal(min.(p.μ, 0)) * As[2] + Diagonal(p.s2) * As[3])
    @test M3 ≈ M
    @test_throws DimensionMismatch assemble((1.0, 2.0), B)
    @test_throws DimensionMismatch assemble!(DLUMatrix(randsq(40, 0.1)), coeffs, B)
    # no O(n) allocations in the tuple form after warm-up
    q = hjb_system(5000)
    Bq = DLUBatch([q.Dfwd, q.Dbwd, q.Dxx])
    cq = (-max.(q.μ, 0), -min.(q.μ, 0), -q.s2)
    Mq = assemble(cq, Bq; shift=q.ρ)
    assemble!(Mq, cq, Bq; shift=q.ρ)
    @test (@allocated assemble!(Mq, cq, Bq; shift=q.ρ)) < 2000
end

@testset "diagonal dominance" begin
    p = hjb_system(30)
    M = DLUMatrix(p.M)
    s = offdiag_rowsums(M)
    @test s ≈ vec(sum(abs.(Matrix(p.M) - Diagonal(diag(p.M))), dims=2))
    @test isdiagdominant(M)
    r = dominance_ratio(M)
    @test 0 < r < 1
    checkdominance(M)
    # weakly but not strictly dominant (like a generator with ρ = 0)
    G = DLUMatrix(sparse([2.0 -2.0; 1.0 1.0]))
    @test !isdiagdominant(G)
    @test isdiagdominant(G; strict=false)
    @test dominance_ratio(G) == 1
    @test_throws ArgumentError checkdominance(G)
    @test_throws ArgumentError jacobi(G, ones(2))
    @test_throws ArgumentError gauss_seidel!(zeros(2), G, ones(2))
    @test jacobi(G, ones(2); check=false, maxiter=5)[2].iterations == 5
end

@testset "solvers" begin
    p = hjb_system(60)
    M = DLUMatrix(p.M)
    xstar = Matrix(p.M) \ p.u

    x, info = jacobi(M, p.u; tol=1e-12)
    @test info.converged
    @test x ≈ xstar rtol = 1e-8
    @test info.residual < 1e-8
    @test sprint(show, info) isa String

    x2, info2 = jacobi(M, p.u; tol=1e-12, ω=0.8)
    @test info2.converged
    @test x2 ≈ xstar rtol = 1e-8

    x3, info3 = jacobi(M, p.u; tol=1e-12, checkevery=7)
    @test info3.converged
    @test x3 ≈ xstar rtol = 1e-8

    for dir in (:forward, :backward, :symmetric)
        z, inf = gauss_seidel!(zeros(60), M, p.u; tol=1e-12, direction=dir)
        @test inf.converged
        @test z ≈ xstar rtol = 1e-8
        @test inf.iterations < info.iterations     # GS beats Jacobi here
    end
    for ω in (0.7, 1.3)
        z, inf = sor!(zeros(60), M, p.u; ω=ω, tol=1e-12)
        @test inf.converged
        @test z ≈ xstar rtol = 1e-8
    end
    @test_throws ArgumentError sor!(zeros(60), M, p.u; ω=2.5)
    @test_throws ArgumentError sor!(zeros(60), M, p.u; direction=:sideways)
    @test_throws DimensionMismatch jacobi!(zeros(5), M, p.u)

    # maxiter reached
    _, inf = jacobi(M, p.u; maxiter=3)
    @test !inf.converged && inf.iterations == 3

    # warm start + workspace, no allocations
    w = (similar(p.u), similar(p.u), similar(p.u))
    x = copy(xstar)
    jacobi!(x, M, p.u; check=false, work=w)
    @test (@allocated jacobi!(x, M, p.u; check=false, work=w)) < 1000

    # random strictly dominant system with a general pattern
    S = sprandn(80, 80, 0.05)
    S += spdiagm(0 => vec(sum(abs.(S), dims=2)) .+ 1)
    A = DLUMatrix(S)
    b = randn(80)
    @test jacobi(A, b; tol=1e-12)[1] ≈ Matrix(S) \ b rtol = 1e-8
    @test gauss_seidel!(zeros(80), A, b; tol=1e-12)[1] ≈ Matrix(S) \ b rtol = 1e-8
end

@testset "policy iteration loop (HJB)" begin
    # max_c log(c) - ... toy: just check reassembly on a fixed pattern + warm starts
    p = hjb_system(50)
    B = DLUBatch([p.Dfwd, p.Dbwd, p.Dxx])
    M = assemble((-max.(p.μ, 0), -min.(p.μ, 0), -p.s2), B; shift=p.ρ)
    v = zeros(50)
    for k in 1:3
        μ = p.μ .* (1 + 0.1k)
        assemble!(M, (-max.(μ, 0), -min.(μ, 0), -p.s2), B; shift=p.ρ)
        _, info = jacobi!(v, M, p.u; tol=1e-12)
        @test info.converged
        Mref = p.ρ * I - (Diagonal(max.(μ, 0)) * p.Dfwd + Diagonal(min.(μ, 0)) * p.Dbwd + Diagonal(p.s2) * p.Dxx)
        @test v ≈ Matrix(Mref) \ p.u rtol = 1e-8
    end
end

@testset "method ambiguities" begin
    @test isempty(Test.detect_ambiguities(DLU))
end

end # DLU testset

# GPU tests (test/gpu.jl) need CUDA.jl and an NVIDIA GPU; see the README.
