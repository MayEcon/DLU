# GPU tests: need CUDA.jl and an NVIDIA GPU. Run from an environment that has
# DLU, StaticSparse and CUDA (see the README):
#   julia --project=test/gpuenv test/gpu.jl
using DLU, StaticSparse, SparseArrays, LinearAlgebra, Test
using CUDA
using DLU: Adapt
const adapt = Adapt.adapt

if !CUDA.functional()
    @info "CUDA not functional; skipping GPU tests"
else
@testset "GPU" begin
    CUDA.allowscalar(false)
    N = 100
    x = range(0, 1; length=N); h = step(x)
    Dfwd = spdiagm(0 => [-ones(N - 1); 0.0], 1 => ones(N - 1)) / h
    Dbwd = spdiagm(0 => [0.0; ones(N - 1)], -1 => -ones(N - 1)) / h
    Dxx = spdiagm(-1 => ones(N - 1), 0 => [-1.0; -2ones(N - 2); -1.0], 1 => ones(N - 1)) / h^2
    μ = 0.3 .* (0.5 .- x); s2 = fill(0.002, N); ρ = 1.0; u = log.(1 .+ x)
    Mref = ρ * I - (Diagonal(max.(μ, 0)) * Dfwd + Diagonal(min.(μ, 0)) * Dbwd + Diagonal(s2) * Dxx)
    vstar = Matrix(Mref) \ u

    B = DLUBatch([Dfwd, Dbwd, Dxx])
    Bg = adapt(CuArray, convert_indices(Int32, B))     # cuSPARSE prefers Int32 indices
    @test pattern(Bg).rowval isa CuVector{Int32}
    μg, s2g, ug = CuArray(μ), CuArray(s2), CuArray(u)

    # assembly on the GPU
    Mg = assemble((-max.(μg, 0), -min.(μg, 0), -s2g), Bg; shift=ρ)
    @test Mg.d isa CuVector
    @test Matrix(adapt(Array, Mg)) ≈ Matrix(Mref)

    # operator expression on the GPU
    Ag = collect(Bg)
    Mg2 = ρ * I - (Diagonal(max.(μg, 0)) * Ag[1] + Diagonal(min.(μg, 0)) * Ag[2] + Diagonal(s2g) * Ag[3])
    @test Array(Mg2.d) ≈ Array(Mg.d)
    @test Array(nonzeros(Mg2.R)) ≈ Array(nonzeros(Mg.R))

    # products and dominance
    xg = CUDA.rand(Float64, N)
    @test Array(Mg * xg) ≈ Mref * Array(xg)
    @test Array(offdiag_rowsums(Mg)) ≈ offdiag_rowsums(adapt(Array, Mg))
    @test isdiagdominant(Mg)
    @test dominance_ratio(Mg) ≈ dominance_ratio(adapt(Array, Mg))

    # Jacobi on the GPU
    vg, info = jacobi(Mg, ug; tol=1e-11, checkevery=10)
    @test info.converged
    @test Array(vg) ≈ vstar rtol = 1e-7
    @test_throws ArgumentError gauss_seidel!(copy(ug), Mg, ug)

    # Float32
    Mg32 = adapt(CuArray, convert_indices(Int32, DLUMatrix(Float32.(Mref))))
    v32, info32 = jacobi(Mg32, CuArray(Float32.(u)); tol=1f-6, checkevery=10)
    @test info32.converged
    @test Array(v32) ≈ vstar rtol = 1e-3

    # adapt_shared keeps one pattern
    P, Ms = adapt_shared(CuArray, collect(convert_indices(Int32, B)))
    @test all(pattern(M) === P for M in Ms)
end
end
