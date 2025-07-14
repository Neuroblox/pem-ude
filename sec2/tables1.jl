include("../src/pemude.jl")
include("../src/utils.jl")

tspan = (0.0f0, 200.0f0)
tsteps = range(tspan[1], tspan[2], length = 8001)

rng = StableRNG(1111)

u0 = Float32.(rand(rng, 3))

function petrzela_polak!(du, u, p, t)
   a, b, c = p
   x, y, z = u

   du[1] = z
   du[2] = a*x^2 - z - c
   du[3] = y - x - b*z
end

p_ = [1.25f0, 0.5f0, 1.0f0]
prob = ODEProblem(petrzela_polak!, u0, tspan, p_)
solution = solve(prob, Tsit5(), abstol = 1e-8, reltol = 1e-8, saveat = tsteps)

# Add noise in terms of the mean
X = Array(solution)
t = solution.t

x̄ = mean(X, dims = 2)
noise_magnitude = 5f-3
Xₙ = X .+ (noise_magnitude * x̄) .* Float32.(randn(rng, eltype(X), size(X)))
noise_magnitude = 5f0
Xₙ_extra = X .+ (noise_magnitude * x̄) .* Float32.(randn(rng, eltype(X), size(X)))
Xₙ[1, :] .= Xₙ_extra[1, :]

# STLSQ fit
X̂ = Xₙ
dydt = solution(solution.t, Val{1}) 
Ŷ = reduce(hcat, dydt.u)[2:2, :]

rng = StableRNG(1111) # re-run before each fit for the supplemental table - very stochastic fits
nn_res = sindy_fit(Float64.(X̂), Float64.(Ŷ), rng, false, 2, 1e-1)
nn_eqs = get_basis(nn_res);
println(nn_eqs)

rng = StableRNG(8675309) # re-run before each fit for the supplemental table - very stochastic fits
nn_res = sindy_fit(Float64.(X̂), Float64.(Ŷ), rng, false, 2, 2e-1)
nn_eqs = get_basis(nn_res);
println(nn_eqs)

rng = StableRNG(8675309) # re-run before each fit for the supplemental table - very stochastic fits
nn_res = sindy_fit(Float64.(X̂), Float64.(Ŷ), rng, false, 2, 3e-1)
nn_eqs = get_basis(nn_res);
println(nn_eqs)

rng = StableRNG(1111) # re-run before each fit for the supplemental table - very stochastic fits
nn_res = sindy_fit(Float64.(X̂), Float64.(Ŷ), rng, false, 2, 4e-1)
nn_eqs = get_basis(nn_res);
println(nn_eqs)

rng = StableRNG(1111) # re-run before each fit for the supplemental table - very stochastic fits
nn_res = sindy_fit(Float64.(X̂), Float64.(Ŷ), rng, false, 2, 5e-1)
nn_eqs = get_basis(nn_res);
println(nn_eqs)
