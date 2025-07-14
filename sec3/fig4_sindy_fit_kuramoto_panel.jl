# SINDy fit
include("../src/pemude.jl")
include("../src/utils.jl")
include("loading_batch_sims.jl")

using CairoMakie
using CairoMakie: Axis
using Optim, OptimizationOptimJL

rng = StableRNG(1111)

function izh_cc_nmm_parameters(;
    η̄=0.12,
    Δ=0.02,
    α=0.6215,
    a=0.0077,
    b=-0.0062,
    wⱼ=0.0189,
    sⱼ=1.2308,
    eᵣ=1.0,
    gₛ=1.2308,
    τₛ=2.6,
    Iₑ=0.0)

    return [η̄, Δ, α, a, b, wⱼ, sⱼ, eᵣ, gₛ, τₛ, Iₑ]
end

p = izh_cc_nmm_parameters()
p_true = p

# Define the hybrid model
function fit_dynamics!(du, u, p, t)

    η̄, Δ, α, a, b, wⱼ, sⱼ, eᵣ, gₛ, τₛ, Iₑ = p_true
    sparsity = p[end]
    û = nn_eqs(vcat(u, sparsity), p[1:end-1]) # Learned symbolic terms
    du[1] = Δ/π + 2*u[1]*u[2] - ((α + gₛ*u[4])*u[1]) + û[1]
    du[2] = u[2]^2 - α*u[2] - u[3] + η̄ + gₛ*u[4]*(eᵣ - u[2]) - ((π*u[1])^2) + û[2]
    du[3] = a*(b*u[2] - u[3]) + wⱼ*u[1]
    du[4] = -u[4]/τₛ + sⱼ*u[1]
end

## Additional setup for other panels
X̂ = deserialize("sec3/data/rossler_Xhat_for_sindy.jld")
Ŷ = deserialize("sec3/data/rossler_Yhat_for_sindy.jld")

nn_res = sindy_fit(X̂, Ŷ, rng, false, 2, 3e-2)

nn_eqs = get_basis(nn_res)
println(nn_res)
get_parameter_map(nn_eqs)
println(nn_eqs)

## Additional optimization step to get much better parameters

function parameter_loss(p)
    Y = reduce(hcat, map(Base.Fix2(nn_eqs, p), eachcol(X̂)))
    sum(abs2, Ŷ .- Y)
end

adtype = Optimization.AutoZygote()
optf = Optimization.OptimizationFunction((x, p) -> parameter_loss(x), adtype)
optprob = Optimization.OptimizationProblem(optf, get_parameter_values(nn_eqs))
parameter_res = Optimization.solve(optprob, Optim.LBFGS(), maxiters = 10000)
sparsity_levels = vcat(0.05, collect(0.1:0.1:1.0))

sparsities = ["0.05", "0.1", "0.2", "0.3",
    "0.4", "0.5", "0.6", "0.7", "0.8",
    "0.9", "1.0"]

tspan = (0.0, 5000.0)
tsteps = range(tspan[1], tspan[2], length = 1000)
fig = Figure(fontsize=48)
CairoMakie.Axis(fig[1, 1], title = "Synchrony from Symbolic-UDE", xlabel = "abs(Z)",
    yticks = ((6:11).*1.4,  sparsities[6:11]))

for i = 11:-1:6
    prob = ODEProblem(fit_dynamics!, [0.01, 0.01, 0.01, 0.02], tspan, vcat(parameter_res, sparsity_levels[i]))
    solution = solve(prob, Tsit5(), abstol = 1e-6, reltol = 1e-6, saveat = tsteps)
    X̂_temp = Array(solution)
    W_temp = (X̂_temp[1, :] .* π) .+ (1im .* X̂_temp[2, :])
    Z_temp = (1 .- conj.(W_temp)) ./ (1 .+ conj.(W_temp))
    d = density!(abs.(Z_temp), offset = i*1.4, color = :x, colormap = :thermal, colorrange = (0, π/2), strokewidth = 3, strokecolor = :black)
    translate!(d, 0, 0, -5i)
end
fig
save("fig4_sim_density.png", fig, size = (800, 1600))

