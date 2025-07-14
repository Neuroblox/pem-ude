## Code to replicate the main results

using OrdinaryDiffEq, Optimization, OptimizationPolyalgorithms, Plots, Statistics,
      DataInterpolations, ForwardDiff

# SciML Tools
using OrdinaryDiffEq, ModelingToolkit, DataDrivenDiffEq, SciMLSensitivity, DataDrivenSparse
using Optimization, OptimizationOptimisers, OptimizationOptimJL, LineSearches

# Standard Libraries
using LinearAlgebra, Statistics

using JLD2, Serialization, CSV

# External Libraries
using ComponentArrays, Lux, Zygote, Enzyme, Plots, StableRNGs, StatsBase

include("loading_batch_sims.jl")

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

tspan = (0.0, 250.0)
tsteps = range(tspan[1], tspan[2], length = 10000)

rbf(x) = exp.(-(x .^ 2))
rng = StableRNG(1111)

# Multilayer FeedForward
const U = Lux.Chain(Lux.Dense(5, 10, rbf), Lux.Dense(10, 10, rbf), Lux.Dense(10, 10, rbf), Lux.Dense(10, 2))
# Get the initial parameters and state variables of the model
p, st = Lux.setup(rng, U)
const _st = st

# Define the hybrid model
function ude_dynamics!(du, u, p, t, p_true, K1, K2, y1, y2, sparsity_inv)
    yt1 = y1(t)
    yt2 = y2(t)

    η̄, Δ, α, a, b, wⱼ, sⱼ, eᵣ, gₛ, τₛ, Iₑ = p_true

    e1 = yt1 - u[1]
    e2 = yt2 - u[2]
    u_appended = vcat(u, sparsity_inv)
    û = U(u_appended, p, _st)[1] # Network prediction
    du[1] = Δ/π + 2*u[1]*u[2] - ((α + gₛ*u[4])*u[1]) + û[1] + K1 * e1
    du[2] = u[2]^2 - α*u[2] - u[3] + η̄ + gₛ*u[4]*(eᵣ - u[2]) - ((π*u[1])^2) + û[2] + K2 * e2
    du[3] = a*(b*u[2] - u[3]) + wⱼ*u[1]
    du[4] = -u[4]/τₛ + sⱼ*u[1]
end


raw_data = read_batch_from_dir("sparsity_sims_scaled_g/"; sparsity_levels=vcat(0.05, collect(0.1:0.1:1.0)))
get_first_minima!(raw_data)
nice_data = create_interpolators_and_u₀(raw_data)

function predict(θ, train_sparsity = 1.0)
    # Closure with the known parameter
    nn_dynamics!(du, u, p, t) = ude_dynamics!(du, u, p, t, p_true, 0.3, 0.3, 
                                              nice_data[train_sparsity].r_interp, 
                                              nice_data[train_sparsity].v_interp, 1-train_sparsity)
    # Define the problem
    u₀ = vcat(nice_data[train_sparsity].u₀, [0.1, 0.0])
    tspan = (nice_data[train_sparsity].t[1], nice_data[train_sparsity].t[end])
    prob_nn = ODEProblem(nn_dynamics!, u₀, tspan, θ)
    solve(prob_nn, Rosenbrock23(), saveat = nice_data[train_sparsity].t,
        abstol = 1e-6, reltol = 1e-6,
        #sensealg = ForwardLSS(g = g)))
        sensealg = QuadratureAdjoint(autojacvec = ReverseDiffVJP(true)))
end

N_batch = 3
sparsity_levels = vcat(0.05, collect(0.1:0.1:1.0))

function mutation_safe_sample(vec, N)
    if N == 1
        return vec[rand(1:length(vec))]
    else
        idx = rand(1:length(vec))
        return vcat(vec[idx], mutation_safe_sample(vcat(vec[1:idx-1], vec[idx+1:end]), N-1))
    end
end

function loss(θ)
    next_batch = mutation_safe_sample(sparsity_levels, N_batch)
    #next_batch = sparsity_levels
    loss_batch = 0
    for sparsity in next_batch
        sol = predict(θ, sparsity)
        if sol.retcode != :Success
            return 1e20
        else
            X̂ = Array(sol)[1:2, :]'
            Xₙ = [nice_data[sparsity].r_true nice_data[sparsity].v_true]
            loss_batch += mean(abs2, Xₙ .- X̂)
        end
    end
    return loss_batch/N_batch
end

losses = Float64[]

callback = function (state, l)
    push!(losses, l)
    if length(losses) % 1 == 0
        println("Current loss after $(length(losses)) iterations: $(losses[end])")
    end
    return false
end

adtype = Optimization.AutoZygote()
optf = Optimization.OptimizationFunction((x, p) -> loss(x), adtype)
optprob = Optimization.OptimizationProblem(optf, ComponentVector{Float64}(p))

mxit = 50000

all_samples = generate_all_samples(sparsity_levels, N_batch, mxit)

res1 = Optimization.solve(
    optprob, AdamW(), callback = callback, maxiters = mxit)
println("Training loss after $(length(losses)) iterations: $(losses[end])")

serialize("izh_sparse_adam1_pm_u_50k.jld", res1.u)
serialize("izh_sparse_adam1_pm_st_50k.jld", _st)
CSV.write("loss_batch1.csv", DataFrame(losses = losses))
