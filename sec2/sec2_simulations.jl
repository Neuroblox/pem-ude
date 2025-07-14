using OrdinaryDiffEq, Optimization, OptimizationPolyalgorithms, Plots, Statistics,
      DataInterpolations, ForwardDiff

# SciML Tools
using OrdinaryDiffEq, ModelingToolkit, DataDrivenDiffEq, SciMLSensitivity, DataDrivenSparse
using Optimization, OptimizationOptimisers, OptimizationOptimJL, LineSearches

# Standard Libraries
using LinearAlgebra, Statistics

using JLD2, Serialization

# External Libraries
using ComponentArrays, Lux, Plots, StableRNGs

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

# Create interpolation for PEM
y = solution[2, :]
y_int = LinearInterpolation(y, tsteps)

# Add noise in terms of the mean
X = Array(solution)
t = solution.t

x̄ = mean(X, dims = 2)
noise_magnitude = 5f-3
Xₙ = X .+ (noise_magnitude * x̄) .* Float32.(randn(rng, eltype(X), size(X)))
noise_magnitude = 5f0
Xₙ_extra = X .+ (noise_magnitude * x̄) .* Float32.(randn(rng, eltype(X), size(X)))
Xₙ[1, :] .= Xₙ_extra[1, :]

rbf(x) = exp.(-(x .^ 2))

# Multilayer FeedForward
const U = Lux.Chain(Lux.Dense(3, 10, rbf), Lux.Dense(10, 10, rbf), Lux.Dense(10, 10, rbf), Lux.Dense(10, 1))
# Get the initial parameters and state variables of the model
p, st = Lux.setup(rng, U)
const _st = st

# Define the hybrid model for learning
function ude_dynamics!(du, u, p, t, p_true, K, y)
    yt = y(t)
    e = yt - u[2]
    û = U(u, p, _st)[1] # Network prediction
    du[1] = u[3]
    du[2] = û[1] + K * e
    du[3] = u[2] - u[1] - p_true[2]*u[3]
end

# Closure with the known parameter
nn_dynamics!(du, u, p, t) = ude_dynamics!(du, u, p, t, p_, 0.25, y_int) # use K = 0.25

# Define the problem
prob_nn = ODEProblem(nn_dynamics!, u0, tspan, p)

# Prediction for training loop
function predict(θ, X = Xₙ[:, 1], T = t)
    _prob = remake(prob_nn, u0 = u0, tspan = (T[1], T[end]), p = θ)
    Array(solve(_prob, Vern7(), saveat = T,
        abstol = 1e-6, reltol = 1e-6,
        sensealg = QuadratureAdjoint(autojacvec = ReverseDiffVJP(true))))
end

# Simple loss function for the training
function loss(θ)
    X̂ = predict(θ)
    mean(abs2, Xₙ .- X̂)
end

# Observe losses during training
losses = Float64[]
callback = function (state, l)
    push!(losses, l)
    if length(losses) % 5 == 0
        println("Current loss after $(length(losses)) iterations: $(losses[end])")
    end
    return false
end

# Train the model
adtype = Optimization.AutoZygote()
optf = Optimization.OptimizationFunction((x, p) -> loss(x), adtype)
optprob = Optimization.OptimizationProblem(optf, ComponentVector{Float64}(p))

mxit = 25000
res = Optimization.solve(
    optprob, OptimizationOptimisers.AdamW(), callback = callback, maxiters = mxit)
println("Training loss after $(length(losses)) iterations: $(losses[end])")

# Get predictions of learned dynamics
X̂ = Array(predict(res.u))
Ŷ = U(X̂, res.u, st)[1]

serialize("pp_res.ser",res.u)
serialize("pp_s.ser",res.s)

# Use STLSQ to fit the learned dynamics and parameters of the new terms
nn_res = sindy_fit(X̂, Ŷ, rng, true, 2)
nn_eqs = get_basis(nn_res)
println(nn_res)
get_parameter_map(nn_eqs)
println(nn_eqs)