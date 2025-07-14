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

include("../src/utils.jl")

####################################################################################################
# Fitting UDE to example system with PEM mechanism on top
####################################################################################################

# Initialize time span and time steps
tspan = (0.0f0, 30.0f0)
tsteps = range(tspan[1], tspan[2], length = 301)

# Set up stable initial conditions for reproducibility
rng = StableRNG(1111)
u0 = rand(rng, 2)

"""
    Basic trig differential equation system.
    
    This is a very easy differential equation system to solve and learn.
    It does serves as as a good toy system to demonstrate the basic functionality
    of the approach presented here.

    The system is described by: 

    ```math
    \\begin{align*}
        \\frac{d}{dt} x &= -y + \\cos(p_1 x) - p_2 x \\\\
        \\frac{d}{dt} y &= x + \\sin(p_1 y) - p_2 y
    \\end{align*}
    ```
"""
# This is taken from the examples shipped with the Grapher app on Macs
function trig_demo!(du, u, p, t)
   a, b = p
   x, y = u

   du[1] = -y + cos(a*x) - 0.05*x
   du[2] =  x + sin(b*y) - 0.05*y
end

# Setup and solve the initial ODE problem
p_ = [2.0f0, 2.0f0]
prob = ODEProblem(trig_demo!, u0, tspan, p_)
solution = solve(prob, Tsit5(), abstol = 1e-8, reltol = 1e-8, saveat = tsteps)


# Create interpolation for PEM
y = solution[1, :]
y_int1 = LinearInterpolation(y, tsteps)
y = solution[2, :]
y_int2 = LinearInterpolation(y, tsteps)

# Add noise as percent of the mean dynamics
X = Array(solution)
t = solution.t
x̄ = mean(X, dims = 2)
noise_magnitude = 5e-3
Xₙ = X .+ (noise_magnitude * x̄) .* randn(rng, eltype(X), size(X))

# Radial basis function for the neural network
rbf(x) = exp.(-(x .^ 2))

# Multilayer FeedForward
const U = Lux.Chain(Lux.Dense(2, 10, rbf), Lux.Dense(10, 10, rbf), Lux.Dense(10, 10, rbf), Lux.Dense(10, 2))
# Get the initial parameters and state variables of the model
p, st = Lux.setup(rng, U)
const _st = st

# Define the hybrid model for learning
function ude_dynamics!(du, u, p, t, p_true, K, y)
    yt1 = y[1](t)
    yt2 = y[2](t)
    # PEM error terms
    e1 = yt1 - u[1]
    e2 = yt2 - u[2]
    # Network prediction
    û = U(u, p, _st)[1]
    # New dynamics 
    du[1] = -u[2] - 0.05*u[1] + û[1] + K[1]*e1
    du[2] =  u[1] - 0.05*u[2] + û[2] + K[2]*e2
end

# Closure with the known parameter
nn_dynamics!(du, u, p, t) = ude_dynamics!(du, u, p, t, p_, [0.25, 0.25], [y_int1, y_int2]) # use K = 0.25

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

mxit = 4000
res = Optimization.solve(
    optprob, OptimizationOptimisers.AdamW(), callback = callback, maxiters = mxit)
println("Training loss after $(length(losses)) iterations: $(losses[end])")

# Get predictions of learned dynamics
X̂ = Array(predict(res.u))
Ŷ = U(X̂, res.u, st)[1]

# Use STLSQ to fit the learned dynamics and parameters of the new terms
# These should approximate the trig functions removed from the original dynamics
nn_res = sindy_fit(X̂, Ŷ, rng, true, 2)
nn_eqs = get_basis(nn_res)
println(nn_res)
get_parameter_map(nn_eqs)
println(nn_eqs)