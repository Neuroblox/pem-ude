using CairoMakie
using CairoMakie: Axis

include("../src/pemude.jl")
rng = StableRNG(1111)

# Import the supporting functions for the demo
include("sec1_support_functions.jl")
include("../src/utils.jl")

# Define the function to simulate the ODE system we want to learn
# This is the function that will serve as the ground truth for the system
f = rössler!

# Define the parameters and initial conditions for the ODE system
p_true  = [0.2, 0.22, 14]
u₀      = 5.0f0 * rand(rng, 3)

# Define the time span and time steps for the ODE system
tspan  = (0.0, 200.0)
tsteps = range(tspan[1], tspan[2], length=10000)

# Define the problem to be solved
prob = ODEProblem(f, u₀, tspan, p_true)

# Solve the problem
solution = solve(prob, Tsit5(), abstol = 1e-6, reltol = 1e-6, saveat=tsteps)
X_true = Array(solution)

####################################################################################################
# Figure S1a
####################################################################################################
# Simulate true loss profile based on the possible parameter space
βs = 0.05:0.001:0.4
simlosses = map(βs) do β
    simloss(prob, vcat(p_true[1], β, p_true[3]), X_true)
end

ŷ = create_interpolators(X_true, solution.t)[2]

# Simulate the same loss profile but with varying degrees of PEM Kalman filter strength
K = 0.2
predprob = ODEProblem(rössler_pem!, u₀, tspan, vcat(p_true, K, ŷ))
predlosses1 = map(βs) do β
    simloss(predprob, vcat(p_true[1], β, p_true[3], K, ŷ), X_true)
end

K = 0.25
predlosses2 = map(βs) do β
    simloss(predprob, vcat(p_true[1], β, p_true[3], K, ŷ), X_true)
end

K = 0.3
predlosses3 = map(βs) do β
    simloss(predprob, vcat(p_true[1], β, p_true[3], K, ŷ), X_true)
end

# Plotting the final figure panel
fig = Figure(fontsize=48)
ax = Axis(fig[1, 1]; title = "Loss landscape", xlabel = "Parameter b", ylabel = "MSE Loss", 
    xscale = identity, yscale = identity,
    xgridvisible = true, ygridvisible = true)

l1 = lines!(ax, βs, simlosses; color = :black, label = "Unadjusted loss", linewidth=4)
l2 = lines!(ax, βs, predlosses1; color = RGBf(0.176, 0.624, 0.073), label = "PEM loss: K=0.2", linewidth=4)
l3 = lines!(ax, βs, predlosses2; color = RGBf(0.024, 0.243, 0.545), label = "PEM loss: K=0.25", linewidth=4)
l4 = lines!(ax, βs, predlosses3; color = RGBf(0.361, 0.020, 0.345), label = "PEM loss: K=0.3", linewidth=4)
Legend(fig[1, 2], [l1, l2, l3, l4], ["Loss landscape", "PEM loss: K=0.20", "PEM loss: K=0.25", "PEM loss: K=0.30"], labelsize=36, position = :lt)
fig
save("figs1a.png", fig, size = (1200, 800))


####################################################################################################
# Figure S1b
####################################################################################################
# Simulate true loss profile based on the possible parameter space
cs = 8:0.05:25
simlosses = map(cs) do c
    simloss(prob, vcat(p_true[1:2], c), X_true)
end

ŷ = create_interpolators(X_true, solution.t)[2]

# Simulate the same loss profile but with varying degrees of PEM Kalman filter strength
K = 0.2
predprob = ODEProblem(rössler_pem!, u₀, tspan, vcat(p_true, K, ŷ))
predlosses1 = map(cs) do c
    simloss(predprob, vcat(p_true[1:2], c, K, ŷ), X_true)
end

K = 0.25
predlosses2 = map(cs) do c
    simloss(predprob, vcat(p_true[1:2], c, K, ŷ), X_true)
end

K = 0.3
predlosses3 = map(cs) do c
    simloss(predprob, vcat(p_true[1:2], c, K, ŷ), X_true)
end

# Plotting the final figure panel
fig = Figure(fontsize=48)
ax = Axis(fig[1, 1]; title = "Loss landscape", xlabel = "Parameter c", ylabel = "MSE Loss", 
    xscale = identity, yscale = identity,
    xgridvisible = true, ygridvisible = true)

l1 = lines!(ax, cs, simlosses; color = :black, label = "Unadjusted loss", linewidth=4)
l2 = lines!(ax, cs, predlosses1; color = RGBf(0.176, 0.624, 0.073), label = "PEM loss: K=0.20", linewidth=4)
l3 = lines!(ax, cs, predlosses2; color = RGBf(0.024, 0.243, 0.545), label = "PEM loss: K=0.25", linewidth=4)
l4 = lines!(ax, cs, predlosses3; color = RGBf(0.361, 0.020, 0.345), label = "PEM loss: K=0.30", linewidth=4)
Legend(fig[1, 2], [l1, l2, l3, l4], ["Loss landscape", "PEM loss: K=0.20", "PEM loss: K=0.25", "PEM loss: K=0.30"], labelsize=36, position = :lt)
fig
save("figs1b.png", fig, size = (1200, 800))

