# This is the basic training that will reproduce the results in Section 1.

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
sol = solve(prob, Tsit5(), abstol = 1e-12, reltol = 1e-12, saveat=tsteps)

# Add noise to solution to simulate noisy observations
Xₙ = make_noisy_observations(sol, 5e-3, rng)
t = sol.t

# Setup hyperparameters and interpolators for the PEM
K = 0.25
ŷ = create_interpolators(Array(solution), t)[2]

# Setup the universal approximator
input_dim   = 3
output_dim  = 1
nLayers     = 4 # vary to 3 and 5 for supplemental results
depth       = 10 # vary to 5 and 20 for supplemental results

U, p, st = create_unet(input_dim, output_dim, nLayers, depth, rng)

 # Closure with the known parameter
 # This step is needed because the solver needs to have a function that 
 # only takes the derivative, states, parameters, and time as arguments
 nn_dynamics!(du, u, p, t) = pemude_dynamics!(du, u, p, t, p_true, U, st, K, ŷ)

 # Define the original problem with the known parameters
 prob_nn = ODEProblem(nn_dynamics!, u₀, tspan, p)

# Define custom loss function
function demo_loss(θ, X_true)
    X̂ = Array(predict(prob_nn, θ, u₀, tsteps))
    return mean(abs2, X_true .- X̂)
end

# Run and time training loop
@time res, losses = training_loop(demo_loss, Xₙ; cb_period=50, maxiters=100000)

# Save out network information
serialize("rossler_res_adam.jld",res.u)
serialize("rossler_s_adam.jld", st)

# Save out training losses
CSV.write("rossler_training_losses.csv", DataFrame(losses=losses))

res_final = deserialize()