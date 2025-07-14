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
tspan  = (0.0, 1000.0)
tsteps = range(tspan[1], tspan[2], length=10000)

# Define the problem to be solved
prob = ODEProblem(f, u₀, tspan, p_true)

# Solve the problem
solution = solve(prob, Vern7(), abstol = 1e-9, reltol = 1e-9, saveat=tsteps)
X_true = Array(solution)

# Define the parameters and initial conditions for the ODE system
p_new  = [0.200000001, 0.22, 14]

ŷ = create_interpolators(X_true, solution.t)[2]
K = 0.0:0.01:0.35
all_mse = []
all_std = []

for k ∈ K
    predprob = ODEProblem(rössler_pem!, u₀, tspan, vcat(p_new, k, ŷ))
    predsol = solve(predprob, Vern7(), abstol = 1e-9, reltol = 1e-9, saveat=tsteps)
    X_pred = Array(predsol)
    diff = X_true[2, :] - X_pred[2, :]
    push!(all_mse, mean(abs2.(diff)))
    push!(all_std, std(abs2.(diff)))
end

using CairoMakie
# Plotting the final figure panel
fig = Figure(fontsize=48)
ax = Axis(fig[1, 1]; title = "", xlabel = "K", ylabel = "MSE", 
    xscale = identity, yscale = log10,
    xgridvisible = true, ygridvisible = true,
    xticklabelsize=36, yticklabelsize=36)

#l1 = band!(ax, K, all_mse .- all_std, all_mse .+ all_std; color = :black, alpha = 0.5)
l2 = lines!(ax, K, all_mse; color = :black, linewidth=4)
#axislegend(ax, [l1, l2, l3, l4], ["Loss landscape", "PEM loss: K=0.20", "PEM loss: K=0.25", "PEM loss: K=0.35"], labelsize=36, position = :lt)
fig
save("figs4a.png", fig, size = (1200, 800))

K = 0.0:0.01:0.25
all_p = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12]
all_mse = zeros(size(K, 1), size(all_p, 1))
for i ∈ axes(K, 1)
    for j ∈ axes(all_p, 1)
        p_new = [0.2 + all_p[j], 0.22, 14]
        predprob = ODEProblem(rössler_pem!, u₀, tspan, vcat(p_new, K[i], ŷ))
        predsol = solve(predprob, Vern7(), abstol = 1e-9, reltol = 1e-9, saveat=tsteps)
        X_pred = Array(predsol)
        diff = X_true[2, :] - X_pred[2, :]
        all_mse[i, j] = mean(abs2.(diff))
    end
end

p_plot = [-1, -2, -3, -4, -5, -6.0, -7.0, -8.0, -9.0, -10.0, -11.0, -12.0]
using GLMakie
GLMakie.closeall()
fig, ax, pltobj = surface(K, p_plot, all_mse; shading = FastShading,
    backlight = 1.0f0,
    colormap = :darkrainbow, transparency = false, 
    axis=(type=Axis3, title = "", xlabel = "K", ylabel = "log10(Deviation)", zlabel = "MSE",
          azimuth=5.235, elevation=0.4093, xticklabelsize=24, yticklabelsize=24, zticklabelsize=24,
          yticks=[-3, -6, -9, -12],
          xlabeloffset=48, ylabeloffset=60, zlabeloffset=60, ),
    figure = (; size = (1200, 800), fontsize = 36))
#Colorbar(fig[1, 2], pltobj, height = Relative(0.5))
#colsize!(fig.layout, 1, Aspect(1, 1.0))
fig
save("figs4b.png", fig, size = (1200, 800))