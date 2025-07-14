using GLMakie

include("../src/pemude.jl")
rng = StableRNG(1111)
# Import the supporting functions for the demo
include("sec1_support_functions.jl")
include("../src/utils.jl")

# Define the function to simulate the ODE system we want to learn
# This is the function that will serve as the ground truth for the system
f_ross = rössler!

# Define the parameters and initial conditions for the ODE system
p_true  = [0.2, 0.22, 14]

# Define the time span and time steps for the ODE system
# Much longer time span and more time steps for the visualization
tspan = (0.0, 6000.0)
tsteps = range(tspan[1], tspan[2], length=300000)

x = zeros(300000, 3)
y = zeros(300000, 3)
z = zeros(300000, 3)
for i in 1:3
    u₀ = 5.0f0 * rand(rng, 3)
    prob = ODEProblem(f_ross, u₀, tspan, p_true)
    sol = solve(prob, Tsit5(), abstol = 1e-12, reltol = 1e-12, saveat=tsteps)
    X̂ = Array(sol)
    x[:, i] .= X̂[1, :]
    y[:, i] .= X̂[2, :]
    z[:, i] .= X̂[3, :]
end


using NearestNeighbors
X̂ = deserialize("sec1/data/rossler_Xhat_for_sindy.jld")
err = deserialize("sec1/data/rossler_error_for_2f.jld")
tree = KDTree(X̂)

fig = Figure(fontsize=36)
ax = Axis3(fig[1, 1]; title = "Relative Error of Fit", aspect = (1, 1, 1), xgridvisible = true,
    ygridvisible = true, zgridvisible = true, xticklabelsize=24, yticklabelsize=24, zticklabelsize=24,
    xlabeloffset=48, ylabeloffset=48, zlabeloffset=60,)
ax.elevation = 0.608
for i in 1:3
    points = [Point3f(x[j, i], y[j, i], z[j, i]) for j in 1:300000]
    color_range = collect(logrange(maximum([minimum(err), 1e-8]), maximum(err), 300000))
    idxs, _ = knn(tree, hcat(x[:, i], y[:, i], z[:, i])', 1)
    idxs = reduce(vcat, idxs)
    colors = color_range[sortperm(sortperm(err[idxs]))]
    lines!(ax, points; alpha = 0.5, color = colors, colormap = :inferno)
end
Colorbar(fig[1, 2], limits=(1e-5, maximum(err)), colormap = :inferno, height = Relative(0.75))
colsize!(fig.layout, 1, Aspect(1, 1.0))
fig

save("fig2f.png", fig, size = (1200, 1000))