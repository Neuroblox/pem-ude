using CairoMakie
using CairoMakie: Axis

include("../src/pemude.jl")
include("../src/utils.jl")

tspan = (0.0, 200.0)
tsteps = range(tspan[1], tspan[2], length = 10000)

rng = StableRNG(1111)

u0 = 5.0f0 * rand(rng, 3)

function rössler!(du, u, p, t)
    a, b, c = p
    du[1] = -u[2] - u[3]
    du[2] = u[1] + a * u[2]
    du[3] = b + u[3] * (u[1] - c)
end

p_ = [0.2, 0.22, 14]
prob = ODEProblem(rössler!, u0, tspan, p_)
solution = solve(prob, Tsit5(), abstol = 1e-12, reltol = 1e-12, saveat = tsteps)

# Create interpolation for PEM
y = solution[2, :]
y_int = LinearInterpolation(y, tsteps)

# Add noise in terms of the mean
X = Array(solution)
t = solution.t

x̄ = mean(X, dims = 2)
noise_magnitude = 5e-3
Xₙ = X .+ (noise_magnitude * x̄) .* randn(rng, eltype(X), size(X))

# SINDy fit
X̂ = deserialize("sec1/data/rossler_Xhat_for_sindy.jld")
Ŷ = deserialize("sec1/data/rossler_Yhat_for_sindy.jld")

nn_res = sindy_fit(X̂, Ŷ, rng)

nn_eqs = get_basis(nn_res)
println(nn_res)
get_parameter_map(nn_eqs)
println(nn_eqs)

function rössler_estimated!(du, u, p, t)
    a, b, c = p_
    û = nn_eqs(u, p)
    du[1] = -u[2] - u[3]
    du[2] = û[1]
    du[3] = b + u[3] * (u[1] - c)
end

p_ = [0.2, 0.22, 14]
prob = ODEProblem(rössler_estimated!, u0, tspan, get_parameter_values(nn_eqs))
solution = solve(prob, Tsit5(), abstol = 1e-6, reltol = 1e-6, saveat = tsteps)

X2 = Array(solution)
## Notice that these are close to the right overall dynamics, but the parameters aren't quite right
## Additional optimization step to get much better parameters

function parameter_loss(p)
    Y = reduce(hcat, map(Base.Fix2(nn_eqs, p), eachcol(X̂)))
    sum(abs2, Ŷ .- Y)
end

adtype = Optimization.AutoZygote()
optf = Optimization.OptimizationFunction((x, p) -> parameter_loss(x), adtype)
optprob = Optimization.OptimizationProblem(optf, get_parameter_values(nn_eqs))
parameter_res = Optimization.solve(optprob, Optim.LBFGS(), maxiters = 10000)

tspan = (0.0, 300.0)
tsteps = range(tspan[1], tspan[2], length = 10000)
u0 = X[:, 1]
final_prob = ODEProblem(rössler_estimated!, u0, tspan, round.(parameter_res, digits = 1))
solution = solve(final_prob, Tsit5(), abstol = 1e-12, reltol = 1e-12, saveat = tsteps)
X_final = Array(solution)

function rössler!(du, u, p, t)
    a, b, c = p
    du[1] = -u[2] - u[3]
    du[2] = u[1] + a * u[2]
    du[3] = b + u[3] * (u[1] - c)
end

p_ = [0.2, 0.22, 14]
prob = ODEProblem(rössler!, u0, tspan, p_)
solution = solve(prob, Tsit5(), abstol = 1e-12, reltol = 1e-12, saveat = tsteps)

X_full = Array(solution)
t = solution.t

x̄ = mean(X, dims = 2)
noise_magnitude = 5e-3
Xₙ = X_full .+ (noise_magnitude * x̄) .* randn(rng, eltype(X_full), size(X_full))

fig = Figure(fontsize=48, size=(1200, 800))
ax1 = Axis(fig[1, 1]; title = "Prediction Learned by Symbolic-UDE", xlabel = "", ylabel = "x", 
    xscale = identity, yscale = identity,
    xgridvisible = true, ygridvisible = true, xticklabelsvisible = false)

ax1.yticks = -20:20:20
lf1 = CairoMakie.lines!(ax1, t, X_final[1, :]; color = RGBf(0, 0.204, 0.431), label = "UDE + PEM", linewidth=4.0)
lf2 = CairoMakie.scatter!(ax1, t[1:30:end], Xₙ[1, 1:30:end]; color = :black, label = "UDE", markersize=16.0)
#axislegend(ax, [lf1, lf2], ["UDE", "UDE+PEM"], labelsize=36, position = :rb, orientation = :horizontal)

ax2 = Axis(fig[2, 1]; title = "", xlabel = "", ylabel = "y", 
    xscale = identity, yscale = identity,
    xgridvisible = true, ygridvisible = true, xticklabelsvisible = false)

lf3 = CairoMakie.lines!(ax2, t, X_final[2, :]; color = RGBf(0, 0.204, 0.431), label = "UDE + PEM", linewidth=4.0)
lf4 = CairoMakie.scatter!(ax2, t[1:30:end], Xₙ[2, 1:30:end]; color = :black, label = "UDE", markersize=16.0)
#axislegend(ax, [lf1, lf2], ["UDE", "UDE+PEM"], labelsize=36, position = :rb, orientation = :horizontal)
ax2.yticks = -20:20:20

ax3 = Axis(fig[3, 1]; title = "", xlabel = "Time", ylabel = "z", 
    xscale = identity, yscale = identity,
    xgridvisible = true, ygridvisible = true)

lf5 = CairoMakie.lines!(ax3, t, X_final[3, :]; color = RGBf(0, 0.204, 0.431), label = "UDE + PEM", linewidth=4.0)
lf6 = CairoMakie.scatter!(ax3, t[1:10:end], Xₙ[3, 1:10:end]; color = :black, label = "UDE", markersize=16.0)
#axislegend(ax, [lf1, lf2], ["UDE", "UDE+PEM"], labelsize=36, position = :rb, orientation = :horizontal)

fig
save("fig2c.png", fig, size = (1200, 800))

### Figure S3
## Under construction

# u0 = X[:, end]
# final_prob = ODEProblem(rössler_estimated!, u0, tspan, parameter_res)
# solution = solve(final_prob, Tsit5(), abstol = 1e-12, reltol = 1e-12, saveat = tsteps)
# X_final = Array(solution)

# tspan = (0.0, 400.0)
# tsteps = range(tspan[1], tspan[2], length = 20000)

# rng = StableRNG(1111)

# u0 = 5.0f0 * rand(rng, 3)

# function rössler!(du, u, p, t)
#     a, b, c = p
#     du[1] = -u[2] - u[3]
#     du[2] = u[1] + a * u[2]
#     du[3] = b + u[3] * (u[1] - c)
# end

# p_ = [0.2, 0.22, 14]
# prob = ODEProblem(rössler!, u0, tspan, p_)
# solution = solve(prob, Tsit5(), abstol = 1e-12, reltol = 1e-12, saveat = tsteps)

# X_full = Array(solution)