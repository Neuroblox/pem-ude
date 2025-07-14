using CairoMakie
using CairoMakie: Axis
using Optim, OptimizationOptimJL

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

fig = Figure(fontsize=48, size=(1200, 800))
ax1 = Axis(fig[1, 1]; title = "Original Signal", xlabel = "", ylabel = "", 
    xscale = identity, yscale = identity,
    xgridvisible = true, ygridvisible = true, xticklabelsvisible = false)
CairoMakie.ylims!(-10, 10)
ax1.yticks = -10:10:10
lf1 = CairoMakie.lines!(ax1, t, X[1, :]; color = RGBf(0, 0.204, 0.431), label = "UDE + PEM", linewidth=4.0)
#axislegend(ax, [lf1, lf2], ["UDE", "UDE+PEM"], labelsize=36, position = :rb, orientation = :horizontal)

ax2 = Axis(fig[2, 1]; title = "Observed Signal", xlabel = "Time", ylabel = "", 
    xscale = identity, yscale = identity,
    xgridvisible = true, ygridvisible = true, xticklabelsvisible = false)
CairoMakie.ylims!(-10, 10)
lf2 = CairoMakie.lines!(ax2, t, Xₙ_extra[1, :]; color = RGBf(0, 0.204, 0.431), label = "UDE + PEM", linewidth=0.5)
#axislegend(ax, [lf1, lf2], ["UDE", "UDE+PEM"], labelsize=36, position = :rb, orientation = :horizontal)
ax2.yticks = -10:10:10
fig
save("fig3b.png", fig, size = (1200, 800))