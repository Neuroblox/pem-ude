using CairoMakie
using CairoMakie: Axis

include("../src/pemude.jl")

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

rbf(x) = exp.(-(x .^ 2))

# Multilayer FeedForward
const U = Lux.Chain(Lux.Dense(3, 10, rbf), Lux.Dense(10, 10, rbf), Lux.Dense(10, 10, rbf), Lux.Dense(10, 1))
# Get the initial parameters and state variables of the model
p, st = Lux.setup(rng, U)
const _st = st

# Define the hybrid model
function ude_dynamics!(du, u, p, t, p_true, K, y)
    yt = y(t)
    e = yt - u[2]
    û = U(u, p, _st)[1] # Network prediction
    du[1] =  -u[2] - u[3]
    du[2] = û[1] + K * e
    du[3] = p_true[2] + u[3] * (u[1] - p_true[3])
end

function ude_dynamics0!(du, u, p, t, p_true)
    û = U(u, p, _st)[1] # Network prediction
    du[1] =  -u[2] - u[3]
    du[2] = û[1]
    du[3] = p_true[2] + u[3] * (u[1] - p_true[3])
end

# Closure with the known parameter
nn_dynamics!(du, u, p, t) = ude_dynamics!(du, u, p, t, p_, 0.25, y_int) # use K = 0.25

# Define the problem
prob_nn = ODEProblem(nn_dynamics!, u0, tspan, p)

function predict(θ, X = Xₙ[:, 1], T = t)
    _prob = remake(prob_nn, u0 = u0, tspan = (T[1], T[end]), p = θ)
    Array(solve(_prob, Vern7(), saveat = T,
        abstol = 1e-6, reltol = 1e-6,
        sensealg = QuadratureAdjoint(autojacvec = ReverseDiffVJP(true))))
end

# Import saved UDE network weights and state variables for the PEM trained network
res_final = deserialize("sec1/data/rossler_u_pem.jld")

X̂ = predict(res_final)
X = Array(solution)
err_pem = mean(abs.(X̂ .- X) .^ 2, dims=1)

res_final_no_pem = deserialize("sec1/data/rossler_u_no_pem.jld")
X̂_no_pem = predict(res_final_no_pem)
err_no_pem = mean(abs.(X̂_no_pem .- X) .^ 2, dims=1)

fig = Figure(fontsize=48)
ax = Axis(fig[1, 1]; title = "Error of Fit Dynamics", xlabel = "Time", ylabel = "MSE", 
    xscale = identity, yscale = log10,
    xgridvisible = true, ygridvisible = true)

lf1 = lines!(ax, tsteps, vec(err_no_pem); color = RGBf(0.804, 0.192, 0.133), label = "UDE", linewidth=4)
lf2 = lines!(ax, tsteps, vec(err_pem); color = RGBf(0, 0.204, 0.431), label = "UDE + PEM", linewidth=4)
axislegend(ax, [lf1, lf2], ["UDE", "UDE+PEM"], labelsize=36, position = :rb, orientation = :horizontal)
ylims!(ax, 1e-6, 1e6)
fig

save("fig2c.png", fig, size = (1200, 800))

## Additional setup for Figure 2D 
Ŷ = U(X̂, res_final, _st)[1]
serialize("sec1/data/rossler_Xhat_for_sindy.jld", X̂)
serialize("sec1/data/rossler_Yhat_for_sindy.jld", Ŷ)

## Additional setup for Figure 2F
serialize("sec1/data/rossler_error_for_2f.jld", vec(err_pem))