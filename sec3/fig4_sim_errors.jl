include("../src/pemude.jl")
include("../src/utils.jl")
include("loading_batch_sims.jl")

using CairoMakie
using CairoMakie: Axis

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


raw_data = read_batch_from_dir("/Users/achesebro/Documents/GitHub/pem-ude/sec3/data/sparsity_sims_scaled_g/"; sparsity_levels=vcat(0.05, collect(0.1:0.1:1.0)))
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

sparsity_levels = vcat(0.05, collect(0.1:0.1:1.0))

p_trained = deserialize("sec3/data/izh_sparse_u_50k.jld") # Load the trained model

sparsity = 0.05
X̂_temp = Array(predict(p_trained, sparsity))
X̂ = zeros(5, size(X̂_temp, 2)*11)
count = 1
for i in vcat(0.05, collect(0.1:0.1:1.0))
    X̂_temp = Array(predict(p_trained, i))
    X̂[:, (count-1)*size(X̂_temp, 2)+1:count*size(X̂_temp, 2)] .= vcat(X̂_temp, repeat([i], 1, size(X̂_temp, 2)))
    count = count+1
end
Ŷ = U(X̂, p_trained, _st)[1]

## Additional setup for other panels
serialize("sec3/data/rossler_Xhat_for_sindy.jld", X̂)
serialize("sec3/data/rossler_Yhat_for_sindy.jld", Ŷ)

## Figure 4 - sim panel

fig = Figure(fontsize=48)
ax1 = CairoMakie.Axis(fig[1, 1]; title = "Prediction Learned by PEM-UDE", xlabel = "", ylabel = "V (a.u.)", 
    xscale = identity, yscale = identity,
    xgridvisible = true, ygridvisible = true, xticklabelsvisible = false)

ax1.yticks = 0.0:0.4:0.8
lf1 = CairoMakie.lines!(ax1, nice_data[1.0].t, nice_data[1.0].v_true; color = :black, linewidth=16.0, alpha=1.0)
lf2 = CairoMakie.lines!(ax1, nice_data[1.0].t, X̂[2, end-1000:end]; color = :red, linewidth=6.0)
ylims!(ax1, -0.1, 0.85)

ax2 = CairoMakie.Axis(fig[2, 1]; title = "", xlabel = "", ylabel = "V (a.u.)", 
    xscale = identity, yscale = identity,
    xgridvisible = true, ygridvisible = true, xticklabelsvisible = false)

ax2.yticks = 0.0:0.4:0.8
lf3 = CairoMakie.lines!(ax2, nice_data[0.5].t, nice_data[0.5].v_true; color = :black, linewidth=16.0, alpha=1.0)
lf4 = CairoMakie.lines!(ax2, nice_data[0.5].t, X̂[2, 5005:6005]; color = :red, linewidth=6.0)
ylims!(ax2, -0.1, 0.85)

ax3 = CairoMakie.Axis(fig[3, 1]; title = "", xlabel = "Time (ms)", ylabel = "V (a.u.)", 
    xscale = identity, yscale = identity,
    xgridvisible = true, ygridvisible = true)

ax3.yticks = 0.0:0.4:0.8
lf5 = CairoMakie.lines!(ax3, nice_data[0.05].t, nice_data[0.05].v_true; color = :black, linewidth=16.0, alpha=1.0)
lf6 = CairoMakie.lines!(ax3, nice_data[0.05].t, X̂[2, 1:1001]; color = :red, linewidth=6.0)
axislegend(ax3, [lf5, lf6], ["Network Simulation", "PEM-UDE Fit"], labelsize=36, position = :lt, orientation = :vertical)
ylims!(ax3, -0.1, 0.85)

fig
save("fig4_sim_errors.png", fig, size = (1200, 1600))

## Figure 4 - power spectrum panel
fig = Figure(fontsize=48)
Fs = 1000
t = (1:Fs+1)/Fs

for i = 1:10
    x = X̂[2, 1001*(i-1)+1:1001*i]
    pxx = periodogram(x; fs=Fs)
    power_db = 10 * log10.(pxx.power)
    power_db = power_db .- power_db[1]
    ax = CairoMakie.Axis(fig[11-i+1, 1]; title = "", xlabel = i == 1 ? "Frequency (Hz)" : "", ylabel = "", 
         xscale = identity, yscale = identity,
         xgridvisible = true, ygridvisible = true, xticklabelsvisible = i == 1)
    lf1 = lines!(ax, pxx.freq, power_db; color = :black, linewidth=4.0)
    xlims!(ax, 0, 20)
    ylims!(ax, -50, 0)    
    band!(ax, collect(8.0:12.0), -50.0, 50.0, color=(:green,0.2))
    band!(ax, collect(0.0:4.0), -50.0, 50.0, color=(:red,0.2))
    band!(ax, collect(4.0:8.0), -50.0, 50.0, color=(:blue,0.2))
    band!(ax, collect(12.0:20.0), -50.0, 50.0, color=(:purple,0.2))
    ax.yticks = -40:40:0.0
end
x = X̂[2, end-1000:end]
pxx = periodogram(x; fs=Fs)
power_db = 10 * log10.(pxx.power)
power_db = power_db .- power_db[1]
ax = CairoMakie.Axis(fig[1, 1]; title = "Frequency shift by sparsity", xlabel = "", ylabel = "", 
     xscale = identity, yscale = identity,
     xgridvisible = true, ygridvisible = true, xticklabelsvisible = false)
lf1 = lines!(ax, pxx.freq, power_db; color = :black, linewidth=4.0)
xlims!(ax, 0, 20)
ylims!(ax, -50, 0)
band!(ax, collect(8.0:12.0), -50.0, 50.0, color=(:green,0.2))
band!(ax, collect(0.0:4.0), -50.0, 50.0, color=(:red,0.2))
band!(ax, collect(4.0:8.0), -50.0, 50.0, color=(:blue,0.2))
band!(ax, collect(12.0:20.0), -50.0, 50.0, color=(:purple,0.2))
ax.yticks = -40:40:0.0
fig

save("fig4_sim_power.png", fig, size = (800, 1600))
