using ChaosTools

function rössler_rule(u, p, t)
    a, b, c = p
    du1 = -u[2] - u[3]
    du2 = u[1] + a*u[2]
    du3 = b + u[3]*(u[1] - c)
    return SVector{3}(du1, du2, du3)
end

rössler = CoupledODEs(rössler_rule, 5 .* rand(3), [0.2, 0.22, 14])

λλ = lyapunovspectrum(rössler, 10000; Δt=0.1)

λ = lyapunov(rössler, 10000; Δt=0.1)

lyapunov_time = 1/λ

# Sample all Lyapunov times of the surrounding parameter space
all_times = Array{Float64}(undef, 0, 4)
for i = 0.15:0.01:0.25
    for j = 0.17:0.01:0.27
        for k = 13:0.05:15
            rössler = CoupledODEs(rössler_rule, 5 .* rand(3), [i, j, k])
            λ = lyapunov(rössler, 10000; Δt=0.1)
            all_times = vcat(all_times, [i j k 1/λ])
        end
    end
    println(i)
end

using StatsBase
# Compute empirical CDF to see where common time constants are
λ_cdf = ecdf(all_times[:, 4])

# > 80% of local parameter space has Lyapunov times < 25 - result discussed in the paper
λ_cdf(25) - λ_cdf(0)