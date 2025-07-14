# This file is a straightforward Julia translation of the original Matlab code
# from Chen and Campbell (2022) for the Izhikevich network simulations.
# The original code can be found at: https://github.com/ModelDBRepository/267382.
# This is specifically the network simulations described in the 1pop_TimeSeries_MATLAB folder.

# Modifications to allow for differing degrees of sparsity, which are not in the original, are noted.

# From parameters.m
function params()
    # Dimensional form of Izhikevich parameters
    β       = -1
    TW      = 200
    VR      = -65
    C       = 250
    k1      = 2.5
    VT      = VR + 40 - β/k1
    Er      = 0
    Gsyn    = 200
    Iext    = 0
    Sjump   = 0.8
    Tsyn    = 4
    Vpeak   = 30
    Vreset  = -55
    Wjump   = 200

    # Dimensionless form used in the simulations
    # See Appendix of the Chen/Campbell paper for scaling
    a = C/(TW*k1*abs(VR))
    b = β/(k1*abs(VR))
    α = 1 + VT/abs(VR)
    gsyn = Gsyn/(k1*abs(VR))
    er = 1 + Er/abs(VR)
    I = Iext/(k1*VR*VR)
    tsyn = Tsyn*k1*abs(VR)/C
    sjump = Sjump*C/(k1*abs(VR))
    vinf  = 200
    vreset = -vinf
    wjump = Wjump/(k1*VR*VR)
    μ = 0.12
    Δ = 0.02

    return [a, b, α, gsyn, er, I, tsyn, sjump, vinf, vreset, wjump, μ, Δ]
end

function cauchyrnd(μ, Δ, N)
    η = zeros(N, 1)
    η .= μ .+ (Δ .* tan.(π .* (rand(N) .- 0.5)))
    return η
end

function run_network_sim(p=params(), N=1000, prob_connected=1.0, tend=1300.0, dt=1e-3)
    # Unpack parameters
    a, b, α, gsyn, er, I, tsyn, sjump, vinf, vreset, wjump, μ, Δ = p

    η = cauchyrnd(μ, Δ, N) # Cauchy noise
    
    # Initialize states
    v = zeros(N, 1)
    v_mean = zeros(Int(tend/dt+1), 1)
    w = b .* v
    w_mean = zeros(Int(tend/dt+1), 1)
    s = zeros(N, 1)
    s = s .+ (1.0 .- s) .* (s .> 1.0) # cap value of synaptic strength

    # Initialize synaptic connections
    SMAX = sjump*ones(N, N)
    sparsity = 1.0 - prob_connected
    adj_matr = rand(N, N)
    adj_matr[adj_matr .< sparsity]  .= 0.0
    adj_matr[adj_matr .>= sparsity] .= 1.0
    SMAX = SMAX .* adj_matr # .* scaling!
    idx = collect(1:N)
    firings = Vector{Tuple}()

    for i ∈ 1:Int(tend/dt)+1
        v_ = v
        w_ = w
        s_ = s

        n_ref = (v_ .>= vreset) .& (v_ .<= vinf)
        v_mean[i] = mean(v_[n_ref])
        w_mean[i] = mean(w_[n_ref])

        fired_inf = (v_ .>= vinf)
        temp_nrns = idx[vec(fired_inf)]
        temp_times = (i-1)*dt .+ zeros(size(temp_nrns))
        if length(temp_nrns) > 0
            firings = vcat(firings, (temp_times, temp_nrns)) # store firings as [time, neuron]
        end
        

        v[fired_inf] = -1.0 .* v_[fired_inf]
        w[fired_inf] = w_[fired_inf] .+ wjump

        n_fired = (v_ .< vinf)
        rhs = v_[n_fired] .* (v_[n_fired] .- α) .- w_[n_fired] .+ η[n_fired] .+ I .+ gsyn .* (er .- v_[n_fired]).*s_[n_fired]
        v[n_fired] = v_[n_fired] .+ (dt .* rhs)
        w[n_fired] = w_[n_fired] .+ (dt .* (a .* (b .* v_[n_fired] - w_[n_fired])))

        n_fired = vec(n_fired)
        fired_inf = vec(fired_inf)
        s[n_fired] = s_[n_fired] .+ (dt .* (-1.0/tsyn) .* s_[n_fired]) .+ (sum(SMAX[n_fired, fired_inf], dims=2)./N)
        s = s .+ (1.0 .- s) .* (s .> 1.0) # cap value of synaptic strength
    end

    return v_mean, w_mean, firings
end

function firing_rate(firings, twin=2e-2)
    fired_time = []
    for i in 1:length(firings)
        fired_time = vcat(fired_time, firings[i][1]) # collect firing times
    end

    tmax = findall(fired_time .<= fired_time[end] - twin)
    fired_num = zeros(tmax[end]+1)
    for i = 1:tmax[end]
        fired_num[i+1] = sum(fired_time .>= fired_time[i] .&& fired_time .< twin .+ fired_time[i])
    end

    avg_fired_time = vcat(0, fired_time[1:tmax[end]])
    R = fired_num ./ twin ./ N

    return avg_fired_time, R
end