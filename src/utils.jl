function make_noisy_observations(sol, noise_magnitude, rng=Random.default_rng())
    X = Array(sol)
    x̄ = mean(X, dims = 2)
    Xₙ = X .+ (noise_magnitude * x̄) .* randn(rng, eltype(X), size(X))
end

rbf(x) = exp.(-(x .^ 2))

function create_unet(input_dim, output_dim, nLayers, depth, rng=Random.default_rng())
    l_first = Lux.Dense(input_dim, depth, rbf)
    l_end   = Lux.Dense(depth, output_dim, rbf)
    l_mid   = Vector{Lux.Dense}()
    
    for _ in 1:nLayers-2
        push!(l_mid, Lux.Dense(depth, depth, rbf))
    end

    U = Lux.Chain(l_first, l_mid..., l_end)
    p, st = Lux.setup(rng, U)
    
    return (U, p, st)
end

function create_interpolators(ŷ, t)
    ŷ_interp = []
    for i in axes(ŷ, 1)
        push!(ŷ_interp, LinearInterpolation(ŷ[i, :], t))
    end
    return ŷ_interp
end

function predict(prob, θ, u₀, T; 
    alg=Vern7(), sensealg=QuadratureAdjoint(autojacvec = ReverseDiffVJP(true)))

    _prob = remake(prob, u0=u₀, tspan = (T[1], T[end]), p=θ)
    return solve(_prob, alg, saveat=T, sensealg=sensealg, abstol=1e-6, reltol=1e-6)

end

function training_loop(loss, Xₙ; cb_period=1, maxiters=1000)
    losses = []
    cb = function(state, l_next)
        push!(losses, l_next)
        if length(losses) % cb_period == 0
            println("Current loss after $(length(losses)) iterations: $(losses[end])")
        end
        return false
    end

    adtype = Optimization.AutoZygote()
    optf = Optimization.OptimizationFunction((x, p) -> loss(x, Xₙ), adtype)
    optprob = Optimization.OptimizationProblem(optf, ComponentVector{Float64}(p))

    res = Optimization.solve(optprob, OptimizationOptimisers.AdamW(), maxiters=maxiters, callback=cb)
    return (res, losses)
end

function sindy_fit(X̂, Ŷ, rng=Random.default_rng(), trig_basis=false, basis_order=4, λ=1e-1, param_digits=2, maxiters=10_000)
    # Number of input data states
    N = size(X̂, 1)

    # Create default polynomial basis set of order basis_order
    @variables u[1:N]
    if trig_basis
        b = vcat(sin_basis(u, basis_order), cos_basis(u, basis_order))
    else
        b = polynomial_basis(u, basis_order)
    end
    basis = Basis(b, u)

    # Create the problem to fit
    nn_problem = DirectDataDrivenProblem(X̂, Ŷ)

    # Specify solver and options - can change for other solvers if desired
    opt = ADMM(λ)

    # Setup options for the SINDy fit
    options = DataDrivenCommonOptions(maxiters = maxiters,
            normalize = DataNormalization(ZScoreTransform),
            selector = bic, digits = param_digits,
            data_processing = DataProcessing(split = 0.9, # arbitrary 90/10 split for training/test
                batchsize = 30, # for the systems here, 30 or 50 are small enough to be fast but large enough to generalize well
                shuffle = true,
                rng = rng))
    
    nn_res = solve(nn_problem, basis, opt, options = options)
    return nn_res
end

# Stub - expand later with defaults for examaple
function symbolic_regression_fit()

end