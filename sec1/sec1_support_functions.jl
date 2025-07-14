
function rössler!(du, u, p, t)
    a, b, c = p
    du[1] = -u[2] - u[3]
    du[2] = u[1] + a * u[2]
    du[3] = b + u[3] * (u[1] - c)
end

function pemude_dynamics!(du, u, p, t, # Basic dynamics needed for ODE solving
                          p_true, U, st, # Parameters for the UDE
                          K, ŷ) # Parameters for the PEM

    # Compute the predicted dynamics
    û = U(u, p, st)[1]

    # Unpack the parameters
    a, b, c = p_true

    # Get interpolated values
    e = ŷ(t) - u[2]

    du[1] = -u[2] - u[3]
    du[2] = û[1] + K * e
    du[3] = b + u[3] * (u[1] - c)

    return du
end

function simloss(prob, p_new, X_true)
    _prob = remake(prob, p = p_new)
    ŷ = solve(_prob, Tsit5(), abstol = 1e-6, reltol = 1e-6, saveat = tsteps)
    if !SciMLBase.successful_retcode(ŷ.retcode)
        return Inf
    end
    return mean(abs2.(X_true[2, :] .- ŷ[2, :]))
end

function rössler_pem!(du, u, p, t)
    # Unpack the parameters
    a, b, c, K, ŷ = p

    # Get interpolated values
    e = ŷ(t) - u[2]

    du[1] = -u[2] - u[3]
    du[2] = u[1] + a * u[2] + K * e
    du[3] = b + u[3] * (u[1] - c) 
end