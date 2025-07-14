
using GLMakie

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
tspan  = (0.0, 200.0)
tsteps = range(tspan[1], tspan[2], length=10000)

# Define the problem to be solved
prob = ODEProblem(f, u₀, tspan, p_true)

# Solve the problem
solution = solve(prob, Tsit5(), abstol = 1e-6, reltol = 1e-6, saveat=tsteps)
X_true = Array(solution)

####################################################################################################
# Figure S2 - (a, b) variations
####################################################################################################
# Simulate true loss profile based on the possible parameter space
αs = 0.01:0.01:0.3
βs = 0.05:0.01:0.3

simlosses = [simloss(prob, vcat(a, b, p_true[3]), X_true) for a in αs, b in βs]

ŷ = create_interpolators(X_true, solution.t)[2]

# Simulate the same loss profile but with varying degrees of PEM Kalman filter strength
K = 0.2
predprob = ODEProblem(rössler_pem!, u₀, tspan, vcat(p_true, K, ŷ))
predlosses1 = [simloss(predprob, vcat(a, b, p_true[3], K, ŷ), X_true) for a in αs, b in βs]

K = 0.25
predlosses2 = [simloss(predprob, vcat(a, b, p_true[3], K, ŷ), X_true) for a in αs, b in βs]

K = 0.3
predlosses3 = [simloss(predprob, vcat(a, b, p_true[3], K, ŷ), X_true) for a in αs, b in βs]

# Original Loss
GLMakie.closeall()
fig, ax, pltobj = surface(αs, βs, simlosses; shading = FastShading,
    backlight = 1.0f0,
    colormap = :darkrainbow, transparency = false, 
    axis=(type=Axis3, title = "Original Landscape", xlabel = "Parameter a", ylabel = "Parameter b", zlabel = "MSE Loss",
          azimuth=4.185, elevation=0.555, xticklabelsize=24, yticklabelsize=24, zticklabelsize=24,
          xlabeloffset=48, ylabeloffset=48, zlabeloffset=60,),
    figure = (; size = (1200, 800), fontsize = 36))
Colorbar(fig[1, 2], pltobj, height = Relative(0.5))
colsize!(fig.layout, 1, Aspect(1, 1.0))
fig
save("figs2-1-1.png", fig, size = (1200, 800))

# K = 0.20 loss landscape
GLMakie.closeall()
fig, ax, pltobj = surface(αs, βs, predlosses1; shading = FastShading,
    backlight = 1.0f0,
    colormap = :darkrainbow, transparency = false, 
    axis=(type=Axis3, title = "K = 0.20", xlabel = "Parameter a", ylabel = "Parameter b", zlabel = "MSE Loss",
          azimuth=4.185, elevation=0.555, xticklabelsize=24, yticklabelsize=24, zticklabelsize=24,
          xlabeloffset=48, ylabeloffset=48, zlabeloffset=60,),
    figure = (; size = (1200, 800), fontsize = 36))
Colorbar(fig[1, 2], pltobj, height = Relative(0.5))
colsize!(fig.layout, 1, Aspect(1, 1.0))
fig
save("figs2-1-2.png", fig, size = (1200, 800))

# K = 0.25 loss landscape
GLMakie.closeall()
fig, ax, pltobj = surface(αs, βs, predlosses2; shading = FastShading,
    backlight = 1.0f0,
    colormap = :darkrainbow, transparency = false, 
    axis=(type=Axis3, title = "K = 0.25", xlabel = "Parameter a", ylabel = "Parameter b", zlabel = "MSE Loss",
          azimuth=4.185, elevation=0.555, xticklabelsize=24, yticklabelsize=24, zticklabelsize=24,
          xlabeloffset=48, ylabeloffset=48, zlabeloffset=60,),
    figure = (; size = (1200, 800), fontsize = 36))
Colorbar(fig[1, 2], pltobj, height = Relative(0.5))
colsize!(fig.layout, 1, Aspect(1, 1.0))
fig
save("figs2-1-3.png", fig, size = (1200, 800))

# K = 0.30 loss landscape
GLMakie.closeall()
fig, ax, pltobj = surface(αs, βs, predlosses3; shading = FastShading,
    backlight = 1.0f0,
    colormap = :darkrainbow, transparency = false, 
    axis=(type=Axis3, title = "K = 0.30", xlabel = "Parameter a", ylabel = "Parameter b", zlabel = "MSE Loss",
          azimuth=4.185, elevation=0.555, xticklabelsize=24, yticklabelsize=24, zticklabelsize=24,
          xlabeloffset=48, ylabeloffset=48, zlabeloffset=60,),
    figure = (; size = (1200, 800), fontsize = 36))
Colorbar(fig[1, 2], pltobj, height = Relative(0.5))
colsize!(fig.layout, 1, Aspect(1, 1.0))
fig
save("figs2-1-4.png", fig, size = (1200, 800))

####################################################################################################
# Figure S2 - (a, c) variations
####################################################################################################
αs = 0.01:0.01:0.3
cs = 12:0.1:16

simlosses = [simloss(prob, vcat(a, p_true[2], c), X_true) for a in αs, c in cs]

ŷ = create_interpolators(X_true, solution.t)[2]

# Simulate the same loss profile but with varying degrees of PEM Kalman filter strength
K = 0.2
predprob = ODEProblem(rössler_pem!, u₀, tspan, vcat(p_true, K, ŷ))
predlosses1 = [simloss(predprob, vcat(a, p_true[2], c, K, ŷ), X_true) for a in αs, c in cs]

K = 0.25
predlosses2 = [simloss(predprob, vcat(a, p_true[2], c, K, ŷ), X_true) for a in αs, c in cs]

K = 0.3
predlosses3 = [simloss(predprob, vcat(a, p_true[2], c, K, ŷ), X_true) for a in αs, c in cs]

# Original Loss
GLMakie.closeall()
fig, ax, pltobj = surface(αs, cs, simlosses; shading = FastShading,
    backlight = 1.0f0,
    colormap = :darkrainbow, transparency = false, 
    axis=(type=Axis3, title = "Original Landscape", xlabel = "Parameter a", ylabel = "Parameter c", zlabel = "MSE Loss",
          azimuth=4.185, elevation=0.555, xticklabelsize=24, yticklabelsize=24, zticklabelsize=24,
          xlabeloffset=48, ylabeloffset=48, zlabeloffset=60,),
    figure = (; size = (1200, 800), fontsize = 36))
Colorbar(fig[1, 2], pltobj, height = Relative(0.5))
colsize!(fig.layout, 1, Aspect(1, 1.0))
fig
save("figs2-2-1.png", fig, size = (1200, 800))

# K = 0.20 loss landscape
GLMakie.closeall()
fig, ax, pltobj = surface(αs, cs, predlosses1; shading = FastShading,
    backlight = 1.0f0,
    colormap = :darkrainbow, transparency = false, 
    axis=(type=Axis3, title = "K = 0.20", xlabel = "Parameter a", ylabel = "Parameter c", zlabel = "MSE Loss",
          azimuth=4.185, elevation=0.555, xticklabelsize=24, yticklabelsize=24, zticklabelsize=24,
          xlabeloffset=48, ylabeloffset=48, zlabeloffset=60,),
    figure = (; size = (1200, 800), fontsize = 36))
Colorbar(fig[1, 2], pltobj, height = Relative(0.5))
colsize!(fig.layout, 1, Aspect(1, 1.0))
fig
save("figs2-2-2.png", fig, size = (1200, 800))

# K = 0.25 loss landscape
GLMakie.closeall()
fig, ax, pltobj = surface(αs, cs, predlosses2; shading = FastShading,
    backlight = 1.0f0,
    colormap = :darkrainbow, transparency = false, 
    axis=(type=Axis3, title = "K = 0.25", xlabel = "Parameter a", ylabel = "Parameter c", zlabel = "MSE Loss",
          azimuth=4.185, elevation=0.555, xticklabelsize=24, yticklabelsize=24, zticklabelsize=24,
          xlabeloffset=48, ylabeloffset=48, zlabeloffset=60,),
    figure = (; size = (1200, 800), fontsize = 36))
Colorbar(fig[1, 2], pltobj, height = Relative(0.5))
colsize!(fig.layout, 1, Aspect(1, 1.0))
fig
save("figs2-2-3.png", fig, size = (1200, 800))

# K = 0.30 loss landscape
GLMakie.closeall()
fig, ax, pltobj = surface(αs, cs, predlosses3; shading = FastShading,
    backlight = 1.0f0,
    colormap = :darkrainbow, transparency = false, 
    axis=(type=Axis3, title = "K = 0.30", xlabel = "Parameter a", ylabel = "Parameter c", zlabel = "MSE Loss",
          azimuth=4.185, elevation=0.555, xticklabelsize=24, yticklabelsize=24, zticklabelsize=24,
          xlabeloffset=48, ylabeloffset=48, zlabeloffset=60,),
    figure = (; size = (1200, 800), fontsize = 36))
Colorbar(fig[1, 2], pltobj, height = Relative(0.5))
colsize!(fig.layout, 1, Aspect(1, 1.0))
fig
save("figs2-2-4.png", fig, size = (1200, 800))