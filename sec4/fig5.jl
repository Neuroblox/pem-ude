include("../src/pemude.jl")
include("../src/utils.jl")

using CairoMakie
using CairoMakie: Axis

## Rat Medial Entorhinal Cortex

filelist = readdir("/Users/achesebro/Documents/GitHub/pem-ude/sec4/hc27_synchs/")
all_data = Vector{Vector{Float64}}(undef, length(filelist))
all_data_concat = []

for i = 1:length(filelist)
    file = filelist[i]
    data = CSV.read("/Users/achesebro/Documents/GitHub/pem-ude/sec4/hc27_synchs/" * file, DataFrame, header=false)
    all_data[i] = data[:, 1]
    all_data_concat = vcat(all_data_concat, data[:, 1])
end

fig = Figure(fontsize=48)
CairoMakie.Axis(fig[1, 1], title = "Rat Medial Entorhinal Cortex", xlabel = "PLV", ylabel="CDF")
density!(all_data_concat, color = :x, colormap = :thermal, colorrange = (0, 1), strokewidth=1, strokecolor = :black)
fig
save("fig5_hc_merged_density.png", fig, size = (800, 800))

fig = Figure(fontsize=48)
CairoMakie.Axis(fig[1, 1], title = "Individual Densities", xlabel = "PLV", ylabel="CDF")
for (i, vector) in enumerate(all_data)
    density!(vector, offset = -i/4, color = (:slategray, 0.4),
        bandwidth = 0.1, strokewidth=1, strokecolor = :black)
end
xlims!(0, 1)
colsize!(fig.layout, 1, Aspect(1, 0.95))
fig
save("fig5_hc_individual_density.png", fig, size = (800, 800))

## Rat PFC

filelist = readdir("/Users/achesebro/Documents/GitHub/pem-ude/sec4/pfc6_synchs/")
all_data = Vector{Vector{Float64}}(undef, length(filelist))
all_data_concat = []

for i = 1:length(filelist)
    file = filelist[i]
    data = CSV.read("/Users/achesebro/Documents/GitHub/pem-ude/sec4/pfc6_synchs/" * file, DataFrame, header=false)
    all_data[i] = data[:, 1]
    all_data_concat = vcat(all_data_concat, data[:, 1])
end

fig = Figure(fontsize=48)
CairoMakie.Axis(fig[1, 1], title = "Rat Prefrontal Cortex", xlabel = "PLV", ylabel="CDF")
density!(all_data_concat, color = :x, colormap = :thermal, colorrange = (0, 1), strokewidth=1, strokecolor = :black)
fig
save("fig5_pfc_merged_density.png", fig, size = (800, 800))

fig = Figure(fontsize=48)
CairoMakie.Axis(fig[1, 1], title = "Individual Densities", xlabel = "PLV", ylabel="CDF")
for (i, vector) in enumerate(all_data)
    density!(vector, offset = -i/4, color = (:slategray, 0.4),
        bandwidth = 0.1, strokewidth=1, strokecolor = :black)
end
xlims!(0, 1)
colsize!(fig.layout, 1, Aspect(1, 0.95))
fig
save("fig5_pfc_individual_density.png", fig, size = (800, 800))

## Human OFC

filelist = readdir("/Users/achesebro/Documents/GitHub/pem-ude/sec4/ofc3_synchs/")
all_data = Vector{Vector{Float64}}(undef, length(filelist))
all_data_concat = []

for i = 1:length(filelist)
    file = filelist[i]
    data = CSV.read("/Users/achesebro/Documents/GitHub/pem-ude/sec4/ofc3_synchs/" * file, DataFrame, header=false)
    all_data[i] = data[:, 1]
    all_data_concat = vcat(all_data_concat, data[:, 1])
end

fig = Figure(fontsize=48)
CairoMakie.Axis(fig[1, 1], title = "Human Orbitofrontal Cortex", xlabel = "PLV", ylabel="CDF")
density!(all_data_concat, color = :x, colormap = :thermal, colorrange = (0, 1), strokewidth=1, strokecolor = :black)
fig
save("fig5_ofc_merged_density.png", fig, size = (800, 800))

fig = Figure(fontsize=48)
CairoMakie.Axis(fig[1, 1], title = "Individual Densities", xlabel = "PLV", ylabel="CDF")
for (i, vector) in enumerate(all_data)
    density!(vector, offset = -i/4, color = (:slategray, 0.4),
        bandwidth = 0.1, strokewidth=1, strokecolor = :black)
end
xlims!(0, 1)
colsize!(fig.layout, 1, Aspect(1, 0.95))
fig
save("fig5_ofc_individual_density.png", fig, size = (800, 800))