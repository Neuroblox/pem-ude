using CairoMakie, CSV, DataFrames

l1 = CSV.read("sec1/data/losses_ude_pem.csv", DataFrame)
l2 = CSV.read("sec1/data/losses_ude_no_pem.csv", DataFrame)

fig = Figure(fontsize=48)
ax = Axis(fig[1, 1]; title = "Losses", xlabel = "Epochs", ylabel = "MSE Loss", 
    xscale = log10, yscale = log10,
    xgridvisible = true, ygridvisible = true)

lf1 = lines!(ax, l2.epoch[2:end], l2.loss[2:end]; color = RGBf(0.804, 0.192, 0.133), label = "UDE", linewidth=4)
lf2 = lines!(ax, l1.epoch[2:end], l1.losses[2:end]; color = RGBf(0, 0.204, 0.431), label = "UDE + PEM", linewidth=4)
axislegend(ax, [lf1, lf2], ["UDE", "UDE+PEM"], labelsize=36, position = :lt)


ax_inset = Axis(fig[1, 1]; title = "Initial Training", width=Relative(0.315), height=Relative(0.32), halign=0.15, valign=0.16,
    xscale = log10, yscale = log10, xticklabelsize=36, yticklabelsize=36, titlesize=36, 
    xticks=([100, 1000, 10000], [rich("10", superscript("2")), rich("10", superscript("3")), rich("10", superscript("4"))]), 
    yticks=([10^1.6, 10^2, 10^2.2], [rich("10", superscript("1.6")), rich("10", superscript("2.0")), rich("10", superscript("2.2"))]))

lines!(ax_inset, l2.epoch[2:201], l2.loss[2:201]; color = RGBf(0.804, 0.192, 0.133), label = "UDE", linewidth=4)
lines!(ax_inset, l1.epoch[2:201], l1.losses[2:201]; color = RGBf(0, 0.204, 0.431), label = "UDE + PEM", linewidth=4)
fig

save("fig2a.png", fig, size = (1200, 800))