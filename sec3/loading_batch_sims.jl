using MAT, Peaks, DataInterpolations
struct LearningData
    t
    v_interp
    v_true
    r_interp
    r_true
    u₀
end

# Read the simulated data in the format output by the Matlab data scripts
function read_batch_from_dir(path; sparsity_levels=0.3:0.1:1.0)
    filelist = readdir(path)

    data = Dict{Float64, Tuple}()
    count = 1
    for file in filelist
        f = matopen(joinpath(path,file))
        t = vec(read(f, "t_final"))
        v = vec(read(f, "v_final"))
        r = vec(read(f, "r_final"))
        data[sparsity_levels[count]] = (t, v, r)
        count += 1
    end
    return data
end

# Find the first minima in the data, with a window threshold so we don't get a ton of local minima in noisy data
function get_first_minima!(data_batch; win_thresh=50)
    d_keys = keys(data_batch)
    for key in d_keys
        d_ = data_batch[key]
        mins = findminima(d_[2], win_thresh)
        idxmin = mins.indices[1]
        data_batch[key] = (d_..., idxmin)
    end
end

# Create a nice dictionary of the items you'll need to fit at different sparsity sparsity_levels
# Defaults to assuming 1s of data are available after the first minimum
function create_interpolators_and_u₀(data_batch; sim_len=1000)
    nice_data = Dict{Float64, LearningData}()
    d_keys = keys(data_batch)
    for key in d_keys
        d_ = data_batch[key]
        if length(d_[1]) < d_[4]+sim_len
            error("Data length is less than the simulation length! Can't safely interpolate unless you have more data (◞‸◟；)")
        end
        t_data = d_[1][d_[4]:d_[4]+sim_len] .- d_[1][d_[4]]
        v_data = d_[2][d_[4]:d_[4]+sim_len]
        r_data = d_[3][d_[4]:d_[4]+sim_len]
        v_interp = LinearInterpolation(v_data, t_data)
        r_interp = LinearInterpolation(r_data, t_data)
        u₀ = [v_data[1], r_data[1]]
        ld = LearningData(t_data, v_interp, v_data, r_interp, r_data, u₀)
        nice_data[key] = ld
    end
    return nice_data
end