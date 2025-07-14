% Run Load_And_View_Data_Examples.m to extract spike counts, then run this
% file to compute synchrony values during the 10 sessions selected from the
% original publication, computed in non-overlapping 10s windows for the
% duration of the data

for ratNum = 2:10
    
    next_spikes = SpkData(ratNum).spks;
    N = length(SpkData(ratNum).NeuronIDs);
    tend = max(next_spikes(:, 1));
    
    t_all = 0:0.5:tend;
    
    nrn_ids = {};
    for j = 1:N
        idx = find(next_spikes(:, 2) == j);
        nrn_ids{j, 1} = idx;
    end
    
    lfp_data = [];
    for i = 2:length(t_all)
        for j = 1:N
            lfp_data(j, i-1) = nnz(and(next_spikes(nrn_ids{j}, 1) > t_all(i-1), next_spikes(nrn_ids{j}, 1) <= t_all(i)));
        end
        if mod(i, 50) == 0
            disp(i)
        end
    end
    
    h_all = [];
    for i = 1:N
        h = hilbert(lfp_data(i, :));
        h_all(i, :) = h;
    end
    
    phi_all = [];
    for i = 1:N
        phi_all(i, :) = wrapTo2Pi(angle(h_all(i, :)));
    end
    
    
    all_synchs = [];
    for i = 20:20:size(phi_all, 2)
        idx = i-19:i;
        for j1 = 1:N
            for j2 = 1:N
                if j1 ~= j2
                    if length(unique(round(phi_all(j1, idx), 4))) > 1 || length(unique(round(phi_all(j2, idx)))) > 1
                        s = abs(sum(exp(complex(0, phi_all(j1, idx) - phi_all(j2, idx))))/length(idx));
                        all_synchs = [all_synchs; s];
                    end
                end
            end
        end
        if mod(i, 50) == 0
            disp(i)
        end
    end
    figure
    histogram(all_synchs)
    
    csvwrite(['rat', num2str(ratNum), '_synchs.csv'], all_synchs);
    disp(['Done Rat Number ', num2str(ratNum)]);
end
