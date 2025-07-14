
for subNum = 1:10
    
    load(['s', num2str(subNum, '%02d'), '_ofc_hg_events.mat']);
    next_data = game_events_hg(:, 1:1000, :);
    
    N1 = size(next_data, 1);
    N2 = size(next_data, 3);
    
    h_all = [];
    for i = 1:N1
        for j = 1:N2
            h = hilbert(next_data(i, :, j));
            h_all(i, :, j) = h;
        end
    end
    
    phi_all = [];
    for i = 1:N1
        for j = 1:N2
            phi_all(i, :, j) = wrapTo2Pi(angle(h_all(i, :, j)));
        end
    end
    
    all_synchs = [];
    for i = 1:N1
        for j1 = 1:N2
            for j2 = 1:N2
                if j1 ~= j2
                    if length(unique(round(phi_all(i, :, j1), 4))) > 1 || length(unique(round(phi_all(i, :, j2)))) > 1
                        s = abs(sum(exp(complex(0, phi_all(i, :, j1) - phi_all(i, :, j2))))/1000);
                        all_synchs = [all_synchs; s];
                    end
                end
            end
        end
        i
    end
    figure
    histogram(all_synchs)
    csvwrite(['sub', num2str(subNum), '_synchs.csv'], all_synchs);
    clear all;
    clc;
end

