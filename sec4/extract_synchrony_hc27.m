% run readData.m to get the data into the workspace for a single rat, then
% do this to extract the synchrony values for each one (non-overlapping 10s
% windows for the duration of the trial)

N = size(lfp_data, 1);
tlen = size(lfp_data, 2);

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
for i = 10000:10000:tlen
    idx = i-9999:i;
    for j1 = 1:N
        for j2 = 1:N
            if j1 ~= j2
                s = abs(sum(exp(complex(0, phi_all(j1, idx) - phi_all(j2, idx))))/length(idx));
                all_synchs = [all_synchs; s];
            end
        end
    end
end
histogram(all_synchs)

csvwrite(['rat', num2str(ratNum), '_synchs.csv'], all_synchs);