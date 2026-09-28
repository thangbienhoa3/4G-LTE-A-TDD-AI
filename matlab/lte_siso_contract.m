function contract = lte_siso_contract()
%LTE_SISO_CONTRACT Return the shared schema-v2 LTE tensor contract.
%   Centralizing structural and normalization constants prevents the MATLAB
%   generator, validators, and inference tools from drifting independently.

    contract = struct;
    contract.SchemaVersion = uint32(2);
    contract.NumSubcarriers = 1200;
    contract.NumSymbols = 14;
    contract.NumPilots = 2;
    contract.ComplexComponents = 2;
    contract.PilotSymbolsZeroBased = [3 10];
    contract.FeatureNames = ["h_ls_real","h_ls_imag", ...
        "h_srs_real","h_srs_imag","snr_norm", ...
        "doppler_norm","srs_age_norm"];
    contract.SignalFeatureIndices = 1:4;
    contract.LsFeatureIndices = 1:2;
    contract.SrsFeatureIndices = 3:4;
    contract.ContextFeatureIndices = 5:7;
    contract.SnrBoundsDb = [-5 30];
    contract.DopplerBoundsHz = [0 300];
    contract.SrsAgeBoundsMs = [1 10];
    contract.ProfileNames = ["EPA","EVA","ETU"];
    contract.DopplerValuesHz = [0 5 30 100 300];
    contract.SrsAgeValuesMs = [1 2 5 10];
    contract.UplinkSubframes = [2 3 4 7 8 9];
    contract.PrbSubcarriers = 12;
end
