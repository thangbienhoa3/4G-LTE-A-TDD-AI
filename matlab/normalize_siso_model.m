function model = normalize_siso_model(model)
%NORMALIZE_SISO_MODEL Validate an exported model and fill legacy metadata.
%   MODEL = NORMALIZE_SISO_MODEL(MODEL) accepts the original weight schema 1
%   or the versioned feature-contract schema 2. It returns a model with the
%   structural fields used by all MATLAB inference entry points. Schema 1
%   defaults describe the historical seven-feature LTE checkpoint.

    arguments
        model (1,1) struct
    end

    assert(isfield(model,"schema_version"), ...
        "Model artifact does not declare schema_version.");
    schemaVersion = double(model.schema_version);
    assert(ismember(schemaVersion,[1 2]), ...
        "Unsupported MATLAB weight schema %g.",schemaVersion);

    if schemaVersion == 1
        model.feature_names = ...
            "h_ls_real,h_ls_imag,h_srs_real,h_srs_imag," + ...
            "snr_norm,doppler_norm,srs_age_norm";
        model.context_feature_indices = int32(5:7);
        model.ls_feature_indices = int32(1:2);
        model.num_subcarriers = int32(1200);
        model.num_symbols = int32(14);
        model.num_pilots = int32(2);
        model.complex_components = int32(2);
        model.pilot_symbol_indices_zero_based = int32([3 10]);
        model.feature_spec_fingerprint = "legacy-schema-1";
    else
        required = ["feature_spec_json","feature_spec_fingerprint", ...
            "feature_names","context_feature_indices","ls_feature_indices", ...
            "num_subcarriers","num_symbols","num_pilots", ...
            "complex_components","pilot_symbol_indices_zero_based"];
        for name = required
            assert(isfield(model,name), ...
                "Schema-2 artifact is missing %s.",name);
        end
        % Parsing verifies that the exported contract is valid JSON before any
        % weights are used. Python remains the authority for its fingerprint.
        jsondecode(char(model.feature_spec_json));
    end

    contextIndices = double(model.context_feature_indices(:).');
    lsIndices = double(model.ls_feature_indices(:).');
    featureCount = size(model.stem_weight,3);
    assert(all(contextIndices >= 1 & contextIndices <= featureCount), ...
        "Context feature indices are outside the stem input range.");
    assert(numel(lsIndices) == 2 && ...
        all(lsIndices >= 1 & lsIndices <= featureCount), ...
        "Exactly two valid LS feature indices are required.");
    assert(double(model.num_pilots) == 2, ...
        "The current estimator supports exactly two pilot columns.");
    assert(double(model.complex_components) == 2, ...
        "The current estimator requires real and imaginary output components.");
    assert(numel(model.pilot_symbol_indices_zero_based) == 2, ...
        "The current estimator requires two pilot symbol positions.");
end
