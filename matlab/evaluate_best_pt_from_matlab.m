function comparison = evaluate_best_pt_from_matlab(checkpoint, h5Pattern, opts)
%EVALUATE_BEST_PT_FROM_MATLAB Compare a PyTorch checkpoint with LTE baselines.
%
% The checkpoint is evaluated by the original PyTorch implementation so its
% custom architecture, feature contract, and subband overlap blending remain
% unchanged. MATLAB loads (or regenerates) the LTE Toolbox baseline results,
% checks that both paths produce the same clamped-LS reference, and writes one
% comparison table.
%
% Example from the project root:
%   comparison = evaluate_best_pt_from_matlab( ...
%       "artifacts/models/best.pt", "data/siso_h5/test_part*.h5", ...
%       BaselineResultsFile="artifacts/results/matlab/matlab_lte_test_results.mat", ...
%       OutputFile="artifacts/results/matlab/best_pt_comparison.mat", ...
%       Device="cpu");
%
% CUDA example (the selected Python environment must have CUDA PyTorch):
%   comparison = evaluate_best_pt_from_matlab( ...
%       "artifacts/models/best.pt", "data/siso_h5/test_part*.h5", ...
%       Device="cuda", AMP=true);
%
% If Python is not on PATH, pass for example:
%   PythonExecutable="C:\path\to\python.exe"

    arguments
        checkpoint (1,1) string
        h5Pattern (1,1) string
        opts.BaselineResultsFile (1,1) string = "artifacts/results/matlab/matlab_lte_test_results.mat"
        opts.OutputFile (1,1) string = "artifacts/results/matlab/best_pt_comparison.mat"
        opts.PythonExecutable (1,1) string = "python"
        opts.Device (1,1) string {mustBeMember(opts.Device,["cpu","cuda"])} = "cpu"
        opts.AMP (1,1) logical = false
        opts.BatchSize (1,1) double {mustBeInteger,mustBePositive} = 64
        opts.Workers (1,1) double {mustBeInteger,mustBeNonnegative} = 0
        opts.RefreshMatlabBaselines (1,1) logical = false
        opts.MaxSamples (1,1) double {mustBePositive} = inf
    end

    assert(isfile(checkpoint),'Checkpoint does not exist: %s',checkpoint);
    if opts.AMP && opts.Device ~= "cuda"
        error('AMP=true requires Device="cuda".');
    end

    projectDir = string(fileparts(fileparts(mfilename('fullpath'))));
    evaluator = fullfile(projectDir,"src","evaluate_siso_checkpoint.py");
    assert(isfile(evaluator),'Python evaluator does not exist: %s',evaluator);

    if opts.RefreshMatlabBaselines || ~isfile(opts.BaselineResultsFile)
        fprintf('Evaluating MATLAB LTE baselines first...\n');
        results = evaluate_matlab_lte_baselines( ...
            h5Pattern,opts.BaselineResultsFile, ...
            MaxSamples=opts.MaxSamples,BatchSize=opts.BatchSize);
    else
        payload = load(opts.BaselineResultsFile,'results');
        assert(isfield(payload,'results'), ...
            '%s does not contain a results struct.',opts.BaselineResultsFile);
        results = payload.results;
    end

    required = {'processed','python_linear_ls_mean','python_linear_ls_db', ...
        'matlab_default_mean','matlab_default_db', ...
        'matlab_linear_1x1_mean','matlab_linear_1x1_db'};
    assert(all(isfield(results,required)), ...
        'The MATLAB baseline file does not have the expected result fields.');
    sampleCount = double(results.processed);
    assert(sampleCount >= 1 && isfinite(sampleCount) && sampleCount == floor(sampleCount), ...
        'Invalid processed sample count in the MATLAB baseline file.');
    if isfield(results,'h5_pattern') && string(results.h5_pattern) ~= h5Pattern
        warning('The saved MATLAB baseline pattern is "%s", not "%s".', ...
            string(results.h5_pattern),h5Pattern);
    end

    jsonFile = string(tempname)+".json";
    cleanup = onCleanup(@() deleteIfPresent(jsonFile)); %#ok<NASGU>
    command = [ ...
        shellQuote(opts.PythonExecutable), ...
        shellQuote(evaluator), ...
        "--checkpoint", shellQuote(checkpoint), ...
        "--test", shellQuote(h5Pattern), ...
        "--batch-size", string(opts.BatchSize), ...
        "--workers", string(opts.Workers), ...
        "--max-samples", string(sampleCount), ...
        "--device", opts.Device, ...
        "--output", shellQuote(jsonFile)];
    if opts.AMP
        command(end+1) = "--amp";
    end

    fprintf('Evaluating neural checkpoint with %s...\n',opts.Device);
    [status,consoleOutput] = system(char(strjoin(command," ")));
    fprintf('%s',consoleOutput);
    if status ~= 0
        error('PyTorch checkpoint evaluation failed with exit code %d.',status);
    end
    assert(isfile(jsonFile),'Python evaluation did not create its JSON result.');
    neural = jsondecode(fileread(jsonFile));

    assert(double(neural.samples) == sampleCount, ...
        'Python evaluated %d samples, but MATLAB evaluated %d.', ...
        double(neural.samples),sampleCount);
    lsDifference = abs(double(neural.python_linear_ls_nmse_db) - ...
        double(results.python_linear_ls_db));
    assert(lsDifference <= 1e-4, ...
        ['Python and MATLAB clamped-LS references differ by %.6g dB. ' ...
         'The checkpoint may have been evaluated on different samples.'],lsDifference);

    method = ["Neural best.pt"; "Python clamped linear LS"; ...
        "MATLAB default"; "MATLAB linear 1x1"];
    nmse = [double(neural.model_nmse); double(results.python_linear_ls_mean); ...
        double(results.matlab_default_mean); double(results.matlab_linear_1x1_mean)];
    nmseDb = 10*log10(max(nmse,1e-12));
    gainOverPythonLsDb = double(results.python_linear_ls_db)-nmseDb;
    methods = table(method,nmse,nmseDb,gainOverPythonLsDb, ...
        'VariableNames',{'Method','NMSE','NMSE_dB','GainOverPythonLS_dB'});

    comparison = struct;
    comparison.checkpoint = checkpoint;
    comparison.checkpoint_epoch = double(neural.checkpoint_epoch);
    comparison.h5_pattern = h5Pattern;
    comparison.samples = sampleCount;
    comparison.chunk_size = double(neural.chunk_size);
    comparison.chunk_overlap = double(neural.chunk_overlap);
    comparison.methods = methods;
    comparison.python_metrics = neural;
    comparison.matlab_baseline_file = opts.BaselineResultsFile;
    comparison.created = datetime('now','TimeZone','local');

    disp(methods);
    fprintf('Positive GainOverPythonLS_dB means better than clamped LS.\n');
    outputParent = fileparts(opts.OutputFile);
    if strlength(outputParent) > 0 && ~isfolder(outputParent)
        mkdir(outputParent);
    end
    save(opts.OutputFile,'comparison','-v7.3');
    fprintf('Saved combined comparison: %s\n',opts.OutputFile);
end

function value = shellQuote(value)
    value = string(value);
    assert(~contains(value,'"'),'Command arguments cannot contain a double quote.');
    value = '"'+value+'"';
end

function deleteIfPresent(file)
    if isfile(file)
        delete(file);
    end
end
