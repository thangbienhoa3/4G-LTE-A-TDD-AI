function report = benchmark_best_pt_matlab(weightsFile, opts)
%BENCHMARK_BEST_PT_MATLAB Benchmark best.pt using native MATLAB operations.
%
% First export the checkpoint once:
%   python src/deployment/export_siso_checkpoint_for_matlab.py ...
%       --checkpoint artifacts/models/best.pt ...
%       --test data/siso_h5/test_part0001.h5 ...
%       --output artifacts/models/best_pt_matlab.mat
%
% Then benchmark native MATLAB CPU inference:
%   report = benchmark_best_pt_matlab("artifacts/models/best_pt_matlab.mat");

    arguments
        weightsFile (1,1) string = "artifacts/models/best_pt_matlab.mat"
        opts.Warmup (1,1) double {mustBeInteger,mustBeNonnegative} = 20
        opts.Runs (1,1) double {mustBeInteger,mustBePositive} = 100
        opts.OutputFile (1,1) string = "artifacts/results/matlab/matlab_online_benchmark.mat"
        opts.Tolerance (1,1) double {mustBePositive} = 2e-4
    end

    assert(isfile(weightsFile),'MATLAB weight file does not exist: %s',weightsFile);
    model = normalize_siso_model(load(weightsFile));
    assert(double(model.blocks) >= 1,'The exported model contains no blocks.');
    model = prepareDepthwiseNetworks(model);

    input = dlarray(single(model.reference_input),'SSCB');
    chunkSize = double(model.chunk_size);
    patchInput = input(1:chunkSize,:,:,:);

    [patchPrediction,trace] = predictPatch(model,patchInput);
    fullPrediction = predictFullBand(model,input);
    batchedFullPrediction = predictFullBandBatched(model,input);
    printTraceError('context',trace.context,model.reference_context);
    printTraceError('stem',trace.stem,model.reference_stem_output);
    for index = 1:double(model.blocks)
        name = "block"+index;
        printTraceError(name,trace.(name),model.("reference_"+name+"_output"));
    end
    printTraceError('folded',trace.folded,model.reference_folded_output);
    printTraceError('head',trace.head,model.reference_head_output);
    printTraceError('correction',trace.correction,model.reference_correction);
    printTraceError('baseline',trace.baseline,model.reference_baseline);
    patchError = max(abs(extractdata(patchPrediction)- ...
        single(model.reference_patch_output)),[],'all');
    fullError = max(abs(extractdata(fullPrediction)- ...
        single(model.reference_full_output)),[],'all');
    batchedFullError = max(abs(extractdata(batchedFullPrediction)- ...
        single(model.reference_full_output)),[],'all');
    fprintf(['MATLAB/PyTorch max error: patch %.3g; sequential full band %.3g; ' ...
        'batched-window full band %.3g\n'],patchError,fullError,batchedFullError);
    assert(patchError <= opts.Tolerance && fullError <= opts.Tolerance && ...
        batchedFullError <= opts.Tolerance, ...
        ['MATLAB output does not match PyTorch within tolerance %.3g. ' ...
         'Benchmark aborted.'],opts.Tolerance);

    for i = 1:opts.Warmup
        predictPatch(model,patchInput);
        predictFullBand(model,input);
        predictFullBandBatched(model,input);
    end
    patchMs = measureLatency(@() predictPatch(model,patchInput),opts.Runs);
    fullMs = measureLatency(@() predictFullBand(model,input),opts.Runs);
    batchedFullMs = measureLatency(@() predictFullBandBatched(model,input),opts.Runs);

    scope = [compose("One %d-SC patch",chunkSize); ...
        "Full band, sequential windows"; ...
        "Full band, windows as batch"];
    p50_ms = [percentileValue(patchMs,50); percentileValue(fullMs,50); ...
        percentileValue(batchedFullMs,50)];
    p95_ms = [percentileValue(patchMs,95); percentileValue(fullMs,95); ...
        percentileValue(batchedFullMs,95)];
    p99_ms = [percentileValue(patchMs,99); percentileValue(fullMs,99); ...
        percentileValue(batchedFullMs,99)];
    mean_ms = [mean(patchMs); mean(fullMs); mean(batchedFullMs)];
    throughput_per_s = 1000./mean_ms;
    latency = table(scope,p50_ms,p95_ms,p99_ms,mean_ms,throughput_per_s, ...
        'VariableNames',{'Scope','P50_ms','P95_ms','P99_ms','Mean_ms','Throughput_per_s'});

    report = struct;
    report.engine = "MATLAB Deep Learning Toolbox native dlarray/dlconv";
    report.matlab_version = version;
    report.checkpoint = string(model.checkpoint);
    report.checkpoint_epoch = double(model.checkpoint_epoch);
    report.parameters = double(model.num_parameters);
    report.chunk_size = chunkSize;
    report.chunk_overlap = double(model.chunk_overlap);
    report.subband_windows = windowStarts(size(input,1),chunkSize,report.chunk_overlap);
    report.runs = opts.Runs;
    report.warmup = opts.Warmup;
    report.patch_max_abs_error = double(patchError);
    report.full_max_abs_error = double(fullError);
    report.batched_full_max_abs_error = double(batchedFullError);
    report.latency = latency;
    report.created = datetime('now','TimeZone','local');

    disp(latency);
    outputParent = fileparts(opts.OutputFile);
    if strlength(outputParent) > 0 && ~isfolder(outputParent)
        mkdir(outputParent);
    end
    save(opts.OutputFile,'report','-v7.3');
    fprintf('Saved native MATLAB benchmark: %s\n',opts.OutputFile);
end

function output = predictFullBandBatched(model,input)
    assert(size(input,4) == 1,'Batched-window inference expects online batch size 1.');
    numSubcarriers = size(input,1);
    chunkSize = double(model.chunk_size);
    overlap = double(model.chunk_overlap);
    starts = windowStarts(numSubcarriers,chunkSize,overlap);
    patches = input(starts(1):starts(1)+chunkSize-1,:,:,:);
    for index = 2:numel(starts)
        range = starts(index):starts(index)+chunkSize-1;
        patches = cat(4,patches,input(range,:,:,:));
    end
    predictions = predictPatch(model,patches);

    output = dlarray(zeros(numSubcarriers,double(model.num_symbols), ...
        double(model.complex_components),1,'single'),'SSCB');
    denominator = dlarray(zeros(numSubcarriers,1,1,1,'single'),'SSCB');
    ramp = single((1:chunkSize).');
    weights = min(ramp,chunkSize-ramp+1);
    weights = dlarray(reshape(weights,chunkSize,1,1,1),'SSCB');
    for index = 1:numel(starts)
        range = starts(index):starts(index)+chunkSize-1;
        output(range,:,:,:) = output(range,:,:,:)+predictions(:,:,:,index).*weights;
        denominator(range,:,:,:) = denominator(range,:,:,:)+weights;
    end
    output = output./denominator;
end

function output = predictFullBand(model,input)
    numSubcarriers = size(input,1);
    chunkSize = double(model.chunk_size);
    overlap = double(model.chunk_overlap);
    starts = windowStarts(numSubcarriers,chunkSize,overlap);
    batchSize = size(input,4);
    output = dlarray(zeros(numSubcarriers,double(model.num_symbols), ...
        double(model.complex_components),batchSize,'single'),'SSCB');
    denominator = dlarray(zeros(numSubcarriers,1,1,1,'single'),'SSCB');
    ramp = single((1:chunkSize).');
    weights = min(ramp,chunkSize-ramp+1);
    weights = dlarray(reshape(weights,chunkSize,1,1,1),'SSCB');
    for start = starts
        indices = start:start+chunkSize-1;
        prediction = predictPatch(model,input(indices,:,:,:));
        output(indices,:,:,:) = output(indices,:,:,:)+prediction.*weights;
        denominator(indices,:,:,:) = denominator(indices,:,:,:)+weights;
    end
    output = output./denominator;
end

function [output,trace] = predictPatch(model,input)
    hidden = dlconv(input,model.stem_weight,model.stem_bias);
    contextIndices = double(model.context_feature_indices(:).');
    context = mean(input(:,:,contextIndices,:),[1 2]);
    if nargout > 1
        trace = struct('context',context,'stem',hidden);
    end
    channels = double(model.channels);
    for index = 1:double(model.blocks)
        name = "block"+index;
        residual = groupNormOne(hidden,model.(name+"_norm_scale"), ...
            model.(name+"_norm_offset"));
        residual = silu(residual);
        residual = predict(model.depthwise_networks{index},residual);
        residual = dlconv(residual,model.(name+"_expand_weight"), ...
            model.(name+"_expand_bias"));
        residual = silu(residual);
        residual = dlconv(residual,model.(name+"_project_weight"), ...
            model.(name+"_project_bias"));
        hidden = hidden+residual;
        if logical(model.use_film)
            film = dlconv(context,model.(name+"_film_weight"), ...
                model.(name+"_film_bias"));
            gamma = film(:,:,1:channels,:);
            beta = film(:,:,channels+1:end,:);
            hidden = hidden.*(1+gamma)+beta;
        end
        if nargout > 1
            trace.(name) = hidden;
        end
    end

    hidden = cat(3,hidden(:,1,:,:),hidden(:,2,:,:));
    if nargout > 1, trace.folded = hidden; end
    correction = dlconv(hidden,model.head_weight,model.head_bias);
    if nargout > 1, trace.head = correction; end
    numSymbols = double(model.num_symbols);
    complexComponents = double(model.complex_components);
    correction = dlarray(reshape(stripdims(correction), ...
        size(input,1),numSymbols,complexComponents,size(input,4)),'SSCB');
    if nargout > 1, trace.correction = correction; end

    pilotSymbols = double(model.pilot_symbol_indices_zero_based(:).');
    alpha = single(min(max(((0:numSymbols-1)-pilotSymbols(1))/ ...
        diff(pilotSymbols),0),1));
    alpha = reshape(alpha,1,numSymbols,1,1);
    pilots = input(:,:,double(model.ls_feature_indices),:);
    baseline = pilots(:,1,:,:).*(1-alpha)+pilots(:,2,:,:).*alpha;
    if nargout > 1, trace.baseline = baseline; end
    output = baseline+correction;
end

function model = prepareDepthwiseNetworks(model)
    % dlconv does not infer PyTorch-style groups from [H,W,1,C] filters.
    % A one-layer dlnetwork preserves MATLAB's optimized native grouped conv.
    channels = double(model.channels);
    chunkSize = double(model.chunk_size);
    example = dlarray(zeros(chunkSize,2,channels,1,'single'),'SSCB');
    model.depthwise_networks = cell(double(model.blocks),1);
    for index = 1:double(model.blocks)
        name = "block"+index;
        layer = groupedConvolution2dLayer( ...
            3,1,channels,Padding="same", ...
            DilationFactor=[double(model.(name+"_dilation")) 1], ...
            Name="depthwise"+index);
        layer.Weights = reshape(single(model.(name+"_depthwise_weight")), ...
            3,3,1,1,channels);
        layer.Bias = reshape(single(model.(name+"_depthwise_bias")), ...
            1,1,1,channels);
        network = dlnetwork(layer,Initialize=false);
        model.depthwise_networks{index} = initialize(network,example);
    end
end

function output = groupNormOne(input,scale,offset)
    average = mean(input,[1 2 3]);
    variance = mean((input-average).^2,[1 2 3]);
    output = (input-average)./sqrt(variance+single(1e-5));
    scale = reshape(single(scale),1,1,[],1);
    offset = reshape(single(offset),1,1,[],1);
    output = output.*scale+offset;
end

function output = silu(input)
    output = input./(1+exp(-input));
end

function starts = windowStarts(numSubcarriers,chunkSize,overlap)
    starts = 1:(chunkSize-overlap):(numSubcarriers-chunkSize+1);
    last = numSubcarriers-chunkSize+1;
    if starts(end) ~= last
        starts(end+1) = last;
    end
end

function milliseconds = measureLatency(operation,runs)
    milliseconds = zeros(runs,1);
    for i = 1:runs
        started = tic;
        value = operation();
        extractdata(value(1)); % Force materialization before stopping the timer.
        milliseconds(i) = toc(started)*1000;
    end
end

function value = percentileValue(values,percent)
    values = sort(values(:));
    position = 1+(numel(values)-1)*percent/100;
    lower = floor(position);
    upper = ceil(position);
    if lower == upper
        value = values(lower);
    else
        value = values(lower)+(position-lower)*(values(upper)-values(lower));
    end
end

function printTraceError(name,value,reference)
    error = max(abs(extractdata(value)-single(reference)),[],'all');
    fprintf('  %-10s max error %.3g\n',name,error);
end
