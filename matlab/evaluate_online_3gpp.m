function report = evaluate_online_3gpp(weightsFile, opts)
%EVALUATE_ONLINE_3GPP Online EPA/EVA/ETU Monte Carlo channel evaluation.
%
% Fresh LTE uplink DM-RS and SRS waveforms are generated for every trial.
% Each realization is passed through lteFadingChannel, AWGN is added, and
% the following estimators are compared against lteULPerfectChannelEstimate:
%   1) the exported best.pt neural estimator running natively in MATLAB,
%   2) raw DM-RS LS with clamped linear interpolation in time,
%   3) the default MathWorks lteULChannelEstimate estimator, and
%   4) lteULChannelEstimate with 1x1 averaging and linear interpolation.
%
% The default sweep contains 648 fresh realizations:
%   evaluate_online_3gpp("artifacts/models/best_pt_matlab.mat")
%
% A quick smoke test:
%   evaluate_online_3gpp("artifacts/models/best_pt_matlab.mat", Profiles="EPA", ...
%       SNRdB=10, DopplerHz=0, SrsAgeMs=1, TrialsPerPoint=1, ...
%       SavePlots=false, OutputFile="online_smoke.mat")
%
% A denser publication-style sweep at one mobility/age operating point:
%   evaluate_online_3gpp("artifacts/models/best_pt_matlab.mat", SNRdB=-5:1:30, ...
%       DopplerHz=30, SrsAgeMs=5, TrialsPerPoint=100)

    arguments
        weightsFile (1,1) string = "artifacts/models/best_pt_matlab.mat"
        opts.Profiles (1,:) string = ["EPA","EVA","ETU"]
        opts.SNRdB (1,:) double = -5:5:30
        opts.DopplerHz (1,:) double = [0 30 300]
        opts.SrsAgeMs (1,:) double = [1 5 10]
        opts.TrialsPerPoint (1,1) double {mustBeInteger,mustBePositive} = 3
        opts.Seed (1,1) double {mustBeInteger,mustBeNonnegative} = 10000
        opts.OutputFile (1,1) string = "artifacts/results/online_3gpp/online_3gpp_results.mat"
        opts.FigurePrefix (1,1) string = "online_3gpp"
        opts.SavePlots (1,1) logical = true
        opts.FigureVisible (1,1) string {mustBeMember(opts.FigureVisible,["on","off"])} = "off"
        opts.ProgressEvery (1,1) double {mustBeInteger,mustBePositive} = 10
        opts.SaveResults (1,1) logical = true
        opts.Plan table = table
    end

    validateOptions(weightsFile,opts);
    assert(exist('lteFadingChannel','file') == 2, ...
        'LTE Toolbox with lteFadingChannel is required.');
    assert(exist('dlnetwork','class') == 8, ...
        'Deep Learning Toolbox with dlnetwork is required.');

    model = normalize_siso_model(load(weightsFile));
    model = prepareDepthwiseNetworks(model);

    cfg = makeConfiguration();
    cfg.srs = selectSrs(cfg.ue,cfg.contract);
    methods = ["Neural best.pt"; "LS linear"; ...
        "MATLAB default"; "MATLAB linear 1x1"];
    numMethods = numel(methods);
    if isempty(opts.Plan)
        [p,s,d,a,t] = ndgrid(1:numel(opts.Profiles),1:numel(opts.SNRdB), ...
            1:numel(opts.DopplerHz),1:numel(opts.SrsAgeMs),1:opts.TrialsPerPoint);
        numSamples = numel(p);
        plan = table(reshape(opts.Profiles(p),[],1), ...
            reshape(opts.SNRdB(s),[],1),reshape(opts.DopplerHz(d),[],1), ...
            reshape(opts.SrsAgeMs(a),[],1),uint32(t(:)), ...
            uint32(opts.Seed+(0:numSamples-1).'), ...
            'VariableNames',{'Profile','SNR_dB','Doppler_Hz', ...
            'SRS_Age_ms','Trial','Seed'});
    else
        plan = opts.Plan;
        numSamples = height(plan);
    end

    profile = strings(numSamples,1);
    snrDb = zeros(numSamples,1);
    dopplerHz = zeros(numSamples,1);
    srsAgeMs = zeros(numSamples,1);
    trial = zeros(numSamples,1,'uint32');
    seed = zeros(numSamples,1,'uint32');
    targetPower = zeros(numSamples,1);
    mse = zeros(numSamples,numMethods);
    nmse = zeros(numSamples,numMethods);
    simulationMs = zeros(numSamples,1);
    neuralMs = zeros(numSamples,1);

    cec = struct('FreqWindow',1,'TimeWindow',1,'InterpType','linear');
    started = tic;
    for out = 1:numSamples
        row = plan(out,:);
        thisSeed = double(row.Seed);
        simStarted = tic;
        sample = simulateOne(cfg,string(row.Profile),double(row.SNR_dB), ...
            double(row.Doppler_Hz),double(row.SRS_Age_ms),thisSeed,out,model);
        simulationMs(out) = toc(simStarted)*1000;

        input = dlarray(sample.input,'SSCB');
        inferStarted = tic;
        neural = predictFullBandBatched(model,input);
        neural = extractdata(neural);
        neural(1); % Materialize an eventual GPU-backed result.
        neuralMs(out) = toc(inferStarted)*1000;

        ls = linearLs(sample.input,model);
        matlabDefault = lteULChannelEstimate( ...
            sample.ue,cfg.pusch,sample.rxGrid);
        matlabDefault = matlabDefault(:,:,1,1)/sample.scale;
        matlabLinear = lteULChannelEstimate( ...
            sample.ue,cfg.pusch,cec,sample.rxGrid);
        matlabLinear = matlabLinear(:,:,1,1)/sample.scale;

        estimates = {toComplex(neural),toComplex(ls), ...
            matlabDefault,matlabLinear};
        truth = toComplex(sample.truth);
        targetPower(out) = mean(abs(truth).^2,'all');
        for m = 1:numMethods
            [mse(out,m),nmse(out,m)] = channelError(estimates{m},truth);
        end

        profile(out) = string(row.Profile);
        snrDb(out) = double(row.SNR_dB);
        dopplerHz(out) = double(row.Doppler_Hz);
        srsAgeMs(out) = double(row.SRS_Age_ms);
        trial(out) = uint32(row.Trial);
        seed(out) = uint32(row.Seed);
        if mod(out,opts.ProgressEvery) == 0 || out == numSamples
            fprintf('%d/%d samples; elapsed %.1f min\n', ...
                out,numSamples,toc(started)/60);
        end
    end

    samples = table(profile,snrDb,dopplerHz,srsAgeMs,trial,seed, ...
        targetPower,simulationMs,neuralMs, ...
        'VariableNames',{'Profile','SNR_dB','Doppler_Hz','SRS_Age_ms', ...
        'Trial','Seed','TargetPower','Simulation_ms','Neural_ms'});
    for m = 1:numMethods
        key = matlab.lang.makeValidName(methods(m));
        samples.(key+"_MSE") = mse(:,m);
        samples.(key+"_NMSE") = nmse(:,m);
    end

    long = makeLongTable(samples,methods,mse,nmse);
    summary = summarizeBySnr(long);
    overall = summarizeOverall(long);

    report = struct;
    report.description = "Fresh online LTE EPA/EVA/ETU Monte Carlo evaluation";
    report.created = datetime('now','TimeZone','local');
    report.matlab_version = version;
    report.weights_file = weightsFile;
    report.checkpoint = string(model.checkpoint);
    report.checkpoint_epoch = double(model.checkpoint_epoch);
    report.chunk_size = double(model.chunk_size);
    report.chunk_overlap = double(model.chunk_overlap);
    report.options = opts;
    report.methods = methods;
    report.samples = samples;
    report.long = long;
    report.summary = summary;
    report.overall = overall;
    report.metric_definition = ...
        "mean(abs(H_hat-H).^2)/max(mean(abs(H).^2),2e-8), averaged per realization";

    ensureParent(opts.OutputFile);
    if opts.SavePlots
        report.figure_files = createPlots(summary,opts.Profiles,methods, ...
            opts.FigurePrefix,opts.FigureVisible);
    else
        report.figure_files = strings(0,1);
    end
    if opts.SaveResults
        save(opts.OutputFile,'report','-v7.3');
        fprintf('Saved online 3GPP evaluation: %s\n',opts.OutputFile);
    end
    disp(overall);
end

function validateOptions(weightsFile,opts)
    contract = lte_siso_contract();
    assert(isfile(weightsFile),'MATLAB weight file does not exist: %s',weightsFile);
    allowedProfiles = ["AWGN","EPA","EVA","ETU"];
    if ~isempty(opts.Plan)
        required = {'Profile','SNR_dB','Doppler_Hz','SRS_Age_ms','Trial','Seed'};
        assert(all(ismember(required,opts.Plan.Properties.VariableNames)), ...
            'Plan is missing one or more required columns.');
        assert(height(opts.Plan) > 0,'Plan must contain at least one row.');
        profiles = string(opts.Plan.Profile);
        snrValues = double(opts.Plan.SNR_dB);
        dopplerValues = double(opts.Plan.Doppler_Hz);
        ageValues = double(opts.Plan.SRS_Age_ms);
        seeds = double(opts.Plan.Seed);
        assert(numel(unique(seeds)) == numel(seeds) && all(seeds >= 0) && ...
            all(seeds < 2^31-1) && all(seeds == round(seeds)), ...
            'Plan seeds must be unique nonnegative integers below 2^31-1.');
    else
        profiles = opts.Profiles;
        snrValues = opts.SNRdB;
        dopplerValues = opts.DopplerHz;
        ageValues = opts.SrsAgeMs;
    end
    assert(all(ismember(profiles,allowedProfiles)), ...
        'Profiles must contain only AWGN, EPA, EVA, or ETU.');
    assert(all(isfinite(snrValues)) && all(snrValues >= -30 & snrValues <= 80), ...
        'SNRdB must be in the numerically supported range [-30,80] dB.');
    assert(all(isfinite(dopplerValues)) && ...
        all(dopplerValues >= 0 & dopplerValues <= 2000), ...
        'DopplerHz must be in the supported stress-test range [0,2000] Hz.');
    assert(all(ageValues == round(ageValues)) && all(ageValues >= 1) && ...
        all(ageValues <= 100) && ...
        all(ismember(mod(ageValues,10), ...
        mod(contract.UplinkSubframes-2,10))), ...
        ['SrsAgeMs must be an integer in [1,100] for which subframe 2+age ' ...
         'is an uplink subframe in TDD configuration 0.']);
    if isempty(opts.Plan)
        assert(~any(profiles == "AWGN") || all(dopplerValues == 0), ...
            'AWGN uses DelayProfile=Off and therefore requires DopplerHz=0.');
    else
        assert(~any(profiles == "AWGN" & dopplerValues ~= 0), ...
            'AWGN uses DelayProfile=Off and therefore requires DopplerHz=0.');
    end
    if isempty(opts.Plan)
        assert(opts.Seed+numel(opts.Profiles)*numel(opts.SNRdB)* ...
            numel(opts.DopplerHz)*numel(opts.SrsAgeMs)*opts.TrialsPerPoint < 2^31-1, ...
            'Seed range exceeds supported fading-channel seed range.');
    end
end

function cfg = makeConfiguration()
    cfg.contract = lte_siso_contract();
    cfg.ue = struct('NULRB',100,'NCellID',0,'NTxAnts',1, ...
        'CyclicPrefixUL','Normal','CyclicPrefix','Normal', ...
        'DuplexMode','TDD','TDDConfig',0,'SSC',0,'TotSubframes',1, ...
        'NFrame',1,'NSubframe',2,'Windowing',0);
    cfg.pusch = struct('PRBSet',(0:99).','NLayers',1);
    cfg.ofdm = lteSCFDMAInfo(cfg.ue);
end

function srs = selectSrs(ue,contract)
    srs = struct('BWConfig',0,'BW',0,'HoppingBW',0,'FreqPosition',0, ...
        'TxComb',0,'CyclicShift',0,'SeqGroup',0,'SeqIdx',0, ...
        'NTxAnts',1,'OffsetIdx',0);
    for c = 0:13
        srs.SubframeConfig = c;
        info = lteSRSInfo(ue,srs);
        if info.IsSRSSubframe, break; end
    end
    assert(info.IsSRSSubframe,'No cell SRS occasion found.');
    for c = 10:24
        srs.ConfigIdx = c;
        indices = lteSRSIndices(ue,srs);
        if ~isempty(indices)
            [~,symbols] = ind2sub( ...
                [contract.NumSubcarriers contract.NumSymbols],double(indices));
            if all(symbols == contract.NumSymbols), return; end
        end
    end
    error('No full-UL SRS occasion found.');
end

function sample = simulateOne(cfg,profile,snrDb,dopplerHz,ageMs,seed,index,model)
    contract = cfg.contract;
    pastSubframe = 12+20*(index-1);
    currentSubframe = pastSubframe+ageMs;
    ue = atSubframe(cfg.ue,currentSubframe);
    uePast = atSubframe(cfg.ue,pastSubframe);
    assert(ismember(ue.NSubframe,contract.UplinkSubframes), ...
        'Current subframe is not uplink.');

    if profile == "AWGN"
        channel = struct('DelayProfile','Off','NRxAnts',1, ...
            'MIMOCorrelation','Low','NormalizeTxAnts','On', ...
            'SamplingRate',cfg.ofdm.SamplingRate);
    else
        channel = struct('Seed',double(seed),'DelayProfile',char(profile), ...
            'DopplerFreq',double(dopplerHz),'NRxAnts',1, ...
            'MIMOCorrelation','Low','NormalizeTxAnts','On', ...
            'NormalizePathGains','On','InitPhase','Random','ModelType','GMEDS', ...
            'NTerms',32,'SamplingRate',cfg.ofdm.SamplingRate);
    end
    stream = RandStream('mrg32k3a','Seed',1000000+double(seed));
    noiseVar = 10^(-double(snrDb)/10);

    indices = ltePUSCHDRSIndices(ue,cfg.pusch);
    sequence = ltePUSCHDRS(ue,cfg.pusch);
    gridSize = [contract.NumSubcarriers contract.NumSymbols];
    grid = complex(zeros(gridSize));
    grid(indices) = sequence;
    if profile ~= "AWGN", channel.InitTime = double(currentSubframe)*1e-3; end
    [rxGrid,offset] = transmit(ue,grid,channel,noiseVar,stream,cfg.ofdm);
    hLs = reshape(rxGrid(indices)./sequence, ...
        contract.NumSubcarriers,contract.NumPilots);
    if profile == "AWGN"
        % DelayProfile='Off' is a deterministic unit-gain channel. Avoid
        % calling lteULPerfectChannelEstimate for this special case because
        % some LTE Toolbox releases do not accept an Off-channel structure.
        hTrue = complex(ones(gridSize));
    else
        hTrue = lteULPerfectChannelEstimate(ue,channel,offset);
        hTrue = reshape(hTrue,gridSize);
    end

    info = lteSRSInfo(uePast,cfg.srs);
    assert(info.IsSRSSubframe && uePast.NSubframe == 2,'Invalid SRS occasion.');
    srsIndices = lteSRSIndices(uePast,cfg.srs);
    srsSequence = lteSRS(uePast,cfg.srs);
    grid(:) = 0;
    grid(srsIndices) = srsSequence;
    if profile ~= "AWGN", channel.InitTime = double(pastSubframe)*1e-3; end
    srsGrid = transmit(uePast,grid,channel,noiseVar,stream,cfg.ofdm);
    [carriers,symbols] = ind2sub(gridSize,double(srsIndices));
    assert(all(symbols == contract.NumSymbols), ...
        'Expected SRS in the final symbol.');
    hComb = srsGrid(srsIndices)./srsSequence;
    query = min(max((1:contract.NumSubcarriers).',min(carriers)),max(carriers));
    hSrs = interp1(double(carriers),hComb,query,'linear');

    scale = max(sqrt(mean(abs(hLs(:)).^2)),1e-8);
    hLs = hLs/scale;
    hSrs = hSrs/scale;
    hTrue = hTrue/scale;
    featureNames = split(string(model.feature_names),",");
    input = zeros(contract.NumSubcarriers,contract.NumPilots, ...
        numel(featureNames),1,'single');
    for featureIndex = 1:numel(featureNames)
        switch featureNames(featureIndex)
            case "h_ls_real"
                input(:,:,featureIndex,1) = single(real(hLs));
            case "h_ls_imag"
                input(:,:,featureIndex,1) = single(imag(hLs));
            case "h_srs_real"
                input(:,:,featureIndex,1) = repmat(single(real(hSrs)),1,2);
            case "h_srs_imag"
                input(:,:,featureIndex,1) = repmat(single(imag(hSrs)),1,2);
            case "snr_norm"
                input(:,:,featureIndex,1) = single( ...
                    (snrDb-contract.SnrBoundsDb(1))/diff(contract.SnrBoundsDb));
            case "doppler_norm"
                input(:,:,featureIndex,1) = single( ...
                    (dopplerHz-contract.DopplerBoundsHz(1))/ ...
                    diff(contract.DopplerBoundsHz));
            case "srs_age_norm"
                input(:,:,featureIndex,1) = single( ...
                    (ageMs-contract.SrsAgeBoundsMs(1))/ ...
                    diff(contract.SrsAgeBoundsMs));
            otherwise
                error("Online simulator cannot produce feature '%s'. "+ ...
                    "Add its physical derivation before using this model.", ...
                    featureNames(featureIndex));
        end
    end
    assert(double(model.num_subcarriers) == contract.NumSubcarriers && ...
        double(model.num_symbols) == contract.NumSymbols, ...
        "This LTE simulator produces only a 1200-by-14 grid.");
    truth = zeros(double(model.num_subcarriers),double(model.num_symbols), ...
        double(model.complex_components),1,'single');
    truth(:,:,1,1) = single(real(hTrue));
    truth(:,:,2,1) = single(imag(hTrue));

    sample = struct('input',input,'truth',truth,'rxGrid',rxGrid, ...
        'scale',scale,'ue',ue);
end

function ue = atSubframe(ue,absolute)
    ue.NFrame = mod(floor(absolute/10),1024);
    ue.NSubframe = mod(absolute,10);
end

function [rxGrid,offset] = transmit(ue,grid,channel,noiseVar,stream,ofdm)
    tx = lteSCFDMAModulate(ue,grid);
    [rx,info] = lteFadingChannel(channel,[tx;zeros(512,1)]);
    offset = info.ChannelFilterDelay;
    rx = rx(offset+1:offset+size(tx,1));
    noiseStd = sqrt(noiseVar/(2*double(ofdm.Nfft)));
    rx = rx+noiseStd*(randn(stream,size(rx))+1i*randn(stream,size(rx)));
    rxGrid = lteSCFDMADemodulate(ue,rx);
end

function estimate = linearLs(input,model)
    numSymbols = double(model.num_symbols);
    pilotSymbols = double(model.pilot_symbol_indices_zero_based(:).');
    alpha = single(min(max(((0:numSymbols-1)-pilotSymbols(1))/ ...
        diff(pilotSymbols),0),1));
    alpha = reshape(alpha,1,numSymbols,1,1);
    pilots = input(:,:,double(model.ls_feature_indices),:);
    estimate = pilots(:,1,:,:).*(1-alpha)+pilots(:,2,:,:).*alpha;
end

function value = toComplex(value)
    value = squeeze(value);
    assert(size(value,3) == 2,'Expected real/imag components in dimension 3.');
    value = complex(double(value(:,:,1)),double(value(:,:,2)));
end

function [mse,nmse] = channelError(estimate,truth)
    mse = mean(abs(double(estimate)-double(truth)).^2,'all');
    power = mean(abs(double(truth)).^2,'all');
    nmse = mse/max(power,2e-8);
end

function long = makeLongTable(samples,methods,mse,nmse)
    n = height(samples);
    count = numel(methods);
    long = table( ...
        repelem(samples.Profile(:),count,1), ...
        repelem(samples.SNR_dB(:),count,1), ...
        repelem(samples.Doppler_Hz(:),count,1), ...
        repelem(samples.SRS_Age_ms(:),count,1), ...
        repelem(samples.Trial(:),count,1), ...
        repelem(samples.Seed(:),count,1), ...
        repmat(methods,n,1), ...
        reshape(mse.',[],1), ...
        reshape(nmse.',[],1), ...
        'VariableNames',{'Profile','SNR_dB','Doppler_Hz','SRS_Age_ms', ...
        'Trial','Seed','Method','MSE','NMSE'});
end

function summary = summarizeBySnr(long)
    [group,profile,snrDb,method] = findgroups( ...
        long.Profile,long.SNR_dB,long.Method);
    count = splitapply(@numel,long.NMSE,group);
    meanMse = splitapply(@mean,long.MSE,group);
    meanNmse = splitapply(@mean,long.NMSE,group);
    medianNmse = splitapply(@median,long.NMSE,group);
    p95Nmse = splitapply(@p95,long.NMSE,group);
    summary = table(profile,snrDb,method,count,meanMse,meanNmse, ...
        10*log10(max(meanNmse,1e-12)),medianNmse,p95Nmse, ...
        'VariableNames',{'Profile','SNR_dB','Method','Count','Mean_MSE', ...
        'Mean_NMSE','Mean_NMSE_dB','Median_NMSE','P95_NMSE'});
    summary = sortrows(summary,{'Profile','SNR_dB','Method'});
end

function overall = summarizeOverall(long)
    [group,profile,method] = findgroups(long.Profile,long.Method);
    count = splitapply(@numel,long.NMSE,group);
    meanNmse = splitapply(@mean,long.NMSE,group);
    overall = table(profile,method,count,meanNmse, ...
        10*log10(max(meanNmse,1e-12)), ...
        'VariableNames',{'Profile','Method','Count','Mean_NMSE','Mean_NMSE_dB'});
    overall = sortrows(overall,{'Profile','Method'});
end

function value = p95(values)
    values = sort(values(:));
    position = 1+0.95*(numel(values)-1);
    lower = floor(position);
    upper = ceil(position);
    if lower == upper
        value = values(lower);
    else
        value = values(lower)+(position-lower)*(values(upper)-values(lower));
    end
end

function files = createPlots(summary,profiles,methods,prefix,visible)
    ensureParent(prefix+"_placeholder");
    files = [prefix+"_nmse_db.png"; prefix+"_nmse_db.fig"; ...
        prefix+"_nmse_log.png"; prefix+"_nmse_log.fig"];
    colors = lines(numel(methods));
    markers = {'o','s','^','d'};

    dbFigure = figure('Visible',char(visible),'Color','w', ...
        'Name','Online 3GPP NMSE (dB)');
    layout = tiledlayout(dbFigure,'flow','TileSpacing','compact', ...
        'Padding','compact');
    for p = 1:numel(profiles)
        axis = nexttile(layout);
        hold(axis,'on'); grid(axis,'on');
        for m = 1:numel(methods)
            rows = summary.Profile == profiles(p) & summary.Method == methods(m);
            values = sortrows(summary(rows,:),"SNR_dB");
            plot(axis,values.SNR_dB,values.Mean_NMSE_dB, ...
                'LineWidth',1.6,'Color',colors(m,:), ...
                'Marker',markers{mod(m-1,numel(markers))+1}, ...
                'DisplayName',methods(m));
        end
        title(axis,profiles(p)); xlabel(axis,'SNR (dB)');
        ylabel(axis,'Mean NMSE (dB)');
        legend(axis,'Location','best');
    end
    title(layout,'Online LTE channel estimation: best.pt vs LS/MathWorks');
    exportgraphics(dbFigure,files(1),'Resolution',200);
    savefig(dbFigure,files(2));
    close(dbFigure);

    logFigure = figure('Visible',char(visible),'Color','w', ...
        'Name','Online 3GPP NMSE (log scale)');
    layout = tiledlayout(logFigure,'flow','TileSpacing','compact', ...
        'Padding','compact');
    for p = 1:numel(profiles)
        axis = nexttile(layout);
        hold(axis,'on'); grid(axis,'on');
        for m = 1:numel(methods)
            rows = summary.Profile == profiles(p) & summary.Method == methods(m);
            values = sortrows(summary(rows,:),"SNR_dB");
            semilogy(axis,values.SNR_dB,values.Mean_NMSE, ...
                'LineWidth',1.6,'Color',colors(m,:), ...
                'Marker',markers{mod(m-1,numel(markers))+1}, ...
                'DisplayName',methods(m));
        end
        title(axis,profiles(p)); xlabel(axis,'SNR (dB)');
        ylabel(axis,'Mean NMSE');
        legend(axis,'Location','best');
    end
    title(layout,'Online LTE channel estimation: logarithmic NMSE');
    exportgraphics(logFigure,files(3),'Resolution',200);
    savefig(logFigure,files(4));
    close(logFigure);
end

function ensureParent(file)
    parent = fileparts(file);
    if strlength(parent) > 0 && ~isfolder(parent)
        mkdir(parent);
    end
end

function output = predictFullBandBatched(model,input)
    assert(size(input,4) == 1,'Online inference expects batch size 1.');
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

function output = predictPatch(model,input)
    hidden = dlconv(input,model.stem_weight,model.stem_bias);
    contextIndices = double(model.context_feature_indices(:).');
    context = mean(input(:,:,contextIndices,:),[1 2]);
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
    end

    hidden = cat(3,hidden(:,1,:,:),hidden(:,2,:,:));
    correction = dlconv(hidden,model.head_weight,model.head_bias);
    numSymbols = double(model.num_symbols);
    correction = dlarray(reshape(stripdims(correction), ...
        size(input,1),numSymbols,double(model.complex_components), ...
        size(input,4)),'SSCB');
    pilotSymbols = double(model.pilot_symbol_indices_zero_based(:).');
    alpha = single(min(max(((0:numSymbols-1)-pilotSymbols(1))/ ...
        diff(pilotSymbols),0),1));
    alpha = reshape(alpha,1,numSymbols,1,1);
    pilots = input(:,:,double(model.ls_feature_indices),:);
    baseline = pilots(:,1,:,:).*(1-alpha)+pilots(:,2,:,:).*alpha;
    output = baseline+correction;
end

function model = prepareDepthwiseNetworks(model)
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
