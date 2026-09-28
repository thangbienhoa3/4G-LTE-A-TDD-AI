function generate_siso_channel_data(outputDir, opts)
%GENERATE_SISO_CHANNEL_DATA LTE Toolbox -> leakage-safe, shuffled HDF5.
% Run: generate_siso_channel_data
%      generate_siso_channel_data('D:\data\lte')
% Quick verification: generate_siso_channel_data('lte_smoke', SmokeTest=true)
% Larger run: generate_siso_channel_data('lte_full', SamplesPerSeed=100)
%
% h5py sees X_input [N,7,1200,2], Y_target [N,2,1200,14], float32.
% X: Re/Im(LS), Re/Im(SRS), SNR_norm, Doppler_norm, SRS_age_norm.
% This v2 contract differs from the old Python trainer's physical metadata.
% Default: 7000/1500/1500 samples; shards contain at most 10000 samples.
% A 10000-sample buffer needs ~2.02 GB plus simulation/compression overhead.
% Reduce SamplesPerFile on low-memory machines. Existing files are preserved.
%
% SNR is per occupied reference RE, referenced to unit mean channel power,
% not a measured instantaneous post-fading SNR. SRS also contains AWGN.
% All channel tensors share an input-only RMS scale (no target leakage).
% SRS age means separation of subframe starts, not exact symbol separation.
% The simulator uses pilot-only waveforms: data-induced ICI is not modeled.
% SRS comb interpolation + nearest edge extension covers all 1200 carriers;
% this is an estimate, not perfect full-band SRS ground truth.
    arguments
        outputDir (1,1) string = fullfile(pwd, 'data', 'siso_h5')
        opts.SamplesPerSeed (1,1) double {mustBeInteger,mustBePositive} = 10
        opts.SamplesPerFile (1,1) double {mustBeInteger,mustBePositive} = 10000
        opts.BatchSize (1,1) double {mustBeInteger,mustBePositive} = 64
        opts.SmokeTest (1,1) logical = false
    end
    assert(exist('lteFadingChannel','file') == 2, 'LTE Toolbox is required.');
    if ~isfolder(outputDir), mkdir(outputDir); end

    %% 1. Scenario space and trajectory-level seed split
    cfg.contract = lte_siso_contract();
    cfg.generatorGitCommit = generatorGitCommit();
    cfg.snrDb = cfg.contract.SnrBoundsDb(1):cfg.contract.SnrBoundsDb(2);
    cfg.dopplerHz = cfg.contract.DopplerValuesHz;
    cfg.ageMs = cfg.contract.SrsAgeValuesMs;
    cfg.profiles = cellstr(cfg.contract.ProfileNames);
    cfg.ue = struct('NULRB',100,'NCellID',0,'NTxAnts',1, ...
        'CyclicPrefixUL','Normal','CyclicPrefix','Normal', ...
        'DuplexMode','TDD','TDDConfig',0,'SSC',0,'TotSubframes',1, ...
        'NFrame',1,'NSubframe',2,'Windowing',0);
    cfg.pusch = struct('PRBSet',(0:99).','NLayers',1);
    cfg.ofdm = lteSCFDMAInfo(cfg.ue);
    cfg.srs = selectSrs(cfg.ue,cfg.contract);
    if opts.SmokeTest, checkPhysics(cfg); end
    splitNames = {'train','val','test'};
    splitSeeds = {1:700,701:850,851:1000};
    if opts.SmokeTest
        splitSeeds = {1:5,701:705,851:855};
        opts.SamplesPerSeed = 4;
        opts.SamplesPerFile = min(opts.SamplesPerFile,13); % partial shard/chunk
        opts.BatchSize = min(opts.BatchSize,4);
    end
    % Fail before doing expensive work if any destination already exists.
    for s = 1:3
        parts = ceil(numel(splitSeeds{s})*opts.SamplesPerSeed/opts.SamplesPerFile);
        for p = 1:parts
            file = fullfile(outputDir,sprintf('%s_part%04d.h5',splitNames{s},p));
            assert(~isfile(file) && ~isfile(file+'.partial'), ...
                'Output already exists: %s',file);
        end
    end
    for s = 1:3
        plan = makePlan(splitSeeds{s},opts.SamplesPerSeed,cfg);
        for first = 1:opts.SamplesPerFile:height(plan)
            last = min(first+opts.SamplesPerFile-1,height(plan));
            part = floor((first-1)/opts.SamplesPerFile)+1;
            file = fullfile(outputDir,sprintf('%s_part%04d.h5',splitNames{s},part));
            writePart(file,plan(first:last,:),cfg,opts,splitNames{s},part);
        end
    end
    fprintf('Finished. Run: python src/sanity_check_siso_h5.py "%s"\n',outputDir);
end

function plan = makePlan(seeds,n,cfg)
    seed_id = repelem(uint32(seeds(:)),n);
    sample_in_seed = repmat(uint32((0:n-1).'),numel(seeds),1);
    k = double(seed_id)-1;
    j = double(sample_in_seed);
    % Profile and Doppler are fixed throughout each seed's trajectory.
    % Use stride 1, not 5 modulo 5 (which would silently select only 0 Hz).
    profile_id = uint8(mod(k,3)+1);
    doppler_hz = reshape(single(cfg.dopplerHz(mod(k,5)+1)),[],1);
    snr_db = reshape(single(cfg.snrDb(mod(7*k+j,numel(cfg.snrDb))+1)),[],1);
    srs_age_ms = reshape(single(cfg.ageMs(mod(k+j,4)+1)),[],1);
    % TDD config 0: UL subframes 2,3,4,7,8,9. For every requested age,
    % past subframe 2 and current subframe 2+age (mod 10) are both UL.
    % 20-ms spacing avoids reusing an observation for different examples.
    srs_subframe = uint32(12+20*j);
    current_subframe = srs_subframe+uint32(srs_age_ms);
    plan = table(seed_id,sample_in_seed,profile_id,snr_db,doppler_hz, ...
        srs_age_ms,srs_subframe,current_subframe);
end

function srs = selectSrs(ue,contract)
    srs = struct('BWConfig',0,'BW',0,'HoppingBW',0,'FreqPosition',0, ...
        'TxComb',0,'CyclicShift',0,'SeqGroup',0,'SeqIdx',0, ...
        'NTxAnts',1,'OffsetIdx',0);
    % Resolve a valid cell/UE SRS schedule at subframe 2, repeated every
    % 20 ms. Never force SRS into a downlink/special subframe.
    for c = 0:13
        srs.SubframeConfig = c;
        info = lteSRSInfo(ue,srs);
        if info.IsSRSSubframe, break; end
    end
    assert(info.IsSRSSubframe,'No cell SRS occasion found.');
    for c = 10:24 % TDD type-0 5/10-ms periodicities
        srs.ConfigIdx = c;
        ind = lteSRSIndices(ue,srs);
        if ~isempty(ind)
            [~,l] = ind2sub( ...
                [contract.NumSubcarriers contract.NumSymbols],double(ind));
            if all(l == contract.NumSymbols), return; end
        end
    end
    error('No full-UL SRS occasion found.');
end

function writePart(file,plan,cfg,opts,split,part)
    n = height(plan);
    chunk = min(opts.BatchSize,n);
    temp = file+'.partial';
    contract = cfg.contract;
    featureCount = numel(contract.FeatureNames);
    %% 2. HDF5 dimensions are reversed by MATLAB relative to h5py.
    inputSize = [contract.NumPilots contract.NumSubcarriers featureCount n];
    targetSize = [contract.NumSymbols contract.NumSubcarriers ...
        contract.ComplexComponents n];
    h5create(temp,'/X_input',inputSize,'Datatype','single', ...
        'ChunkSize',[inputSize(1:3) chunk],'Deflate',5);
    h5create(temp,'/Y_target',targetSize,'Datatype','single', ...
        'ChunkSize',[targetSize(1:3) chunk],'Deflate',5);
    h5writeatt(temp,'/','schema_version',contract.SchemaVersion);
    h5writeatt(temp,'/','split',split);
    h5writeatt(temp,'/','complete',uint8(0));
    h5writeatt(temp,'/','feature_names',strjoin(contract.FeatureNames,','));
    h5writeatt(temp,'/','profile_names',strjoin(contract.ProfileNames,','));
    h5writeatt(temp,'/','snr_bounds_db',contract.SnrBoundsDb);
    h5writeatt(temp,'/','doppler_bounds_hz',contract.DopplerBoundsHz);
    h5writeatt(temp,'/','srs_age_bounds_ms',contract.SrsAgeBoundsMs);
    h5writeatt(temp,'/','dmrs_symbols_zero_based', ...
        contract.PilotSymbolsZeroBased);
    h5writeatt(temp,'/','scaling','shared RMS of noisy current LS; target never used');
    h5writeatt(temp,'/','snr_reference','unit expected channel power per pilot RE');
    h5writeatt(temp,'/','srs_age_definition','subframe-start separation in ms');
    h5writeatt(temp,'/','srs_interpolation','linear inside comb; nearest at band edges');
    h5writeatt(temp,'/','ue_config',jsonencode(cfg.ue));
    h5writeatt(temp,'/','srs_config',jsonencode(cfg.srs));
    h5writeatt(temp,'/','matlab_version',version);
    h5writeatt(temp,'/','generator_git_commit',cfg.generatorGitCommit);
    X = zeros(inputSize,'single');
    Y = zeros(targetSize,'single');
    plan.rms_scale = zeros(n,1,'single');
    plan.noise_variance_scaled = zeros(n,1,'single');
    bytesPerSample = 4*(prod(inputSize(1:3))+prod(targetSize(1:3)));
    fprintf('Generating %s: %d samples (buffer %.2f GB)\n', ...
        file,n,n*bytesPerSample/1e9);
    %% 3-4. Simulate actual reference signals and apply common scaling.
    for i = 1:n
        [X(:,:,:,i),Y(:,:,:,i),plan.rms_scale(i), ...
            plan.noise_variance_scaled(i)] = simulate(plan(i,:),cfg);
        if mod(i,100)==0 || i==n, fprintf('  %d/%d\n',i,n); end
    end
    %% 5. Shuffle within this shard, identically for inputs/labels/metadata.
    stream = RandStream('mt19937ar','Seed',2000000+double(plan.seed_id(1))+part);
    order = randperm(stream,n);
    % Apply the in-memory permutation in write batches, avoiding a second
    % full-size allocation of the ~2-GB shard.
    for first = 1:chunk:n
        count = min(chunk,n-first+1);
        idx = order(first:first+count-1);
        h5write(temp,'/X_input',X(:,:,:,idx),[1 1 1 first], ...
            [inputSize(1:3) count]);
        h5write(temp,'/Y_target',Y(:,:,:,idx),[1 1 1 first], ...
            [targetSize(1:3) count]);
    end
    clear X Y
    for name = plan.Properties.VariableNames
        values = plan.(name{1})(order);
        path = ['/metadata/' name{1}];
        h5create(temp,path,[1 n],'Datatype',class(values), ...
            'ChunkSize',[1 chunk],'Deflate',5);
        h5write(temp,path,reshape(values,1,[]));
    end
    %% 6. Read back every sample, check shape/finiteness/scaling and histogram.
    checkPart(temp,n,chunk,contract);
    h5writeatt(temp,'/','complete',uint8(1));
    movefile(temp,file);
end

function [x,y,scale,noiseScaled] = simulate(row,cfg)
    contract = cfg.contract;
    channel = struct('Seed',double(row.seed_id),'DelayProfile', ...
        cfg.profiles{double(row.profile_id)},'DopplerFreq',double(row.doppler_hz), ...
        'NRxAnts',1,'MIMOCorrelation','Low','NormalizeTxAnts','On', ...
        'NormalizePathGains','On','InitPhase','Random','ModelType','GMEDS', ...
        'NTerms',16,'SamplingRate',cfg.ofdm.SamplingRate);
    % One private stream per sample, with disjoint IDs for all trajectories.
    % Substreams retain independent AWGN without the global RNG or
    % colliding offsets between adjacent seeds.
    stream = RandStream('mrg32k3a','Seed',1000000+double(row.seed_id));
    stream.Substream = double(row.sample_in_seed)+1;
    noiseVar = 10^(-double(row.snr_db)/10);
    ue = atSubframe(cfg.ue,double(row.current_subframe));
    assert(ismember(ue.NSubframe,contract.UplinkSubframes), ...
        'PUSCH must be uplink.');
    ind = ltePUSCHDRSIndices(ue,cfg.pusch);
    seq = ltePUSCHDRS(ue,cfg.pusch);
    gridSize = [contract.NumSubcarriers contract.NumSymbols];
    [~,symbols] = ind2sub(gridSize,double(ind));
    expectedPilots = contract.PilotSymbolsZeroBased+1;
    assert(isequal(unique(symbols).',expectedPilots), ...
        'Unexpected DM-RS symbols.');
    grid = complex(zeros(gridSize));
    grid(ind) = seq;
    channel.InitTime = double(row.current_subframe)*1e-3;
    [rx,offset] = transmit( ...
        ue,grid,channel,noiseVar,stream,cfg.ofdm,contract);
    hLs = reshape(rx(ind)./seq,contract.NumSubcarriers,contract.NumPilots);
    hTrue = lteULPerfectChannelEstimate(ue,channel,offset);
    hTrue = reshape(hTrue,gridSize);

    uePast = atSubframe(cfg.ue,double(row.srs_subframe));
    info = lteSRSInfo(uePast,cfg.srs);
    assert(info.IsSRSSubframe && uePast.NSubframe==2,'Invalid SRS occasion.');
    ind = lteSRSIndices(uePast,cfg.srs);
    seq = lteSRS(uePast,cfg.srs);
    assert(~isempty(ind),'SRS is not scheduled.');
    grid(:) = 0;
    grid(ind) = seq;
    channel.InitTime = double(row.srs_subframe)*1e-3;
    rx = transmit(uePast,grid,channel,noiseVar,stream,cfg.ofdm,contract);
    [k,l] = ind2sub(gridSize,double(ind));
    assert(all(l==contract.NumSymbols), ...
        'Expected SRS in final symbol of a full UL subframe.');
    hComb = rx(ind)./seq;
    query = min(max((1:contract.NumSubcarriers).',min(k)),max(k));
    hSrs = interp1(double(k),hComb,query,'linear');

    scale = single(max(sqrt(mean(abs(hLs(:)).^2)),1e-8));
    hLs = hLs/double(scale);
    hSrs = hSrs/double(scale);
    hTrue = hTrue/double(scale);
    noiseScaled = single(noiseVar/double(scale)^2);
    x = zeros(contract.NumPilots,contract.NumSubcarriers, ...
        numel(contract.FeatureNames),'single');
    x(:,:,1) = real(hLs).'; x(:,:,2) = imag(hLs).';
    x(:,:,3) = repmat(real(hSrs).',2,1);
    x(:,:,4) = repmat(imag(hSrs).',2,1);
    x(:,:,5) = (double(row.snr_db)-contract.SnrBoundsDb(1))/ ...
        diff(contract.SnrBoundsDb);
    x(:,:,6) = (double(row.doppler_hz)-contract.DopplerBoundsHz(1))/ ...
        diff(contract.DopplerBoundsHz);
    x(:,:,7) = (double(row.srs_age_ms)-contract.SrsAgeBoundsMs(1))/ ...
        diff(contract.SrsAgeBoundsMs);
    y = zeros(contract.NumSymbols,contract.NumSubcarriers, ...
        contract.ComplexComponents,'single');
    y(:,:,1) = real(hTrue).'; y(:,:,2) = imag(hTrue).';
end

function ue = atSubframe(ue,absolute)
    ue.NFrame = mod(floor(absolute/10),1024);
    ue.NSubframe = mod(absolute,10);
end

function [rxGrid,offset] = transmit( ...
        ue,grid,channel,noiseVar,stream,ofdm,contract)
    tx = lteSCFDMAModulate(ue,grid);
    % Padding covers 5-us ETU plus fractional-delay filter and FFT extraction.
    [rx,info] = lteFadingChannel(channel,[tx;zeros(512,1)]);
    offset = info.ChannelFilterDelay;
    rx = rx(offset+1:offset+size(tx,1));
    % LTE SC-FDMA FFT convention: variance per RE = Nfft * time variance.
    noiseStd = sqrt(noiseVar/(2*double(ofdm.Nfft)));
    rx = rx+noiseStd*(randn(stream,size(rx))+1i*randn(stream,size(rx)));
    rxGrid = lteSCFDMADemodulate(ue,rx);
    assert(isequal(size(rxGrid), ...
        [contract.NumSubcarriers contract.NumSymbols]), ...
        'Unexpected received grid.');
end

function checkPart(file,n,batch,contract)
    a = h5info(file,'/X_input'); b = h5info(file,'/Y_target');
    inputSize = [contract.NumPilots contract.NumSubcarriers ...
        numel(contract.FeatureNames) n];
    targetSize = [contract.NumSymbols contract.NumSubcarriers ...
        contract.ComplexComponents n];
    assert(isequal(a.Dataspace.Size,inputSize));
    assert(isequal(b.Dataspace.Size,targetSize));
    edges = [-inf linspace(-4,4,161) inf];
    counts = zeros(1,numel(edges)-1);
    for first = 1:batch:n
        m = min(batch,n-first+1);
        x = h5read(file,'/X_input',[1 1 1 first],[inputSize(1:3) m]);
        y = h5read(file,'/Y_target',[1 1 1 first],[targetSize(1:3) m]);
        assert(all(isfinite(x),'all') && all(isfinite(y),'all'),'NaN/Inf found.');
        context = x(:,:,contract.ContextFeatureIndices,:);
        assert(all(context>=0 & context<=1,'all'),'Invalid min-max scaling.');
        power = mean(x(:,:,1,:).^2+x(:,:,2,:).^2,[1 2]);
        assert(all(abs(power-1)<1e-4,'all'),'LS RMS is not one.');
        ls = x(:,:,contract.LsFeatureIndices,:);
        counts = counts+histcounts(ls(:),edges);
    end
    h5create(file,'/sanity/ls_histogram_counts',size(counts),'Datatype','double');
    h5write(file,'/sanity/ls_histogram_counts',counts);
    h5create(file,'/sanity/ls_histogram_edges',size(edges),'Datatype','double');
    h5write(file,'/sanity/ls_histogram_edges',edges);
    fprintf('  Read-back checks passed; LS tails outside [-2,2] are not clipped.\n');
end

function checkPhysics(cfg)
    % Check the two physical conventions most likely to silently corrupt
    % labels: FFT noise scaling and the target's time/phase reference.
    stream = RandStream('mt19937ar','Seed',900001);
    count = round(cfg.ofdm.SamplingRate*1e-3);
    noise = (randn(stream,count,1)+1i*randn(stream,count,1)) ...
        /sqrt(2*double(cfg.ofdm.Nfft));
    grid = lteSCFDMADemodulate(cfg.ue,noise);
    measured = mean(abs(grid(:)).^2);
    assert(abs(measured-1)<0.05,'FFT noise normalization is incorrect.');
    channel = struct('Seed',37,'DelayProfile','EPA','DopplerFreq',0, ...
        'NRxAnts',1,'MIMOCorrelation','Low','NormalizeTxAnts','On', ...
        'NormalizePathGains','On','InitPhase','Random','ModelType','GMEDS', ...
        'NTerms',16,'SamplingRate',cfg.ofdm.SamplingRate,'InitTime',0.012);
    indices = ltePUSCHDRSIndices(cfg.ue,cfg.pusch);
    sequence = ltePUSCHDRS(cfg.ue,cfg.pusch);
    grid = complex(zeros(cfg.contract.NumSubcarriers, ...
        cfg.contract.NumSymbols));
    grid(indices) = sequence;
    [rx,offset] = transmit( ...
        cfg.ue,grid,channel,0,stream,cfg.ofdm,cfg.contract);
    truth = lteULPerfectChannelEstimate(cfg.ue,channel,offset);
    ls = rx(indices)./sequence;
    errorPower = mean(abs(ls-truth(indices)).^2)/mean(abs(truth(indices)).^2);
    assert(errorPower<1e-8,'Noiseless static EPA LS and target are misaligned.');
    channel.InitTime = 0.002;
    past = transmit(cfg.ue,grid,channel,0,stream,cfg.ofdm,cfg.contract);
    assert(max(abs(past(:)-rx(:)))<1e-8,'Zero-Doppler trajectory changed with time.');
    fprintf('Physics checks passed: noise RE power %.4f; static LS NMSE %.3g.\n', ...
        measured,errorPower);
end

function commit = generatorGitCommit()
    % Record source lineage at generation time; a manifest created later cannot
    % infer which revision originally produced existing data.
    projectDir = fileparts(fileparts(mfilename('fullpath')));
    command = sprintf('git -C "%s" rev-parse HEAD',projectDir);
    [status,output] = system(command);
    if status == 0
        commit = string(strtrim(output));
    else
        commit = "unknown";
    end
end
