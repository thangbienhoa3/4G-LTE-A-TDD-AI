function generate_siso_channel_data(outputDir, opts)
%GENERATE_SISO_CHANNEL_DATA LTE Toolbox -> leakage-safe, shuffled HDF5.
% Run: generate_siso_channel_data
%      generate_siso_channel_data('D:\data\lte')
% Larger run: generate_siso_channel_data('lte_full', SamplesPerSeed=100)
% Fixed channel-space parameters (SNR values, delay profiles, Doppler values,
% and SRS ages) are defined by lte_siso_contract.m so generation, validation,
% and model training cannot silently drift. Runtime and storage parameters are
% exposed below as name-value arguments.
%
% h5py sees X_input [N,7,K,2], Y_target [N,2,K,14], float32.
% Default BandwidthMHz=[5 10] produces K=300/600 from native waveforms.
% X: Re/Im(LS), Re/Im(SRS), SNR_norm, Doppler_norm, SRS_age_norm.
% This v2 contract differs from the old Python trainer's physical metadata.
% Default: 7000/1500/1500 samples PER bandwidth; shard buffers <=128 MiB.
% SamplesPerFile is an upper bound, also capped by MaxShardMiB.
% Existing files are preserved. Seed namespaces are disjoint by bandwidth.
% Resume=true validates completed shards and regenerates interrupted .partial
% shards. Never run two generators against the same output directory.
%
% SNR is per occupied reference RE, referenced to unit mean channel power,
% not a measured instantaneous post-fading SNR. SRS also contains AWGN.
% All channel tensors share an input-only RMS scale (no target leakage).
% SRS age means separation of subframe starts, not exact symbol separation.
% PuschPayload=true uses coded UL-SCH/QPSK, allocated RBs in a 100-RB cell.
% Default pilot-only mode is preserved for historical datasets.
% SRS comb interpolation + nearest edge extension covers the native band;
% this is an estimate, not perfect full-band SRS ground truth.
% BenchmarkScenario is an optional fixed test-only scenario used by
% generate_lte_benchmark_data; ordinary training generation is unchanged.
    arguments
        outputDir (1,1) string = fullfile(pwd, 'data', 'siso_h5')
        opts.SamplesPerSeed (1,1) double {mustBeInteger,mustBePositive} = 10
        opts.SeedOffset (1,1) double {mustBeInteger,mustBeNonnegative} = 0
        opts.BandwidthMHz (1,:) double = [5 10]
        opts.SamplesPerFile (1,1) double {mustBeInteger,mustBePositive} = 10000
        opts.MaxShardMiB (1,1) double {mustBePositive,mustBeFinite} = 128
        opts.BatchSize (1,1) double {mustBeInteger,mustBePositive} = 64
        opts.UseParallel (1,1) logical = true
        opts.NumWorkers (1,1) double {mustBeInteger,mustBeNonnegative} = 0
        opts.AllowSerialFallback (1,1) logical = true
        opts.ProgressInterval (1,1) double {mustBeInteger,mustBePositive} = 25
        opts.PuschPayload (1,1) logical = false
        opts.AllocationRB (1,:) double {mustBeInteger,mustBePositive} = [6 15 25 50 75 100]
        opts.LowSNRFraction (1,1) double {mustBeNonnegative,mustBeFinite} = 0.7
        opts.Resume (1,1) logical = false
        opts.BenchmarkScenario (1,1) struct = struct
    end
    assert(exist('lteFadingChannel','file') == 2, 'LTE Toolbox is required.');
    assert(~isempty(opts.BandwidthMHz) && ...
        all(ismember(opts.BandwidthMHz,[5 10 20])) && ...
        numel(unique(opts.BandwidthMHz)) == numel(opts.BandwidthMHz), ...
        'BandwidthMHz must contain unique values from [5 10 20].');
    assert(opts.SeedOffset <= 2^31-1-4006000, ...
        'SeedOffset is too large for the generator RNG seeds.');
    assert(opts.LowSNRFraction<=1);
    assert(~isempty(opts.AllocationRB) && all(opts.AllocationRB<=100) && ...
        numel(unique(opts.AllocationRB))==numel(opts.AllocationRB));
    for allocation=opts.AllocationRB
        remainder=allocation;
        for prime=[2 3 5]
            while mod(remainder,prime)==0, remainder=remainder/prime; end
        end
        assert(remainder==1,'LTE PUSCH RB allocation must have only 2/3/5 prime factors.');
    end
    benchmarkMode = ~isempty(fieldnames(opts.BenchmarkScenario));
    if benchmarkMode
        validateBenchmarkScenario(opts.BenchmarkScenario,opts);
    end
    if ~isfolder(outputDir), mkdir(outputDir); end
    totalTimer = tic;

    %% 1. Scenario space and trajectory-level seed split
    cfg.contract = lte_siso_contract();
    cfg.generatorGitCommit = generatorGitCommit();
    sourceBytes = [fileread([mfilename('fullpath') '.m']) fileread(fullfile(fileparts(mfilename('fullpath')),'lte_siso_contract.m'))];
    digest = java.security.MessageDigest.getInstance('SHA-256');
    digest.update(uint8(unicode2native(sourceBytes,'UTF-8')));
    cfg.generatorSourceSha256 = lower(reshape(dec2hex(typecast(digest.digest(),'uint8'),2).',1,[]));
    cfg.generatorPhysicsSha256 = physicsSourceHash(benchmarkMode);
    cfg.snrDb = cfg.contract.SnrBoundsDb(1):cfg.contract.SnrBoundsDb(2);
    cfg.dopplerHz = cfg.contract.DopplerValuesHz;
    cfg.ageMs = cfg.contract.SrsAgeValuesMs;
    cfg.profiles = cellstr(cfg.contract.ProfileNames);
    cfg.puschPayload=opts.PuschPayload;
    cfg.lowSNRFraction=opts.LowSNRFraction;
    cfg.ue = struct('NULRB',100,'NCellID',0,'NTxAnts',1, ...
        'CyclicPrefixUL','Normal','CyclicPrefix','Normal', ...
        'DuplexMode','TDD','TDDConfig',0,'SSC',0,'TotSubframes',1, ...
        'NFrame',1,'NSubframe',2,'Windowing',0);
    cfg.ue.RNTI=1; cfg.ue.CyclicShift=0; cfg.ue.Hopping='Off'; cfg.ue.SeqGroup=0;
    if opts.PuschPayload
        cfg.dopplerHz=[0 5 30 70 100 300]; cfg.ageMs=1; % Same sf2 SRS -> sf3 PUSCH as benchmark.
    end
    splitNames = {'train','val','test'};
    splitSeeds = {1:700,701:850,851:1000};
    if benchmarkMode
        cfg.benchmarkScenario = opts.BenchmarkScenario;
        cfg.snrDb = cfg.benchmarkScenario.SNRdB;
        cfg.dopplerHz = cfg.benchmarkScenario.DopplerHz;
        cfg.ageMs = cfg.benchmarkScenario.SrsAgeMs;
        splitSeeds = {[],[],851:850+cfg.benchmarkScenario.RealizationsPerPoint};
    end
    baseSeeds = splitSeeds;
    if opts.PuschPayload, groups=opts.AllocationRB; else, groups=opts.BandwidthMHz; end
    configs = cell(size(groups));
    bandOptions = cell(size(groups));
    seedsByBand = cell(size(groups));
    bandwidths = [5 10 20];
    resourceBlocks = [25 50 100];
    totalSamples = 0;
    for b = 1:numel(groups)
        bandCfg = cfg;
        if opts.PuschPayload
            index=find([6 15 25 50 75 100]==groups(b));
            assert(~isempty(index),'Payload dataset currently supports RB=[6 15 25 50 75 100].');
            bandCfg.bandwidthMHz=20; bandCfg.ue.NULRB=100;
            allocatedRB=groups(b); startRB=floor((100-allocatedRB)/2);
            prbs=(startRB:startRB+allocatedRB-1).';
        else
            index=find(bandwidths==groups(b));
            bandCfg.bandwidthMHz=bandwidths(index); bandCfg.ue.NULRB=resourceBlocks(index);
            allocatedRB=bandCfg.ue.NULRB; prbs=(0:allocatedRB-1).';
        end
        bandCfg.contract.NumSubcarriers=12*allocatedRB;
        bandCfg.gridSubcarriers=12*bandCfg.ue.NULRB;
        bandCfg.carriers=(12*prbs(1)+1:12*(prbs(end)+1)).';
        bandCfg.pusch=struct('PRBSet',prbs,'NLayers',1,'Modulation','QPSK','RV',0, ...
            'DynCyclicShift',0,'OrthCover','On');
        bandCfg.ofdm = lteSCFDMAInfo(bandCfg.ue);
        fullContract=bandCfg.contract; fullContract.NumSubcarriers=bandCfg.gridSubcarriers;
        bandCfg.srs = selectSrs(bandCfg.ue,fullContract);
        if opts.PuschPayload
            next=bandCfg.ue; next.NSubframe=3; nextInfo=lteSRSInfo(next,bandCfg.srs);
            assert(~nextInfo.IsSRSSubframe,'Payload sf3 must be unshortened, matching benchmark.');
        end
        bandOpts = opts;
        bandOpts.SeedOffset = opts.SeedOffset + (index-1)*1000;
        contract = bandCfg.contract;
        bytesPerSample = 4*contract.NumSubcarriers*( ...
            numel(contract.FeatureNames)*contract.NumPilots + ...
            contract.ComplexComponents*contract.NumSymbols)+64;
        sizeLimit = floor(opts.MaxShardMiB*2^20/bytesPerSample);
        assert(sizeLimit >= 1,'MaxShardMiB is too small for one sample.');
        bandOpts.SamplesPerFile = min(opts.SamplesPerFile,sizeLimit);
        configs{b} = bandCfg;
        bandOptions{b} = bandOpts;
        seedsByBand{b} = cellfun(@(seeds) seeds+bandOpts.SeedOffset, ...
            baseSeeds,'UniformOutput',false);
        totalSamples = totalSamples + sum(cellfun(@numel,baseSeeds))*opts.SamplesPerSeed;
        fprintf('%d MHz: K=%d; <=%d samples/shard; <=%.1f MiB before compression.\n', ...
            bandCfg.bandwidthMHz,bandCfg.contract.NumSubcarriers, ...
            bandOpts.SamplesPerFile,bandOpts.SamplesPerFile*bytesPerSample/2^20);
    end
    % Validate all completed destinations before deleting any interrupted file.
    skipFiles = strings(0,1);
    partialFiles = strings(0,1);
    skippedSamples = 0;
    for b = 1:numel(configs)
        cfg = configs{b};
        bandOpts = bandOptions{b};
        splitSeeds = seedsByBand{b};
        for s = 1:3
            plan=generationPlan(splitSeeds{s},opts.SamplesPerSeed,cfg);
            parts = ceil(numel(splitSeeds{s})*opts.SamplesPerSeed/bandOpts.SamplesPerFile);
            for p = 1:parts
                file = shardPath(outputDir,splitNames{s},cfg,p);
                if ~opts.Resume
                    assert(~isfile(file) && ~isfile(file+'.partial'), ...
                        'Output already exists: %s. Use Resume=true to validate and resume.',file);
                elseif isfile(file)
                    first=(p-1)*bandOpts.SamplesPerFile+1;
                    last=min(p*bandOpts.SamplesPerFile,height(plan));
                    validateResumeShard(file,plan(first:last,:),cfg,bandOpts,splitNames{s});
                    skipFiles(end+1,1)=file;
                    skippedSamples=skippedSamples+last-first+1;
                    fprintf('Resume: validated, skipping %s (%d samples).\n',file,last-first+1);
                end
                if opts.Resume && isfile(file+'.partial')
                    partialFiles(end+1,1)=file+'.partial';
                end
            end
        end
    end
    % Exact planned paths only: no wildcard deletion, no changes to .h5 files.
    for temp=partialFiles.'
        fprintf('Resume: removing interrupted temporary shard %s.\n',temp);
        delete(temp);
    end
    if skippedSamples==totalSamples
        fprintf('Resume complete: all %d samples already validated.\n',totalSamples);
        return
    end
    parallelWorkers = startExecutionPool(opts);
    for b = 1:numel(configs)
        cfg = configs{b};
        bandOpts = bandOptions{b};
        splitSeeds = seedsByBand{b};
        checkPhysics(cfg);
        for s = 1:3
            plan = generationPlan(splitSeeds{s},opts.SamplesPerSeed,cfg);
            for first = 1:bandOpts.SamplesPerFile:height(plan)
                last = min(first+bandOpts.SamplesPerFile-1,height(plan));
                part = floor((first-1)/bandOpts.SamplesPerFile)+1;
                file = shardPath(outputDir,splitNames{s},cfg,part);
                if any(skipFiles==file), continue; end
                writePart(file,plan(first:last,:),cfg,bandOpts,splitNames{s},part, ...
                    parallelWorkers);
            end
        end
    end
    totalSeconds = toc(totalTimer);
    fprintf('Finished: %d new samples; %d resumed samples; %.3f s (%.2f new samples/s).\n', ...
        totalSamples-skippedSamples,skippedSamples,totalSeconds,(totalSamples-skippedSamples)/totalSeconds);
    fprintf('Run: python src/data/sanity_check_siso_h5.py "%s"\n',outputDir);
end

function file = shardPath(outputDir,split,cfg,part)
    if cfg.puschPayload
        file=fullfile(outputDir,sprintf('%s_rb%03d_part%04d.h5',split,numel(cfg.pusch.PRBSet),part));
    else
        file=fullfile(outputDir,sprintf('%s_bw%02d_part%04d.h5',split,cfg.bandwidthMHz,part));
    end
end

function hash=physicsSourceHash(benchmarkMode)
    % Logging/resume edits must not invalidate unchanged waveform physics.
    source=fileread([mfilename('fullpath') '.m']);
    starts=regexp(source,'(?m)^function ');
    stops=[starts(2:end)-1 numel(source)];
    selected={};
    names={'makePlan','selectSrs','simulate','atSubframe','transmit','putPayload'};
    if benchmarkMode, names=[names {'generationPlan','validateBenchmarkScenario'}]; end
    for name=names
        found=false;
        for i=1:numel(starts)
            block=source(starts(i):stops(i));
            header=extractBefore(string(block),newline);
            if ~isempty(regexp(char(header),['\<' name{1} '\('],'once'))
                selected{end+1}=block; found=true; break; %#ok<AGROW>
            end
        end
        assert(found,'Missing physics function %s.',name{1});
    end
    selected{end+1}=fileread(fullfile(fileparts(mfilename('fullpath')),'lte_siso_contract.m'));
    digest=java.security.MessageDigest.getInstance('SHA-256');
    digest.update(uint8(unicode2native(strjoin(selected,''),'UTF-8')));
    hash=lower(reshape(dec2hex(typecast(digest.digest(),'uint8'),2).',1,[]));
end

function validateResumeShard(file,plan,cfg,opts,split)
    % Read-only validation: completion, physics, allocation, exact sample plan
    % and all tensor batches. Corrupt/incompatible completed shards are kept.
    try
        contract=cfg.contract; n=height(plan);
        pairs={'schema_version',contract.SchemaVersion; 'complete',1; ...
            'split',split; 'seed_offset',opts.SeedOffset; ...
            'bandwidth_mhz',cfg.bandwidthMHz; 'num_resource_blocks',numel(cfg.pusch.PRBSet); ...
            'num_subcarriers',contract.NumSubcarriers; ...
            'feature_names',strjoin(contract.FeatureNames,','); ...
            'profile_names',strjoin(contract.ProfileNames,','); ...
            'snr_bounds_db',contract.SnrBoundsDb; 'doppler_bounds_hz',contract.DopplerBoundsHz; ...
            'srs_age_bounds_ms',contract.SrsAgeBoundsMs; ...
            'dmrs_symbols_zero_based',contract.PilotSymbolsZeroBased; ...
            'doppler_values_hz',cfg.dopplerHz; ...
            'ue_config',jsonencode(cfg.ue); 'srs_config',jsonencode(cfg.srs)};
        if cfg.puschPayload
            pairs=[pairs; {'waveform_kind','pusch_payload'; 'cell_resource_blocks',cfg.ue.NULRB; ...
                'allocation_start_prb',cfg.pusch.PRBSet(1); 'modulation','QPSK'; ...
                'tbs_index',6; 'low_snr_fraction',cfg.lowSNRFraction}];
        else
            pairs=[pairs; {'waveform_kind','pilot_only'}];
        end
        if isfield(cfg,'benchmarkScenario')
            pairs=[pairs; {'benchmark_scenario',jsonencode(cfg.benchmarkScenario)}];
        end
        for i=1:size(pairs,1)
            actual=h5readatt(file,'/',pairs{i,1}); expected=pairs{i,2};
            if isnumeric(expected)
                matches=isequal(double(actual(:)),double(expected(:)));
            else
                matches=isequal(string(actual),string(expected));
            end
            assert(matches,'Incompatible attribute %s.',pairs{i,1});
        end
        rootInfo=h5info(file,'/');
        if any(strcmp({rootInfo.Attributes.Name},'generator_physics_sha256'))
            assert(strcmp(h5readatt(file,'/','generator_physics_sha256'),cfg.generatorPhysicsSha256), ...
                'Generator physics source differs.');
        else
            % Exact source version deployed before Resume was added. Allows
            % the user's in-flight run to resume without weakening validation.
            previousSource='440748b7f6c5bf02e1e389d7947307a6c6b73ed1d1f9de2aad35ce2a8a854226';
            assert(strcmp(h5readatt(file,'/','generator_source_sha256'),previousSource), ...
                'Unrecognized legacy generator source; cannot safely resume.');
        end
        a=h5info(file,'/X_input'); b=h5info(file,'/Y_target');
        assert(isequal(a.Dataspace.Size,[2 contract.NumSubcarriers numel(contract.FeatureNames) n]),'Input shape differs.');
        assert(isequal(b.Dataspace.Size,[14 contract.NumSubcarriers 2 n]),'Target shape differs.');
        assert(strcmp(a.Datatype.Class,'H5T_FLOAT') && a.Datatype.Size==4 && ...
            strcmp(b.Datatype.Class,'H5T_FLOAT') && b.Datatype.Size==4,'Expected float32 tensors.');
        % Convert each column before concatenation: mixed uint32/single table
        % contents would otherwise cast negative SNR to unsigned integers.
        expected=zeros(n,width(plan)); actual=zeros(size(expected));
        for i=1:width(plan)
            expected(:,i)=double(plan.(plan.Properties.VariableNames{i}));
            values=h5read(file,['/metadata/' plan.Properties.VariableNames{i}]);
            assert(numel(values)==n,'Metadata sample count differs.');
            actual(:,i)=double(values(:));
        end
        assert(isequal(sortrows(actual),sortrows(expected)),'Sample plan differs (seed/count/SNR/profile/Doppler/age).');
        rmsScale=double(h5read(file,'/metadata/rms_scale')); rmsScale=rmsScale(:);
        noise=double(h5read(file,'/metadata/noise_variance_scaled')); noise=noise(:);
        assert(numel(rmsScale)==n && numel(noise)==n && ...
            all(isfinite(rmsScale) & rmsScale>0 & isfinite(noise) & noise>0),'Invalid scaling metadata.');
        snrColumn=find(strcmp(plan.Properties.VariableNames,'snr_db'));
        expectedNoise=10.^(-actual(:,snrColumn)/10)./rmsScale.^2;
        assert(all(abs(noise-expectedNoise)<=1e-5*expectedNoise+1e-7),'Noise scaling differs.');
        if cfg.puschPayload
            sizes=h5read(file,'/metadata/tb_size');
            assert(numel(sizes)==n && all(sizes(:)==lteTBS(numel(cfg.pusch.PRBSet),6)),'Payload TBS differs.');
        end
        for first=1:32:n
            count=min(32,n-first+1);
            x=h5read(file,'/X_input',[1 1 1 first],[2 contract.NumSubcarriers numel(contract.FeatureNames) count]);
            y=h5read(file,'/Y_target',[1 1 1 first],[14 contract.NumSubcarriers 2 count]);
            assert(all(isfinite(x),'all') && all(isfinite(y),'all'),'Nonfinite tensor data.');
            power=mean(x(:,:,1,:).^2+x(:,:,2,:).^2,[1 2]);
            assert(all(abs(power-1)<1e-4,'all'),'Invalid LS normalization.');
            assert(all(mean(y.^2,[1 2 3])>0,'all'),'Empty target data.');
            for field={'snr_db','doppler_hz','srs_age_ms'}
                name=field{1}; col=find(strcmp(plan.Properties.VariableNames,name));
                if strcmp(name,'snr_db'), index=5; bounds=contract.SnrBoundsDb;
                elseif strcmp(name,'doppler_hz'), index=6; bounds=contract.DopplerBoundsHz;
                else, index=7; bounds=contract.SrsAgeBoundsMs; end
                values=(actual(first:first+count-1,col)-bounds(1))/diff(bounds);
                reference=reshape(single(values),1,1,1,count);
                assert(all(abs(x(:,:,index,:)-reference)<1e-6,'all'),'Packed metadata differs.');
            end
        end
    catch exception
        error('generate_siso_channel_data:ResumeMismatch', ...
            'Cannot resume %s: %s File preserved; use the original configuration or another output directory.', ...
            file,exception.message);
    end
end

function workerCount = startExecutionPool(opts)
    % Start one process pool for the whole run. If the local cluster cannot
    % launch workers (licensing/profile/OS issue), parfor(...,0) provides a
    % deterministic serial fallback without changing generated samples.
    workerCount = 0;
    if ~opts.UseParallel
        fprintf('Serial generation selected; no parallel pool will be started.\n');
        return
    end
    if isempty(ver('parallel'))
        message = 'Parallel Computing Toolbox is unavailable.';
        if ~opts.AllowSerialFallback, error(message); end
        warning('generate_siso_channel_data:SerialFallback','%s Using serial execution.',message);
        return
    end
    try
        pool = gcp('nocreate');
        if isempty(pool)
            if opts.NumWorkers == 0
                pool = parpool('Processes');
            else
                pool = parpool('Processes',opts.NumWorkers);
            end
        elseif opts.NumWorkers > 0 && pool.NumWorkers ~= opts.NumWorkers
            warning('generate_siso_channel_data:ExistingPoolSize', ...
                'Using existing pool with %d workers; NumWorkers=%d was requested.', ...
                pool.NumWorkers,opts.NumWorkers);
        end
        workerCount = pool.NumWorkers;
        fprintf('Parallel generation enabled with %d process workers.\n',workerCount);
    catch exception
        if ~opts.AllowSerialFallback, rethrow(exception); end
        warning('generate_siso_channel_data:SerialFallback', ...
            ['Parallel pool could not start (%s). Continuing serially; ' ...
             'dataset values and schema are unchanged.'],exception.message);
    end
end

function validateBenchmarkScenario(scenario,opts)
    % Keep the existing Python schema-v2 seed namespace and physical ranges.
    required = {'Profile','DopplerHz','SNRdB','SrsAgeMs','RealizationsPerPoint'};
    assert(isequal(sort(fieldnames(scenario)),sort(required.')), ...
        'BenchmarkScenario has missing or unknown fields.');
    contract = lte_siso_contract();
    assert(isscalar(string(scenario.Profile)) && ...
        any(string(scenario.Profile)==contract.ProfileNames),'Invalid benchmark profile.');
    validateattributes(scenario.DopplerHz,{'double'},{'scalar','real','finite','>=',0,'<=',300});
    validateattributes(scenario.SNRdB,{'double'},{'row','nonempty','real','finite','>=',-5,'<=',30});
    assert(numel(unique(scenario.SNRdB))==numel(scenario.SNRdB),'Duplicate SNR points.');
    validateattributes(scenario.SrsAgeMs,{'double'},{'scalar','integer'});
    assert(ismember(scenario.SrsAgeMs,contract.SrsAgeValuesMs),'Unsupported SRS age.');
    validateattributes(scenario.RealizationsPerPoint,{'double'}, ...
        {'scalar','integer','>=',1,'<=',150});
    assert(opts.SamplesPerSeed==numel(scenario.SNRdB), ...
        'Benchmark SamplesPerSeed must equal the number of SNR points.');
    assert(~opts.PuschPayload && numel(opts.BandwidthMHz)==1, ...
        'BenchmarkScenario requires one bandwidth, pilot-only mode.');
end

function plan = generationPlan(seeds,n,cfg)
    % Ordinary runs use the historical planner verbatim. A benchmark reuses
    % each realization at the same times across SNR, with independent AWGN
    % substreams; changing SNR must not silently change the fading trajectory.
    if ~isfield(cfg,'benchmarkScenario')
        plan=makePlan(seeds,n,cfg);
        return
    end
    scenario=cfg.benchmarkScenario;
    seed_id=repelem(uint32(seeds(:)),n);
    sample_in_seed=repmat(uint32((0:n-1).'),numel(seeds),1);
    profile= find(string(scenario.Profile)==cfg.contract.ProfileNames);
    profile_id=repmat(uint8(profile),numel(seed_id),1);
    snr_db=repmat(single(scenario.SNRdB(:)),numel(seeds),1);
    doppler_hz=repmat(single(scenario.DopplerHz),numel(seed_id),1);
    srs_age_ms=repmat(single(scenario.SrsAgeMs),numel(seed_id),1);
    srs_subframe=repmat(uint32(12),numel(seed_id),1);
    current_subframe=srs_subframe+uint32(scenario.SrsAgeMs);
    plan=table(seed_id,sample_in_seed,profile_id,snr_db,doppler_hz, ...
        srs_age_ms,srs_subframe,current_subframe);
end

function plan = makePlan(seeds,n,cfg)
    seed_id = repelem(uint32(seeds(:)),n);
    sample_in_seed = repmat(uint32((0:n-1).'),numel(seeds),1);
    k = double(seed_id)-1;
    j = double(sample_in_seed);
    % Profile and Doppler are fixed throughout each seed's trajectory.
    % Use stride 1, not 5 modulo 5 (which would silently select only 0 Hz).
    profile_id = uint8(mod(k,3)+1);
    doppler_hz = reshape(single(cfg.dopplerHz(mod(k,numel(cfg.dopplerHz))+1)),[],1);
    snr_db = reshape(single(cfg.snrDb(mod(7*k+j,numel(cfg.snrDb))+1)),[],1);
    if cfg.puschPayload
        % Cross all 3 profiles with all 6 Dopplers without correlation.
        doppler_hz=reshape(single(cfg.dopplerHz(mod(floor(k/3),numel(cfg.dopplerHz))+1)),[],1);
        % Private plan RNG: low-SNR weighting cannot alter waveform/noise RNG.
        lowStream=RandStream('mt19937ar','Seed',4000000+double(seeds(1)));
        low=rand(lowStream,numel(k),1)<cfg.lowSNRFraction;
        snr_db(low)=single(randi(lowStream,[0 10],sum(low),1));
    end
    srs_age_ms = reshape(single(cfg.ageMs(mod(k+j,numel(cfg.ageMs))+1)),[],1);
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
    if ue.NULRB == 25, srs.BWConfig = 2; end % 24-RB sounding at 5 MHz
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

function writePart(file,plan,cfg,opts,split,part,parallelWorkers)
    partTimer = tic;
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
    h5writeatt(temp,'/','seed_offset',opts.SeedOffset);
    h5writeatt(temp,'/','bandwidth_mhz',cfg.bandwidthMHz);
    h5writeatt(temp,'/','num_resource_blocks',numel(cfg.pusch.PRBSet));
    h5writeatt(temp,'/','num_subcarriers',contract.NumSubcarriers);
    h5writeatt(temp,'/','max_shard_mib',opts.MaxShardMiB);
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
    h5writeatt(temp,'/','generator_source_sha256',cfg.generatorSourceSha256);
    h5writeatt(temp,'/','generator_physics_sha256',cfg.generatorPhysicsSha256);
    h5writeatt(temp,'/','doppler_values_hz',cfg.dopplerHz);
    if isfield(cfg,'benchmarkScenario')
        h5writeatt(temp,'/','benchmark_scenario',jsonencode(cfg.benchmarkScenario));
        h5writeatt(temp,'/','snr_pairing','same channel seed and observation times across SNR; independent AWGN');
    end
    if cfg.puschPayload
        h5writeatt(temp,'/','waveform_kind','pusch_payload');
        h5writeatt(temp,'/','cell_resource_blocks',cfg.ue.NULRB);
        h5writeatt(temp,'/','allocation_start_prb',cfg.pusch.PRBSet(1));
        h5writeatt(temp,'/','modulation','QPSK'); h5writeatt(temp,'/','tbs_index',6);
        h5writeatt(temp,'/','low_snr_fraction',cfg.lowSNRFraction);
        plan.tb_size=repmat(uint32(lteTBS(numel(cfg.pusch.PRBSet),6)),height(plan),1);
    else
        h5writeatt(temp,'/','waveform_kind','pilot_only');
    end
    X = zeros(inputSize,'single');
    Y = zeros(targetSize,'single');
    rmsScale = zeros(n,1,'single');
    noiseVarianceScaled = zeros(n,1,'single');
    bytesPerSample = 4*(prod(inputSize(1:3))+prod(targetSize(1:3)));
    fprintf('Generating %s: %d samples (buffer %.2f GB)\n', ...
        file,n,n*bytesPerSample/1e9);
    %% 3-4. Simulate samples and apply common scaling.
    % Parallel iterations own independent fourth-dimension slices. Serial mode
    % reports bounded progress without changing the deterministic RNG mapping.
    if parallelWorkers > 0
        fprintf('  Simulating with %d parallel workers.\n',parallelWorkers);
    else
        fprintf('  Simulating serially.\n');
    end
    % Extract table columns once. Plain numeric sliced variables have lower
    % indexing overhead and unambiguous parfor classification.
    seedId = plan.seed_id;
    sampleInSeed = plan.sample_in_seed;
    profileId = plan.profile_id;
    snrDb = plan.snr_db;
    dopplerHz = plan.doppler_hz;
    srsAgeMs = plan.srs_age_ms;
    srsSubframe = plan.srs_subframe;
    currentSubframe = plan.current_subframe;
    if parallelWorkers > 0
        parfor i = 1:n
            [X(:,:,:,i),Y(:,:,:,i),rmsScale(i),noiseVarianceScaled(i)] = ...
                simulate(seedId(i),sampleInSeed(i),profileId(i),snrDb(i), ...
                    dopplerHz(i),srsAgeMs(i),srsSubframe(i), ...
                    currentSubframe(i),cfg);
        end
    else
        simulationTimer = tic;
        for i = 1:n
            [X(:,:,:,i),Y(:,:,:,i),rmsScale(i),noiseVarianceScaled(i)] = ...
                simulate(seedId(i),sampleInSeed(i),profileId(i),snrDb(i), ...
                    dopplerHz(i),srsAgeMs(i),srsSubframe(i), ...
                    currentSubframe(i),cfg);
            if mod(i,opts.ProgressInterval) == 0 || i == n
                elapsed = toc(simulationTimer);
                rate = i/elapsed;
                etaMinutes = (n-i)/max(rate,eps)/60;
                fprintf(['  %d/%d samples (%.1f%%), %.2f samples/s, ' ...
                    'ETA %.1f min\n'],i,n,100*i/n,rate,etaMinutes);
            end
        end
    end
    plan.rms_scale = rmsScale;
    plan.noise_variance_scaled = noiseVarianceScaled;
    %% 5. Shuffle within this shard, identically for inputs/labels/metadata.
    stream = RandStream('mt19937ar','Seed',2000000+double(plan.seed_id(1))+part);
    order = randperm(stream,n);
    % Apply the in-memory permutation in write batches, avoiding a second
    % full-size allocation of the shard buffer.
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
    partSeconds = toc(partTimer);
    fprintf('  Completed %d samples in %.3f s (%.2f samples/s).\n', ...
        n,partSeconds,n/partSeconds);
end

function [x,y,scale,noiseScaled] = simulate(seedId,sampleInSeed,profileId, ...
        snrDb,dopplerHz,srsAgeMs,srsSubframe,currentSubframe,cfg)
    contract = cfg.contract;
    channel = struct('Seed',double(seedId),'DelayProfile', ...
        cfg.profiles{double(profileId)},'DopplerFreq',double(dopplerHz), ...
        'NRxAnts',1,'MIMOCorrelation','Low','NormalizeTxAnts','On', ...
        'NormalizePathGains','On','InitPhase','Random','ModelType','GMEDS', ...
        'NTerms',16,'SamplingRate',cfg.ofdm.SamplingRate);
    % One private stream per sample, with disjoint IDs for all trajectories.
    % Substreams retain independent AWGN without the global RNG or
    % colliding offsets between adjacent seeds.
    stream = RandStream('mrg32k3a','Seed',1000000+double(seedId));
    stream.Substream = double(sampleInSeed)+1;
    noiseVar = 10^(-double(snrDb)/10);
    ue = atSubframe(cfg.ue,double(currentSubframe));
    assert(ismember(ue.NSubframe,contract.UplinkSubframes), ...
        'PUSCH must be uplink.');
    ind = ltePUSCHDRSIndices(ue,cfg.pusch);
    seq = ltePUSCHDRS(ue,cfg.pusch);
    gridSize = [cfg.gridSubcarriers contract.NumSymbols];
    [~,symbols] = ind2sub(gridSize,double(ind));
    expectedPilots = contract.PilotSymbolsZeroBased+1;
    assert(isequal(unique(symbols).',expectedPilots), ...
        'Unexpected DM-RS symbols.');
    grid = complex(zeros(gridSize));
    if cfg.puschPayload
        payloadStream=RandStream('mrg32k3a','Seed',2000000+double(seedId));
        payloadStream.Substream=double(sampleInSeed)+1;
        grid=putPayload(ue,cfg.pusch,grid,payloadStream);
    end
    grid(ind) = seq;
    channel.InitTime = double(currentSubframe)*1e-3;
    [rx,offset] = transmit( ...
        ue,grid,channel,noiseVar,stream,cfg.ofdm,contract);
    hLs = reshape(rx(ind)./seq,contract.NumSubcarriers,contract.NumPilots);
    hTrue = lteULPerfectChannelEstimate(ue,channel,offset);
    hTrue = reshape(hTrue,gridSize);
    hTrue = hTrue(cfg.carriers,:);

    uePast = atSubframe(cfg.ue,double(srsSubframe));
    info = lteSRSInfo(uePast,cfg.srs);
    assert(info.IsSRSSubframe && uePast.NSubframe==2,'Invalid SRS occasion.');
    ind = lteSRSIndices(uePast,cfg.srs);
    seq = lteSRS(uePast,cfg.srs);
    assert(~isempty(ind),'SRS is not scheduled.');
    grid(:) = 0;
    grid(ind) = seq;
    channel.InitTime = double(srsSubframe)*1e-3;
    rx = transmit(uePast,grid,channel,noiseVar,stream,cfg.ofdm,contract);
    [k,l] = ind2sub(gridSize,double(ind));
    assert(all(l==contract.NumSymbols), ...
        'Expected SRS in final symbol of a full UL subframe.');
    hComb = rx(ind)./seq;
    query = min(max(cfg.carriers,min(k)),max(k));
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
    x(:,:,5) = (double(snrDb)-contract.SnrBoundsDb(1))/ ...
        diff(contract.SnrBoundsDb);
    x(:,:,6) = (double(dopplerHz)-contract.DopplerBoundsHz(1))/ ...
        diff(contract.DopplerBoundsHz);
    x(:,:,7) = (double(srsAgeMs)-contract.SrsAgeBoundsMs(1))/ ...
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
        [12*ue.NULRB contract.NumSymbols]), ...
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
    grid = complex(zeros(cfg.gridSubcarriers, ...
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
    if cfg.puschPayload
        current=cfg.ue; current.NSubframe=3; channel.InitTime=.013;
        [payloadGrid,bits,dataIndices]=putPayload(current,cfg.pusch,zeros(cfg.gridSubcarriers,14),stream);
        pilots=ltePUSCHDRSIndices(current,cfg.pusch); references=ltePUSCHDRS(current,cfg.pusch);
        payloadGrid(pilots)=references;
        [received,delay]=transmit(current,payloadGrid,channel,0,stream,cfg.ofdm,cfg.contract);
        perfect=lteULPerfectChannelEstimate(current,channel,delay);
        llr=ltePUSCHDecode(current,cfg.pusch,received(dataIndices),reshape(perfect(dataIndices),[],1,1),1e-10);
        [decoded,crc]=lteULSCHDecode(current,cfg.pusch,numel(bits),llr);
        if iscell(decoded), decoded=decoded{1}; end
        assert(crc==0 && isequal(double(decoded(:)),double(bits(:))),'Noiseless payload decode failed.');
    end
    fprintf('Physics checks passed: noise RE power %.4f; static LS NMSE %.3g.\n', ...
        measured,errorPower);
end

function [grid,bits,indices]=putPayload(ue,pusch,grid,stream)
    bits=randi(stream,[0 1],lteTBS(numel(pusch.PRBSet),6),1);
    codeword=lteULSCH(ue,pusch,bits);
    indices=ltePUSCHIndices(ue,pusch); grid(indices)=ltePUSCH(ue,pusch,codeword);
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
