function manifest = generate_lte_benchmark_data(outputDir, opts)
%GENERATE_LTE_BENCHMARK_DATA Balanced LTE uplink CE test data for Python.
%   Defaults: 20 MHz, SISO, normal CP, TDD configuration 0, pilot-only DM-RS
%   and past SRS; EPA/EVA/ETU x [0 5 30 100 300] Hz x (-5:30) dB.
%   100 independent channel seeds per point give 54,000 samples. SRS age is
%   fixed at 1 ms (subframe-start separation). This tests channel estimation,
%   not coded PUSCH BER/BLER. Perfect synchronization and no CFO are assumed.
%   ETU's 5-us final tap exceeds the shortest normal CP (~4.69 us); residual
%   ISI/ICI can remain even without AWGN. Normal CP preserves model shapes.
%
%   generate_lte_benchmark_data
%   generate_lte_benchmark_data('data/lte_benchmark_subset', ...
%       SNRdB=[0 20], RealizationsPerPoint=2, UseParallel=false)
%   generate_lte_benchmark_data('data/lte_benchmark', Resume=true)
%
%   Files are grouped by profile/Doppler under outputDir. h5py sees float32
%   X_input [N,7,K,2] and Y_target [N,2,K,14]. K=1200 by default. Shared RMS
%   comes only from noisy LS inputs. Every realization uses identical fading
%   seed/time across SNR with independent noise substreams. Do not treat all
%   SNR points of one seed as independent realizations when bootstrapping.
%
%   RealizationsPerPoint is limited to 150 by the existing schema-v2 test
%   seed namespace. SeedOffset creates fresh disjoint namespaces per scenario;
%   use a new offset for an independent repeat and never train on these files.
%
%   Channel definitions follow MathWorks LTE Toolbox:
%   https://www.mathworks.com/help/lte/ug/propagation-channel-models.html
%   https://www.mathworks.com/help/lte/ref/ltefadingchannel.html
%   https://www.mathworks.com/help/lte/ref/lteulperfectchannelestimate.html
%   https://www.mathworks.com/help/lte/ug/pusch-throughput-conformance-test.html
%   Built-in profiles retain their standardized delay/power taps. Crossed
%   Dopplers are exploratory unless the pair is EPA5/EVA5/EVA70/ETU70/ETU300;
%   a valid channel configuration alone does not constitute conformance.

    arguments
        outputDir (1,1) string = fullfile(pwd,'data','lte_benchmark')
        opts.Profiles (1,:) string = ["EPA","EVA","ETU"]
        opts.DopplerHz (1,:) double {mustBeFinite,mustBeNonnegative} = [0 5 30 100 300]
        opts.SNRdB (1,:) double {mustBeFinite} = -5:30
        opts.SrsAgeMs (1,1) double {mustBeInteger} = 1
        opts.RealizationsPerPoint (1,1) double {mustBeInteger,mustBePositive} = 100
        opts.BandwidthMHz (1,1) double {mustBeMember(opts.BandwidthMHz,[5 10 20])} = 20
        opts.SeedOffset (1,1) double {mustBeInteger,mustBePositive} = 100000
        opts.SamplesPerFile (1,1) double {mustBeInteger,mustBePositive} = 512
        opts.MaxShardMiB (1,1) double {mustBeFinite,mustBePositive} = 128
        opts.BatchSize (1,1) double {mustBeInteger,mustBePositive} = 32
        opts.UseParallel (1,1) logical = true
        opts.NumWorkers (1,1) double {mustBeInteger,mustBeNonnegative} = 0
        opts.ProgressInterval (1,1) double {mustBeInteger,mustBePositive} = 25
        opts.Resume (1,1) logical = false
    end
    contract=lte_siso_contract();
    assert(~isempty(opts.Profiles) && all(ismember(opts.Profiles,contract.ProfileNames)) && ...
        numel(unique(opts.Profiles))==numel(opts.Profiles),'Profiles must be unique EPA/EVA/ETU values.');
    assert(~isempty(opts.DopplerHz) && all(opts.DopplerHz<=contract.DopplerBoundsHz(2)) && ...
        numel(unique(opts.DopplerHz))==numel(opts.DopplerHz),'Invalid/duplicate Doppler values.');
    assert(~isempty(opts.SNRdB) && all(opts.SNRdB>=contract.SnrBoundsDb(1) & ...
        opts.SNRdB<=contract.SnrBoundsDb(2)) && numel(unique(opts.SNRdB))==numel(opts.SNRdB), ...
        'SNR points must be unique and within [-5,30] dB.');
    assert(ismember(opts.SrsAgeMs,contract.SrsAgeValuesMs),'SrsAgeMs must be 1, 2, 5 or 10.');
    assert(opts.RealizationsPerPoint<=150,'Schema-v2 permits at most 150 test realizations per scenario.');
    % The shared generator reserves 1000 seed IDs per native bandwidth. Use
    % 3000 per scenario to avoid overlap even between different bandwidths.
    seedStride=3000;
    numScenarios=numel(opts.Profiles)*numel(opts.DopplerHz);
    assert(opts.SeedOffset+seedStride*(numScenarios-1)<=2^31-1-4006000,'SeedOffset is too large.');
    bandwidthIndex=find([5 10 20]==opts.BandwidthMHz);
    scenarios=repmat(struct('profile',"",'doppler_hz',0,'classification',"", ...
        'relative_directory',"",'seed_offset',0,'seed_range',[],'samples',0),numScenarios,1);
    index=0;
    for profile=opts.Profiles
        for doppler=opts.DopplerHz
            index=index+1;
            relative=sprintf('%s_doppler_%gHz',profile,doppler);
            offset=opts.SeedOffset+seedStride*(index-1);
            effectiveOffset=offset+(bandwidthIndex-1)*1000;
            classification="exploratory_profile_doppler";
            if (profile=="EPA" && doppler==5) || (profile=="EVA" && ismember(doppler,[5 70])) || ...
                    (profile=="ETU" && ismember(doppler,[70 300]))
                classification="canonical_propagation_pair";
            end
            scenarios(index)=struct('profile',profile,'doppler_hz',doppler, ...
                'classification',classification,'relative_directory',string(relative), ...
                'seed_offset',offset,'seed_range',[851 850+opts.RealizationsPerPoint]+effectiveOffset, ...
                'samples',numel(opts.SNRdB)*opts.RealizationsPerPoint);
        end
    end
    planOptions=rmfield(opts,{'Resume','UseParallel','NumWorkers','ProgressInterval'});
    plan=struct('version',1,'kind','lte_siso_ce_balanced_snr_sweep', ...
        'options',planOptions,'scenarios',scenarios);
    manifestPath=fullfile(outputDir,'benchmark_plan.json');
    if isfile(manifestPath)
        assert(opts.Resume,'Benchmark plan already exists; choose another directory or Resume=true.');
        saved=jsondecode(fileread(manifestPath));
        % JSON decoding turns vectors into columns; compare their canonical
        % serialized values so execution controls cannot alter the sample plan.
        assert(isequaln(jsondecode(jsonencode(saved.plan)),jsondecode(jsonencode(plan))), ...
            'Existing benchmark plan differs; files preserved.');
    else
        assert(~opts.Resume || isempty(dir(fullfile(outputDir,'**','*.h5'))), ...
            'Cannot resume existing HDF5 without its benchmark plan.');
    end
    if ~opts.Resume
        assert(isempty(dir(fullfile(outputDir,'**','*.h5'))) && ...
            isempty(dir(fullfile(outputDir,'**','*.partial'))),'Output contains existing dataset files.');
    end
    if ~isfolder(outputDir), mkdir(outputDir); end
    manifest=struct('complete',false,'plan',plan,'matlab_version',version, ...
        'precision','float32','waveform_kind','pilot_only','snr_reference', ...
        'unit expected channel power per occupied pilot RE', ...
        'normal_cp_note','ETU 5-us tap exceeds the shortest normal CP; noiseless LS need not equal the diagonal perfect channel', ...
        'pairing','same fading seed and subframe times across SNR; independent AWGN', ...
        'total_samples',sum([scenarios.samples]),'files',strings(0,1));
    writeManifest(manifestPath,manifest);
    fprintf('LTE benchmark: %d scenarios, %d samples; SRS age %g ms.\n', ...
        numScenarios,manifest.total_samples,opts.SrsAgeMs);
    for index=1:numScenarios
        scenario=scenarios(index);
        fixed=struct('Profile',scenario.profile,'DopplerHz',scenario.doppler_hz, ...
            'SNRdB',opts.SNRdB,'SrsAgeMs',opts.SrsAgeMs, ...
            'RealizationsPerPoint',opts.RealizationsPerPoint);
        directory=fullfile(outputDir,scenario.relative_directory);
        generate_siso_channel_data(directory, ...
            SamplesPerSeed=numel(opts.SNRdB),SeedOffset=scenario.seed_offset, ...
            BandwidthMHz=opts.BandwidthMHz,SamplesPerFile=opts.SamplesPerFile, ...
            MaxShardMiB=opts.MaxShardMiB,BatchSize=opts.BatchSize, ...
            UseParallel=opts.UseParallel,NumWorkers=opts.NumWorkers, ...
            ProgressInterval=opts.ProgressInterval,Resume=opts.Resume,BenchmarkScenario=fixed);
        files=dir(fullfile(directory,'test_*.h5'));
        actualSamples=0;
        coverage=zeros(1,numel(opts.SNRdB));
        for file=files.'
            path=fullfile(file.folder,file.name);
            assert(h5readatt(path,'/','complete')==1,'Incomplete shard.');
            snr=double(h5read(path,'/metadata/snr_db'));
            actualSamples=actualSamples+numel(snr);
            for point=1:numel(opts.SNRdB)
                coverage(point)=coverage(point)+sum(abs(snr(:)-opts.SNRdB(point))<1e-5);
            end
            manifest.files(end+1,1)=string(fullfile(scenario.relative_directory,file.name));
        end
        assert(actualSamples==scenario.samples && all(coverage==opts.RealizationsPerPoint), ...
            'Scenario count or exact-SNR coverage differs from its plan.');
        fprintf('Verified %s: %d samples, %d realizations at every SNR.\n', ...
            scenario.relative_directory,actualSamples,opts.RealizationsPerPoint);
    end
    manifest.complete=true;
    writeManifest(manifestPath,manifest);
    fprintf('Benchmark ready for Python: %s\n',manifestPath);
end

function writeManifest(path,manifest)
    % Atomic publication avoids presenting interrupted sweeps as complete.
    temporary=path+".partial";
    stream=fopen(temporary,'w','n','UTF-8');
    assert(stream>=0,'Cannot open benchmark manifest.');
    cleanup=onCleanup(@() fclose(stream));
    fprintf(stream,'%s\n',jsonencode(manifest,PrettyPrint=true));
    clear cleanup
    movefile(temporary,path,'f');
end
