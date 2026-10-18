function results = evaluate_matlab_lte_baselines(h5Pattern, outputFile, opts)
%EVALUATE_MATLAB_LTE_BASELINES Evaluate LTE Toolbox estimators on H5 test data.
%
% The received PUSCH DM-RS grid is regenerated from the metadata and exact
% deterministic seeds used by generate_siso_channel_data.m. Three values are
% reported on the same per-example NMSE convention as the Python trainer:
%   1) Python-equivalent raw LS with linear time interpolation,
%   2) the default lteULChannelEstimate estimator, and
%   3) lteULChannelEstimate with 1x1 averaging and linear interpolation.
%
% Example:
%   evaluate_matlab_lte_baselines("data/siso_h5/test_part*.h5", ...
%       "artifacts/results/matlab/matlab_lte_test_results.mat")
%
% Quick reconstruction check:
%   evaluate_matlab_lte_baselines("data/siso_h5/test_part*.h5", ...
%       "artifacts/results/matlab/matlab_lte_subset.mat", MaxSamples=10)

    arguments
        h5Pattern (1,1) string
        outputFile (1,1) string = "artifacts/results/matlab/matlab_lte_test_results.mat"
        opts.MaxSamples (1,1) double {mustBePositive} = inf
        opts.BatchSize (1,1) double {mustBeInteger,mustBePositive} = 64
        opts.ProgressEvery (1,1) double {mustBeInteger,mustBePositive} = 25
    end

    assert(exist('lteULChannelEstimate','file') == 2, ...
        'LTE Toolbox with lteULChannelEstimate is required.');
    contract = lte_siso_contract();
    files = dir(h5Pattern);
    assert(~isempty(files),'No HDF5 files match: %s',h5Pattern);
    [~,order] = sort({files.name});
    files = files(order);

    available = 0;
    for f = 1:numel(files)
        file = fullfile(files(f).folder,files(f).name);
        split = string(h5readatt(file,'/','split'));
        assert(split == "test",'%s is not a declared test shard.',file);
        info = h5info(file,'/X_input');
        available = available+double(info.Dataspace.Size(4));
    end
    requested = min(available,opts.MaxSamples);
    assert(isfinite(requested),'Could not determine the requested sample count.');

    results = struct;
    results.python_linear_ls_nmse = nan(requested,1);
    results.matlab_default_nmse = nan(requested,1);
    results.matlab_linear_1x1_nmse = nan(requested,1);
    results.seed_id = zeros(requested,1,'uint32');
    results.sample_in_seed = zeros(requested,1,'uint32');
    results.reconstruction_max_error = nan(requested,1);
    results.processed = 0;
    results.h5_pattern = h5Pattern;
    results.created = datetime('now','TimeZone','local');

    profiles = cellstr(contract.ProfileNames);
    cec = struct('FreqWindow',1,'TimeWindow',1,'InterpType','linear');
    pilotSymbols = contract.PilotSymbolsZeroBased+1;
    alpha = min(max(((1:contract.NumSymbols)-pilotSymbols(1))/ ...
        diff(pilotSymbols),0),1);
    alpha = reshape(alpha,[contract.NumSymbols 1]);
    out = 0;
    started = tic;

    for f = 1:numel(files)
        if out >= requested, break; end
        file = fullfile(files(f).folder,files(f).name);
        ueBase = jsondecode(h5readatt(file,'/','ue_config'));
        pusch = struct('PRBSet',(0:double(ueBase.NULRB)-1).','NLayers',1);
        ofdm = lteSCFDMAInfo(ueBase);
        metadata = readMetadata(file);
        n = min(numel(metadata.seed_id),requested-out);
        featureNames = split(string(h5readatt(file,'/','feature_names')),',');
        lsRealIndex = find(featureNames == "h_ls_real",1);
        lsImagIndex = find(featureNames == "h_ls_imag",1);
        assert(~isempty(lsRealIndex) && ~isempty(lsImagIndex), ...
            '%s is missing required LS features.',file);
        featureCount = numel(featureNames);

        for first = 1:opts.BatchSize:n
            count = min(opts.BatchSize,n-first+1);
            X = h5read(file,'/X_input',[1 1 1 first], ...
                [contract.NumPilots contract.NumSubcarriers featureCount count]);
            Y = h5read(file,'/Y_target',[1 1 1 first], ...
                [contract.NumSymbols contract.NumSubcarriers ...
                contract.ComplexComponents count]);

            for local = 1:count
                row = first+local-1;
                index = out+row;
                ue = atSubframe(ueBase,double(metadata.current_subframe(row)));
                channel = struct( ...
                    'Seed',double(metadata.seed_id(row)), ...
                    'DelayProfile',profiles{double(metadata.profile_id(row))}, ...
                    'DopplerFreq',double(metadata.doppler_hz(row)), ...
                    'NRxAnts',1,'MIMOCorrelation','Low', ...
                    'NormalizeTxAnts','On','NormalizePathGains','On', ...
                    'InitPhase','Random','ModelType','GMEDS','NTerms',16, ...
                    'SamplingRate',ofdm.SamplingRate, ...
                    'InitTime',double(metadata.current_subframe(row))*1e-3);
                stream = RandStream('mrg32k3a', ...
                    'Seed',1000000+double(metadata.seed_id(row)));
                stream.Substream = double(metadata.sample_in_seed(row))+1;
                noiseVar = 10^(-double(metadata.snr_db(row))/10);

                indices = ltePUSCHDRSIndices(ue,pusch);
                sequence = ltePUSCHDRS(ue,pusch);
                grid = complex(zeros(contract.NumSubcarriers,contract.NumSymbols));
                grid(indices) = sequence;
                rxGrid = transmit(ue,grid,channel,noiseVar,stream,ofdm);

                raw = reshape(rxGrid(indices)./sequence, ...
                    contract.NumSubcarriers,contract.NumPilots);
                scale = double(metadata.rms_scale(row));
                savedRaw = complex( ...
                    reshape(X(:,:,lsRealIndex,local).', ...
                    contract.NumSubcarriers,contract.NumPilots), ...
                    reshape(X(:,:,lsImagIndex,local).', ...
                    contract.NumSubcarriers,contract.NumPilots));
                reconstructed = raw/scale;
                results.reconstruction_max_error(index) = ...
                    max(abs(reconstructed(:)-savedRaw(:)));

                truth = complex(Y(:,:,1,local),Y(:,:,2,local));
                ls1 = reshape(savedRaw(:,1),1,contract.NumSubcarriers);
                ls2 = reshape(savedRaw(:,2),1,contract.NumSubcarriers);
                pythonLs = (1-alpha).*ls1+alpha.*ls2;

                matlabDefault = lteULChannelEstimate(ue,pusch,rxGrid);
                matlabDefault = matlabDefault(:,:,1,1)/scale;
                matlabLinear = lteULChannelEstimate(ue,pusch,cec,rxGrid);
                matlabLinear = matlabLinear(:,:,1,1)/scale;

                results.python_linear_ls_nmse(index) = sampleNmse(pythonLs,truth);
                results.matlab_default_nmse(index) = sampleNmse(matlabDefault.',truth);
                results.matlab_linear_1x1_nmse(index) = sampleNmse(matlabLinear.',truth);
                results.seed_id(index) = metadata.seed_id(row);
                results.sample_in_seed(index) = metadata.sample_in_seed(row);

                if mod(index,opts.ProgressEvery) == 0 || index == requested
                    fprintf('%d/%d samples; elapsed %.1f min\n', ...
                        index,requested,toc(started)/60);
                end
            end
        end
        out = out+n;
    end

    results.processed = requested;
    results.python_linear_ls_mean = mean(results.python_linear_ls_nmse);
    results.matlab_default_mean = mean(results.matlab_default_nmse);
    results.matlab_linear_1x1_mean = mean(results.matlab_linear_1x1_nmse);
    results.python_linear_ls_db = 10*log10(results.python_linear_ls_mean);
    results.matlab_default_db = 10*log10(results.matlab_default_mean);
    results.matlab_linear_1x1_db = 10*log10(results.matlab_linear_1x1_mean);
    results.max_reconstruction_error = max(results.reconstruction_max_error);
    outputParent = fileparts(outputFile);
    if strlength(outputParent) > 0 && ~isfolder(outputParent)
        mkdir(outputParent);
    end
    save(outputFile,'results','-v7.3');

    fprintf('\nPython-equivalent linear LS: %.6f dB\n',results.python_linear_ls_db);
    fprintf('MATLAB default estimator:    %.6f dB\n',results.matlab_default_db);
    fprintf('MATLAB linear 1x1:           %.6f dB\n',results.matlab_linear_1x1_db);
    fprintf('Max regenerated-LS error:    %.3g\n',results.max_reconstruction_error);
    fprintf('Saved: %s\n',outputFile);
end

function metadata = readMetadata(file)
    group = h5info(file,'/metadata');
    for i = 1:numel(group.Datasets)
        name = group.Datasets(i).Name;
        metadata.(name) = reshape(h5read(file,"/metadata/"+name),[],1);
    end
end

function ue = atSubframe(ue,absolute)
    ue.NFrame = mod(floor(absolute/10),1024);
    ue.NSubframe = mod(absolute,10);
end

function rxGrid = transmit(ue,grid,channel,noiseVar,stream,ofdm)
    tx = lteSCFDMAModulate(ue,grid);
    [rx,info] = lteFadingChannel(channel,[tx;zeros(512,1)]);
    offset = info.ChannelFilterDelay;
    rx = rx(offset+1:offset+size(tx,1));
    noiseStd = sqrt(noiseVar/(2*double(ofdm.Nfft)));
    rx = rx+noiseStd*(randn(stream,size(rx))+1i*randn(stream,size(rx)));
    rxGrid = lteSCFDMADemodulate(ue,rx);
end

function value = sampleNmse(estimate,truth)
    value = mean(abs(estimate-truth).^2,'all') / ...
        max(mean(abs(truth).^2,'all'),2e-8);
end
