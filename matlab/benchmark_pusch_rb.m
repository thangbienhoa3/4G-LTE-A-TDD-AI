function summary = benchmark_pusch_rb(opts)
%BENCHMARK_PUSCH_RB Paired LS/LMMSE/student benchmark, one contiguous allocation.
% addpath('matlab'); benchmark_pusch_rb();
% Three outputs only: results.mat, summary.csv, rb_comparison.png (Python plot).
    arguments
        opts.RB (1,:) double {mustBeInteger,mustBePositive} = [6 15 25 50 75 100]
        opts.SNRdB (1,:) double = [0 10 20]
        opts.Seeds (1,:) double {mustBeInteger,mustBePositive} = 5000:5019
        opts.Profile (1,1) string {mustBeMember(opts.Profile,["EPA","EVA","ETU"])} = "EVA"
        opts.DopplerHz (1,1) double {mustBeNonnegative} = 70
        opts.Warmup (1,1) double {mustBeInteger,mustBePositive} = 2
        opts.Repeats (1,1) double {mustBeInteger,mustBePositive} = 3
        opts.Output (1,1) string = "artifacts/results/pusch_rb"
        opts.Python (1,1) string = ""
        opts.Experiment (1,1) string {mustBeMember(opts.Experiment,["matched","robustness"])} = "matched"
    end
    root = fileparts(fileparts(mfilename('fullpath')));
    assert(~isempty(opts.RB) && ~isempty(opts.SNRdB) && ~isempty(opts.Seeds));
    assert(numel(unique(opts.RB))==numel(opts.RB) && ...
        numel(unique(opts.SNRdB))==numel(opts.SNRdB),'RB and SNR values must be unique.');
    assert(all(opts.RB<=100 & smoothAllocation(opts.RB)), ...
        'RB must be <=100 and have only 2/3/5 prime factors (LTE DFT sizes).');
    assert(all(isfinite(opts.SNRdB)) && all(opts.SNRdB>=-5 & opts.SNRdB<=30));
    assert(opts.DopplerHz<=300 && numel(unique(opts.Seeds))==numel(opts.Seeds));
    assert(all(opts.Seeds>1000),'Keep test seeds outside declared training/validation 1:1000.');
    if opts.Python=="", opts.Python=fullfile(root,'.venv','Scripts','python.exe'); end
    assert(isfile(opts.Python),'Python environment not found: %s',opts.Python);
    if ~isfolder(opts.Output), mkdir(opts.Output); end
    assert(~isfile(fullfile(opts.Output,'results.mat')), ...
        'Output already has results.mat; select Output to preserve previous results.');
    pe=pyenv;
    if pe.Status=="NotLoaded"
        pyenv('Version',opts.Python,'ExecutionMode','OutOfProcess');
    else
        assert(strcmpi(string(pe.Executable),opts.Python) && pe.ExecutionMode=="OutOfProcess", ...
            'Restart MATLAB with the configured out-of-process Python environment.');
    end
    insert(py.sys.path,int32(0),fullfile(root,'src','deployment'));
    bridge=py.importlib.import_module('pusch_onnx_runtime');
    runtime=bridge.PuschOnnxRuntime(fullfile(root,'artifacts','models', ...
        'openvino_comparison','best_student.onnx'),fullfile(root,'configs','pusch_student_contract.json'));
    ue=lteRMCUL('A3-7','TDD'); pusch=ue.PUSCH; ue=rmfield(ue,'PUSCH');
    ue.TDDConfig=0; ue.TotSubframes=1; ue.NSubframe=3; ue.NFrame=1;
    ue.Shortened=0; pusch.RV=0;
    ofdm=lteSCFDMAInfo(ue);
    ofdm.Nfft=double(ofdm.Nfft); ofdm.SamplingRate=double(ofdm.SamplingRate);
    past=ue; past.NSubframe=2;
    srs=selectSrs(past);
    srsInd=lteSRSIndices(past,srs); srsSeq=lteSRS(past,srs);
    [srsK,srsL]=ind2sub([1200 14],double(srsInd));
    assert(all(srsL==14) && ~isempty(srsInd));
    srsGrid=complex(zeros(1200,14)); srsGrid(srsInd)=srsSeq;
    pastTx=lteSCFDMAModulate(past,srsGrid);
    scenarios=makeScenarios(opts);
    algorithms=["LS","LMMSE","best_student.onnx"];
    if opts.Experiment=="robustness", algorithms=[algorithms,"LMMSE oracle"]; end
    samples=cell(1,numel(scenarios)*numel(opts.RB)*numel(opts.Seeds)*numel(opts.SNRdB)*numel(algorithms));
    directInputs=struct; row=0; checks=struct('NoiselessReceiver',false,'DenseLMMSE',false, ...
        'MatchedOracleParity',false);
    started=tic;
    for scenario=scenarios
    for rb=opts.RB
        first=floor((100-rb)/2); pusch.PRBSet=(first:first+rb-1).';
        k=12*rb; carriers=(12*first+1:12*(first+rb)).';
        dmrsInd=ltePUSCHDRSIndices(ue,pusch); dmrsSeq=ltePUSCHDRS(ue,pusch);
        dataInd=ltePUSCHIndices(ue,pusch);
        [dataK,dataL]=ind2sub([1200 14],double(dataInd));
        localData=sub2ind([k 14],dataK-carriers(1)+1,dataL);
        tbSize=lteTBS(rb,6); % Fixed QPSK + I_TBS=6 across allocations.
        useSrs=find(srsK>=carriers(1) & srsK<=carriers(end));
        for seed=opts.Seeds
            stream=RandStream('mt19937ar','Seed',1000000+seed);
            bits=randi(stream,[0 1],tbSize,1);
            cw=lteULSCH(ue,pusch,bits);
            grid=complex(zeros(1200,14));
            grid(dataInd)=ltePUSCH(ue,pusch,cw); grid(dmrsInd)=dmrsSeq;
            tx=lteSCFDMAModulate(ue,grid);
            channel=struct('Seed',seed,'DelayProfile',char(scenario.TrueProfile), ...
                'DopplerFreq',scenario.TrueDopplerHz,'NRxAnts',1,'MIMOCorrelation','Low', ...
                'NormalizeTxAnts','On','NormalizePathGains','On','InitPhase','Random', ...
                'ModelType','GMEDS','NTerms',16,'SamplingRate',ofdm.SamplingRate,'InitTime',.013);
            [clean,info]=passChannel(ue,tx,channel);
            truth=lteULPerfectChannelEstimate(ue,channel,info.ChannelFilterDelay);
            truth=reshape(truth,1200,14); truth=truth(carriers,:);
            channel.InitTime=.012;
            cleanPast=passChannel(past,pastTx,channel);
            noise=(randn(stream,size(tx))+1i*randn(stream,size(tx)))/sqrt(2*ofdm.Nfft);
            noisePast=(randn(stream,size(pastTx))+1i*randn(stream,size(pastTx)))/sqrt(2*ofdm.Nfft);
            if seed==opts.Seeds(1)
                % EPA wiring check: ETU can exceed normal CP and contain residual ISI.
                static=channel; static.DelayProfile='EPA'; static.DopplerFreq=0; static.InitTime=.013;
                [r0,i0]=passChannel(ue,tx,static);
                g0=lteSCFDMADemodulate(ue,r0);
                hp=reshape(g0(dmrsInd)./dmrsSeq,k,2); h0=linearLS(hp);
                ht=lteULPerfectChannelEstimate(ue,static,i0.ChannelFilterDelay);
                ht=reshape(ht,1200,14); ht=ht(carriers,:);
                assert(norm(h0(:)-ht(:))/norm(ht(:))<1e-4,'Static LS/truth mismatch.');
                [b0,c0]=decode(ue,pusch,tbSize,g0(dataInd),h0(localData),1e-10);
                assert(c0==0 && isequal(b0,bits),'Noiseless receiver check failed.');
                checks.NoiselessReceiver=true;
                assumed=channel; assumed.DelayProfile=char(scenario.AssumedProfile);
                assumed.DopplerFreq=scenario.AssumedDopplerHz;
                [~,assumedInfo]=lteFadingChannel(assumed,zeros(512,1));
                plan=lmmsePlan(carriers,srsK(useSrs),abs(srsSeq(useSrs)).^2, ...
                    assumedInfo,ofdm,scenario.AssumedDopplerHz,opts.SNRdB+scenario.SNRBiasDb);
                oraclePlan=lmmsePlan(carriers,srsK(useSrs),abs(srsSeq(useSrs)).^2, ...
                    info,ofdm,scenario.TrueDopplerHz,opts.SNRdB);
                checks.DenseLMMSE=checkDenseLmmse(plan) && checkDenseLmmse(oraclePlan);
                if scenario.Name=="Matched"
                    for n=1:numel(opts.SNRdB)
                        assert(norm(plan.Weights{n}-oraclePlan.Weights{n},'fro')<1e-9);
                    end
                    checks.MatchedOracleParity=true;
                end
            end
            for snrIndex=1:numel(opts.SNRdB)
                snr=opts.SNRdB(snrIndex); variance=10^(-snr/10);
                estimatedSnr=snr+scenario.SNRBiasDb;
                estimatedVariance=10^(-estimatedSnr/10);
                rx=lteSCFDMADemodulate(ue,clean+sqrt(variance)*noise);
                rxPast=lteSCFDMADemodulate(past,cleanPast+sqrt(variance)*noisePast);
                hp=reshape(rx(dmrsInd)./dmrsSeq,k,2);
                hs=rxPast(srsInd)./srsSeq;
                query=min(max(carriers,min(srsK)),max(srsK));
                hsFeature=interp1(double(srsK),hs,double(query),'linear');
                obs=[hp(:);hs(useSrs)];
                estimators={@() linearLS(hp),@() applyLmmse(plan,obs,snrIndex), ...
                    @() student(runtime,hp,hsFeature,estimatedSnr,scenario.AssumedDopplerHz)};
                if opts.Experiment=="robustness"
                    estimators{4}=@() applyLmmse(oraclePlan,obs,snrIndex);
                end
                key=sprintf('rb%d',rb);
                if ~isfield(directInputs,key)
                    directInputs.(key)=studentFeatures(hp,hsFeature,estimatedSnr,scenario.AssumedDopplerHz);
                end
                % Warm every estimator before rotating timing order.
                for a=1:numel(algorithms)
                    for w=1:opts.Warmup, estimators{a}(); end
                end
                order=circshift(1:numel(algorithms),mod(seed+snrIndex,numel(algorithms)));
                for a=order
                    decodeVariance=estimatedVariance;
                    if algorithms(a)=="LMMSE oracle", decodeVariance=variance; end
                    estimatorTimes=zeros(opts.Repeats,1); receiverTimes=estimatorTimes;
                    for repeat=1:opts.Repeats
                        t=tic; h=estimators{a}(); estimatorTimes(repeat)=toc(t)*1e6;
                        [decoded,crc]=decode(ue,pusch,tbSize,rx(dataInd),h(localData),decodeVariance);
                        receiverTimes(repeat)=toc(t)*1e6;
                    end
                    assert(isequal(size(h),[k 14]) && all(isfinite(h),'all'));
                    nmse=sum(abs(h(localData)-truth(localData)).^2)/sum(abs(truth(localData)).^2);
                    row=row+1;
                    samples{row}=struct('Scenario',scenario.Name,'TrueProfile',scenario.TrueProfile, ...
                        'TrueDopplerHz',scenario.TrueDopplerHz,'AssumedProfile',scenario.AssumedProfile, ...
                        'AssumedDopplerHz',scenario.AssumedDopplerHz,'SNRBiasDb',scenario.SNRBiasDb, ...
                        'RB',rb,'SNRdB',snr,'Seed',seed,'Algorithm',algorithms(a), ...
                        'NMSE',nmse,'BitErrors',sum(decoded~=bits),'BlockError',double(crc~=0), ...
                        'TBSize',tbSize,'EstimatorUs',mean(estimatorTimes),'LatencyUs',mean(receiverTimes));
                end
            end
            fprintf('%s RB=%d seed=%d (%d/%d), elapsed %.1fs\n',scenario.Name,rb,seed, ...
                find(opts.Seeds==seed),numel(opts.Seeds),toc(started));
        end
    end
    end
    trials=struct2table([samples{:}]); summary=summarize(trials);
    provenance=struct('CellRB',100,'Allocation','centered contiguous, no hopping', ...
        'Profile',opts.Profile,'DopplerHz',opts.DopplerHz,'SrsAgeMs',1, ...
        'ModelContract',string(runtime.contract_json()),'SeedLineage','declared_unverified', ...
        'MatlabVersion',version,'Python',opts.Python,'ElapsedSeconds',toc(started), ...
        'LMMSESetup','covariance/factorization cached per RB/SNR, excluded from latency', ...
        'GoodputDurationMs',1,'Scenarios',scenarios,'Checks',checks, ...
        'MetadataPolicy','LS/LMMSE/student share assumed noise; student shares assumed Doppler. Oracle uses true statistics.');
    save(fullfile(opts.Output,'results.mat'),'opts','trials','summary','provenance','directInputs');
    writetable(summary,fullfile(opts.Output,'summary.csv'));
    disp(summary(:,{'RB','SNRdB','Algorithm','NMSEDb','BLER','EstimatorUs'}));
    fprintf('Saved %s. Render using src/deployment/plot_pusch_results.py.\n',opts.Output);
end

function scenarios=makeScenarios(opts)
    if opts.Experiment=="matched"
        names="Matched"; actual=opts.Profile; fd=opts.DopplerHz;
        assumed=opts.Profile; assumedFd=opts.DopplerHz; bias=0;
    else
        names=["Matched","Noise+6dB","Doppler stale","PDP narrow","PDP shift","Joint stale"];
        actual=["EVA","EVA","EVA","EVA","ETU","ETU"];
        fd=[70 70 300 70 70 300];
        assumed=["EVA","EVA","EVA","EPA","EVA","EVA"];
        assumedFd=[70 70 70 70 70 70]; bias=[0 6 0 0 0 6];
        assert(all(opts.SNRdB+max(bias)<=30),'Biased SNR must remain within model feature bounds.');
    end
    scenarios=struct('Name',cellstr(names),'TrueProfile',cellstr(actual), ...
        'TrueDopplerHz',num2cell(fd),'AssumedProfile',cellstr(assumed), ...
        'AssumedDopplerHz',num2cell(assumedFd),'SNRBiasDb',num2cell(bias));
    % Store names as strings for consistent table filtering and comparisons.
    for n=1:numel(scenarios)
        scenarios(n).Name=string(scenarios(n).Name);
        scenarios(n).TrueProfile=string(scenarios(n).TrueProfile);
        scenarios(n).AssumedProfile=string(scenarios(n).AssumedProfile);
    end
end

function valid=smoothAllocation(rb)
    for p=[2 3 5]
        while any(mod(rb,p)==0), idx=mod(rb,p)==0; rb(idx)=rb(idx)/p; end
    end
    valid=rb==1;
end

function srs=selectSrs(ue)
    srs=struct('BWConfig',0,'BW',0,'HoppingBW',0,'FreqPosition',0,'TxComb',0, ...
        'CyclicShift',0,'SeqGroup',0,'SeqIdx',0,'NTxAnts',1,'OffsetIdx',0);
    for cellConfig=0:13
        srs.SubframeConfig=cellConfig; info=lteSRSInfo(ue,srs);
        next=ue; next.NSubframe=3; nextInfo=lteSRSInfo(next,srs);
        if ~info.IsSRSSubframe || nextInfo.IsSRSSubframe, continue; end
        for ueConfig=10:24
            srs.ConfigIdx=ueConfig;
            if ~isempty(lteSRSIndices(ue,srs)), return; end
        end
    end
    error('No SRS schedule at sf2 with unshortened sf3.');
end

function [rx,info]=passChannel(~,tx,channel)
    [rx,info]=lteFadingChannel(channel,[tx;zeros(512,1)]);
    rx=rx(info.ChannelFilterDelay+1:info.ChannelFilterDelay+numel(tx));
end

function h=linearLS(hp)
    alpha=min(max(((1:14)-4)/7,0),1);
    h=hp(:,1).*(1-alpha)+hp(:,2).*alpha;
end

function h=student(runtime,hp,hs,snr,doppler)
    [x,scale]=studentFeatures(hp,hs,snr,doppler); k=size(hp,1);
    flat=runtime.infer_flat(py.numpy.array(x(:).',pyargs('dtype','float32')),int32(k));
    y=reshape(single(py.array.array('f',flat)),14,k,2);
    h=double(complex(y(:,:,1).',y(:,:,2).'))*scale;
end

function [x,scale]=studentFeatures(hp,hs,snr,doppler)
    k=size(hp,1); scale=max(sqrt(mean(abs(hp(:)).^2)),1e-8);
    x=zeros(2,k,7,'single'); hp=hp/scale; hs=hs/scale;
    x(:,:,1)=real(hp).'; x(:,:,2)=imag(hp).';
    x(:,:,3)=repmat(real(hs).',2,1); x(:,:,4)=repmat(imag(hs).',2,1);
    x(:,:,5)=(snr+5)/35; x(:,:,6)=doppler/300; x(:,:,7)=0;
end

function plan=lmmsePlan(carriers,srsK,srsPower,info,ofdm,doppler,snrs)
    % WSSUS PDP x Jakes time covariance, represented by a thin factor.
    powers=10.^(double(info.AveragePathGaindB(:))/10); powers=powers/sum(powers);
    delays=double(info.PathSampleDelays(:))/ofdm.SamplingRate;
    f=exp(-2i*pi*(double(carriers)-1)*15000*delays.').*sqrt(powers).';
    cp=double(ofdm.CyclicPrefixLengths(:));
    starts=[0;cumsum(ofdm.Nfft+cp(1:end-1))];
    times=(starts+cp+ofdm.Nfft/2)/ofdm.SamplingRate;
    times=[times(14)-.001;times];
    rt=besselj(0,2*pi*doppler*abs(times-times.'));
    [v,d]=eig((rt+rt')/2,'vector'); keep=d>max(d)*1e-10;
    timeFactor=v(:,keep).*sqrt(d(keep)).';
    localSrs=srsK-carriers(1)+1;
    obsF=[f;f;f(localSrs,:)];
    obsT=[repmat(timeFactor(5,:),numel(carriers),1); ...
          repmat(timeFactor(12,:),numel(carriers),1);repmat(timeFactor(1,:),numel(srsK),1)];
    a=zeros(size(obsF,1),size(f,2)*size(timeFactor,2));
    for j=1:size(timeFactor,2)
        a(:,(j-1)*size(f,2)+(1:size(f,2)))=obsF.*obsT(:,j);
    end
    relativeVariance=[ones(2*numel(carriers),1);1./srsPower(:)];
    plan=struct('F',f,'T',timeFactor(2:end,:),'A',a, ...
        'RelativeVariance',relativeVariance,'Weights',{{}});
    for n=1:numel(snrs)
        variance=10^(-snrs(n)/10)*relativeVariance;
        weighted=a'./variance.';
        normal=eye(size(a,2))+weighted*a;
        normal=(normal+normal')/2; % Remove roundoff imaginary diagonal.
        r=chol(normal);
        plan.Weights{n}=r\(r'\weighted);
    end
end

function h=applyLmmse(plan,obs,n)
    coefficients=reshape(plan.Weights{n}*obs,size(plan.F,2),size(plan.T,2));
    h=plan.F*coefficients*plan.T.';
end

function ok=checkDenseLmmse(plan)
    % Independent dense Wiener solve on a small observation subset.
    idx=unique(round(linspace(1,size(plan.A,1),24))); a=plan.A(idx,:);
    noise=.1*plan.RelativeVariance(idx); y=sin((1:numel(idx)).')+1i*cos((1:numel(idx)).');
    dense=a' *((a*a'+diag(noise))\y);
    thin=(eye(size(a,2))+(a'./noise.')*a)\((a'./noise.')*y);
    ok=norm(dense-thin)/max(norm(dense),eps)<1e-8;
    assert(ok,'Low-rank LMMSE differs from dense Wiener solution.');
end

function [bits,crc]=decode(ue,pusch,tbSize,received,h,variance)
    llr=ltePUSCHDecode(ue,pusch,received,reshape(h,[],1,1),variance);
    [bits,crc]=lteULSCHDecode(ue,pusch,tbSize,llr);
    if iscell(bits), bits=bits{1}; end
    bits=double(bits(:)); crc=double(crc);
end

function result=summarize(trials)
    result={}; n=0;
    algorithms=unique(trials.Algorithm,'stable').';
    scenarios=unique(trials.Scenario,'stable').';
    for scenario=scenarios
    for rb=unique(trials.RB).'
        for snr=unique(trials.SNRdB).'
            for algorithm=algorithms
                t=trials(trials.Scenario==scenario & trials.RB==rb & trials.SNRdB==snr & trials.Algorithm==algorithm,:);
                count=height(t); failures=sum(t.BlockError);
                lo=0; hi=1;
                if failures>0, lo=betaincinv(.025,failures,count-failures+1); end
                if failures<count, hi=betaincinv(.975,failures+1,count-failures); end
                n=n+1;
                wins=0; losses=0; pairedP=1;
                if algorithm=="LMMSE"
                    ai=trials(trials.Scenario==scenario & trials.RB==rb & trials.SNRdB==snr ...
                        & trials.Algorithm=="best_student.onnx",:);
                    t=sortrows(t,'Seed'); ai=sortrows(ai,'Seed'); assert(isequal(t.Seed,ai.Seed));
                    wins=sum(ai.BlockError==0 & t.BlockError==1);
                    losses=sum(ai.BlockError==1 & t.BlockError==0); discordant=wins+losses;
                    if discordant>0
                        pairedP=min(1,2*betainc(.5,discordant-min(wins,losses),min(wins,losses)+1));
                    end
                end
                result{n}=struct('Scenario',scenario,'TrueProfile',t.TrueProfile(1), ...
                    'TrueDopplerHz',t.TrueDopplerHz(1),'AssumedProfile',t.AssumedProfile(1), ...
                    'AssumedDopplerHz',t.AssumedDopplerHz(1),'SNRBiasDb',t.SNRBiasDb(1), ...
                    'RB',rb,'Subcarriers',12*rb,'SNRdB',snr,'Algorithm',algorithm, ...
                    'NumTrials',count,'TBSize',t.TBSize(1),'NMSEDb',10*log10(mean(t.NMSE)), ...
                    'BER',sum(t.BitErrors)/sum(t.TBSize),'BlockErrors',failures,'BLER',failures/count, ...
                    'BLERCILow',lo,'BLERCIHigh',hi,'ActiveGoodputMbps',(1-failures/count)*t.TBSize(1)/1000, ...
                    'EstimatorUs',mean(t.EstimatorUs),'EstimatorP50Us',median(t.EstimatorUs), ...
                    'EstimatorP95Us',prctile(t.EstimatorUs,95),'LatencyUs',mean(t.LatencyUs), ...
                    'StudentBetterBlocks',wins,'LMMSEBetterBlocks',losses,'PairedP',pairedP, ...
                    'PairedPBonferroni',min(1,pairedP*numel(scenarios)*numel(unique(trials.RB))*numel(unique(trials.SNRdB))));
            end
        end
    end
    end
    result=struct2table([result{:}]);
end
