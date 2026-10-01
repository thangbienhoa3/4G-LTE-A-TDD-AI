function report = run_best_pt_3gpp_test_suite(weightsFile, opts)
%RUN_BEST_PT_3GPP_TEST_SUITE Independent, scenario-based best.pt evaluation.
%
% This is an estimator test, not a 3GPP conformance claim. It creates fresh
% waveforms online and never reads train/validation/test HDF5 shards.
%
% Standard run (3,720 realizations with the default 10 trials/point):
%   report = run_best_pt_3gpp_test_suite("artifacts/models/best_pt_matlab.mat");
%
% Fast verification of plumbing, all canonical environments and OOD paths:
%   report = run_best_pt_3gpp_test_suite( ...
%       "artifacts/models/best_pt_matlab.mat",Preset="smoke");
%
% Publication run (100 independent realizations at every point):
%   report = run_best_pt_3gpp_test_suite( ...
%       "artifacts/models/best_pt_matlab.mat", ...
%       Preset="full",OutputDir="artifacts/results/3gpp_suite_full");
%
% Canonical propagation conditions are AWGN/static, EPA5, EVA5, EVA70,
% ETU70 and ETU300. The last four test categories deliberately go outside
% the checkpoint's training grid and are labeled engineering stress tests.

    arguments
        weightsFile (1,1) string = "artifacts/models/best_pt_matlab.mat"
        opts.Preset (1,1) string {mustBeMember(opts.Preset,["smoke","standard","full"])} = "standard"
        opts.TrialsPerPoint (1,1) double {mustBeInteger,mustBeNonnegative} = 0
        opts.Seed (1,1) double {mustBeInteger,mustBePositive} = 100001
        opts.OutputDir (1,1) string = "artifacts/results/3gpp_suite"
        opts.FigureVisible (1,1) string {mustBeMember(opts.FigureVisible,["on","off"])} = "off"
        opts.ProgressEvery (1,1) double {mustBeInteger,mustBePositive} = 25
    end

    assert(isfile(weightsFile),'Missing exported checkpoint: %s',weightsFile);
    assert(opts.Seed > 1000, ...
        'Evaluation seed namespace must be disjoint from generator seeds 1:1000.');
    if opts.TrialsPerPoint == 0
        trials = struct('smoke',1,'standard',10,'full',100).(opts.Preset);
    else
        trials = opts.TrialsPerPoint;
    end
    if ~isfolder(opts.OutputDir), mkdir(opts.OutputDir); end

    cases = buildCases(opts.Preset);
    pointsPerTrial = sum(arrayfun( ...
        @(x) numel(x.SNRdB)*numel(x.SrsAgeMs),cases));
    expectedPoints = struct('smoke',35,'standard',372,'full',372).(opts.Preset);
    assert(pointsPerTrial == expectedPoints, ...
        ['Internal test-matrix regression: preset %s has %d points/trial; ' ...
         'expected %d. Update the documented test plan deliberately before ' ...
         'changing this guard.'],opts.Preset,pointsPerTrial,expectedPoints);
    planned = pointsPerTrial*trials;
    assert(opts.Seed+planned-1 < 2^31-1,'Requested fading seed range is too large.');
    fprintf('Running %d cases, %d fresh realizations, seeds %d:%d.\n', ...
        numel(cases),planned,opts.Seed,opts.Seed+planned-1);

    plan = expandPlan(cases,trials,opts.Seed);
    one = evaluate_online_3gpp(weightsFile,Plan=plan(:,{ ...
        'Profile','SNR_dB','Doppler_Hz','SRS_Age_ms','Trial','Seed'}), ...
        SavePlots=false,SaveResults=false,ProgressEvery=opts.ProgressEvery);
    allSamples = one.samples;
    allSamples.CaseID = plan.CaseID;
    allSamples.Category = plan.Category;
    allSamples.Environment = plan.Environment;
    allSamples.StandardsBased = plan.StandardsBased;
    methodCount = numel(one.methods);
    allLong = one.long;
    allLong.CaseID = repelem(plan.CaseID,methodCount);
    allLong.Category = repelem(plan.Category,methodCount);
    allLong.Environment = repelem(plan.Environment,methodCount);
    allLong.StandardsBased = repelem(plan.StandardsBased,methodCount);
    allLong.InTrainingDomain = allLong.SNR_dB >= -5 & ...
        allLong.SNR_dB <= 30 & allLong.Doppler_Hz <= 300 & ...
        ismember(allLong.SRS_Age_ms,[1 2 5 10]) & ...
        allLong.Profile ~= "AWGN";
    nextSeed = opts.Seed+height(plan);

    assert(height(allSamples) == planned,'Executed realization count differs from plan.');
    assert(numel(unique(allSamples.Seed)) == height(allSamples), ...
        'A test seed was reused.');
    assert(~any(ismember(double(allSamples.Seed),1:1000)), ...
        'Evaluation seed overlaps the known data-generator seed namespace.');

    summary = summarizeConditions(allLong);
    diagnostics = compareAgainstBaselines(summary);
    figures = createEnvironmentPlots(allLong,opts.OutputDir,opts.FigureVisible);

    report = struct;
    report.title = "Independent best.pt LTE channel-estimator test suite";
    report.created = datetime('now','TimeZone','local');
    report.matlab_version = version;
    report.weights_file = weightsFile;
    report.preset = opts.Preset;
    report.trials_per_point = trials;
    report.seed_range = uint32([opts.Seed nextSeed-1]);
    report.independence_statement = [ ...
        "No stored training/validation/test examples are loaded. ", ...
        "Every waveform is generated online from a disjoint seed namespace. ", ...
        "The evaluator uses LTE Toolbox like the training generator, but uses ", ...
        "32 GMEDS oscillators instead of 16; this is data-independent, not a ", ...
        "fully independent channel implementation."];
    report.metric_definition = [ ...
        "Per realization: MSE=mean(abs(Hhat-H).^2); ", ...
        "NMSE=MSE/max(mean(abs(H).^2),2e-8). Summary dB is ", ...
        "10*log10(mean(per-realization NMSE))."];
    report.diagnostic_rule = [ ...
        "A model-quality flag is raised when neural mean NMSE is >0.5 dB ", ...
        "worse than the best non-neural baseline at the identical condition. ", ...
        "This is an engineering regression rule, not a 3GPP limit."];
    report.scope_limit = [ ...
        "Checkpoint contract is fixed to SISO, 100 RB, normal CP, full-band ", ...
        "allocation and 14 symbols. MIMO, other bandwidths, partial allocation ", ...
        "and extended CP are unsupported-contract tests and require retraining."];
    report.cases = cases;
    report.case_manifest = casesToTable(cases);
    report.samples = allSamples;
    report.long = allLong;
    report.summary = summary;
    report.diagnostics = diagnostics;
    report.figure_files = figures;
    report.sources = sourceTable();

    matFile = fullfile(opts.OutputDir,"best_pt_3gpp_suite_results.mat");
    save(matFile,'report','-v7.3');
    writetable(summary,fullfile(opts.OutputDir,"condition_summary.csv"));
    writetable(diagnostics,fullfile(opts.OutputDir,"diagnostics.csv"));
    writetable(report.case_manifest,fullfile(opts.OutputDir,"test_case_manifest.csv"));
    fprintf('\nSaved suite results to %s\n',matFile);
    fprintf('Diagnostic flags: %d of %d evaluated conditions.\n', ...
        nnz(diagnostics.Flag),height(diagnostics));
end

function plan = expandPlan(cases,trials,firstSeed)
    plan = table;
    nextSeed = firstSeed;
    for c = 1:numel(cases)
        item = cases(c);
        [s,a,t] = ndgrid(item.SNRdB,item.SrsAgeMs,1:trials);
        n = numel(s);
        block = table(repmat(item.Profile,n,1),double(s(:)), ...
            repmat(double(item.DopplerHz),n,1),double(a(:)),uint32(t(:)), ...
            uint32((nextSeed:nextSeed+n-1).'),repmat(item.ID,n,1), ...
            repmat(item.Category,n,1),repmat(item.Environment,n,1), ...
            repmat(item.StandardsBased,n,1), ...
            'VariableNames',{'Profile','SNR_dB','Doppler_Hz','SRS_Age_ms', ...
            'Trial','Seed','CaseID','Category','Environment','StandardsBased'});
        plan = [plan;block]; %#ok<AGROW>
        nextSeed = nextSeed+n;
    end
end

function cases = buildCases(preset)
    environments = [ ...
        struct('Name',"AWGN-static",'Profile',"AWGN",'Doppler',0); ...
        struct('Name',"EPA5",'Profile',"EPA",'Doppler',5); ...
        struct('Name',"EVA5",'Profile',"EVA",'Doppler',5); ...
        struct('Name',"EVA70",'Profile',"EVA",'Doppler',70); ...
        struct('Name',"ETU70",'Profile',"ETU",'Doppler',70); ...
        struct('Name',"ETU300",'Profile',"ETU",'Doppler',300)];
    if preset == "smoke"
        canonicalSnr = 10; canonicalAge = 1;
        interpolationSnr = 2.5; interpolationAge = 5;
        extremeSnr = [-15 40]; extremeAge = 10;
        staleSnr = 10; staleAge = 20;
    else
        canonicalSnr = -5:5:30; canonicalAge = [1 2 5 10];
        interpolationSnr = -2.5:5:27.5; interpolationAge = [2 5];
        extremeSnr = [-15 -10 35 40]; extremeAge = [1 10];
        staleSnr = [-5 10 30]; staleAge = [20 50];
    end
    template = struct('ID',"",'Category',"",'Environment',"", ...
        'Profile',"",'DopplerHz',0,'SNRdB',[],'SrsAgeMs',[], ...
        'StandardsBased',false,'Purpose',"");
    cases = repmat(template,0,1);

    for k = 1:numel(environments)
        e = environments(k);
        cases(end+1) = makeCase("canonical_"+lower(e.Name),"canonical",e, ...
            canonicalSnr,canonicalAge,true, ...
            "3GPP/MathWorks propagation condition; full trained SNR/age grid."); %#ok<AGROW>
        cases(end+1) = makeCase("interpolation_"+lower(e.Name),"interpolation",e, ...
            interpolationSnr,interpolationAge,true, ...
            "Unseen half-step SNR values within the trained numeric range."); %#ok<AGROW>
        cases(end+1) = makeCase("snr_extreme_"+lower(e.Name),"stress_snr",e, ...
            extremeSnr,extremeAge,false, ...
            "Very low/high SNR outside the checkpoint training range."); %#ok<AGROW>
        if e.Profile ~= "AWGN"
            cases(end+1) = makeCase("stale_srs_"+lower(e.Name),"stress_age",e, ...
                staleSnr,staleAge,false, ...
                "SRS age beyond the trained maximum of 10 ms."); %#ok<AGROW>
        end
    end

    mobility = [ ...
        struct('Name',"EPA500",'Profile',"EPA",'Doppler',500); ...
        struct('Name',"EVA500",'Profile',"EVA",'Doppler',500); ...
        struct('Name',"ETU1000",'Profile',"ETU",'Doppler',1000)];
    if preset == "smoke", mobilitySnr = 10; else, mobilitySnr = [-5 10 30]; end
    for k = 1:numel(mobility)
        e = mobility(k);
        cases(end+1) = makeCase("mobility_extreme_"+lower(e.Name), ...
            "stress_mobility",e,mobilitySnr,[1 10],false, ...
            "3GPP delay profile with non-canonical Doppler beyond training."); %#ok<AGROW>
    end
end

function item = makeCase(id,category,environment,snr,age,standardsBased,purpose)
    item = struct('ID',regexprep(id,'[^a-zA-Z0-9_]','_'), ...
        'Category',string(category),'Environment',environment.Name, ...
        'Profile',environment.Profile,'DopplerHz',environment.Doppler, ...
        'SNRdB',double(snr),'SrsAgeMs',double(age), ...
        'StandardsBased',logical(standardsBased),'Purpose',string(purpose));
end

function summary = summarizeConditions(long)
    keys = {'CaseID','Category','Environment','StandardsBased', ...
        'InTrainingDomain','Profile','Doppler_Hz','SNR_dB','SRS_Age_ms','Method'};
    [group,caseId,category,environment,standardsBased,inDomain,profile, ...
        doppler,snr,age,method] = findgroups(long.CaseID,long.Category, ...
        long.Environment,long.StandardsBased,long.InTrainingDomain, ...
        long.Profile,long.Doppler_Hz,long.SNR_dB,long.SRS_Age_ms,long.Method);
    count = splitapply(@numel,long.NMSE,group);
    meanMse = splitapply(@mean,long.MSE,group);
    meanNmse = splitapply(@mean,long.NMSE,group);
    medianNmse = splitapply(@median,long.NMSE,group);
    p95Nmse = splitapply(@percentile95,long.NMSE,group);
    ci = splitapply(@meanConfidenceInterval,long.NMSE,group);
    summary = table(caseId,category,environment,standardsBased,inDomain, ...
        profile,doppler,snr,age,method,count,meanMse,meanNmse, ...
        10*log10(max(meanNmse,1e-12)),medianNmse,p95Nmse,ci(:,1),ci(:,2), ...
        'VariableNames',[keys,{'Count','Mean_MSE','Mean_NMSE','Mean_NMSE_dB', ...
        'Median_NMSE','P95_NMSE','Mean_NMSE_CI95_Low','Mean_NMSE_CI95_High'}]);
    summary = sortrows(summary,keys);
end

function manifest = casesToTable(cases)
    id = string({cases.ID}).';
    category = string({cases.Category}).';
    environment = string({cases.Environment}).';
    profile = string({cases.Profile}).';
    dopplerHz = reshape([cases.DopplerHz],[],1);
    snrDb = arrayfun(@(x) join(string(x.SNRdB),","),cases).';
    srsAgeMs = arrayfun(@(x) join(string(x.SrsAgeMs),","),cases).';
    standardsBased = reshape([cases.StandardsBased],[],1);
    purpose = string({cases.Purpose}).';
    manifest = table(id,category,environment,profile,dopplerHz,snrDb, ...
        srsAgeMs,standardsBased,purpose, ...
        'VariableNames',{'CaseID','Category','Environment','Profile', ...
        'Doppler_Hz','SNR_dB','SRS_Age_ms','StandardsBased','Purpose'});
end

function diagnostics = compareAgainstBaselines(summary)
    conditions = unique(summary(:,1:9),'rows','stable');
    n = height(conditions);
    neural = nan(n,1); bestBaseline = nan(n,1); bestMethod = strings(n,1);
    gapDb = nan(n,1); flag = false(n,1); reason = strings(n,1);
    for k = 1:n
        mask = true(height(summary),1);
        for c = 1:9
            mask = mask & equalColumn(summary{:,c},conditions{k,c});
        end
        rows = summary(mask,:);
        neuralRow = rows.Method == "Neural best.pt";
        baselineRows = ~neuralRow;
        if nnz(neuralRow) ~= 1 || ~any(baselineRows)
            flag(k) = true; reason(k) = "missing method result"; continue;
        end
        neural(k) = rows.Mean_NMSE(neuralRow);
        [bestBaseline(k),index] = min(rows.Mean_NMSE(baselineRows));
        names = rows.Method(baselineRows); bestMethod(k) = names(index);
        gapDb(k) = 10*log10(max(neural(k),1e-12)/max(bestBaseline(k),1e-12));
        if ~isfinite(neural(k))
            flag(k) = true; reason(k) = "non-finite neural metric";
        elseif gapDb(k) > 0.5
            flag(k) = true; reason(k) = "neural NMSE > best baseline by 0.5 dB";
        else
            reason(k) = "ok";
        end
    end
    diagnostics = [conditions table(neural,bestBaseline,bestMethod,gapDb,flag,reason, ...
        'VariableNames',{'Neural_Mean_NMSE','Best_Baseline_Mean_NMSE', ...
        'Best_Baseline_Method','Neural_Gap_dB','Flag','Reason'})];
end

function mask = equalColumn(left,right)
    if iscell(left), mask = cellfun(@(x) isequal(x,right),left);
    elseif isstring(left) || iscategorical(left), mask = left == right;
    else, mask = left == right;
    end
end

function files = createEnvironmentPlots(long,outputDir,visible)
    canonical = long(long.Category == "canonical",:);
    environments = unique(canonical.Environment,'stable');
    methods = unique(canonical.Method,'stable');
    colors = lines(numel(methods)); markers = {'o','s','^','d','v','>'};
    files = strings(0,1);
    for e = 1:numel(environments)
        rows = canonical(canonical.Environment == environments(e),:);
        [g,snr,method] = findgroups(rows.SNR_dB,rows.Method);
        meanMse = splitapply(@mean,rows.MSE,g);
        meanNmse = splitapply(@mean,rows.NMSE,g);
        plotData = table(snr,method,meanMse,meanNmse);
        fig = figure('Visible',char(visible),'Color','w', ...
            'Name',char(environments(e)+" channel-estimator errors"));
        layout = tiledlayout(fig,1,2,'TileSpacing','compact','Padding','compact');
        ax1 = nexttile(layout); hold(ax1,'on'); grid(ax1,'on');
        ax2 = nexttile(layout); hold(ax2,'on'); grid(ax2,'on');
        for m = 1:numel(methods)
            data = sortrows(plotData(plotData.method == methods(m),:),'snr');
            style = {'LineWidth',1.6,'Color',colors(m,:), ...
                'Marker',markers{mod(m-1,numel(markers))+1}, ...
                'DisplayName',char(methods(m))};
            plot(ax1,data.snr,10*log10(max(data.meanNmse,1e-12)),style{:});
            semilogy(ax2,data.snr,max(data.meanMse,1e-12),style{:});
        end
        xlabel(ax1,'SNR (dB)'); ylabel(ax1,'Mean NMSE (dB)');
        xlabel(ax2,'SNR (dB)'); ylabel(ax2,'Mean MSE');
        title(ax1,'Normalized error'); title(ax2,'Absolute error');
        legend(ax1,'Location','best'); legend(ax2,'Location','best');
        title(layout,environments(e)+" — canonical sweep, averaged over SRS ages");
        filename = fullfile(outputDir,regexprep(lower(environments(e)), ...
            '[^a-z0-9]+','_')+"_mse_nmse.png");
        exportgraphics(fig,filename,'Resolution',220); close(fig);
        files(end+1,1) = filename; %#ok<AGROW>
    end

    neural = canonical(canonical.Method == "Neural best.pt",:);
    fig = figure('Visible',char(visible),'Color','w','Name','best.pt overview');
    layout = tiledlayout(fig,'flow','TileSpacing','compact','Padding','compact');
    for e = 1:numel(environments)
        ax = nexttile(layout); hold(ax,'on'); grid(ax,'on');
        rows = neural(neural.Environment == environments(e),:);
        ages = unique(rows.SRS_Age_ms);
        for a = 1:numel(ages)
            selected = rows(rows.SRS_Age_ms == ages(a),:);
            [g,snr] = findgroups(selected.SNR_dB);
            value = splitapply(@mean,selected.NMSE,g);
            [snr,order] = sort(snr); value = value(order);
            plot(ax,snr,10*log10(max(value,1e-12)),'-o','LineWidth',1.3, ...
                'DisplayName',sprintf('SRS age %g ms',ages(a)));
        end
        title(ax,environments(e)); xlabel(ax,'SNR (dB)'); ylabel(ax,'NMSE (dB)');
        legend(ax,'Location','best');
    end
    title(layout,'best.pt across 3GPP propagation environments');
    filename = fullfile(outputDir,"best_pt_environment_overview.png");
    exportgraphics(fig,filename,'Resolution',220); close(fig);
    files(end+1,1) = filename;
end

function value = percentile95(values)
    values = sort(values(:));
    position = 1+0.95*(numel(values)-1);
    lo = floor(position); hi = ceil(position);
    value = values(lo)+(position-lo)*(values(hi)-values(lo));
end

function interval = meanConfidenceInterval(values)
    values = values(:); n = numel(values);
    if n < 2
        interval = [NaN NaN]; return;
    end
    % Normal CI over independent channel realizations. Raw samples remain in
    % the MAT file for a trajectory bootstrap in publication analyses.
    half = 1.96*std(values,0)/sqrt(n);
    interval = [max(0,mean(values)-half) mean(values)+half];
end

function sources = sourceTable()
    title = [ ...
        "3GPP TS 36.104 — BS radio transmission and reception"; ...
        "3GPP TS 36.141 — BS conformance testing"; ...
        "3GPP TS 36.211 — Physical channels and modulation"; ...
        "MathWorks — LTE propagation channel models"; ...
        "MathWorks — lteFadingChannel"; ...
        "MathWorks — lteULChannelEstimate"; ...
        "MathWorks — lteULPerfectChannelEstimate"; ...
        "MathWorks — PUSCH throughput conformance test"];
    url = [ ...
        "https://portal.3gpp.org/desktopmodules/Specifications/SpecificationDetails.aspx?specificationId=2412"; ...
        "https://portal.3gpp.org/desktopmodules/Specifications/SpecificationDetails.aspx?specificationId=2421"; ...
        "https://portal.3gpp.org/desktopmodules/Specifications/SpecificationDetails.aspx?specificationId=2425"; ...
        "https://www.mathworks.com/help/lte/ug/propagation-channel-models.html"; ...
        "https://www.mathworks.com/help/lte/ref/ltefadingchannel.html"; ...
        "https://www.mathworks.com/help/lte/ref/lteulchannelestimate.html"; ...
        "https://www.mathworks.com/help/lte/ref/lteulperfectchannelestimate.html"; ...
        "https://www.mathworks.com/help/lte/ug/pusch-throughput-conformance-test.html"];
    sources = table(title,url,'VariableNames',{'Title','URL'});
end
