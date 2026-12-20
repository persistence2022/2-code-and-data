function run_source_analysis_core(root)
started = tic;
I = fullfile(root,'Inputs'); O = fullfile(root,'Results');
if ~isfolder(O), mkdir(O); end
if ~isfolder(fullfile(root,'Validation')), mkdir(fullfile(root,'Validation')); end
protocol=jsondecode(fileread(fullfile(root,'Config','analysis_protocol.json')));
assert(protocol.new_model_fits==0 && protocol.new_observations==0);
P = readtable(fullfile(I,'matched_predictions.csv'),'TextType','string');
E = readtable(fullfile(I,'formula_eligibility.csv'),'TextType','string');
B = readtable(fullfile(I,'paired_endpoints.csv'),'TextType','string');
D = readtable(fullfile(I,'main79.csv'),'TextType','string');
C = readtable(fullfile(I,'source_material_contracts.csv'),'TextType','string');
G = readtable(fullfile(I,'control_groups.csv'),'TextType','string');
R = readtable(fullfile(I,'reference_effect_by_source.csv'),'TextType','string');
B = B(B.model == "GPR_Membrane6_N",:);
assert(height(D)==79 && numel(unique(D.UniqueID))==79);
assert(height(B)==37 && numel(unique(B.strict_group))==26);
assert(height(G)==26 && height(C)==8);
formulas = ["Ding2018","Hassanein2023","Tao2007"];
learners = ["GPR_Raw_N","GPR_Membrane6_N","KRR_Raw_N","KRR_Membrane6_N"];
ac=cell(0,13); pc=cell(0,14);
for f = formulas
    for k=1:height(B)
        b=B(k,:); lo=E(E.Formula==f & E.UniqueID==b.from_id,:);
        hi=E(E.Formula==f & E.UniqueID==b.to_id,:);
        assert(height(lo)==1 && height(hi)==1);
        eligible=(lo.Eligible==1 && hi.Eligible==1);
        assert(lo.SourceGroup==b.source && hi.SourceGroup==b.source);
        assert(lo.KnownFormulaSourceOverlap==hi.KnownFormulaSourceOverlap);
        hist=lo.KnownFormulaSourceOverlap;
        area=max(lo.NominalAreaBasisUnresolved,hi.NominalAreaBasisUnresolved);
        ac(end+1,:)={f,b.strict_group,b.source,b.from_id,b.to_id,...
            lo.Eligible,hi.Eligible,double(eligible),lo.EligibilityReason,...
            hi.EligibilityReason,hist,area,lo.ConcreteInputBasis};
        if ~eligible, continue; end
        for model=[f,learners]
            qlo=P(P.Formula==f & P.Model==model & P.UniqueID==b.from_id,:);
            qhi=P(P.Formula==f & P.Model==model & P.UniqueID==b.to_id,:);
            assert(height(qlo)==1 && height(qhi)==1);
            assert(abs(qlo.Observed_kN-b.observed_low)<1e-8);
            assert(abs(qhi.Observed_kN-b.observed_high)<1e-8);
            if model==f
                assert(abs(qlo.Predicted_kN-lo.FormulaPrediction_kN)<1e-8);
                assert(abs(qhi.Predicted_kN-hi.FormulaPrediction_kN)<1e-8);
            end
            obs=qhi.Observed_kN-qlo.Observed_kN;
            pred=qhi.Predicted_kN-qlo.Predicted_kN; err=pred-obs;
            assert(obs>0);
            if model=="GPR_Membrane6_N", assert(abs(err-b.archived_error)<1e-7); end
            pc(end+1,:)={f,model,b.source,b.strict_group,b.from_id,b.to_id,...
                obs,pred,err,abs(err),100*abs(err)/obs,hist,area,qlo.EstimatorType};
        end
    end
end
A=cell2table(ac,'VariableNames',{'Formula','strict_group','source','from_id','to_id',...
    'LowEligible','HighEligible','PairEligible','LowEligibilityReason',...
    'HighEligibilityReason','KnownFormulaSourceOverlap','NominalAreaBasisUnresolved','ConcreteInputBasis'});
T=cell2table(pc,'VariableNames',{'Formula','Model','source','strict_group','from_id','to_id',...
    'ObservedGain_kN','PredictedGain_kN','SignedError_kN','AbsoluteError_kN',...
    'AbsoluteRelativeError_pct','KnownFormulaSourceOverlap','NominalAreaBasisUnresolved','EstimatorType'});
writetable(A,fullfile(O,'native_gain_eligibility.csv'));
writetable(T,fullfile(O,'native_gain_predictions.csv'));
mc=cell(0,20); pop=cell(0,8);
for f=formulas
    all=T(T.Formula==f,:);
    base=all(all.Model==f,:);
    pop(end+1,:)={f,height(base),numel(unique(base.strict_group)),numel(unique(base.source)),...
        numel(unique([base.from_id;base.to_id])),sum(base.KnownFormulaSourceOverlap),...
        sum(base.NominalAreaBasisUnresolved),strjoin(unique(base.source),';')};
    scopes=["AllNativeEligiblePairs","ExcludeMohammedFixedSummary",...
        "KnownFormulaSourceOverlap","NoListedFormulaSourceOverlap",unique(all.source)'];
    for model=[f,learners]
        q=all(all.Model==model,:);
        for scope=scopes
            if scope=="AllNativeEligiblePairs", z=q;
            elseif scope=="ExcludeMohammedFixedSummary", z=q(q.source~="Mohammed2025",:);
            elseif scope=="KnownFormulaSourceOverlap", z=q(q.KnownFormulaSourceOverlap==1,:);
            elseif scope=="NoListedFormulaSourceOverlap", z=q(q.KnownFormulaSourceOverlap==0,:);
            else, z=q(q.source==scope,:); end
            if isempty(z), continue; end
            gg=unique(z.strict_group); ss=unique(z.source); ga=zeros(numel(gg),1); sa=zeros(numel(ss),1);
            for j=1:numel(gg), ga(j)=mean(z.AbsoluteError_kN(z.strict_group==gg(j))); end
            for j=1:numel(ss), sa(j)=mean(z.AbsoluteError_kN(z.source==ss(j))); end
            mc(end+1,:)={f,model,scope,height(z),numel(gg),numel(ss),...
                numel(unique([z.from_id;z.to_id])),mean(z.AbsoluteError_kN),mean(ga),mean(sa),...
                sqrt(mean(z.SignedError_kN.^2)),mean(z.SignedError_kN),...
                median(z.AbsoluteRelativeError_pct),mean(z.AbsoluteRelativeError_pct),...
                sum(z.PredictedGain_kN>0),sum(z.AbsoluteRelativeError_pct>50),...
                sum(z.AbsoluteRelativeError_pct>100),sum(z.KnownFormulaSourceOverlap),...
                sum(z.NominalAreaBasisUnresolved),mean(z.ObservedGain_kN)};
        end
    end
end
M=cell2table(mc,'VariableNames',{'Formula','Model','Subset','N_differences','N_groups','N_sources',...
    'N_unique_specimens','Gain_MAE_kN','GroupEqual_MAE_kN','SourceEqual_MAE_kN','Gain_RMSE_kN',...
    'Gain_Bias_kN','MedianAbsoluteRelativeGainError_pct','MeanAbsoluteRelativeGainError_pct',...
    'CorrectPositiveSigns','AbsoluteRelativeError_over50pct','AbsoluteRelativeError_over100pct',...
    'KnownFormulaOverlap_differences','NominalAreaUnresolved_differences','MeanObservedGain_kN'});
writetable(M,fullfile(O,'native_gain_metrics.csv'));
writetable(cell2table(pop,'VariableNames',{'Formula','N_differences','N_groups','N_sources',...
    'N_unique_specimens','KnownFormulaOverlap_differences','NominalAreaUnresolved_differences','Sources'}),...
    fullfile(O,'native_gain_populations.csv'));
R=R(R.anchor_kernel=="GPR_Membrane6_N",:); R=sortrows(R,'SourceGroup');
assert(height(R)==6 && numel(unique(R.SourceGroup))==6);
delta=R.actual_M_MAPE-R.actual_N_MAPE;
Z=table(R.SourceGroup,R.n,R.actual_M_MAPE,R.actual_N_MAPE,delta,delta/6,100*delta/sum(delta),...
    'VariableNames',{'SourceGroup','N_specimens','M_MAPE_pct','N_MAPE_pct','Reduction_pp',...
    'ContributionToSixSourceMean_pp','ShareOfSixSourceReduction_pct'});
writetable(Z,fullfile(O,'reference_source_contributions.csv'));
rc=cell(0,7);
for scope=["AllSixSources","RetainedFiveFixedSummary"]
    if scope=="AllSixSources", q=R; else, q=R(R.SourceGroup~="Mohammed2025",:); end
    rc(end+1,:)={scope,height(q),sum(q.n),mean(q.actual_M_MAPE),mean(q.actual_N_MAPE),...
        mean(q.actual_M_MAPE-q.actual_N_MAPE),0};
end
writetable(cell2table(rc,'VariableNames',{'Scope','N_sources','N_specimens','M_MAPE_pct',...
    'N_MAPE_pct','Reduction_pp','NewModelFits'}),fullfile(O,'reference_aggregate_sensitivity.csv'));
ids=unique([B.from_id;B.to_id]); assert(numel(ids)==63);
cohorts=["Full79","GainEndpoints63"]; sr=cell(0,8); sf=cell(0,4); sumc=cell(0,8);
labels=["D_mm","ts_mm","L_mm","L_over_D","Tf_mm","fy_MPa","fc_MPa",...
    "ff_MPa","Ef_MPa","Es_MPa","Nu_kN","ts_over_D","Tf_ff_over_D_fc","Tf_Ef_over_D_fc","Ef_over_ff"];
for cohort=cohorts
    if cohort=="Full79", q=D; ng=NaN; nd=NaN; else, q=D(ismember(D.UniqueID,ids),:); ng=26; nd=37; end
    vals=[q.D,q.ts,q.L,q.L./q.D,q.Tf,q.fy,q.NativeFC,q.NativeF,q.Ef,q.Es,q.NuTest,...
        q.ts./q.D,q.Tf.*q.NativeF./(q.D.*q.NativeFC),q.Tf.*q.Ef./(q.D.*q.NativeFC),q.Ef./q.NativeF];
    for k=1:numel(labels)
        v=vals(:,k); sr(end+1,:)={cohort,labels(k),numel(v),min(v),median(v),max(v),...
            mean(v),numel(unique(v))};
    end
    keys=unique(q.SourceGroup+"|"+q.FRPType);
    for key=keys'
        z=q(q.SourceGroup+"|"+q.FRPType==key,:);
        sf(end+1,:)={cohort,z.SourceGroup(1),z.FRPType(1),height(z)};
    end
    sumc(end+1,:)={cohort,height(q),numel(unique(q.SourceGroup)),numel(unique(q.SeriesGroup)),...
        numel(keys),size(unique([q.NativeF,q.Ef,q.tf],'rows'),1),ng,nd};
end
writetable(cell2table(sr,'VariableNames',{'Cohort','Variable','N','Minimum','Median','Maximum','Mean','UniqueValues'}),fullfile(O,'support_ranges.csv'));
writetable(cell2table(sf,'VariableNames',{'Cohort','SourceGroup','FRPType','N_specimens'}),fullfile(O,'support_source_family.csv'));
writetable(cell2table(sumc,'VariableNames',{'Cohort','N_specimens','N_sources','N_series',...
    'N_source_family_contracts','N_distinct_ff_Ef_tf_contracts','N_strict_groups','N_differences'}),fullfile(O,'support_summary.csv'));
cc=cell(0,13);
for k=1:height(C)
    c=C(k,:); q=D(D.SourceGroup==c.SourceGroup & D.FRPType==c.FRPType,:);
    assert(height(q)==c.n);
    err=max([abs(q.NativeF-c.ff_MPa);abs(q.Ef-c.Ef_MPa);abs(q.tf-c.ply_thickness_mm);abs(q.Es-c.Es_MPa)]);
    assert(err<1e-8);
    same=D(D.NativeF==c.ff_MPa & D.Ef==c.Ef_MPa & abs(D.tf-c.ply_thickness_mm)<1e-10,:);
    cc(end+1,:)={c.SourceGroup,c.FRPType,height(q),sum(ismember(q.UniqueID,ids)),...
        c.ff_MPa,c.Ef_MPa,c.ply_thickness_mm,c.Es_MPa,c.Ef_MPa/c.ff_MPa,...
        numel(unique(same.SourceGroup)),numel(unique(q.NativeF)),numel(unique(q.Ef)),err};
end
writetable(cell2table(cc,'VariableNames',{'SourceGroup','FRPType','N_full79','N_gain_endpoints',...
    'ff_MPa','Ef_MPa','tf_mm','Es_MPa','Ef_over_ff','N_sources_sharing_material_triple',...
    'N_unique_ff_within_contract','N_unique_Ef_within_contract','MaxInputContractAbsDifference'}),fullfile(O,'material_contract_support.csv'));
tc=cell(0,9);
nonthick={'D','ts','L','fy','NativeFC','NativeF','Ef','Es'};
for k=1:height(G)
    g=G(k,:); bs=B(B.strict_group==g.strict_group,:); gid=unique([bs.from_id;bs.to_id]); q=D(ismember(D.UniqueID,gid),:);
    assert(height(q)==g.specimens && height(bs)==g.differences);
    span=max(max(q{:,nonthick},[],1)-min(q{:,nonthick},[],1));
    ratio=q.Ef./q.NativeF;
    c=q.Tf.*q.NativeF./(q.D.*q.NativeFC); e=q.Tf.*q.Ef./(q.D.*q.NativeFC);
    residual=max(abs(e-c*ratio(1)));
    assert(span<1e-8 && max(ratio)-min(ratio)<1e-10 && residual<1e-10);
    tc(end+1,:)={g.strict_group,g.SourceGroup,g.FRPType,height(q),height(bs),...
        ratio(1),max(ratio)-min(ratio),span,residual};
end
writetable(cell2table(tc,'VariableNames',{'strict_group','SourceGroup','FRPType','N_specimens','N_differences',...
    'Ef_over_ff','Ef_over_ff_range','MaxNonThicknessDescriptorRange','Max_e_minus_c_Ef_over_ff'}),fullfile(O,'thickness_path_checks.csv'));
BB=readtable(fullfile(I,'paired_endpoints.csv'),'TextType','string'); gc=cell(0,12);
for model=["GPR_Raw_N","GPR_Membrane6_N"]
    q=BB(BB.model==model,:); obs=q.observed_high-q.observed_low;
    pr=q.predicted_high-q.predicted_low; ae=abs(pr-obs); rel=100*ae./obs;
    gc(end+1,:)={model,height(q),mean(obs),median(obs),min(obs),max(obs),mean(ae),...
        median(rel),mean(rel),sum(rel>50),sum(rel>100),sum(pr>0)};
end
writetable(cell2table(gc,'VariableNames',{'Model','N_differences','MeanObservedGain_kN',...
    'MedianObservedGain_kN','MinimumObservedGain_kN','MaximumObservedGain_kN','Gain_MAE_kN',...
    'MedianAbsoluteRelativeGainError_pct','MeanAbsoluteRelativeGainError_pct','Over50pct',...
    'Over100pct','CorrectPositiveSigns'}),fullfile(O,'all_gain_error_context.csv'));
status=struct('status','PASS_MATLAB_CALCULATION','matlab_version',version,...
    'elapsed_seconds',toc(started),'n_inputs',7,'n_pair_formula_candidates',height(A),...
    'n_eligible_pair_formula_cases',sum(A.PairEligible),'n_prediction_rows',height(T),...
    'n_metrics_rows',height(M),'new_model_fits',0,'new_observations',0,...
    'runtime_paths','Resolved relative to this module; all input copies required and included');
fprintf('Source MATLAB analysis PASS: %d predictions, %d metric rows; %.3f s.\n',height(T),height(M),status.elapsed_seconds);
end
