function run_increment_core(root)
t0=tic;
for f=["Results"]
 if ~isfolder(fullfile(root,f)),mkdir(fullfile(root,f));end
end
manifest=rt(root,'Config/input_manifest.csv');
for i=1:height(manifest),assert(sha(fullfile(root,'Inputs',manifest.input_file(i)))==manifest.sha256(i),'Frozen input mismatch');end
D=rt(root,'Inputs/main79.csv');F=rt(root,'Inputs/nnls_frozen_coefficients.csv');
Old=rt(root,'Inputs/nnls_frozen_source_predictions.csv');assert(height(D)==79&&height(unique(D(:,"UniqueID"),'rows'))==79);
N=zeros(height(D),1);C=N;S=N;J=N;
for i=1:height(D)
 k=find(F.SourceGroup==D.SourceGroup(i));assert(isscalar(k));
 d=D.D(i)-2*D.ts(i);C(i)=.001*pi*d^2*D.NativeFC(i)/4;
 S(i)=.001*sqrt(2.92)*pi*d*D.ts(i)*D.fy(i);
 J(i)=.001*1.7*pi*d*D.Tf(i)*D.NativeF(i);
 N(i)=F.C(k)*C(i)+F.S(k)*S(i)+F.J(k)*J(i);
end
assert(all(isfinite(N))&&all(N>0));[ok,j]=ismember(D.UniqueID,Old.UniqueID);assert(all(ok));
assert(max(abs(D.NuTest-Old.observed_kN(j)))<1e-10);
capacityError=max(abs(N-Old.predicted_kN(j)));assert(capacityError<1e-7);
Cap=table(D.UniqueID,D.SourceGroup,D.NuTest,N,Old.predicted_kN(j),C,S,J,...
 'VariableNames',{'UniqueID','SourceGroup','Observed_kN','Replayed_kN','Archived_kN','C_kN','S_kN','J_kN'});
wt(root,Cap,'frozen_nnls_capacity_replay.csv');
T=rt(root,'Inputs/gpr_pairs37.csv');assert(height(T)==37&&numel(unique(T.strict_group))==26&&numel(unique(T.SourceGroup))==5);
assert(numel(unique([T.from_id;T.to_id]))==63);
V=rt(root,'Inputs/hierarchical_four_model_gains.csv');A=rt(root,'Inputs/archived_all_gain_predictions.csv');
G=table();
for i=1:height(V)
 q=find(T.from_id==V.from_id(i)&T.to_id==V.to_id(i));assert(isscalar(q));
 G=[G;pairrow(V.model(i),T(q,:),V.predicted_gain_kN(i))];
end
nnlsPairError=0;
for i=1:height(T)
 lo=find(D.UniqueID==T.from_id(i));hi=find(D.UniqueID==T.to_id(i));assert(isscalar(lo)&&isscalar(hi));
 assert(abs(D.NuTest(hi)-D.NuTest(lo)-T.observed_gain_kN(i))<1e-10);
 pg=N(hi)-N(lo);q=find(A.model=="MechNNLS_CSJ"&A.from_id==T.from_id(i)&A.to_id==T.to_id(i));assert(isscalar(q));
 nnlsPairError=max(nnlsPairError,abs(pg-A.predicted_gain_kN(q)));
 G=[G;pairrow("MechNNLS_CSJ",T(i,:),pg)];
end
assert(height(G)==185&&nnlsPairError<1e-7);G=sortrows(G,{'Model','SourceGroup','strict_group','from_id','to_id'});wt(root,G,'gain_predictions.csv');
models=unique(G.Model);M=table();MS=table();
for i=1:numel(models)
 X=G(G.Model==models(i),:);assert(height(X)==37);
 M=[M;metrics(X,models(i))];
 for s=unique(X.SourceGroup)'
  U=X(X.SourceGroup==s,:);u=metrics(U,models(i));u.SourceGroup=s;MS=[MS;u];
 end
end
wt(root,M,'all_model_gain_metrics.csv');wt(root,MS,'all_model_source_gain_metrics.csv');
E=T;E.BaselineAbsoluteError_kN=abs(T.raw_predicted_gain_kN-T.observed_gain_kN);
E.MembraneAbsoluteError_kN=abs(T.membrane_predicted_gain_kN-T.observed_gain_kN);
E.SignedReduction_kN=E.BaselineAbsoluteError_kN-E.MembraneAbsoluteError_kN;
E.TotalNetReductionDenominator_kN=repmat(sum(E.SignedReduction_kN),height(E),1);
E.PairShare_pct=100*E.SignedReduction_kN/sum(E.SignedReduction_kN);wt(root,E,'main_37_pair_contributions.csv');
SC=contributions(E,"Main37_RawGPR");wt(root,SC,'main_gain_source_contributions.csv');
P=popsummary(E,"Main37_RawGPR");
B=rt(root,'Inputs/native_gain_predictions.csv');BP=table();BC=table();
for form=unique(B.Formula)'
 B0=B(B.Formula==form&B.Model==form,:);B1=B(B.Formula==form&B.Model=="GPR_Membrane6_N",:);
 U=table();
 for i=1:height(B0)
  j=find(B1.from_id==B0.from_id(i)&B1.to_id==B0.to_id(i));assert(isscalar(j));
  assert(abs(B0.ObservedGain_kN(i)-B1.ObservedGain_kN(j))<1e-10);
  z=table(form,B0.source(i),B0.strict_group(i),B0.from_id(i),B0.to_id(i),B0.ObservedGain_kN(i),B0.PredictedGain_kN(i),B1.PredictedGain_kN(j),...
   abs(B0.PredictedGain_kN(i)-B0.ObservedGain_kN(i)),abs(B1.PredictedGain_kN(j)-B0.ObservedGain_kN(i)),...
   'VariableNames',{'Population','SourceGroup','strict_group','from_id','to_id','ObservedGain_kN','BaselineGain_kN','MembraneGain_kN','BaselineAbsoluteError_kN','MembraneAbsoluteError_kN'});
  U=[U;z];
 end
 U.SignedReduction_kN=U.BaselineAbsoluteError_kN-U.MembraneAbsoluteError_kN;
 U.TotalNetReductionDenominator_kN=repmat(sum(U.SignedReduction_kN),height(U),1);
 U.PairShare_pct=100*U.SignedReduction_kN/sum(U.SignedReduction_kN);
 BP=[BP;U];BC=[BC;contributions(U,form)];P=[P;popsummary(U,form)];
end
assert(height(BP)==66);wt(root,BP,'native_66_pair_contributions.csv');wt(root,BC,'native_gain_source_contributions.csv');wt(root,P,'comparison_population_summary.csv');
DI=popsummary(E(~ismember(E.SourceGroup,["Mohammed2025","Tao"]),:),"Main37_without_Mohammed_and_Tao");
for f=["Hassanein2023","Tao2007"]
 X=BP(BP.Population==f&BP.SourceGroup~="Mohammed2025",:);
 DI=[DI;popsummary(X,f+"_without_Mohammed")];
end
wt(root,DI,'fixed_prediction_composition_diagnostics.csv');
RF=rt(root,'Inputs/reference_effect_by_source.csv');[sources,ids]=unique(RF.SourceGroup);RF=RF(ids,:);
rd=RF.actual_M_MAPE-RF.actual_N_MAPE;
RT=table(sources,RF.actual_M_MAPE,RF.actual_N_MAPE,rd,rd/height(RF),repmat(sum(rd),height(RF),1),100*rd/sum(rd),...
 'VariableNames',{'SourceGroup','M_MAPE_pct','N_MAPE_pct','SourceReduction_pp','ContributionToSourceEqualReduction_pp','TotalSourceReductionDenominator_pp','NetReductionShare_pct'});wt(root,RT,'reference_source_contributions.csv');
disp(M);disp(P);disp(SC);disp(BC);fprintf('PASS frozen increment analysis %.3f seconds\n',toc(t0));
end
function x=pairrow(model,t,pred)
obs=t.observed_gain_kN;
x=table(model,t.SourceGroup,t.strict_group,t.from_id,t.to_id,obs,pred,pred-obs,abs(pred-obs),100*abs(pred-obs)/obs,...
 'VariableNames',{'Model','SourceGroup','strict_group','from_id','to_id','ObservedGain_kN','PredictedGain_kN','SignedError_kN','AbsoluteError_kN','AbsoluteRelativeError_pct'});
end
function m=metrics(x,model)
gg=unique(x.strict_group);sg=unique(x.SourceGroup);a=zeros(numel(gg),1);b=zeros(numel(sg),1);
for i=1:numel(gg),a(i)=mean(x.AbsoluteError_kN(x.strict_group==gg(i)));end
for i=1:numel(sg),b(i)=mean(x.AbsoluteError_kN(x.SourceGroup==sg(i)));end
m=table(model,height(x),numel(gg),numel(sg),mean(x.AbsoluteError_kN),mean(a),mean(b),mean(x.SignedError_kN),sum(sign(x.PredictedGain_kN)==sign(x.ObservedGain_kN)),median(x.AbsoluteRelativeError_pct),mean(x.AbsoluteRelativeError_pct),...
 'VariableNames',{'Model','N_differences','N_groups','N_sources','Difference_MAE_kN','Group_MAE_kN','Source_MAE_kN','Bias_kN','CorrectSigns','MedianRelativeError_pct','MeanRelativeError_pct'});
end
function C=contributions(x,pop)
C=table();den=sum(x.SignedReduction_kN);
for s=unique(x.SourceGroup)'
 u=x(x.SourceGroup==s,:);signed=sum(u.SignedReduction_kN);
 z=table(pop,s,height(u),height(x),mean(u.BaselineAbsoluteError_kN),mean(u.MembraneAbsoluteError_kN),signed,den,signed/height(x),100*signed/den,...
  'VariableNames',{'Population','SourceGroup','SourceDifferences','PopulationDifferences','Baseline_MAE_kN','Membrane_MAE_kN','SignedSourceSum_kN','TotalNetSumDenominator_kN','ContributionToMAEReduction_kN','NetReductionShare_pct'});C=[C;z];
end
assert(abs(sum(C.NetReductionShare_pct)-100)<1e-9);
end
function p=popsummary(x,pop)
p=table(pop,height(x),numel(unique(x.strict_group)),numel(unique(x.SourceGroup)),mean(x.BaselineAbsoluteError_kN),mean(x.MembraneAbsoluteError_kN),100*(1-mean(x.MembraneAbsoluteError_kN)/mean(x.BaselineAbsoluteError_kN)),sum(x.SignedReduction_kN),...
 'VariableNames',{'Population','N_differences','N_groups','N_sources','Baseline_MAE_kN','Membrane_MAE_kN','RelativeReduction_pct','NetSignedSum_kN'});
end
function t=rt(root,f),t=readtable(fullfile(root,strrep(f,'/',filesep)),'Delimiter',',','Encoding','UTF-8','TextType','string','VariableNamingRule','preserve');end
function wt(root,t,name),writetable(t,fullfile(root,'Results',name));end
function h=sha(path)
fid=fopen(path,'rb');assert(fid>=0);cl=onCleanup(@()fclose(fid));
b=fread(fid,Inf,'*uint8');md=java.security.MessageDigest.getInstance('SHA-256');md.update(b);v=typecast(md.digest(),'uint8');h=string(lower(reshape(dec2hex(v,2)',1,[])));
end
function writejson(x,path),fid=fopen(path,'w','n','UTF-8');assert(fid>=0);cl=onCleanup(@()fclose(fid));fprintf(fid,'%s\n',jsonencode(x,'PrettyPrint',true));end
