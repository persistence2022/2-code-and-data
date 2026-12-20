function audit=run_native_baselines(root)
if nargin<1,root=fileparts(fileparts(mfilename('fullpath')));end
started=tic; data=fullfile(root,'Data'); out=fullfile(root,'Results'); val=fullfile(root,'Validation');
A=readtable(fullfile(data,'main79.csv'),'TextType','string','VariableNamingRule','preserve');
V=readtable(fullfile(data,'hierarchical_source_heldout_capacity_predictions.csv'),'TextType','string');
R=readtable(fullfile(data,'native_formula_eligibility.csv'),'TextType','string');
H=readtable(fullfile(data,'native_formula_predictions_archived.csv'),'TextType','string');
assert(height(A)==79 && numel(unique(A.UniqueID))==79 && height(V)==316);
models=["GPR_Raw_N","GPR_Membrane6_N","KRR_Raw_N","KRR_Membrane6_N"];
formulas=["Ding2018","Hassanein2023","Tao2007"]; expected=[33,71,39];
for m=models
 z=V(V.model==m,:);assert(height(z)==79 && numel(unique(z.UniqueID))==79);
 assert(all(z.scheme=="source") && ~any(truth(z.source_seen)) && ~any(truth(z.series_seen)));
end
ledger=struct([]); rows=struct([]); literal=struct([]); maxReplay=0; maxFC=0; k=0;
for f=1:numel(formulas)
 name=formulas(f);
 for i=1:height(A)
  a=A(i,:); [fc,pred,eligible,reason,basis,gamma,pressure,lit]=native_formula(a,name);
  r=R(R.UniqueID==a.UniqueID & R.Model==name,:);h=H(H.UniqueID==a.UniqueID & H.Model==name,:);
  assert(height(r)==1 && height(h)==1 && eligible==truth(r.native_input_available) && eligible==truth(h.Eligible));
  if eligible
   maxReplay=max(maxReplay,abs(pred-h.Predicted_kN));maxFC=max(maxFC,abs(fc-r.native_fc_MPa));
   assert(abs(pred-h.Predicted_kN)<1e-8 && abs(fc-r.native_fc_MPa)<1e-10);
  else
   assert(~isfinite(h.Predicted_kN));
  end
  overlap=known_overlap(name,a.SourceGroup);
  k=k+1;newLedger=struct('Formula',name,'UniqueID',a.UniqueID,'SourceGroup',a.SourceGroup,'FRPType',a.FRPType,'Eligible',eligible,'EligibilityReason',reason,'NativeConcrete_MPa',fc,'ConcreteInputBasis',basis,'FormulaPrediction_kN',pred,'Observed_kN',a.NuTest,'KnownFormulaSourceOverlap',overlap,'NominalAreaBasisUnresolved',a.SourceGroup=="Mohammed2025");
  if k==1,ledger=newLedger;else,assert(isequal(fieldnames(ledger),fieldnames(newLedger)));ledger(k)=newLedger;end
  if ~eligible,continue;end
  row=struct('Formula',name,'UniqueID',a.UniqueID,'SourceGroup',a.SourceGroup,'Model',name,'EstimatorType',"FixedPublishedExpression",'Observed_kN',a.NuTest,'Predicted_kN',pred,'SignedError_pct',100*(pred/a.NuTest-1),'AbsError_kN',abs(pred-a.NuTest),'KnownFormulaSourceOverlap',overlap,'NominalAreaBasisUnresolved',a.SourceGroup=="Mohammed2025");
  rows=append_struct(rows,row);
  for m=models
   v=V(V.UniqueID==a.UniqueID & V.model==m,:);assert(height(v)==1 && abs(v.observed_kN-a.NuTest)<1e-10 && v.SourceGroup==a.SourceGroup);
   rr=row;rr.Model=m;rr.EstimatorType="Frozen_hierarchical_SourceHeldOut";rr.Predicted_kN=v.predicted_kN;rr.SignedError_pct=100*(v.predicted_kN/a.NuTest-1);rr.AbsError_kN=abs(v.predicted_kN-a.NuTest);rows=append_struct(rows,rr);
  end
  if name=="Hassanein2023"
   literal=append_struct(literal,struct('UniqueID',a.UniqueID,'SourceGroup',a.SourceGroup,'Observed_kN',a.NuTest,'NativeConcrete_MPa',fc,'Gamma',gamma,'Pressure_MPa',pressure,'Primary_Eq30plus33_kN',pred,'Literal_Eq37_substitution_kN',lit));
  end
 end
end
L=struct2table(ledger);P=struct2table(rows);E=struct2table(literal);
assert(height(L)==237 && sum(L.Eligible)==143 && height(P)==715);
for f=1:3,assert(sum(L.Formula==formulas(f)&L.Eligible)==expected(f));end
writetable(L,fullfile(out,'formula_eligibility_recomputed.csv'));writetable(P,fullfile(out,'matched_predictions.csv'));writetable(E,fullfile(out,'hassanein_eq37_notation_sensitivity.csv'));
common=intersect(intersect(L.UniqueID(L.Formula==formulas(1)&L.Eligible),L.UniqueID(L.Formula==formulas(2)&L.Eligible)),L.UniqueID(L.Formula==formulas(3)&L.Eligible));assert(numel(common)==4);
S=struct([]);B=struct([]);C=struct([]);D=struct([]);
for f=1:3
 name=formulas(f);q=P(P.Formula==name,:);ums=[name,models];
 for subset=["NativeEligible","KnownFormulaSourceOverlap","NoListedFormulaSourceOverlap","AllThreeCommon"]
  qq=q;
  if subset=="KnownFormulaSourceOverlap",qq=qq(qq.KnownFormulaSourceOverlap,:);end
  if subset=="NoListedFormulaSourceOverlap",qq=qq(~qq.KnownFormulaSourceOverlap,:);end
  if subset=="AllThreeCommon",qq=qq(ismember(qq.UniqueID,common),:);end
  for m=ums
   z=qq(qq.Model==m,:);if isempty(z),continue;end
   rr=metric_row(z);rr.Subset=subset;S=append_struct(S,rr);
  end
 end
 for src=unique(q.SourceGroup)'
  for m=ums
   z=q(q.Model==m&q.SourceGroup==src,:);rr=metric_row(z);rr.SourceGroup=src;B=append_struct(B,rr);
  end
  zz=q(q.SourceGroup==src&q.Model==name,:);
  C=append_struct(C,struct('Formula',name,'SourceGroup',src,'N',height(zz),'KnownFormulaSourceOverlap',known_overlap(name,src),'Evidence',overlap_evidence(name,src)));
 end
 base=q(q.Model==name,:);
 for m=models
  z=q(q.Model==m,:);[tf,ix]=ismember(base.UniqueID,z.UniqueID);assert(all(tf));z=z(ix,:);
  ae0=abs(100*(base.Predicted_kN./base.Observed_kN-1));ae1=abs(100*(z.Predicted_kN./z.Observed_kN-1));
  mb=metric_row(base);mm=metric_row(z);
  D=append_struct(D,struct('Formula',name,'Model',m,'N',height(z),'MAPE_Model_minus_Formula_pp',mean(ae1-ae0),'SourceEqual_MAPE_Model_minus_Formula_pp',mm.SourceEqualMAPE_pct-mb.SourceEqualMAPE_pct,'MAE_Model_minus_Formula_kN',mm.MAE_kN-mb.MAE_kN,'ModelLowerAPE_N',sum(ae1<ae0),'EqualAPE_N',sum(abs(ae1-ae0)<1e-10)));
 end
end
S=struct2table(S);B=struct2table(B);C=struct2table(C);D=struct2table(D);
writetable(S,fullfile(out,'matched_metrics_all_subsets.csv'));writetable(S(S.Subset=="NativeEligible",:),fullfile(out,'TableS13_hierarchical_native_matched_comparison.csv'));writetable(B,fullfile(out,'matched_metrics_by_source.csv'));writetable(C,fullfile(out,'formula_source_overlap.csv'));writetable(D,fullfile(out,'paired_model_minus_formula.csv'));
N=struct([]);
for variant=["Primary_Eq30plus33","Literal_Eq37_substitution"]
 z=P(P.Formula=="Hassanein2023" & P.Model=="Hassanein2023",:);[tf,ix]=ismember(z.UniqueID,E.UniqueID);assert(all(tf));z.Predicted_kN=E.(variant+"_kN")(ix);z.Model(:)=variant;
 rr=metric_row(z);N=append_struct(N,rr);
end
writetable(struct2table(N),fullfile(out,'hassanein_notation_metrics.csv'));
G0=readtable(fullfile(data,'archived_gain_metrics_by_weighting.csv'),'TextType','string');
G1=readtable(fullfile(data,'hierarchical_increment_metrics_recomputed.csv'),'TextType','string');
Policy=struct([]);
for m=["GPR_Raw_N","GPR_Membrane6_N"]
 a=G0(G0.model==m,:);b=G1(G1.model==m,:);assert(height(a)==1 && height(b)==1);
 Policy=append_struct(Policy,struct('TrainingPolicy',"dimensional_reference",'Model',m,'InnerPolicy',"specimen_random",'Difference_MAE_kN',a.pair_weighted_MAE_kN,'Group_MAE_kN',a.strict_group_equal_MAE_kN,'Source_MAE_kN',a.source_equal_MAE_kN));
 Policy=append_struct(Policy,struct('TrainingPolicy',"hierarchical",'Model',m,'InnerPolicy',"series_disjoint",'Difference_MAE_kN',b.difference_MAE_kN,'Group_MAE_kN',b.group_MAE_kN,'Source_MAE_kN',b.source_MAE_kN));
end
writetable(struct2table(Policy),fullfile(out,'training_policy_gain_comparison.csv'));
audit=struct('MATLAB_version',version,'utc_completed',char(datetime('now','TimeZone','UTC','Format','yyyy-MM-dd HH:mm:ss Z')),'elapsed_seconds',toc(started),'new_fits',0,'new_specimens',0,'formula_specimen_eligibility_cases',height(L),'eligible_formula_predictions',sum(L.Eligible),'matched_prediction_rows',height(P),'primary_comparison_rows',sum(S.Subset=="NativeEligible"),'source_metric_rows',height(B),'known_source_overlap_counts',[16,44,4],'all_three_common_n',numel(common),'max_formula_vs_archived_difference_kN',maxReplay,'max_native_fc_vs_registry_difference_MPa',maxFC,'scope','Arithmetic and matched-population comparison of fixed formulae and frozen hierarchical source-held-out predictions.');
disp(jsonencode(audit,PrettyPrint=true));disp(S(S.Subset=="NativeEligible",:));
end
function [fc,N,ok,reason,basis,gamma,pressure,literal]=native_formula(a,name)
gamma=NaN;pressure=NaN;literal=NaN;N=NaN;cube=a.ReportedCube_MPa;cyl=a.ReportedCylinder_MPa;
if name=="Ding2018",fc=.4*cube^(7/6);family=a.FRPType=="CFRP";basis="Measured cube; 0.4*fcu^(7/6); MPa";
elseif name=="Tao2007",fc=cyl;family=a.FRPType=="CFRP";basis="Direct reported cylinder; no inferred cylinder";
else
 if isfinite(cyl),fc=cyl;basis="Direct reported cylinder";else,fc=(.76+.2*log10(cube/19.6))*cube;basis="Measured cube; [0.76+0.2*log10(fcu/19.6)]*fcu; MPa";end
 family=ismember(a.FRPType,["CFRP","GFRP"]);
end
d=a.D-2*a.ts;geom=all(isfinite([a.D,a.ts,a.Tf,a.L])) && all([d,a.ts,a.Tf,a.L]>0) && a.L/a.D<=5;
material=all(isfinite([fc,a.NativeF,a.fy]))&&all([fc,a.NativeF,a.fy]>0);ok=family&&geom&&material;reason="Within inherited native-input/material/loading contract";
if ~ok
 reason="";if ~family,reason=reason+"FRP family outside original scope; ";end
 if ~geom,reason=reason+"Geometry outside short-column contract; ";end
 if ~material,reason=reason+"Native concrete/material input unavailable; ";end
 return
end
Ac=pi*d^2/4;As=pi*(a.D^2-d^2)/4;Af=pi*((a.D+2*a.Tf)^2-a.D^2)/4;
if name=="Ding2018",N=1e-3*(Ac*fc+1.7*As*a.fy+1.7*Af*a.NativeF);
elseif name=="Tao2007",N=1e-3*(fc*(Ac+As)+1.02*As*a.fy*(Ac+As)/Ac+1.15*Af*a.NativeF);
else
 if a.FRPType=="CFRP",coef=2.1253;expo=.929;else,coef=1.2022;expo=.85;end
 gamma=min(1,max(.85,1.85*d^(-.135)));pressure=coef*sqrt(a.fy*a.NativeF)*(a.D/sqrt(a.ts*a.Tf))^(-expo);
 N=1e-3*(As*a.fy+Ac*(gamma*fc+2.86*pressure));literal=1e-3*(As*a.fy+Ac*(gamma*(gamma*fc+2.86*pressure)+2.86*pressure));
end
end
function r=metric_row(z)
e=100*(z.Predicted_kN./z.Observed_kN-1);d=z.Predicted_kN-z.Observed_kN;src=unique(z.SourceGroup);sm=zeros(numel(src),1);
for j=1:numel(src),sm(j)=mean(abs(e(z.SourceGroup==src(j))));end
r=struct('Formula',z.Formula(1),'Model',z.Model(1),'N',height(z),'SourceCount',numel(src),'KnownFormulaSourceOverlapN',sum(z.KnownFormulaSourceOverlap),'MAPE_pct',mean(abs(e)),'P90_APE_pct',q7(abs(e),.9),'SourceEqualMAPE_pct',mean(sm),'MAE_kN',mean(abs(d)),'RMSE_kN',sqrt(mean(d.^2)),'Bias_pct',mean(e),'MaxOver_pct',max(0,max(e)),'MinSigned_pct',min(e));
end
function x=q7(v,p)
v=sort(v);h=1+(numel(v)-1)*p;i=floor(h);j=ceil(h);x=v(i)+(h-i)*(v(j)-v(i));
end
function b=truth(x)
b=lower(string(x))=="true" | string(x)=="1";
end
function b=known_overlap(f,s)
if f=="Ding2018",b=ismember(s,["Ding","Tao","Wei2014"]);
elseif f=="Hassanein2023",b=ismember(s,["Che","Ding","Lu","Tao","Wei2014"]);
else,b=s=="Tao";end
end
function x=overlap_evidence(f,s)
if ~known_overlap(f,s),x="No matching source in the published development or evaluation records.";
elseif f=="Ding2018",x="Original Table 2, printed p117: own Ding, Wei and Tao studies; Wei rows fail native cube-input eligibility here";
elseif f=="Hassanein2023",x="Original Table 1, p4: Wei[7], Lu[12], Che[13], Ding[15], Tao[10]; source-level overlap, compilation discrepancies retained";
else,x="Own four wrapped circular specimens; original Tables 1 and 4, Eq8; Gu/Xiao assessed but absent from this eligible set";end
end
function s=append_struct(s,r)
if isempty(s),s=r;else,s(end+1)=r;end
end
