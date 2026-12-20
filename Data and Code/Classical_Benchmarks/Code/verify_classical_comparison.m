function checks = verify_classical_comparison(root)
if nargin < 1, root = fileparts(fileparts(mfilename('fullpath'))); end
opts = {'TextType','string','VariableNamingRule','preserve'};
A = readtable(fullfile(root,'Data','experimental_inputs.csv'),opts{:});
E = readtable(fullfile(root,'Data','formula_eligibility.csv'),opts{:});
C = readtable(fullfile(root,'Results','formula_components.csv'),opts{:});
P = readtable(fullfile(root,'Results','capacity_predictions.csv'),opts{:});
G = readtable(fullfile(root,'Results','controlled_gain_predictions.csv'),opts{:});
CM = readtable(fullfile(root,'Results','capacity_metrics.csv'),opts{:});
GM = readtable(fullfile(root,'Results','gain_metrics.csv'),opts{:});
formulas = ["Ding2018","Hassanein2023","Tao2007"];
maxDelta = 0; eligibilityChecks = 0; nativeChecks = 0;
for j=1:numel(formulas)
    name=formulas(j);
    for i=1:height(A)
        cube=A.MeasuredCube_MPa(i); cyl=A.MeasuredCylinder_MPa(i);
        if name=="Ding2018"
            fc=.4*cube^(7/6); family=A.FRPType(i)=="CFRP";
        elseif name=="Tao2007"
            fc=cyl; family=A.FRPType(i)=="CFRP";
        else
            if isfinite(cyl) && cyl>0
                fc=cyl;
            else
                fc=(.76+.2*log10(cube/19.6))*cube;
            end
            family=ismember(A.FRPType(i),["CFRP","GFRP"]);
        end
        D=A.D(i); t=A.ts(i); T=A.Tf(i); fy=A.fy(i); ff=A.NativeF(i);
        positive=[fc,D,t,T,A.L(i),fy,ff];
        ok=family && all(isfinite(positive)&positive>0) && D>2*t && A.L(i)/D<=5;
        ie=E.Formula==name & E.UniqueID==A.UniqueID(i);
        assert(nnz(ie)==1);
        assert(ok==aslogical(E.Eligible(ie)));
        eligibilityChecks=eligibilityChecks+1;
        if ~ok, continue; end
        Ac=pi*(D/2-t)^2; As=pi*t*(D-t); Af=pi*T*(D+T);
        xs=As*fy/(Ac*fc); xf=Af*ff/(Ac*fc);
        if name=="Ding2018"
            N=Ac*fc*(1+1.7*xs+1.7*xf)/1000;
        elseif name=="Tao2007"
            N=((1+1.02*xs)*fc*(Ac+As)+1.15*xf*fc*Ac)/1000;
        else
            if A.FRPType(i)=="CFRP", c=2.1253; q=.929;
            else, c=1.2022; q=.85; end
            gamma=max(.85,min(1,1.85*(D-2*t)^(-.135)));
            pressure=c*sqrt(fy*ff)*(t*T/D^2)^(q/2);
            fcc=gamma*fc+2.86*pressure;
            N=(As*fy+Ac*fcc)/1000;
        end
        ic=C.Formula==name & C.UniqueID==A.UniqueID(i);
        assert(nnz(ic)==1);
        deltas=abs([N-C.Predicted_kN(ic),Ac-C.Ac_mm2(ic),As-C.As_mm2(ic),Af-C.Af_mm2(ic)]);
        maxDelta=max(maxDelta,max(deltas));
        assert(all(deltas<1e-7));
        nativeChecks=nativeChecks+1;
        if name=="Hassanein2023"
            literal=(As*fy+Ac*(gamma*fcc+2.86*pressure))/1000;
            assert(abs(literal-C.LiteralEq37_kN(ic))<1e-7);
        end
    end
end
metricDelta=0;
for i=1:height(CM)
    ix=P.Formula==CM.Formula(i) & P.Model==CM.Model(i);
    if CM.Subset(i)=="KnownFormulaSourceOverlap"
        ix=ix & aslogical(P.KnownFormulaSourceOverlap);
    elseif CM.Subset(i)=="NoListedFormulaSourceOverlap"
        ix=ix & ~aslogical(P.KnownFormulaSourceOverlap);
    elseif CM.Subset(i)=="AllThreeCommon"
        good=E.UniqueID(E.Formula==formulas(1)&aslogical(E.Eligible));
        for f=formulas(2:end)
            good=intersect(good,E.UniqueID(E.Formula==f&aslogical(E.Eligible)));
        end
        ix=ix & ismember(P.UniqueID,good);
    end
    Q=P(ix,:); error=Q.Predicted_kN-Q.Observed_kN; ape=100*abs(error./Q.Observed_kN);
    sourceMean=zeros(numel(unique(Q.SourceGroup)),1);
    src=unique(Q.SourceGroup);
    for s=1:numel(src), sourceMean(s)=mean(ape(Q.SourceGroup==src(s))); end
    actual=[mean(ape),mean(abs(error)),sqrt(mean(error.^2)),mean(error),mean(sourceMean)];
    expected=[CM.MAPE_percent(i),CM.MAE_kN(i),CM.RMSE_kN(i),CM.Bias_kN(i),CM.SourceEqualMAPE_percent(i)];
    metricDelta=max(metricDelta,max(abs(actual-expected)));
    assert(all(abs(actual-expected)<1e-7));
end
gainDelta=0;
for i=1:height(G)
    low=split(G.LowIDs(i),'|'); high=split(G.HighIDs(i),'|');
    a=ismember(A.UniqueID,low); b=ismember(A.UniqueID,high);
    ylo=mean(A.NuTest(a)); yhi=mean(A.NuTest(b));
    p=P.Formula==G.Formula(i)&P.Model==G.Model(i);
    plo=mean(P.Predicted_kN(p&ismember(P.UniqueID,low)));
    phi=mean(P.Predicted_kN(p&ismember(P.UniqueID,high)));
    actual=[ylo,yhi,plo,phi,yhi-ylo,phi-plo,phi-plo-yhi+ylo];
    expected=[G.ObservedLow_kN(i),G.ObservedHigh_kN(i),G.PredictedLow_kN(i),G.PredictedHigh_kN(i),G.ObservedGain_kN(i),G.PredictedGain_kN(i),G.GainError_kN(i)];
    gainDelta=max(gainDelta,max(abs(actual-expected)));
    assert(all(abs(actual-expected)<1e-7));
end
for i=1:height(GM)
    ix=G.Formula==GM.Formula(i)&G.Model==GM.Model(i);
    if GM.Subset(i)=="KnownFormulaSourceOverlap", ix=ix&aslogical(G.KnownFormulaSourceOverlap);
    elseif GM.Subset(i)=="NoListedFormulaSourceOverlap", ix=ix&~aslogical(G.KnownFormulaSourceOverlap); end
    Q=G(ix,:); source=unique(Q.SourceGroup); groups=unique(Q.Group);
    sourceMean=zeros(numel(source),1);groupMean=zeros(numel(groups),1);
    for s=1:numel(source),sourceMean(s)=mean(Q.AbsGainError_kN(Q.SourceGroup==source(s)));end
    for g=1:numel(groups),groupMean(g)=mean(Q.AbsGainError_kN(Q.Group==groups(g)));end
    actual=[mean(Q.AbsGainError_kN),mean(Q.GainError_kN),mean(sourceMean),mean(groupMean)];
    expected=[GM.MAE_kN(i),GM.Bias_kN(i),GM.SourceEqualMAE_kN(i),GM.GroupEqualMAE_kN(i)];
    metricDelta=max(metricDelta,max(abs(actual-expected)));assert(all(abs(actual-expected)<1e-7));
end
checks=struct('status','PASS','MATLAB',version,'EligibilityCases',eligibilityChecks,...
    'NativeFormulaChecks',nativeChecks,'CapacityMetricRows',height(CM),'GainMetricRows',height(GM),...
    'GainRows',height(G),'MaximumFormulaComponentDifference',maxDelta,...
    'MaximumMetricDifference',metricDelta,'MaximumGainDifference',gainDelta);
end

function x=aslogical(v)
x=strcmpi(string(v),"true")|strcmp(string(v),"1");
end
