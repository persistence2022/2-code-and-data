function report = verify_information_assessment(studyRoot, mode)
if nargin<1 || strlength(string(studyRoot))==0
    studyRoot=fileparts(fileparts(mfilename('fullpath')));
end
if nargin<2, mode="full"; end
studyRoot=char(studyRoot); mode=string(mode);
checks=0; maxRelativeDifference=0; started=datetime('now');
protocol=jsondecode(fileread(fullfile(studyRoot,'Config','protocol.json')));
T=readcsv('Data','experimental_database.csv');
G=readcsv('Data','control_groups.csv');
P=readcsv('Data','source_and_series_predictions.csv');
L=readcsv('Data','candidate_level_predictions.csv');
check(height(T)==115 && numel(unique(T.UniqueID))==115,'115 unique physical specimens');
check(height(G)==32 && numel(unique(G.source))==9,'32 groups in nine sources');
check(all(T.D>2*T.ts) && all(T.NativeF>0) && all(T.NativeFC>0),'positive geometric and strength domain');

near(Jforce(100,2,.2,4000),1.7*pi*96*.2*4000/1000,'force dimensions');
near(Jforce(200,4,.4,4000),4*Jforce(100,2,.2,4000),'quadratic length scaling');
near(Jforce(100,2,.2,8000),2*Jforce(100,2,.2,4000),'linear stress scaling');
near(1.7,3.4/2,'equilibrium increment coefficient');
near(nnSlope([1;2],[2;4],[.5;.5]),2,'known exact through-origin slope');
near(nnSlope([1;2],[-1;-2],[.5;.5]),0,'nonnegative boundary optimum');
near(nnSlope([1;2;3;4],[2;3;5;9],[.125;.125;.25;.5]),22.75/10.875,'unequal hierarchical weights');
ej=[-2;3;7];e0=[1;-4;2];delta=[-2;2];
anchored=(ej-e0)+delta';
near(mean(anchored.^2,'all')-mean(ej.^2),mean(e0.^2)-2*mean(ej.*e0)+mean(delta.^2),'independent zero-mean anchor MSE identity');
toyQ=[100;130;160;190]; toyS=ones(4,1);toyO=[100;180;140;220];toyD=160;
toyThreshold=(toyD-toyQ)./toyS;
for z=[-99,-31,-30,-1,0,1,29,30,59,60,100]
    j=pick(toyQ+toyS*z,toyD);
    symbolic=find(z>=toyThreshold,1,'first');if isempty(symbolic),symbolic=0;end
    check(j==symbolic,'synthetic event enumeration');
end
check(pick(toyQ,toyD)==3 && toyO(3)<toyD,'nonmonotonic insufficient middle level');
check(toyO(pick(toyQ-10,toyD))>=toyD && toyO(pick(toyQ+40,toyD))>=toyD,'disconnected adequate components');
check(~(-100>-100),'positive-anchor boundary strictly excluded');
toyQ=[100;210;130;195];toyS=[1;2;.5;1.5];
for z=[-99.9,-60,-30,0,30,80]
    j=pick(toyQ+toyS*z,toyD);k=find(z>=(toyD-toyQ)./toyS,1);if isempty(k),k=0;end
    check(j==k,'nonmonotonic predicted curve and unequal positive sensitivity');
end

records=cell(height(G),1);gmap=containers.Map('KeyType','char','ValueType','double');
incSource=strings(0,1);incGroup=strings(0,1);incIndex=[];incX=[];incY=[];incDJ=[];incDN=[];incNom=[];
repeatedAnchorIDs=strings(0,1); material=["D","ts","L","fy","NativeFC","NativeF","Ef","Es"];
for gi=1:height(G)
    ids=split(G.ids(gi),'|');[found,ix]=ismember(ids,T.UniqueID);check(all(found),'group physical IDs exist');
    Z=T(ix,:);check(all(Z.SourceGroup==G.source(gi)),'group source identity');
    for v=material,near(Z.(v),repmat(Z.(v)(1),height(Z),1),'exact-control descriptor');end
    tf=unique(Z.Tf);tf=sort(tf);check(all(tf>0)&&numel(tf)>=2,'positive observed candidate thicknesses');
    obs=zeros(numel(tf),1);sd=nan(numel(tf),1);n=zeros(numel(tf),1);lid=cell(numel(tf),1);
    for k=1:numel(tf)
        q=Z.Tf==tf(k);n(k)=sum(q);obs(k)=mean(Z.NuTest(q));lid{k}=sort(Z.UniqueID(q));
        if n(k)>1,sd(k)=std(Z.NuTest(q),0);end
    end
    near(obs(1),mean(Z.NuTest(Z.Tf==tf(1))),'anchor observed mean');
    ac=pi*(Z.D(1)-2*Z.ts(1))^2/4;as=pi*(Z.D(1)^2-(Z.D(1)-2*Z.ts(1))^2)/4;
    nom=(ac*Z.NativeFC(1)+as*Z.fy(1))/1000;
    near([G.Ac_mm2(gi);G.As_mm2(gi);G.nominal_capacity_kN(gi)],[ac;as;nom],'exact areas and nominal force');
    jf=Jforce(Z.D(1),Z.ts(1),tf,Z.NativeF(1));
    records{gi}=struct('group',G.group(gi),'source',G.source(gi),'tf',tf,'obs',obs,'sd',sd,'n',n,'ids',{lid},'n0',obs(1),'nom',nom,'J',jf);
    gmap(char(G.group(gi)))=gi;
    nn=numel(tf)-1;incSource=[incSource;repmat(G.source(gi),nn,1)];incGroup=[incGroup;repmat(G.group(gi),nn,1)];
    incIndex=[incIndex;(0:nn-1)'];incDJ=[incDJ;diff(jf)];incDN=[incDN;diff(obs)];incNom=[incNom;repmat(nom,nn,1)];
    incX=[incX;diff(jf)/nom];incY=[incY;diff(obs)/nom];
    if n(1)>1,repeatedAnchorIDs=[repeatedAnchorIDs;lid{1}];end
end
check(numel(incX)==48 && sum(cellfun(@(x)numel(x.tf),records))==80,'48 gains and 80 candidate levels');
check(numel(unique(repeatedAnchorIDs))==7,'seven genuine first-level replicate IDs');
members=jsondecode(fileread(fullfile(studyRoot,'Data','source_training_membership.json')));
check(numel(members)==44,'44 frozen source-held-out kernel fits');
for m=1:numel(members)
    s=regexp(members(m).path,'source_([^/\\]+)[/\\]','tokens','once');s=string(s{1});
    train=double(members(m).training_indices(:))+1;test=double(members(m).job.test(:))+1;
    check(isequal(sort(train),find(T.SourceGroup~=s)) && isequal(sort(test),find(T.SourceGroup==s)),'whole-source training/test exclusion');
end
P=P(P.scheme=="source",:);check(height(P)==460,'four predictions for each original test');
for li=1:height(L)
    r=records{gmap(char(L.group(li)))};k=find(r.tf==L.Tf_mm(li));check(isscalar(k),'candidate level exists');
    id=split(L.ids(li),'|');check(isequal(sort(id),r.ids{k}),'candidate-level replicate identity');
    pred=P(ismember(P.UniqueID,id)&P.model==L.model(li),:);check(height(pred)==numel(id),'source prediction physical count');
    near(L.observed_mean_kN(li),r.obs(k),'original measured mean');near(L.observed_sd_kN(li),r.sd(k),'original measured sample SD');
    near(L.predicted_mean_kN(li),mean(pred.predicted_kN),'frozen prediction mean');near(L.nominal_capacity_kN(li),r.nom,'nominal force shared');
end
report=struct('status','PASS','mode',mode,'matlab',version,'checks',checks,'groups',height(G),'candidate_levels',80,'controlled_increments',48,'source_fits_checked',44,'replicate_anchor_IDs',repeatedAnchorIDs,'protocol_study',protocol.study);
if mode=="smoke",finish();return;end

F=readcsv('Results','mechanical_fit_coefficients.csv');W=readcsv('Results','mechanical_fit_membership.csv');I=readcsv('Results','mechanical_training_increments.csv');
check(height(F)==9 && height(I)==48,'saved coefficient and increment counts');
beta=containers.Map('KeyType','char','ValueType','double');
for h=1:height(F)
    source=F.held_out_source(h);train=incSource~=source;ts=unique(incSource(train));weights=zeros(sum(train),1);is=incSource(train);ig=incGroup(train);ii=incIndex(train);
    for z=1:numel(weights),weights(z)=1/(numel(ts)*numel(unique(ig(is==is(z))))*sum(ig==ig(z)));end
    near(sum(weights),1,'hierarchical weights sum');x=incX(train);y=incY(train);b=nnSlope(x,y,weights);beta(char(source))=b;
    near([F.beta(h);F.weighted_xy(h);F.weighted_xx(h);F.weighted_SSE(h)],[b;sum(weights.*x.*y);sum(weights.*x.^2);sum(weights.*(y-b*x).^2)],'leave-source coefficient reconstruction');
    check(numel(ts)==8 && ~any(is==source),'scalar fit whole-source exclusion');
    gradient=2*sum(weights.*x.*(b*x-y));
    if b>0,near(gradient,0,'interior weighted normal equation');else,check(gradient>=-1e-12,'nonnegative KKT boundary');end
    testBeta=max(0,b+[-1,-.1,0,.1,1]);objective=arrayfun(@(bb)sum(weights.*(y-bb*x).^2),testBeta);
    check(all(objective>=sum(weights.*(y-b*x).^2)-1e-12),'coefficient objective minimum');
    wk=W(W.held_out_source==source,:);check(height(wk)==sum(train),'coefficient membership count');
    for z=1:height(wk)
        a=find(ig==wk.group(z)&ii==wk.adjacent_index(z));check(isscalar(a)&&wk.source(z)==is(a),'coefficient membership identity');
        near(wk.weight(z),weights(a),'source/group/gain weight');near(wk.normalized_observed_gain(z),y(a),'normalized observed gain');near(wk.normalized_mechanical_gain(z),x(a),'normalized mechanical gain');
    end
end
for z=1:height(I)
    a=find(incGroup==I.group(z)&incIndex==I.adjacent_index(z));check(isscalar(a),'adjacent pair identity');
    near([I.observed_gain_kN(z);I.mechanical_gain_kN(z);I.nominal_capacity_kN(z)],[incDN(a);incDJ(a);incNom(a)],'original physical adjacent gains');
end

V=readcsv('Results','policy_levels.csv');C=readcsv('Data','classical_capacity_predictions.csv');E=readcsv('Data','classical_formula_eligibility.csv');
route=containers.Map('KeyType','char','ValueType','any');[bundle,scope,policy,group]=findgroups(V.scope,V.policy,V.group);
for u=1:numel(scope)
    a=sortrows(V(bundle==u,:),'level_index');r=records{gmap(char(group(u)))};
    check(isequal(a.level_index,(0:numel(r.tf)-1)'),'level ordering');
    near(a.Tf_mm,r.tf,'observed thickness ordering');near(a.observed_mean_kN,r.obs,'saved level truth');near(a.N0_kN,repmat(r.n0,height(a),1),'shared measured anchor');
    if scope(u)~="all"
        ids=vertcat(r.ids{:});ee=E(E.Formula==scope(u)&ismember(E.UniqueID,ids),:);
        check(height(ee)==numel(ids)&&all(truth(ee.Eligible)),'complete formula eligibility');
    end
    pp=policy(u);s=ones(numel(r.tf),1);
    if pp=="Mechanical_calibrated",q=r.n0+beta(char(r.source))*(r.J-r.J(1));
    elseif pp=="Mechanical_unfitted",q=r.n0+r.J-r.J(1);
    else
        model=erase(erase(pp,"_additive"),"_proportional");p=zeros(numel(r.tf),1);
        for k=1:numel(r.tf)
            if startsWith(model,"GPR_")||startsWith(model,"KRR_"),zz=P(ismember(P.UniqueID,r.ids{k})&P.model==model,:);p(k)=mean(zz.predicted_kN);
            else,zz=C(ismember(C.UniqueID,r.ids{k})&C.Model==model&C.Formula==model,:);p(k)=mean(zz.Predicted_kN);end
            check(height(zz)==numel(r.ids{k}),'policy mean physical sample basis');
        end
        check(all(p>0),'positive proportional denominator and sensitivities');
        if endsWith(pp,"_proportional"),s=p/p(1);q=r.n0*s;else,q=r.n0+p-p(1);end
    end
    near(a.prediction_at_zero_kN,q,'independent policy reconstruction');near(a.anchor_sensitivity,s,'independent anchor derivative');
    near(q(1),r.n0,'all policies meet supplied anchor');near(s(1),1,'first-level sensitivity');
    route(char(scope(u)+"|"+policy(u)+"|"+group(u)))=struct('q',a.prediction_at_zero_kN,'s',a.anchor_sensitivity,'r',r);
end

D=readcsv('Results','policy_decisions.csv');[di,ds,dp,dg]=findgroups(D.scope,D.policy,D.group);
for u=1:numel(ds)
    rows=find(di==u);r=records{gmap(char(dg(u)))};key=char(ds(u)+"|"+dp(u)+"|"+dg(u));
    if isKey(route,key),v=route(key);q=v.q;else,q=[];end
    near(sort(D.demand_ratio(rows)),(10:60)'/20,'all common fixed demands');
    near(D.demand_kN(rows),D.demand_ratio(rows)*r.nom,'demand nominal scale');
    for z=rows'
        demand=D.demand_kN(z);j=pick(q,demand);
        if dp(u)=="Always_lowest",j=1;elseif dp(u)=="Always_largest",j=numel(r.tf);end
        o=evaluate(r,j,demand);
        near(D.selected_level_index(z),j-1,'independent policy choice');near(D.oracle_level_index(z),o.oracle-1,'minimum sufficient observed candidate');
        check(D.truth_domain(z)==o.domain,'demand truth domain');check(truth(D.truth_feasible(z))==(o.oracle>0),'truth feasibility');
        names=["adequate_selection","exact_adequate_selection","excess_adequate_selection","insufficient_selection","rejected","adequate_excess_Tf_mm","insufficient_shortfall_fraction","selected_shortfall_fraction_unconditional"];
        for name=names,near(double(truthOrNumber(D.(name)(z))),o.(name),'decision outcome');end
        if j>0,near(D.selected_observed_kN(z),r.obs(j),'selected measured mean');near(D.selected_Tf_mm(z),r.tf(j),'selected thickness');end
    end
end
main=D(D.scope=="all"&D.policy=="GPR_Raw_N_additive"&D.truth_domain=="nontrivial_feasible",:);
check(height(main)==215&&numel(unique(main.group))==32&&numel(unique(main.source))==9,'unchanged primary population');

B=readcsv('Results','anchor_breakpoints.csv');A=readcsv('Results','anchor_choice_intervals.csv');
for z=1:height(B)
    v=route(char(B.scope(z)+"|"+B.policy(z)+"|"+B.group(z)));k=B.level_index(z)+1;
    b=(B.demand_kN(z)-v.q(k))/v.s(k);
    near([B.q0_kN(z);B.sensitivity(z);B.threshold_delta_kN(z);B.threshold_r(z)],[v.q(k);v.s(k);b;b/v.r.n0],'exact affine breakpoint');
end
boundaryProbes=0;boundaryAlignmentCount=0;maxBoundaryAlignment_kN=0;
for z=1:height(A)
    v=route(char(A.scope(z)+"|"+A.policy(z)+"|"+A.group(z)));threshold=(A.demand_kN(z)-v.q)./v.s;
    lo=A.lower_delta_kN(z);hi=A.upper_delta_kN(z);j=A.selected_level_index(z)+1;
    check(lo<hi && lo>=-v.r.n0,'nonempty positive-anchor interval');
    check(truth(A.lower_closed(z))==(lo>-v.r.n0)&&~truth(A.upper_closed(z)),'half-open interval and strict domain boundary');
    if isfinite(hi),mid=lo+(hi-lo)/2;else,mid=lo+max(1,abs(lo)+1);end
    probe=[mid,lo+min((mid-lo)/2,max(1e-8,abs(lo)*1e-8))];
    if isfinite(hi),probe(end+1)=hi-min((hi-mid)/2,max(1e-8,abs(hi)*1e-8));end
    for value=probe
        chosen=pick(v.q+v.s*value,A.demand_kN(z));check(chosen==j,'direct decision inside exact interval');boundaryProbes=boundaryProbes+1;
    end
    if lo>-v.r.n0,event=alignEvent(lo,threshold);chosen=find(event>=threshold,1);if isempty(chosen),chosen=0;end;check(chosen==j,'attained exact lower endpoint');boundaryProbes=boundaryProbes+1;end
    if isfinite(hi),event=alignEvent(hi,threshold);chosen=find(event>=threshold,1);if isempty(chosen),chosen=0;end;check(chosen~=j,'excluded exact upper endpoint');boundaryProbes=boundaryProbes+1;end
    out=evaluate(v.r,j,A.demand_kN(z));check(A.outcome(z)==out.outcome,'nonmonotonic truth interval outcome');
end

Q=readcsv('Results','anchor_replicate_scenarios.csv');check(isequal(sort(unique(Q.anchor_id)),sort(unique(repeatedAnchorIDs))),'all seven real anchor specimen IDs');
for z=1:height(Q)
    v=route(char(Q.scope(z)+"|"+Q.policy(z)+"|"+Q.group(z)));ix=find(T.UniqueID==Q.anchor_id(z));check(isscalar(ix)&&ismember(Q.anchor_id(z),v.r.ids{1}),'actual first-level replicate membership');
    near(Q.anchor_actual_kN(z),T.NuTest(ix),'actual replicate load');delta0=T.NuTest(ix)-v.r.n0;
    near([Q.N0_kN(z);Q.delta_kN(z);Q.r(z);Q.demand_kN(z)],[v.r.n0;delta0;delta0/v.r.n0;Q.demand_ratio(z)*v.r.nom],'replicate input and unchanged demand');
    j=pick(v.q+v.s*delta0,Q.demand_kN(z));near(Q.selected_level_index(z),j-1,'replicate direct choice');o=evaluate(v.r,j,Q.demand_kN(z));check(Q.outcome(z)==o.outcome,'replicate outcome with mean truth');
end
report.policy_levels_checked=height(V);report.decisions_checked=height(D);report.scalar_source_fits_checked=height(F);report.thresholds_checked=height(B);report.choice_intervals_checked=height(A);report.interval_probes=boundaryProbes;report.replicate_cases_checked=height(Q);report.primary_demands=height(main);report.boundary_serialization_alignment_count=boundaryAlignmentCount;report.max_boundary_alignment_kN=maxBoundaryAlignment_kN;
finish();

    function t=readcsv(folder,name)
        t=readtable(fullfile(studyRoot,folder,name),'TextType','string','VariableNamingRule','preserve');
    end
    function check(condition,label)
        checks=checks+1;assert(all(condition,'all'),'InformationAudit:Failure','%s',label);
    end
    function near(actual,expected,label)
        actual=double(actual);expected=double(expected);check(isequal(size(actual),size(expected)),label+" shape");
        sameSpecial=(isnan(actual)&isnan(expected))|(isinf(actual)&isinf(expected)&sign(actual)==sign(expected));
        finite=isfinite(actual)&isfinite(expected);diff=abs(actual(finite)-expected(finite))./max(1,abs(expected(finite)));
        if ~isempty(diff),maxRelativeDifference=max(maxRelativeDifference,max(diff));end
        check(all(sameSpecial|finite,'all')&&all(diff<2e-9),'Numerical match: '+string(label));
    end
    function finish()
        report.checks=checks;report.max_relative_numeric_difference=maxRelativeDifference;report.elapsed_seconds=seconds(datetime('now')-started);report.status='PASS';
        if nargout==0,disp(jsonencode(report,PrettyPrint=true));else,disp("Independent information assessment: PASS ("+checks+" checks)");end
    end
    function event=alignEvent(stored,events)
        [distance,k]=min(abs(events-stored));event=events(k);
        check(distance<=128*eps(max([1,abs(stored),abs(event)])),'same analytic event within floating-point resolution');
        if distance>0,boundaryAlignmentCount=boundaryAlignmentCount+1;maxBoundaryAlignment_kN=max(maxBoundaryAlignment_kN,distance);end
    end
end
function y=Jforce(D,ts,Tf,ff),y=1e-3*1.7*pi*(D-2*ts).*Tf.*ff;end
function b=nnSlope(x,y,w),b=max(0,sum(w.*x.*y)/sum(w.*x.^2));end
function j=pick(q,d),j=find(q>=d,1,'first');if isempty(j),j=0;end;end
function b=truth(x),if islogical(x)||isnumeric(x),b=logical(x);else,b=lower(string(x))=="true"|string(x)=="1";end;end
function x=truthOrNumber(x),if isstring(x)||iscellstr(x),x=double(truth(x));end;end
function o=evaluate(r,j,d)
oracle=pick(r.obs,d);adequate=j>0&&r.obs(j)>=d;insufficient=j>0&&~adequate;
if oracle==0,domain="infeasible";elseif r.obs(1)>=d,domain="lowest_level_sufficient";else,domain="nontrivial_feasible";end
if j==0,outcome="rejected";elseif insufficient,outcome="insufficient";elseif j==oracle,outcome="exact_adequate";else,outcome="excess_adequate";end
excess=NaN;short=NaN;unconditional=0;
if adequate,excess=r.tf(j)-r.tf(oracle);end
if insufficient,short=(d-r.obs(j))/d;unconditional=short;end
o=struct('oracle',oracle,'domain',domain,'outcome',outcome,'adequate_selection',double(adequate),'exact_adequate_selection',double(adequate&&j==oracle),'excess_adequate_selection',double(adequate&&j~=oracle),'insufficient_selection',double(insufficient),'rejected',double(j==0),'adequate_excess_Tf_mm',excess,'insufficient_shortfall_fraction',short,'selected_shortfall_fraction_unconditional',unconditional);
end
