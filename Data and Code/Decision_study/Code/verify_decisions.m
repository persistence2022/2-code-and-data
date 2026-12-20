function stats = verify_decisions(root)
if nargin==0
    root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
end
read=@(n)readtable(fullfile(root,n),'TextType','string','VariableNamingRule','preserve','Encoding','UTF-8');
t=read('Information_Assessment/Data/candidate_level_predictions.csv');
d=read('Expanded_database/Data/experimental_database.csv');
p=read('Expanded_database/Results/formal/predictions.csv');
p=p(p.scheme=="source",:);
v=read('Decision_study/Results/group_diagnostics.csv');
m=read('Decision_study/Results/absolute_error_identity.csv');
sh=read('Decision_study/Results/shift_response.csv');
s=read('Decision_study/Results/mechanical_slopes.csv');
b=read('Information_Assessment/Results/mechanical_training_increments.csv');
assert(height(d)==115 && height(t)==320 && height(p)==460 && height(sh)==128)
names=unique(t.model);
groups=unique(t.group);
maxErr=0;
n=0;
for i=1:height(s)
    r=b(b.source~=s.omitted(i),:);
    values=splitapply(@mean,r.observed_gain_kN./r.mechanical_gain_kN,findgroups(r.group));
    src=splitapply(@(x)x(1),r.source,findgroups(r.group));
    mu=mean(splitapply(@mean,values,findgroups(src)));
    maxErr=max(maxErr,abs(mu-s.Mean_ratio(i)));
end
for i=1:numel(names)
    u=[];z=[];
    for j=1:numel(groups)
        a=sortrows(t(t.model==names(i) & t.group==groups(j),:),'Tf_mm');
        y=a.observed_mean_kN;
        q=a.predicted_mean_kN;
        for k=1:height(a)
            id=split(a.ids(k),"|");
            test=p(p.model==names(i) & ismember(p.UniqueID,id),:);
            assert(height(test)==a.n(k) && all(test.SourceGroup==a.source(k)))
            maxErr=max([maxErr,abs(mean(test.predicted_kN)-q(k)),abs(mean(d.NuTest(ismember(d.UniqueID,id)))-y(k))]);
        end
        e=q-y;
        u=[u;e(1:end-1)];
        z=[z;e(2:end)];
        r=b(b.group==groups(j),:);
        r=sortrows(r,'adjacent_index');
        mu=s.Mean_ratio(s.omitted==a.source(1));
        raw=[q,[y(1);q(2:end)],y(1)+q-q(1),y(1)+mu*[0;cumsum(r.mechanical_gain_kN)]];
        types=[names(i),names(i)+"_screen",names(i)+"_additive","Mean_ratio"];
        for h=1:numel(types)
            f=raw(:,h);
            lo=max(y(1),[-Inf;cummax(f(1:end-1))]);
            hi=min(y(end),f);
            tot=sum(max(hi-lo,0));
            met=sum(max(min(hi,y)-lo,0));
            opt=sum(max(min(hi,y)-max(lo,[-Inf;y(1:end-1)]),0));
            span=y(end)-y(1);
            actual=100*[met,tot-met,span-tot,opt,met-opt]/span;
            row=v(v.group==groups(j) & v.rule==types(h) & v.domain=="full",:);
            assert(height(row)==1);
            expected=[row.sufficient,row.insufficient,row.rejected,row.minimum,row.excess];
            maxErr=max(maxErr,max(abs(expected-actual)));
            n=n+1;
            if h==2,w0=actual;end
            if h==3
                point=sh(sh.group==groups(j) & sh.model==names(i),:);
                check=[point.additive_sufficient_change_pp,point.additive_insufficient_change_pp,point.additive_rejected_change_pp];
                maxErr=max(maxErr,max(abs(actual(1:3)-w0(1:3)-check)));
            end
        end
    end
    assert(numel(u)==48);
    avg=mean(abs([u;z]));
    overlap=mean(min(abs(u),abs(z)).*(u.*z>0));
    loss=mean(abs(z-u));
    r=m(m.model==names(i) & m.fit=="expanded115" & m.cohort=="expanded",:);
    assert(height(r)==1);
    maxErr=max([maxErr,abs(avg-r.mean_endpoint_abs_kN),abs(overlap-r.overlap_kN),abs(loss-r.mean_abs_gain_kN),abs(2*(avg-overlap)-loss)]);
end
assert(maxErr<1e-7)
diag=independent_shift(root);
disp(diag);
disp(independent_gains(root));
stats=struct('sources',numel(unique(t.source)),'groups',numel(groups),'models',numel(names),'interval_vectors',n,'maximum_absolute_discrepancy',maxErr);
end
