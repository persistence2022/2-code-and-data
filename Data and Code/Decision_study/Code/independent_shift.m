function results=independent_shift(root)
loadcsv=@(name)readtable(fullfile(root,name),'TextType','string','VariableNamingRule','preserve','Encoding','UTF-8');
g=loadcsv('Decision_study/Results/selection_floor_by_group.csv');
c=loadcsv('Information_Assessment/Data/candidate_level_predictions.csv');
q=loadcsv('Decision_study/Results/selection_floor.csv');
d=loadcsv('Decision_study/Results/selection_floor_intervals.csv');
assert(height(g)==880 && height(q)==55 && height(d)==7);
dev=0;
n=0;
for i=1:height(g)
    x=g(i,:);
    y=[x.b_kN,x.m_kN,x.h_kN];
    gap=x.predicted_upper_gain;
    band=y(3)-y(1);
    u=[y(2)-x.upper_kN,y(3)-x.lower_kN];
    assert(abs(diff(u)-gap)<1.e-8);
    k=strrep(x.rule,'_additive','');
    if x.arm=="original" && any(c.model==k)
        a=sortrows(c(c.group==x.group & c.model==k,:),'Tf_mm');
        dev=max([dev,max(abs(a.observed_mean_kN'-y)),max(abs(a.predicted_mean_kN(2:3)'-u)),abs(y(1)-a.predicted_mean_kN(1)-x.shift_kN)]);
    end
    nodes=unique([y-u(1),y-u(2),x.shift_kN]);
    offsets=[nodes,(nodes(2:end)+nodes(1:end-1))/2,nodes(1)-band,nodes(end)+band];
    scores=zeros(numel(offsets),1);
    for j=1:numel(offsets)
        r=u+offsets(j);
        cuts=unique([y,r(r>y(1)&r<y(3))]);
        requests=(cuts(1:end-1)+cuts(2:end))/2;
        ok=(r(1)>=requests & requests<=y(2)) | (r(1)<requests & r(2)>=requests);
        scores(j)=100*sum(diff(cuts).*(~ok))/band;
        if offsets(j)==x.shift_kN,dev=max(dev,abs(scores(j)-x.loss_pct));end
    end
    assert(logical(x.positive_floor)==(gap<diff(y(2:3))-1e-9));
    dev=max([dev,abs(min(scores)-x.floor_pct),abs(min(scores)+x.distance_pct-x.loss_pct)]);
    n=n+numel(offsets);
end
for i=1:height(q)
    t=g(g.arm==q.arm(i) & g.rep==q.rep(i) & g.rule==q.rule(i),:);
    assert(height(t)==16)
    gid=findgroups(t.source);
    dev=max([dev,abs(mean(splitapply(@mean,t.floor_pct,gid))-q.floor_pct(i)),abs(mean(splitapply(@mean,t.loss_pct,gid))-q.loss_pct(i))]);
end
assert(dev<1.e-7)
results=struct('three_level_cases',height(g),'offsets',n,'maximum_discrepancy',dev);
end
