function outcome=independent_gains(root)

read=@(n)readtable(fullfile(root,n),'TextType','string','VariableNamingRule','preserve','Encoding','UTF-8');
a=read('Information_Assessment/Results/mechanical_training_increments.csv');
d=read('Expanded_database/Data/experimental_database.csv');
F=loadGains(fullfile(root,'Decision_study','Results','reference_gain_pairs.csv'));
H=loadGains(fullfile(root,'Decision_study','Results','reference_gain_summary.csv'));
w=read('Decision_study/Results/source_ratio_identity.csv');
n=height(a);
obs=zeros(n,1);
force=obs;
base=obs;
orig=false(n,1);
for i=1:n
    lo=d(ismember(d.UniqueID,split(a.lower_ids(i),"|")),:);
    hi=d(ismember(d.UniqueID,split(a.upper_ids(i),"|")),:);
    assert(height(lo)>0 && height(hi)>0)
    q=[lo;hi];
    assert(numel(unique(q.Cohort))==1 && numel(unique(q.SourceGroup))==1)
    orig(i)=startsWith(q.Cohort(1),"Original");
    assert(all(q.SourceGroup==a.source(i)));
    D=q.D(1);
    t=q.ts(1);
    Dcore=D-2*t;
    assert(Dcore>0 && max(lo.Tf)<min(hi.Tf));
    obs(i)=mean(hi.NuTest)-mean(lo.NuTest);
    force(i)=1.7*pi*Dcore*q.NativeF(1)*(mean(hi.Tf)-mean(lo.Tf))/1000;
    fc=q.ReportedConcrete_MPa(1);
    if contains(lower(q.ConcreteTest(1)),"cube")
        fc=0.4*fc^(7/6);
    else
        assert(contains(lower(q.ConcreteTest(1)),"cylinder"))
    end
    assert(abs(fc-q.NativeFC(1))<1e-7)
    base(i)=pi*(Dcore^2*fc+(D^2-Dcore^2)*q.fy(1))/4000;
end
assert(nnz(orig)==37 && nnz(~orig)==11 && all(obs>0) && all(force>0));
err=max(abs([obs-a.observed_gain_kN,force-a.mechanical_gain_kN,base-a.nominal_capacity_kN]),[],'all');
x=force./base;
y=obs./base;
checks=0;
smean=@(v,sel)mean(splitapply(@mean,splitapply(@mean,v(sel),findgroups(a.group(sel))), ...
    findgroups(splitapply(@(z)z(1),a.source(sel),findgroups(a.group(sel))))));
for code=["79","transfer","115"]
    train=orig;
    selected=orig;
    if code=="transfer"
        selected=~orig;
    elseif code=="115"
        train=true(n,1);
        selected=train;
    end
    hat=zeros(n,2);
    for s=unique(a.source(selected))'
        mask=train & a.source~=s;
        target=selected & a.source==s;
        beta=[smean(y./x,mask),smean(x.*y,mask)/smean(x.^2,mask)];
        hat(target,:)=force(target)*beta;
        if code~="transfer"
            rec=w(w.fit==str2double(code) & w.source==s,:);
            assert(height(rec)==1)
            h=smean(y./x,target);
            grand=smean(y./x,train);
            ns=numel(unique(a.source(train)));
            err=max([err,abs(h-rec.source_ratio),abs(grand-rec.all_source_ratio), ...
                abs(beta(1)-h-ns/(ns-1)*(grand-h)),abs(beta(1)-rec.training_ratio)]);
        end
    end
    for r=1:2
        rules=["Mean_ratio","Mechanical_calibrated"];
        model=rules(r);
        for k=find(selected)'
            idx=F.model==model & F.fit==code & F.group==a.group(k) & F.adjacent_index==a.adjacent_index(k);
            assert(any(idx))
            err=max([err;abs(hat(k,r)-F.predicted_kN(idx));abs(obs(k)-F.observed_kN(idx))]);
            checks=checks+nnz(idx);
        end
        out=H(H.model==model & H.fit==code & H.source=="all",:);
        for i=1:height(out)
            use=selected;
            if out.pop(i)=="additional",use=use & ~orig;end
            if out.pop(i)=="original",use=use & orig;end
            loss=abs(hat(:,r)-obs);
            if out.weight(i)=="pair"
                mae=mean(loss(use));
            else
                mae=smean(loss,use);
            end
            err=max(err,abs(mae-out.gain_MAE_kN(i)));
        end
    end
end
assert(checks==288 && err<1e-7);
outcome=struct('unique_observed_pairs',n,'mechanical_comparisons',checks,'maximum_absolute_discrepancy',err);
end

function T=loadGains(filename)
opts=detectImportOptions(filename,'Encoding','UTF-8','TextType','string','VariableNamingRule','preserve');
opts=setvartype(opts,{'fit','model','source','pop'},'string');
T=readtable(filename,opts);
assert(any(T.fit=="transfer"));
end
