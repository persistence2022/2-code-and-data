function run_diagnostics(mode)
if nargin==0, mode='full'; end
root=fileparts(fileparts(mfilename('fullpath'))); inp=fullfile(root,'Inputs');
out=fullfile(root,'Results'); if ~isfolder(out),mkdir(out);end
models=["GPR_Membrane6_N","GPR_Raw_N"];
paths=readtable(fullfile(inp,'path_inputs.csv'),'TextType','string');
data=readtable(fullfile(inp,'main79_numeric.csv'),'TextType','string');
if strcmp(mode,'smoke'),paths=paths(1:2,:); grids=401; else,grids=[401 801 1601];end
pairs=readtable(fullfile(inp,'paired_endpoints.csv'),'TextType','string');
pairs.e1=pairs.predicted_low-pairs.observed_low;
pairs.e2=pairs.predicted_high-pairs.observed_high;
pairs.common=(pairs.e1+pairs.e2)/2;
pairs.difference=pairs.e2-pairs.e1;
pairs.identity_error=abs(pairs.difference-pairs.archived_error);
assert(max(pairs.identity_error)<1e-9);
pairs.square_identity_error=abs((pairs.e1.^2+pairs.e2.^2)/2-pairs.common.^2-pairs.difference.^2/4);
res={};uniq=table();
for mi=1:2
    p=pairs(pairs.model==models(mi),:);
    ids=unique([p.from_id;p.to_id]);assert(numel(ids)==63);
    u=table();u.model=repmat(models(mi),numel(ids),1);u.UniqueID=ids;
    u.source=strings(numel(ids),1);u.strict_group=strings(numel(ids),1);
    u.observed_kN=zeros(numel(ids),1);u.predicted_kN=u.observed_kN;
    for j=1:numel(ids)
        k=find(p.from_id==ids(j),1);low=true;
        if isempty(k),k=find(p.to_id==ids(j),1);low=false;end
        u.source(j)=p.source(k);u.strict_group(j)=p.strict_group(k);
        if low,u.observed_kN(j)=p.observed_low(k);u.predicted_kN(j)=p.predicted_low(k);
        else,u.observed_kN(j)=p.observed_high(k);u.predicted_kN(j)=p.predicted_high(k);end
    end
    u.error_kN=u.predicted_kN-u.observed_kN;u.group_mean_error=zeros(height(u),1);
    for g=unique(u.strict_group)',mask=u.strict_group==g;u.group_mean_error(mask)=mean(u.error_kN(mask));end
    u.centered_error=u.error_kN-u.group_mean_error;uniq=[uniq;u];
    observed_gain=p.observed_high-p.observed_low;assert(all(observed_gain>0));relative=100*abs(p.difference)./observed_gain;
    res(end+1,:)={models(mi),height(u),height(p),mean(abs(u.error_kN)),mean(100*abs(u.error_kN)./u.observed_kN),sqrt(mean(u.error_kN.^2)),mean(abs(p.difference)),sqrt(mean(p.difference.^2)),mean(p.difference),mean(p.common),sqrt(mean(p.common.^2)),mean(p.common.^2)/mean((p.e1.^2+p.e2.^2)/2),sum(p.e1.*p.e2>0),sqrt(mean(u.centered_error.^2)),median(relative),sum(relative>50),sum(relative>100),100*mean(abs(p.difference))/mean(observed_gain)};
end
summary=cell2table(res,'VariableNames',{'model','unique_n','pairs','capacity_MAE_kN','capacity_MAPE_percent','capacity_RMSE_kN','gain_MAE_kN','gain_RMSE_kN','gain_bias_kN','common_mean_kN','common_RMS_kN','common_square_fraction','same_sign_pairs','within_group_RMSE_kN','median_absolute_relative_gain_error_percent','gain_error_over50pct_count','gain_error_over100pct_count','gain_MAE_over_mean_observed_gain_percent'});
suffix="";if strcmp(mode,'smoke'),suffix="_smoke";end
writetable(pairs,fullfile(out,"paired_residuals"+suffix+".csv"));
writetable(uniq,fullfile(out,"unique63_residuals"+suffix+".csv"));
writetable(summary,fullfile(out,"residual_summary"+suffix+".csv"));
allDense=table();rows={};fdrows={};native=readtable(fullfile(inp,'native_full79_predictions.csv'),'TextType','string');
replay={};steps=[1e-3 1e-4 1e-5 1e-6];example=table();
for mi=1:2
    f=load(fullfile(inp,models(mi)+".mat"));f.keep=logical(f.keep);f.sd=f.sd(:)';f.mu=f.mu(:)';f.keep=f.keep(:)';
    f.length_scale=f.length_scale(:)';f.y=f.y(:);f.Z=double(f.Z);
    r2=distances(f.Z,f.Z,f.length_scale);v=sqrt(3*r2);
    K=f.amplitude*(1+v).*exp(-v)+(f.noise+f.regularizer)*eye(size(f.Z,1));
    L=chol(K,'lower');f.alpha=L'\(L\f.y);
    [pr,~]=evaluate(f,data);n=native(native.model==models(mi),:);
    [tf,ix]=ismember(data.UniqueID,n.UniqueID);assert(all(tf));maxerr=max(abs(pr-n.predicted_kN(ix)));
    assert(all(abs(pr-n.predicted_kN(ix))<=2e-6+2e-9*abs(n.predicted_kN(ix))));
    replay(end+1,:)={models(mi),maxerr,max(abs(f.alpha-f.native_alpha(:)))};
    for gi=1:height(paths)
        a=paths(gi,:);
        for ng=grids
            t=repmat(a,ng,1);t.Tf=linspace(a.Tmin,a.Tmax,ng)';
            [pred,elas,nearest]=evaluate(f,t);der=pred.*elas./t.Tf;
            rows(end+1,:)={models(mi),a.strict_group,a.panel_order,a.source,ng,min(elas),max(elas),sum(elas< -1e-8),min(diff(pred)),min(der),max(der)};
            if ng==max(grids)
                q=table(repmat(models(mi),ng,1),repmat(a.strict_group,ng,1),repmat(a.panel_order,ng,1),repmat(a.source,ng,1),t.Tf,pred,elas,der,nearest,'VariableNames',{'model','strict_group','panel_order','source','Tf_mm','capacity_kN','elasticity','derivative_kN_per_mm','nearest_RMS'});
                allDense=[allDense;q];
                for h=steps
                    [ef,stencil]=fd_elasticity(f,t,h,a.Tmin,a.Tmax);
                    fdrows(end+1,:)={models(mi),a.strict_group,h,max(abs(ef-elas)),sqrt(mean((ef-elas).^2)),sum(stencil==0),sum(stencil==1),sum(stencil==-1)};
                end
            end
        end
        if gi==1
            t=repmat(a,2,1);t.Tf=[a.Tmin;a.Tmax];[pr,el,near]=evaluate(f,t);
            e=t;e.model=repmat(models(mi),2,1);e.predicted_capacity_kN=pr;e.elasticity=el;e.nearest_RMS=near;
            e.Nref_kN=.001*t.D.^2.*t.NativeFC;e.J_kN=.001*1.7*pi*(t.D-2*t.ts).*t.Tf.*t.NativeF;
            example=[example;e];
        end
    end
end
pathsum=cell2table(rows,'VariableNames',{'model','strict_group','panel_order','source','grid_n','min_elasticity','max_elasticity','negative_grid_points','min_adjacent_capacity_difference_kN','min_derivative_kN_per_mm','max_derivative_kN_per_mm'});
fdsum=cell2table(fdrows,'VariableNames',{'model','strict_group','log_step','max_abs_elasticity_error','RMS_elasticity_error','central_count','forward_count','backward_count'});
writetable(allDense,fullfile(out,"dense_paths"+suffix+".csv"));writetable(pathsum,fullfile(out,"grid_convergence"+suffix+".csv"));writetable(fdsum,fullfile(out,"derivative_convergence"+suffix+".csv"));writetable(example,fullfile(out,"engineering_example"+suffix+".csv"));
audit=struct('status','PASS','mode',mode,'matlab_release',version('-release'),'groups',height(paths),'models',2,'grid_sizes',grids,'derivative_log_steps',steps,'pair_identity_max_kN',max(pairs.identity_error),'pair_square_identity_max_kN2',max(pairs.square_identity_error),'native_prediction_max_kN',max(cell2mat(replay(:,2))),'negative_grid_points',sum(pathsum.negative_grid_points),'max_fd_error',max(fdsum.max_abs_elasticity_error),'no_training',true,'scope','Fixed full-cohort estimators evaluated on finite observed-thickness grids.');
disp(audit);
end
function r2=distances(a,b,ell)
a=a./ell;b=b./ell;
r2=zeros(size(a,1),size(b,1));for j=1:size(a,2),r2=r2+(a(:,j)-b(:,j)').^2;end
end
function [pred,elas,nearest]=evaluate(f,t)
if strcmp(string(f.view),"Raw_N")
    x=log([t.D,t.ts,t.L,t.Tf,t.fy,t.NativeFC,t.NativeF,t.Ef,t.Es]); off=ones(height(t),1);direction=zeros(1,11);direction(4)=1;
else
    x=log([t.ts./t.D,t.L./t.D,t.fy./t.NativeFC,t.Es./t.NativeFC,t.Tf.*t.NativeF./(t.D.*t.NativeFC),t.Tf.*t.Ef./(t.D.*t.NativeFC)]);
    off=.001*t.D.^2.*t.NativeFC;direction=zeros(1,8);direction([5 6])=1;
end
x=[x,double(t.FRPType=="GFRP"),double(t.FRPType=="BFRP")];z=(x(:,f.keep)-f.mu(f.keep))./f.sd(f.keep);
dz=direction(f.keep)./f.sd(f.keep);r2=distances(z,f.Z,f.length_scale);v=sqrt(3*r2);
ks=f.amplitude*(1+v).*exp(-v);logn=log(off)+f.ym+f.ys*(ks*f.alpha);pred=exp(logn);
s=zeros(height(t),size(f.Z,1));for j=1:size(z,2),s=s+(z(:,j)-f.Z(:,j)')*dz(j)/f.length_scale(j)^2;end
dk=-3*f.amplitude*exp(-v).*s;elas=f.ys*(dk*f.alpha);
nearest=sqrt(min(distances(z,f.Z,ones(1,size(z,2))),[],2)/size(z,2));
end
function [ef,stencil]=fd_elasticity(f,t,h,tmin,tmax)
x=log(t.Tf);lo=log(tmin);hi=log(tmax);stencil=zeros(height(t),1);
stencil(x-h<lo)=1;stencil(x+h>hi)=-1;
u=t;v=t;w=t;
u.Tf=exp(x-h);v.Tf=exp(x+h);w.Tf=t.Tf;
fw=stencil==1;bw=stencil==-1;
u.Tf(fw)=t.Tf(fw);v.Tf(fw)=exp(x(fw)+h);w.Tf(fw)=exp(x(fw)+2*h);
u.Tf(bw)=t.Tf(bw);v.Tf(bw)=exp(x(bw)-h);w.Tf(bw)=exp(x(bw)-2*h);
assert(min([u.Tf;v.Tf;w.Tf])>=tmin*(1-1e-12)&&max([u.Tf;v.Tf;w.Tf])<=tmax*(1+1e-12));
a=log(evaluate(f,u));b=log(evaluate(f,v));c=log(evaluate(f,w));ef=(b-a)/(2*h);
ef(fw)=(-3*a(fw)+4*b(fw)-c(fw))/(2*h);ef(bw)=(3*a(bw)-4*b(bw)+c(bw))/(2*h);
end
