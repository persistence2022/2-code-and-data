function result = run_theory_validation(root)
if nargin<1
    root=fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
end
outdir=fullfile(root,'Theory');if ~isfolder(outdir),mkdir(outdir);end
fprintf('MATLAB %s; UTC %s\n',version,string(datetime('now','TimeZone','UTC')));
rng(541037,'twister');
checks=struct('Name',{},'Value',{},'Tolerance',{},'Passed',{});
P=[-1 1 0 0 0 0 0 0 0;-1 0 1 0 0 0 0 0 0;-1 0 0 1 0 0 0 0 0;...
   0 0 0 0 1 -1 0 0 0;0 0 0 0 0 -1 1 0 0;0 0 0 0 0 -1 0 1 0;0 0 0 0 0 -1 0 0 1];
U=[1 1 1 1 0 0 0 0 0;0 0 0 0 1 1 1 1 1];
P9=[P;eye_row(1,9);eye_row(6,9)];
Q=[1 0 0 0 0 0 0;0 1 0 0 0 0 0;0 0 0 1 0 0 0;0 0 0 0 0 0 1;0 0 1 0 1 0 0;0 0 1 0 0 1 0];
v1=[0;0;1;0;-1;-1;0];comparison=[0;0;0;0;0;1;1];
add('dimension_matrix_rank',abs(rank(U)-2),0);
add('complete_pi_exponent_rank',abs(rank(P)-7),0);
add('complete_pi9_exponent_rank',abs(rank(P9)-9),0);
add('complete_pi9_absdet_one',abs(abs(det(P9))-1),1e-13);
add('pi_annihilates_units',max(abs(P*U'),[],'all'),1e-14);
add('membrane_rank',abs(rank(Q)-6),0);
add('membrane_gauge_null',max(abs(Q*v1)),1e-14);
n=100;D=exp(log(100)+rand(n,1)*log(8));ts=D.*(.005+.12*rand(n,1));
x=[D,ts,D.*(1+3*rand(n,1)),.1+2*rand(n,1),200+400*rand(n,1),20+80*rand(n,1),...
    1200+3500*rand(n,1),40000+240000*rand(n,1),170000+60000*rand(n,1)];
z=theory_pi_features(x);xr=exp(z.Pi9/P9');
add('inverse_pi9_reconstruction_max_relative',max(abs(xr./x-1),[],'all'),2e-13);
add('pi7_linear_transform_max_error',max(abs(z.Pi7-log(x)*P'),[],'all'),5e-14);
add('membrane_transform_max_error',max(abs(z.Membrane6-z.Pi7*Q'),[],'all'),5e-14);
a=z.Pi7(:,1);h=1-2*exp(a);ratio=pi*h.^2/4+sqrt(2.92)*pi*h.*exp(a+z.Pi7(:,4))+1.7*pi*h.*exp(z.Pi7(:,3)+z.Pi7(:,5));
add('mechanics_ratio_dimensionless_max_relative',max(abs(ratio./(z.M./z.Nref)-1)),5e-14);
target=1800+rand(n,1)*5000;
add('response_offset_identity',max(abs(log(target./z.Nref)-log(target./z.M)-log(z.M./z.Nref))),5e-14);
Jerr=0;Jrankerr=0;minorerr=0;nullerr=0;steps=[1e-3 1e-4];derivdiff=0;
for k=1:n
    ak=a(k);hk=h(k);
    J=[1/hk 0 0 1 0 0 0;2*exp(ak)/hk 0 1 0 1 0 0;-1 0 1 0 0 1 -1;-1 0 0 0 0 0 0;0 1 0 0 0 0 0];
    Jrankerr=max(Jrankerr,abs(rank(J)-5));minorerr=max(minorerr,abs(det(J(:,[1 2 4 5 6]))+1));
    nullerr=max(nullerr,max(abs(J*[v1 comparison]),[],'all'));
    Js=cell(2,1);
    for si=1:2
        epsh=steps(si);Js{si}=zeros(5,7);
        for c=1:7
            up=z.Pi7(k,:);um=up;up(c)=up(c)+epsh;um(c)=um(c)-epsh;
            Js{si}(:,c)=(compact_from_pi(up)-compact_from_pi(um))'/(2*epsh);
        end
    end
    Jerr=max(Jerr,max(abs(Js{2}-J),[],'all'));
    derivdiff=max(derivdiff,max(abs(Js{2}-Js{1}),[],'all'));
end
add('compact_rank_all_fixtures',Jrankerr,0);add('compact_exact_minor_minus_one',minorerr,1e-13);
add('compact_two_null_directions',nullerr,1e-13);add('compact_analytic_vs_fd_1e4',Jerr,1e-7);
add('compact_fd_1e3_vs_1e4',derivdiff,1e-5);
gauge=x;gauge(:,4)=x(:,4)*1.7;gauge(:,7)=x(:,7)/1.7;gauge(:,8)=x(:,8)/1.7;zg=theory_pi_features(gauge);
moduli=x;moduli(:,8:9)=x(:,8:9)*1.2;zm=theory_pi_features(moduli);
add('gauge_preserves_old_features',max(abs(zg.Compact5-z.Compact5),[],'all'),5e-14);
add('gauge_preserves_membrane_features',max(abs(zg.Membrane6-z.Membrane6),[],'all'),5e-14);
add('gauge_preserves_M_relative',max(abs(zg.M./z.M-1)),5e-14);
add('modulus_direction_preserves_old_features',max(abs(zm.Compact5-z.Compact5),[],'all'),5e-14);
add('modulus_direction_preserves_M_relative',max(abs(zm.M./z.M-1)),5e-14);
add('gauge_changes_pi7_by_expected_log_factor',abs(max(abs(zg.Pi7-z.Pi7),[],'all')-log(1.7)),5e-14);
add('modulus_changes_membrane_by_expected_log_factor',abs(max(abs(zm.Membrane6-z.Membrane6),[],'all')-log(1.2)),5e-14);
xs=x;xs(:,1:4)=xs(:,1:4)/1000;xs(:,5:9)=xs(:,5:9)*1e6;ds=xs(:,1)-2*xs(:,2);
siC=pi/4*ds.^2.*xs(:,6)/1000;siS=sqrt(2.92)*pi*ds.*xs(:,2).*xs(:,5)/1000;
siJ=1.7*pi*ds.*xs(:,4).*xs(:,7)/1000;
add('independent_SI_C_S_J_relative',max(abs([siC siS siJ]./[z.C z.S z.J]-1),[],'all'),5e-14);
mu=sqrt(((3.4-1)^2+3)/3);add('coefficient_derivation',abs(mu-sqrt(2.92)),1e-14);
kk=3.4;AA=13.7;qs=AA*(kk-1)/sqrt(9+3*(kk-1)^2);
g=@(q)(kk-1)*q+sqrt(AA^2-3*q.^2);
add('corrected_stationary_value',abs(g(qs)/AA-sqrt(2.92)),1e-13);
add('corrected_stationarity',abs(kk-1-3*qs/sqrt(AA^2-3*qs^2)),1e-13);
add('stationary_is_maximum_fixture',max(0,max(g(linspace(0,AA/2,10001)))-g(qs)),1e-12);
add('stationary_steel_compression_domain',max(0,qs/AA-.5),0);
qq=z.Compact5;ss=z.Pi7(:,7);aa=-qq(:,4);hh=1-2*exp(aa);
recw=[aa,qq(:,5),qq(:,1)-log(4*sqrt(2.92))-aa+log(hh),ss,qq(:,2)-log(6.8)+log(hh),qq(:,3)+ss+aa];
add('membrane_recovery_from_compact_plus_elastic_scale',max(abs(recw-z.Membrane6),[],'all'),5e-14);
simerr=0;eulerL=0;eulerS=0;gradientstep=0;
for oi=1:2
    base=manufactured(x,oi);lambda=[.3 1.4 2.5];eta=[.4 1.2 3.1];
    for li=1:numel(lambda)
        scaled=x;scaled(:,1:4)=lambda(li)*x(:,1:4);scaled(:,5:9)=eta(li)*x(:,5:9);
        ys=manufactured(scaled,oi);simerr=max(simerr,max(abs(ys./(base*lambda(li)^2*eta(li))-1)));
    end
    grads=cell(2,1);
    for si=1:2
        epsh=steps(si);gg=zeros(n,9);
        for c=1:9
            xp=x;xm=x;xp(:,c)=xp(:,c)*exp(epsh);xm(:,c)=xm(:,c)*exp(-epsh);
            gg(:,c)=(log(manufactured(xp,oi))-log(manufactured(xm,oi)))/(2*epsh);
        end
        grads{si}=gg;
    end
    gradientstep=max(gradientstep,max(abs(grads{1}-grads{2}),[],'all'));
    eulerL=max(eulerL,max(abs(sum(grads{2}(:,1:4),2)-2)));
    eulerS=max(eulerS,max(abs(sum(grads{2}(:,5:9),2)-1)));
end
add('conditional_surrogate_similarity',simerr,5e-13);
add('Euler_log_length_sum_is_2',eulerL,1e-7);add('Euler_log_stress_sum_is_1',eulerS,1e-7);
add('Euler_fd_1e3_vs_1e4',gradientstep,1e-5);
for which=[6 5]
    gradient=zeros(n,9);epsh=1e-4;
    for c=1:9
        xp=x;xm=x;xp(:,c)=xp(:,c)*exp(epsh);xm(:,c)=xm(:,c)*exp(-epsh);
        gradient(:,c)=(log(manufactured_quotient(xp,which))-log(manufactured_quotient(xm,which)))/(2*epsh);
    end
    add(sprintf('quotient%d_gauge_gradient_identity',which),max(abs(gradient(:,4)-gradient(:,7)-gradient(:,8))),1e-7);
    if which==5,add('compact_common_moduli_gradient_identity',max(abs(gradient(:,8)+gradient(:,9))),1e-7);end
end
ref=fullfile(outdir,'python_feature_reference.csv');dataRows=0;
if isfile(ref)
    t=readtable(ref,'VariableNamingRule','preserve');dataRows=height(t);
    xx=t{:,{'D','ts','L','Tf','fy','NativeFC','NativeF','Ef','Es'}};zz=theory_pi_features(xx);
    fields={'C','S','J','M','Nref'};
    for k=1:numel(fields),f=fields{k};add(['actual_data_Python_' f],max(abs(zz.(f)./t.(f)-1)),5e-13);end
    add('actual_data_Python_pi7',max(abs(zz.Pi7-t{:,compose('Pi7_%d',1:7)}),[],'all'),5e-13);
    add('actual_data_Python_pi9',max(abs(zz.Pi9-t{:,compose('Pi9_%d',1:9)}),[],'all'),5e-13);
    add('actual_data_Python_compact5',max(abs(zz.Compact5-t{:,compose('Compact5_%d',1:5)}),[],'all'),5e-13);
    if ismember('Membrane6_1',t.Properties.VariableNames)
        add('actual_data_Python_membrane6',max(abs(zz.Membrane6-t{:,compose('Membrane6_%d',1:6)}),[],'all'),5e-13);
    end
end
fixture=x(1,:);f1=fixture;f1([4 7 8])=f1([4 7 8]).*[1.7 1/1.7 1/1.7];f2=fixture;f2(8:9)=f2(8:9)*1.2;
ft=array2table([fixture;f1;f2],'VariableNames',{'D','ts','L','Tf','fy','fc','ff','Ef','Es'});
ft.Kind=["software_fixture_base";"membrane_gauge_transform";"common_modulus_transform"];
fz=theory_pi_features([fixture;f1;f2]);ft.M_kN=fz.M;ft.Nref_kN=fz.Nref;
ft.ManufacturedResponse_kN=fz.Nref.*(1+.1*tanh(fz.Pi7(:,7)-log(5000)));
writetable(ft,fullfile(outdir,'analytical_counterexample_fixtures_NOT_EXPERIMENTS.csv'));
result=struct('status','PASS','MATLAB',version,'timestamp_UTC',char(datetime('now','TimeZone','UTC')), ...
    'fixture_count',n,'actual_data_rows',dataRows,'check_count',numel(checks),'checks',checks, ...
    'synthetic_fixtures_used_for_training',false,'pi_constant',pi);
if ~all([checks.Passed]),result.status='FAIL';end
residuals=struct2table(checks);
writetable(residuals(:,{'Name','Value','Tolerance'}),fullfile(outdir,'dimension_identity_residuals.csv'));
fprintf('%s: %d checks, %d actual input rows, %d synthetic software fixtures.\n',result.status,numel(checks),dataRows,n);
assert(strcmp(result.status,'PASS'),'At least one theory implementation fixture failed.');
    function add(name,value,tol)
        checks(end+1)=struct('Name',name,'Value',value,'Tolerance',tol,'Passed',isfinite(value)&&value<=tol);
        fprintf('%s %.17g tol %.3g\n',name,value,tol);
    end
end
function r=eye_row(k,n)
r=zeros(1,n);r(k)=1;
end
function q=compact_from_pi(u)
h=1-2*exp(u(1));q=[log(4*sqrt(2.92))+u(1)-log(h)+u(4),log(6.8)+u(3)-log(h)+u(5),...
u(6)-u(7)+u(3)-u(1),-u(1),u(2)];
end
function y=manufactured(x,oi)
t=theory_pi_features(x);u=t.Pi7;
r=.08*sin(u(:,1))+.03*u(:,3)+.012*u(:,4).*u(:,7)-.02*cos(u(:,6));
if oi==1,y=t.Nref.*exp(r);else,y=t.M.*exp(r);end
end
function y=manufactured_quotient(x,which)
t=theory_pi_features(x);
if which==6,w=t.Membrane6;r=.1*sin(w(:,1))+.03*w(:,6)+.02*w(:,4).*w(:,3);
else,w=t.Compact5;r=.1*sin(w(:,1))+.01*w(:,3).^2;end
y=t.M.*exp(r);
end
