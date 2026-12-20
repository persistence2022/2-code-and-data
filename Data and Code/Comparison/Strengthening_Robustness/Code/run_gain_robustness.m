function run_gain_robustness(projectRoot)
if nargin==0, projectRoot=fileparts(fileparts(mfilename('fullpath'))); end
tStart=tic;
out=fullfile(projectRoot,'Results'); val=fullfile(projectRoot,'Resampling');

if ~isfolder(out), mkdir(out); end
if ~isfolder(val), mkdir(val); end

P=jsondecode(fileread(fullfile(projectRoot,'Config','analysis_protocol.json')));
inputFile=fullfile(projectRoot,strrep(P.input_relative_path,'/',filesep));
assert(strcmp(sha256file(inputFile),P.input_sha256),'Input fingerprint mismatch');
T=readtable(inputFile,'TextType','string','VariableNamingRule','preserve');
R=T(T.model==string(P.comparison.reference),:);
M=T(T.model==string(P.comparison.candidate),:);
keycols={'SourceGroup','strict_group','from_id','to_id'};
R=sortrows(R,keycols); M=sortrows(M,keycols);
assert(height(R)==37 && height(M)==37);
assert(height(unique(R(:,keycols),'rows'))==37 && height(unique(M(:,keycols),'rows'))==37,'Duplicate edge key');
for k=1:numel(keycols), assert(isequal(R.(keycols{k}),M.(keycols{k}))); end
for f={'observed_gain_kN','from_Tf_mm','to_Tf_mm'}
    assert(max(abs(R.(f{1})-M.(f{1})))<1e-10);
end
for X={R,M}
    x=X{1}; assert(all(isfinite(x{:,{'observed_gain_kN','predicted_gain_kN','abs_error_kN','from_Tf_mm','to_Tf_mm'}}),'all'));
    assert(max(abs(abs(x.predicted_gain_kN-x.observed_gain_kN)-x.abs_error_kN))<1e-9);
end
[sources,~,si]=unique(R.SourceGroup); [groups,~,gi]=unique(R.SourceGroup+"|"+R.strict_group);
S=numel(sources); G=numel(groups); E=height(R);
nodes=[R.from_id;R.to_id]; nodegroups=[gi;gi];
[nodeNames,~,nodeIndex]=unique(nodes); degree=accumarray(nodeIndex,1);
for i=1:numel(nodeNames), assert(numel(unique(nodegroups(nodeIndex==i)))==1,'Shared node crosses groups'); end
assert(S==5 && G==26 && numel(nodeNames)==63 && nnz(degree>1)==11);
gSource=zeros(G,1); gN=zeros(G,1); gRaw=zeros(G,1); gMem=zeros(G,1);
for g=1:G
    ix=gi==g; gSource(g)=unique(si(ix)); gN(g)=nnz(ix);
    gRaw(g)=sum(R.abs_error_kN(ix)); gMem(g)=sum(M.abs_error_kN(ix));
end
groupRaw=gRaw./gN; groupMem=gMem./gN;
sN=accumarray(si,1); sG=accumarray(gSource,1);
sRaw=accumarray(si,R.abs_error_kN); sMem=accumarray(si,M.abs_error_kN);
edge=table((1:E)',R.SourceGroup,R.strict_group,gi,R.from_id,R.to_id,R.from_Tf_mm,R.to_Tf_mm,R.observed_gain_kN,R.predicted_gain_kN,M.predicted_gain_kN,R.abs_error_kN,M.abs_error_kN,M.abs_error_kN-R.abs_error_kN,...
    'VariableNames',{'edge_index','SourceGroup','strict_group','group_index','from_id','to_id','from_Tf_mm','to_Tf_mm','observed_gain_kN','raw_predicted_gain_kN','membrane_predicted_gain_kN','raw_abs_error_kN','membrane_abs_error_kN','delta_mem_minus_raw_kN'});
writetable(edge,fullfile(out,'paired_predictions.csv'));
GT=table((1:G)',groups,sources(gSource),gN,groupRaw,groupMem,groupMem-groupRaw,100*(groupRaw-groupMem)./groupRaw,...
    'VariableNames',{'group_index','group_key','SourceGroup','n_differences','raw_MAE_kN','membrane_MAE_kN','delta_mem_minus_raw_kN','relative_MAE_reduction_pct'});
writetable(GT,fullfile(out,'control_group_effects.csv'));
ST=table((1:S)',sources,sN,sG,sRaw./sN,sMem./sN,(sMem-sRaw)./sN,100*(sRaw-sMem)./sRaw,...
    'VariableNames',{'source_index','SourceGroup','n_differences','n_control_groups','raw_MAE_kN','membrane_MAE_kN','delta_mem_minus_raw_kN','relative_MAE_reduction_pct'});
writetable(ST,fullfile(out,'source_effects.csv'));
estimands=["difference_equal","control_group_equal","source_equal"];
point=scoreCounts(ones(1,G),gN,gRaw,gMem,gSource,S);
pointTable=metricTable(point,estimands); writetable(pointTable,fullfile(out,'point_estimates.csv'));
delSource=table();
for s=1:S
    counts=ones(1,G); counts(gSource==s)=0;
    z=scoreCounts(counts,gN,gRaw,gMem,gSource,S);
    u=metricTable(z,estimands); u.removed_source=repmat(sources(s),3,1);u.remaining_differences=repmat(E-sN(s),3,1);
    delSource=[delSource;u];
end
writetable(delSource,fullfile(out,'leave_one_source_out_fixed_predictions.csv'));
delGroup=table();
for g=1:G
    counts=ones(1,G);counts(g)=0;
    z=scoreCounts(counts,gN,gRaw,gMem,gSource,S);
    u=metricTable(z,estimands);u.removed_group=repmat(groups(g),3,1);u.remaining_differences=repmat(E-gN(g),3,1);
    delGroup=[delGroup;u];
end
writetable(delGroup,fullfile(out,'leave_one_group_out_fixed_predictions.csv'));
N=S^S; seq=zeros(N,S);
for j=1:S, seq(:,j)=mod(floor((0:N-1)'/S^(j-1)),S)+1; end
sourceCounts=zeros(N,S);
for s=1:S,sourceCounts(:,s)=sum(seq==s,2);end
cg=sourceCounts(:,gSource); exact=zeros(N,12);
exact(:,1:4)=metric(cg*gRaw./(cg*gN),cg*gMem./(cg*gN));
exact(:,5:8)=metric(cg*groupRaw./sum(cg,2),cg*groupMem./sum(cg,2));
exact(:,9:12)=metric(sourceCounts*(sRaw./sN)/S,sourceCounts*(sMem./sN)/S);
writematrix(sourceCounts,fullfile(val,'exact_source_counts.csv'));
writeReplicates(exact,estimands,fullfile(out,'source_block_exact_replicates.csv'));
summary=rangeTable(exact,'source_block_exact',estimands);
B=P.group_resampling.replicates;
rng(P.group_resampling.conditional_seed,'twister'); C=zeros(B,G);
for s=1:S
    ix=find(gSource==s); draws=randi(numel(ix),B,numel(ix));
    for k=1:numel(ix),C(:,ix(k))=sum(draws==k,2);end
end
conditional=scoreCounts(C,gN,gRaw,gMem,gSource,S);
writematrix(C,fullfile(val,'conditional_group_counts.csv'));
writeReplicates(conditional,estimands,fullfile(out,'conditional_group_replicates.csv'));
summary=[summary;rangeTable(conditional,'conditional_group',estimands)];
rng(P.group_resampling.hierarchical_seed,'twister'); HS=randi(S,B,S); HC=zeros(B,S*G);
slotRaw=zeros(B,S); slotMem=zeros(B,S);
for j=1:S
    for s=1:S
        rows=find(HS(:,j)==s); ix=find(gSource==s); draws=randi(numel(ix),numel(rows),numel(ix));
        for k=1:numel(ix),HC(rows,(j-1)*G+ix(k))=sum(draws==k,2);end
    end
    cc=HC(:,(j-1)*G+(1:G)); slotRaw(:,j)=cc*gRaw./(cc*gN);slotMem(:,j)=cc*gMem./(cc*gN);
end
totalC=zeros(B,G);
for j=1:S,totalC=totalC+HC(:,(j-1)*G+(1:G));end
hier=zeros(B,12);
hier(:,1:4)=metric(totalC*gRaw./(totalC*gN),totalC*gMem./(totalC*gN));
hier(:,5:8)=metric(totalC*groupRaw./sum(totalC,2),totalC*groupMem./sum(totalC,2));
hier(:,9:12)=metric(mean(slotRaw,2),mean(slotMem,2));
writematrix(HS,fullfile(val,'hierarchical_source_slots.csv'));
writematrix(HC,fullfile(val,'hierarchical_group_slot_counts.csv'));
writeReplicates(hier,estimands,fullfile(out,'hierarchical_replicates.csv'));
summary=[summary;rangeTable(hier,'source_group_hierarchical',estimands)];
writetable(summary,fullfile(out,'resampling_sensitivity_ranges.csv'));
record=struct('status','PASS','matlab_version',version,'release',version('-release'),...
    'input_sha256',sha256file(inputFile),'protocol_sha256',sha256file(fullfile(projectRoot,'Config','analysis_protocol.json')),...
    'code_sha256',sha256file([mfilename('fullpath'),'.m']),'n_differences',E,'n_groups',G,'n_sources',S,...
    'n_unique_specimens',numel(nodeNames),'n_shared_specimens',nnz(degree>1),'source_order',sources,...
    'group_order',groups,'exact_source_replicates',N,'conditional_replicates',B,'hierarchical_replicates',B,...
    'pair_wins',nnz(M.abs_error_kN<R.abs_error_kN),'group_wins',nnz(groupMem<groupRaw),'source_wins',nnz(sMem<sRaw),...
    'elapsed_seconds',toc(tStart),'interpretation',P.interpretation,'utc_completed',char(datetime('now','TimeZone','UTC','Format','yyyy-MM-dd''T''HH:mm:ss''Z''')));
disp(pointTable);disp(summary);fprintf('PASS: %d exact and %d+%d simulated resamples, %.2f seconds.\n',N,B,B,toc(tStart));
end
function z=scoreCounts(C,gN,gR,gM,gS,S)
z=zeros(size(C,1),12);
z(:,1:4)=metric(C*gR./(C*gN),C*gM./(C*gN));
z(:,5:8)=metric(C*(gR./gN)./sum(C,2),C*(gM./gN)./sum(C,2));
a=zeros(size(C,1),S);b=a;active=false(size(a));
for s=1:S
    ix=gS==s;den=C(:,ix)*gN(ix);active(:,s)=den>0;
    a(:,s)=C(:,ix)*gR(ix)./max(den,eps);b(:,s)=C(:,ix)*gM(ix)./max(den,eps);
end
z(:,9:12)=metric(sum(a,2)./sum(active,2),sum(b,2)./sum(active,2));
end
function z=metric(r,m)
z=[r,m,m-r,100*(r-m)./r];
end
function t=metricTable(z,estimands)
assert(size(z,1)==1);
a=reshape(z,4,[])';
t=array2table(a,'VariableNames',{'raw_MAE_kN','membrane_MAE_kN','delta_mem_minus_raw_kN','relative_MAE_reduction_pct'});
t=addvars(t,estimands','Before',1,'NewVariableNames','estimand');
end
function writeReplicates(z,estimands,path)
n={};suffix={'raw_MAE_kN','membrane_MAE_kN','delta_mem_minus_raw_kN','relative_MAE_reduction_pct'};
for e=1:3,for k=1:4,n{end+1}=char(estimands(e)+"__"+suffix{k});end,end
t=array2table(z,'VariableNames',n);writetable(t,path);
end
function t=rangeTable(z,method,estimands)
names={'raw_MAE_kN','membrane_MAE_kN','delta_mem_minus_raw_kN','relative_MAE_reduction_pct'};
t=table();
for e=1:3
    for k=1:4
        x=z(:,(e-1)*4+k);q=type7(x,[.025,.5,.975]);
        u=table(string(method),estimands(e),string(names{k}),numel(x),q(1),q(2),q(3),min(x),max(x),...
            'VariableNames',{'method','estimand','metric','n_replicates','q025','median','q975','minimum','maximum'});
        t=[t;u];
    end
end
end
function q=type7(x,p)
x=sort(x);h=1+(numel(x)-1)*p;j=floor(h);f=h-j;q=x(j).*(1-f(:))+x(min(j+1,numel(x))).*f(:);q=q(:)';
end
function h=sha256file(path)
fid=fopen(path,'rb');assert(fid>=0);cleanup=onCleanup(@()fclose(fid));
bytes=fread(fid,Inf,'*uint8');md=java.security.MessageDigest.getInstance('SHA-256');md.update(bytes);
digest=typecast(md.digest(),'uint8');h=lower(reshape(dec2hex(digest,2)',1,[]));
end
function writejson(obj,path)
fid=fopen(path,'w','n','UTF-8');assert(fid>=0);cleanup=onCleanup(@()fclose(fid));
fprintf(fid,'%s\n',jsonencode(obj,'PrettyPrint',true));
end
