function check_prediction_interfaces(root,pythonExe,outdir)
if nargin<1,root=fileparts(fileparts(fileparts(mfilename('fullpath'))));end
if nargin<2,pythonExe=getenv('FRP_ROUTE_PYTHON');end
assert(~isempty(pythonExe) && isfile(pythonExe),'Supply pythonExe or set FRP_ROUTE_PYTHON.');
if nargin<3 || isempty(outdir),outdir=tempname;end
addpath(fullfile(root,'Code'));if ~isfolder(outdir),mkdir(outdir);end
input=fullfile(root,'Data','prediction_input_example.csv');views={'Raw_N','Raw_M','Pi9_M','Pi7_N','Pi7_M','Membrane6_M','Compact5_M','Membrane6_N'};families={'GPR','KRR'};cohorts={'Main79','CFRP68'};models=strings(32,1);n=0;
for a=1:2,for b=1:2,for c=1:8
 model=[families{b} '_' views{c}];n=n+1;models(n)=string(cohorts{a})+" "+model;
 result=predict_final_route(input,fullfile(outdir,[cohorts{a} '_' model '.csv']),model,cohorts{a},pythonExe);
 assert(height(result)==3 && all(isfinite(result.predicted_capacity_kN)) && all(result.predicted_capacity_kN>0));
 assert(all(string(result.interpretation)=="Conditional axial capacity point prediction"));
end,end,end
fid=fopen(fullfile(outdir,'prediction_interface_check.json'),'w');fprintf(fid,'%s',jsonencode(struct('status','PASS','actualMATLAB',version,'interfaces',n,'inputRows',3,'responseColumnRequired',false,'models',models),'PrettyPrint',true));fclose(fid);
end
