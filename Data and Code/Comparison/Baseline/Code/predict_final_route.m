function result=predict_final_route(inputCSV,outputCSV,model,cohort,pythonExe)
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<3,model='GPR_Membrane6_N';end
if nargin<4,cohort='Main79';end
if nargin<5,pythonExe=getenv('FRP_ROUTE_PYTHON');end
if isempty(pythonExe),error('Supply pythonExe or set FRP_ROUTE_PYTHON.');end
assert(all(~contains(string({inputCSV,outputCSV,model,cohort,pythonExe}), '"')),'Double quote in argument unsupported');
cmd=sprintf('"%s" -B -X utf8 "%s" --input "%s" --output "%s" --model "%s" --cohort "%s"',pythonExe,fullfile(root,'Code','predict_route.py'),inputCSV,outputCSV,model,cohort);
[status,out]=system(cmd);if status~=0,error('%s',out);end
result=readtable(outputCSV,'TextType','string');
end
