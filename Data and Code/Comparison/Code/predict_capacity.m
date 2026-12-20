function result=predict_capacity(inputCSV,outputCSV,model,pythonExe)
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<3 || isempty(model),model='GPR_Membrane6_N';end
if nargin<4 || isempty(pythonExe)
 pythonExe=getenv('FRP_ROUTE_PYTHON');
 if isempty(pythonExe),error('Supply pythonExe or set FRP_ROUTE_PYTHON.');end
end
values=string({inputCSV,outputCSV,model,pythonExe,root});
assert(~any(contains(values,'"')),'Double quotes in paths unsupported.');
cmd=sprintf('"%s" "%s" --input "%s" --output "%s" --model "%s"',pythonExe,fullfile(root,'Code','predict_capacity.py'),inputCSV,outputCSV,model);
[status,text]=system(cmd,'-echo');assert(status==0,'Prediction failed: %s',text);
result=readtable(outputCSV,'TextType','string','VariableNamingRule','preserve');
end
