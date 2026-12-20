function run_submission(action,pythonExe)
if nargin<1,action='verify';end
if nargin<2,pythonExe='';end
root=fileparts(fileparts(mfilename('fullpath')));
addpath(root);
run_study('comparison',pythonExe,action);
end
