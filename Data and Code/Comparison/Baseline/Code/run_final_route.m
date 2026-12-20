function run_final_route(action,pythonExe,outputFolder)
if nargin<1,action='verify';end
if nargin<2,pythonExe='';end
if nargin<3,outputFolder='';end
root=fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
addpath(root);
if strcmp(action,'figures'),run_study('figures',pythonExe,'analyze');
elseif strcmp(action,'complete'),run_study('all',pythonExe,'analyze');
else,run_study('comparison',pythonExe,action,outputFolder);end
end
