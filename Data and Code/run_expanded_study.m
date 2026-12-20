function run_expanded_study(pythonExe,mode,outputFolder)
if nargin<1,pythonExe='';end
if nargin<2,mode='verify';end
if nargin<3,outputFolder='';end
run_study('expanded',pythonExe,mode,outputFolder);
end
