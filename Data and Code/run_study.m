function run_study(stage,pythonExe,mode,outputFolder,workers)
if nargin<1 || isempty(stage),stage='all';end
if nargin<2 || isempty(pythonExe),pythonExe=getenv('FRP_ROUTE_PYTHON');end
if nargin<3 || isempty(mode),mode='verify';end
if nargin<4,outputFolder='';end
if nargin<5 || isempty(workers),workers=1;end
validateattributes(workers,{'numeric'},{'scalar','positive','integer','finite'});
root=fileparts(mfilename('fullpath'));
if isempty(pythonExe)
    p=pyenv;
    if strlength(p.Executable)>0,pythonExe=char(p.Executable);else,pythonExe='python';end
end
assert(ischar(stage) || isstring(stage),'Stage must be text');
assert(any(strcmp(stage,{'comparison','frozen','expanded','source_composition','classical','engineering','information','continuous','decisions','sensitivity','figures','all'})),'Unknown analysis stage');
assert(any(strcmp(mode,{'verify','analyze','smoke','train'})),'Unknown action');
assert(~contains(pythonExe,'"') && ~contains(outputFolder,'"'),'Double quotes are not permitted in supplied paths');
entry=fullfile(root,'Code','run_study.py');
command=sprintf('"%s" -B -X utf8 "%s" --stage %s --mode %s',pythonExe,entry,char(stage),char(mode));
if strcmp(mode,'train'),command=sprintf('%s --workers %d',command,workers);end
if ~isempty(outputFolder),command=sprintf('%s --output "%s"',command,outputFolder);end
[code,message]=system(command,'-echo');
assert(code==0,'Study execution failed: %s',message);
if any(strcmp(stage,{'classical','all'})) && any(strcmp(mode,{'verify','analyze'}))
    addpath(fullfile(root,'Classical_Benchmarks','Code'));
    checks=verify_classical_comparison(fullfile(root,'Classical_Benchmarks'));
    disp(checks);
end
if any(strcmp(stage,{'information','all'})) && any(strcmp(mode,{'verify','analyze','smoke'}))
    addpath(fullfile(root,'Information_Assessment','Code'));
    verificationMode='full';
    if strcmp(mode,'smoke'),verificationMode='smoke';end
    checks=verify_information_assessment(fullfile(root,'Information_Assessment'),verificationMode);
    disp(checks);
end
if any(strcmp(stage,{'decisions','all'})) && any(strcmp(mode,{'verify','analyze'}))
    addpath(fullfile(root,'Decision_study','Code'));
    checks=verify_decisions(root);
    disp(checks);
end
if any(strcmp(stage,{'comparison','all'})) && strcmp(mode,'analyze')
    base=fullfile(root,'Comparison');
    addpath(fullfile(base,'Baseline','Code','matlab','theory'));
    run_theory_validation(fullfile(base,'Baseline'));
    addpath(fullfile(base,'Increment_Analysis','Code'));
    run_increment_core(fullfile(base,'Increment_Analysis'));
    addpath(fullfile(base,'Strengthening_Robustness','Code'));
    run_gain_robustness(fullfile(base,'Strengthening_Robustness'));
    addpath(fullfile(base,'Reference_Diagnostics','Baselines','Code'));
    run_native_baselines(fullfile(base,'Reference_Diagnostics','Baselines'));
    addpath(fullfile(base,'Reference_Diagnostics','Diagnostics','Code'));
    run_diagnostics('full');
    addpath(fullfile(base,'Source_Support','Analysis','Code'));
    run_source_analysis_core(fullfile(base,'Source_Support','Analysis'));
end
if strcmp(stage,'figures') || (strcmp(stage,'all') && strcmp(mode,'analyze'))
    source=fullfile(fileparts(root),'Figures');
    if isfolder(source)
        addpath(fullfile(root,'Code'));
        export_matlab_figures(source,fullfile(root,'Figures'),true);
    end
end
end
