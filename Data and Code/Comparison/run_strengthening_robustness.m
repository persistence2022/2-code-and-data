function run_strengthening_robustness()
packageRoot=fileparts(mfilename('fullpath'));
analysisRoot=fullfile(packageRoot,'Strengthening_Robustness');
originalPath=path; cleanup=onCleanup(@()path(originalPath));
addpath(fullfile(analysisRoot,'Code'));
run_gain_robustness(analysisRoot);
end
