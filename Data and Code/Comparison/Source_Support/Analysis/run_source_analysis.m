function run_source_analysis()
root = fileparts(mfilename('fullpath'));
oldpath = path;
cleanup = onCleanup(@() path(oldpath));
addpath(fullfile(root,'Code'));
run_source_analysis_core(root);
end
