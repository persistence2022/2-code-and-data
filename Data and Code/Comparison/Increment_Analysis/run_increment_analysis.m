function run_increment_analysis()
root=fileparts(mfilename('fullpath'));
addpath(fullfile(root,'Code'));
run_increment_core(root);
end
