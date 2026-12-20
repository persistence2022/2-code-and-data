function run_reference_diagnostics()
r=fileparts(mfilename('fullpath'));
b=fullfile(r,'Reference_Diagnostics','Baselines');d=fullfile(r,'Reference_Diagnostics','Diagnostics');
addpath(fullfile(b,'Code'));addpath(fullfile(d,'Code'));
run_native_baselines(b);run_diagnostics('full');
end
