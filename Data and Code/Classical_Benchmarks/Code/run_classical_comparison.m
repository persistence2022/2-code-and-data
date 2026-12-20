function checks = run_classical_comparison(pythonExecutable, verificationDirectory)
if nargin < 1 || strlength(string(pythonExecutable)) == 0
    pythonExecutable = "python";
end
if nargin < 2, verificationDirectory = ""; end
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
script = fullfile(here, 'classical_analysis.py');
cmd = sprintf('"%s" "%s"', pythonExecutable, script);
if strlength(string(verificationDirectory)) > 0
    cmd = sprintf('%s --verification-dir "%s"', cmd, verificationDirectory);
end
[status, message] = system(cmd);
assert(status == 0, 'Classical:PythonExecution', '%s', message);
checks = verify_classical_comparison(root);
disp(checks);
if strlength(string(verificationDirectory)) > 0
    if ~isfolder(verificationDirectory), mkdir(verificationDirectory); end
    fid = fopen(fullfile(verificationDirectory, 'matlab_checks.json'), 'w');
    cleanup = onCleanup(@()fclose(fid));
    fprintf(fid, '%s', jsonencode(checks, PrettyPrint=true));
end
end
