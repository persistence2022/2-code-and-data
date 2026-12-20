function run_engineering_assessment(pythonExecutable, stage)
arguments
    pythonExecutable (1,1) string = "python"
    stage (1,1) string {mustBeMember(stage,["analysis","figures","verify","all"])} = "all"
end
moduleRoot = fileparts(mfilename('fullpath'));
scriptPath = fullfile(moduleRoot,'Code','run_engineering_assessment.py');
if contains(pythonExecutable,'"') || contains(scriptPath,'"')
    error('Invalid quote character in executable or script path.');
end
command = sprintf('"%s" "%s" --stage "%s"',pythonExecutable,scriptPath,stage);
[status, output] = system(command);
disp(output);
if status ~= 0
    error('Engineering assessment returned exit code %d.',status);
end
end
