# 作用：从 Windows 把命令转交给 Ubuntu-24.04 中的项目启动脚本，并传回退出码。
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CommandArgs
)

$scriptPath = '/home/denni/Job/wm-robot-lab/scripts/run.sh'
& wsl.exe -d Ubuntu-24.04 -- bash $scriptPath @CommandArgs
exit $LASTEXITCODE
