param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CommandArgs
)

$scriptPath = '/home/denni/Job/wm-robot-lab/scripts/run.sh'
& wsl.exe -d Ubuntu-24.04 -- bash $scriptPath @CommandArgs
exit $LASTEXITCODE
