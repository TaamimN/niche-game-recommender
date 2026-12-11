$ErrorActionPreference='Stop'
try {
 $root=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
 $frontend=Join-Path $root 'frontend'
 $uv=Get-Command uv.exe -ErrorAction SilentlyContinue
 if($uv){$uvPath=$uv.Source}else{$uvPath=Join-Path $env:USERPROFILE '.local\bin\uv.exe';if(-not(Test-Path $uvPath)){throw 'Install uv (winget install --id astral-sh.uv -e) and reopen CMD.'}}
 Add-Type -AssemblyName System.Windows.Forms
 $d=New-Object System.Windows.Forms.OpenFileDialog
 $d.Title='Choose your Nightreign recording';$d.Filter='Gameplay video|*.mkv;*.mp4;*.webm;*.mov;*.avi|All files|*.*';$d.CheckFileExists=$true;$d.InitialDirectory=Join-Path $env:USERPROFILE 'Videos'
 if($d.ShowDialog() -ne 'OK'){throw 'No recording selected.'}
 $times=Read-Host 'Enter 2-12 comma-separated timestamps (seconds), or Enter for six evenly spaced frames'
 $output=Join-Path $frontend 'research-local\nightreign_aggregation.json'
 & git.exe -C $root check-ignore -q -- 'frontend/research-local/nightreign_aggregation.json'
 if($LASTEXITCODE -ne 0){throw 'Private output is not Git-ignored. Refusing to generate media.'}
 Push-Location $PSScriptRoot
 try {
   & $uvPath sync --locked --python 3.12
   if($LASTEXITCODE -ne 0){throw 'Dependency setup failed.'}
   $argv=@('run','--locked','--python','3.12','python','generate_aggregation.py','--source',$d.FileName,'--output',$output)
   if($times.Trim()){$argv+=@('--timestamps',$times.Trim())}
   & $uvPath @argv
   if($LASTEXITCODE -ne 0){throw 'Inference failed.'}
 }finally{Pop-Location}
 Write-Host "Private sample: $output"
 Write-Host 'Refresh /research/gameplay. No media uploaded.'
}catch{Write-Host ('FAIL: '+$_.Exception.Message);exit 1}
