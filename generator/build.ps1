<#
.SYNOPSIS
  Build people: foundation, pose and clothes, skin maps, packed models.
.EXAMPLE
  build.ps1                       # everything, all characters: hours
  build.ps1 -Only companion       # one character; its body is made too if the cache has none
  build.ps1 -Only companion -SkipSkin
  build.ps1 -Only companion -Foundation   # after a change to base, height, sculpt, macro or targets
.NOTES
  CPU only. Needs Blender 4.5, toktx, python with numpy, scipy, opencv and Pillow, and the CC0 sources (fetched and checked here).
#>
param([string[]]$Only = @(), [int]$Threads = 14, [switch]$SkipSkin, [switch]$Foundation)
$Only = @($Only -split ',' | Where-Object { $_ })       # pwsh -File hands 'a,b' over as one name
$ErrorActionPreference = 'Stop'
$project = $PSScriptRoot
Push-Location $project
$previousBlender = $env:BLENDER_USER_RESOURCES
function Assert-Step([string]$what) { if ($LASTEXITCODE -ne 0) { throw $what } }
try {
  $blender = if ($env:BLENDER) { $env:BLENDER } else { 'C:/Program Files/Blender Foundation/Blender 4.5/blender.exe' }
  if (-not (Test-Path $blender)) { $blender = (Get-Command blender -ErrorAction Stop).Source }
  python tools/fetch_sources.py --blender $blender
  Assert-Step 'Could not prepare the MakeHuman inputs'
  $source = (Get-Content assets/human-sources.json -Raw | ConvertFrom-Json).foundation
  $folder = 'cache/blender-bases'
  if (-not (Test-Path "$folder/human-base-meshes-bundle-v1.4.1/human_base_meshes_bundle.blend")) {
    New-Item -ItemType Directory -Force $folder | Out-Null
    if (-not (Test-Path "$folder/bundle.zip")) { Invoke-WebRequest $source.url -OutFile "$folder/bundle.zip" }
    if ((Get-FileHash "$folder/bundle.zip" -Algorithm SHA256).Hash -ne $source.sha256) { throw 'The base mesh bundle does not match its recorded hash' }
    Expand-Archive "$folder/bundle.zip" $folder
  }
  $env:BLENDER_USER_RESOURCES = (Resolve-Path 'cache/blender-user').Path
  # An entry with `actor` wears that person's body: it needs the actor's foundation, not its own.
  $people = (Get-Content assets/human-characters.json -Raw | ConvertFrom-Json).characters
  $body = { param($id) $a = $people.$id.actor; if ($a) { $a } else { $id } }
  $new = @($Only | Where-Object { -not (Test-Path "cache/humans/$(& $body $_)-shaped.npz") })
  $bodies = @($Only | ForEach-Object { & $body $_ } | Select-Object -Unique)
  $base = if ($bodies.Count) { @('--only', ($bodies -join ',')) } else { @() }
  if (-not $Only.Count -or $Foundation -or $new.Count) {
    & $blender -b -t $Threads --python-exit-code 1 --python blender/human_base.py -- @base
    Assert-Step 'Stage 1 (bodies) failed'
    python tools/wrap.py @base
    Assert-Step 'Stage 2 (wrap) failed'
  }
  $pick = if ($Only.Count) { @('--only', ($Only -join ',')) } else { @() }
  $own = @($Only | Where-Object { -not $people.$_.actor })            # an actor's maps are there already
  if ($own.Count -and -not $SkipSkin) {
    # The skin maps need only the points that stage 3 writes in its first seconds: the two run side by side.
    $began = Get-Date
    $fine = @($own | ForEach-Object { "$project/cache/humans/$_-fine.npz" })
    $skin = Start-ThreadJob -ArgumentList "$project", ($own -join ','), $fine, $began {
      param($at, $who, $fine, $began)
      Set-Location $at
      $end = $began.AddMinutes(10)
      while (@($fine | Where-Object { (Test-Path $_) -and (Get-Item $_).LastWriteTime -gt $began }).Count -lt $fine.Count) { if ((Get-Date) -gt $end) { throw 'no points for the skin maps' }; Start-Sleep 1 }
      Start-Sleep 2
      # Two to three minutes a person on about one core: three people at a time.
      $bad = @($who -split ',' | ForEach-Object -ThrottleLimit 3 -Parallel {
        $said = python tools/skin.py --only $_ 2>&1 | Out-String
        if ($LASTEXITCODE -ne 0) { "$_`n$said" }
      })
      if ($bad.Count) { throw "Stage 4 (skin maps) failed: $bad" }
    }
  }
  & $blender -b -t $Threads --python-exit-code 1 --python blender/human_build.py -- @pick
  if ($LASTEXITCODE -ne 0) { if ($skin) { Stop-Job $skin }; throw 'Stage 3 (pose, clothes, hair, light) failed' }
  if ($skin) { Receive-Job $skin -Wait -ErrorAction Stop } elseif (-not $SkipSkin -and -not $Only.Count) { python tools/skin.py; Assert-Step 'Stage 4 (skin maps) failed' }
  $flex = @($Only | Where-Object { $people.$_.flex })                 # people who run and swim: shapes for bent shoulders and hips
  if ($flex.Count) { python tools/flex.py @flex; Assert-Step 'The shapes of bent joints failed' }
  node tools/pack.mjs @Only
  Assert-Step 'Stage 5 (pack) failed'
} finally {
  $env:BLENDER_USER_RESOURCES = $previousBlender
  Pop-Location
}
