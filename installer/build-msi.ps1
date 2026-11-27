# DeepInfer-ECS MSI 构建脚本（Windows PowerShell 5.1+）
#
#   powershell -ExecutionPolicy Bypass -File installer\build-msi.ps1
#   powershell -ExecutionPolicy Bypass -File installer\build-msi.ps1 -SkipValidate
#
# 产物：dist\DeepInfer-ECS-<版本>-x64.msi
#
# 依赖：Go 1.21+（编启动器）、.NET SDK + WiX 5（打 MSI）。
# 版本号唯一来源是 launcher\main.go 里的 appVersion。

param(
    [string]$WixPath = "",
    [string]$GoExe = "",
    [switch]$SkipValidate
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$Root = Split-Path $PSScriptRoot -Parent
$Stage = Join-Path $PSScriptRoot 'stage'
$Dist = Join-Path $Root 'dist'
$Wxs = Join-Path $PSScriptRoot 'DeepInferECS.wxs'

function Write-Step($text) {
    Write-Host ""
    Write-Host "==> $text" -ForegroundColor Cyan
}

function Fail($text) {
    Write-Host "错误：$text" -ForegroundColor Red
    exit 1
}

# ---------------------------------------------------------------- 版本号 ----

$mainGo = Join-Path $Root 'launcher\main.go'
if (-not (Test-Path $mainGo)) { Fail "找不到 $mainGo" }

$match = Select-String -Path $mainGo -Pattern 'appVersion\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)"' |
         Select-Object -First 1
if (-not $match) { Fail "无法从 launcher\main.go 解析 appVersion" }
$Version = $match.Matches[0].Groups[1].Value
Write-Host "版本号 $Version（来自 launcher\main.go）"

# ------------------------------------------------------------- 缓存目录 ----
# 换机器后 GOCACHE/GOMODCACHE 常指到不存在的盘符，甚至留下指向旧盘的失效 junction；
# 逐个实测可写性，不行就退回 %LOCALAPPDATA%\DeepInfer-ECS-build。

function Test-DirWritable($path) {
    if (-not $path) { return $false }
    try {
        if (-not (Test-Path -LiteralPath $path)) {
            New-Item -ItemType Directory -Path $path -Force | Out-Null
        }
        $probe = Join-Path $path ('.probe-' + [guid]::NewGuid().ToString('N'))
        [System.IO.File]::WriteAllText($probe, 'x')
        Remove-Item -LiteralPath $probe -Force
        return $true
    } catch {
        return $false
    }
}

$cacheRoot = Join-Path $env:LOCALAPPDATA 'DeepInfer-ECS-build'

foreach ($name in @('GOCACHE', 'GOMODCACHE')) {
    $current = [Environment]::GetEnvironmentVariable($name)
    if (-not (Test-DirWritable $current)) {
        $fallback = Join-Path $cacheRoot $name.ToLower()
        if ($current) {
            Write-Host "  $name=$current 不可用，改用 $fallback" -ForegroundColor Yellow
        }
        [Environment]::SetEnvironmentVariable($name, $fallback)
    }
}

# ------------------------------------------------------------------ 清场 ----

Write-Step "准备 stage 目录"
if (Test-Path $Stage) { Remove-Item $Stage -Recurse -Force }
New-Item -ItemType Directory -Path $Stage -Force | Out-Null
if (-not (Test-Path $Dist)) { New-Item -ItemType Directory -Path $Dist -Force | Out-Null }

# -------------------------------------------------------------- 编启动器 ----

Write-Step "编译 Go 启动器"

if (-not $GoExe) {
    $cmd = Get-Command go -ErrorAction SilentlyContinue
    if ($cmd) {
        $GoExe = $cmd.Source
    } elseif (Test-Path 'C:\Program Files\Go\bin\go.exe') {
        $GoExe = 'C:\Program Files\Go\bin\go.exe'
    } else {
        Fail "找不到 go，请安装 Go 1.21+ 或指定 -GoExe <路径>"
    }
}
Write-Host "  go: $GoExe"

$exeOut = Join-Path $Stage 'deepinfer-ecs.exe'
Push-Location (Join-Path $Root 'launcher')
try {
    & $GoExe build -trimpath -ldflags '-s -w' -o $exeOut .
    if ($LASTEXITCODE -ne 0) { Fail "go build 失败（exit $LASTEXITCODE）" }
} finally {
    Pop-Location
}
$exeSize = [math]::Round((Get-Item $exeOut).Length / 1MB, 2)
Write-Host "  deepinfer-ecs.exe  $exeSize MB"

# ------------------------------------------------------------- 打 app.zip ----

Write-Step "打包 app.zip"

Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem

$zipPath = Join-Path $Stage 'app.zip'
if (Test-Path $zipPath) { Remove-Item $zipPath -Force }

$rootFiles = @('pyproject.toml', 'README.md', 'LICENSE', 'NOTICE', 'COMMERCIAL-LICENSE.md')
foreach ($f in $rootFiles) {
    if (-not (Test-Path (Join-Path $Root $f))) { Fail "缺少必要文件 $f" }
}

$pkgDir = Join-Path $Root 'deepinfer'
if (-not (Test-Path $pkgDir)) { Fail "找不到 deepinfer\ 包目录" }

$entries = New-Object System.Collections.ArrayList
foreach ($f in $rootFiles) {
    [void]$entries.Add([pscustomobject]@{ Full = (Join-Path $Root $f); Rel = $f })
}

Get-ChildItem -Path $pkgDir -Recurse -File | ForEach-Object {
    $rel = $_.FullName.Substring($Root.Length).TrimStart('\', '/') -replace '\\', '/'
    if ($rel -match '__pycache__|\.pyc$|\.pyo$|\.egg-info') { return }
    [void]$entries.Add([pscustomobject]@{ Full = $_.FullName; Rel = $rel })
}

$zip = [System.IO.Compression.ZipFile]::Open($zipPath, 'Create')
try {
    foreach ($e in $entries) {
        [void][System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
            $zip, $e.Full, $e.Rel, [System.IO.Compression.CompressionLevel]::Optimal)
    }
} finally {
    $zip.Dispose()
}

$zipSize = [math]::Round((Get-Item $zipPath).Length / 1MB, 2)
Write-Host "  app.zip  $($entries.Count) 个文件  $zipSize MB"

# -------------------------------------------------------------- 准备 WiX 5 ----

Write-Step "准备 WiX 5"

if (-not $WixPath) {
    $localWix = Join-Path $PSScriptRoot '.wix\wix.exe'
    if (Test-Path $localWix) {
        $WixPath = $localWix
    } else {
        $cmd = Get-Command wix -ErrorAction SilentlyContinue
        if ($cmd) {
            $WixPath = $cmd.Source
        } elseif (Test-Path 'E:\Aether\installer\.wix\wix.exe') {
            $WixPath = 'E:\Aether\installer\.wix\wix.exe'   # 本机已有的 WiX 5
        }
    }
}

if (-not $WixPath -or -not (Test-Path $WixPath)) {
    Write-Host "  未找到 wix.exe，尝试用 dotnet tool 安装 WiX 5.0.2 ..." -ForegroundColor Yellow
    $dotnet = Get-Command dotnet -ErrorAction SilentlyContinue
    if (-not $dotnet) { Fail "找不到 dotnet SDK。请安装 .NET SDK 后重试，或用 -WixPath 指定 wix.exe" }
    & $dotnet.Source tool install --tool-path (Join-Path $PSScriptRoot '.wix') wix --version 5.0.2
    if ($LASTEXITCODE -ne 0) { Fail "安装 WiX 失败（exit $LASTEXITCODE）" }
    $WixPath = Join-Path $PSScriptRoot '.wix\wix.exe'
}

$wixVersion = (& $WixPath --version) -join ''
Write-Host "  wix: $WixPath  ($wixVersion)"

# ---------------------------------------------------------------- 打 MSI ----

Write-Step "构建 MSI"

$msiName = "DeepInfer-ECS-$Version-x64.msi"
$msiOut = Join-Path $Dist $msiName
if (Test-Path $msiOut) { Remove-Item $msiOut -Force }

& $WixPath build $Wxs -arch x64 -d "Version=$Version" -o $msiOut
if ($LASTEXITCODE -ne 0) { Fail "wix build 失败（exit $LASTEXITCODE）" }

$msiSize = [math]::Round((Get-Item $msiOut).Length / 1MB, 2)
Write-Host "  $msiName  $msiSize MB"

# ---------------------------------------------------------------- 自检 ------

if (-not $SkipValidate) {
    Write-Step "校验 MSI"
    & $WixPath msi validate $msiOut
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  ICE 校验有警告，请检查上面的输出" -ForegroundColor Yellow
    } else {
        Write-Host "  校验通过" -ForegroundColor Green
    }
}

Write-Step "完成"
$hash = (Get-FileHash $msiOut -Algorithm SHA256).Hash.ToLower()
Write-Host "  文件  $msiOut"
Write-Host "  大小  $msiSize MB"
Write-Host "  SHA256  $hash"
Write-Host ""
Write-Host "安装：双击 MSI，或  msiexec /i `"$msiOut`""
