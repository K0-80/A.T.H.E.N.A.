[CmdletBinding()]
param(
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$modelDirectory = Join-Path (Split-Path -Parent $PSScriptRoot) 'assets\models'
New-Item -ItemType Directory -Force -Path $modelDirectory | Out-Null

$models = @(
    @{
        Name = 'palm_detection_full_Nx3x192x192.onnx'
        Uri = 'https://github.com/yakhyo/mediapipe-hand-landmark-onnx/releases/download/weights/palm_detection_full_Nx3x192x192.onnx'
        Sha256 = '42CBAC27CD02625C823A3CEFE833F60F945F89163EC2BF681F598C6EA26FFE41'
    },
    @{
        Name = 'hand_landmark_full_Nx3x224x224.onnx'
        Uri = 'https://github.com/yakhyo/mediapipe-hand-landmark-onnx/releases/download/weights/hand_landmark_full_Nx3x224x224.onnx'
        Sha256 = '0965B9C5BABDDDD961D406AA7AF4868321E9EA0E1C30F1832D5F3BE21F79023C'
    }
)

foreach ($model in $models) {
    $destination = Join-Path $modelDirectory $model.Name
    if (Test-Path $destination) {
        $existingHash = (Get-FileHash -Algorithm SHA256 -Path $destination).Hash
        if ($existingHash -eq $model.Sha256 -and -not $Force) {
            Write-Host "Verified existing model: $($model.Name)"
            continue
        }
        if (-not $Force -and $existingHash -ne $model.Sha256) {
            throw "Existing model hash mismatch: $destination. Use -Force to replace it."
        }
    }

    $temporaryPath = "$destination.download"
    try {
        Write-Host "Downloading $($model.Name)..."
        Invoke-WebRequest -Uri $model.Uri -OutFile $temporaryPath
        $downloadHash = (Get-FileHash -Algorithm SHA256 -Path $temporaryPath).Hash
        if ($downloadHash -ne $model.Sha256) {
            throw "SHA-256 mismatch for $($model.Name): expected $($model.Sha256), got $downloadHash"
        }
        Move-Item -Force -Path $temporaryPath -Destination $destination
        Write-Host "Verified and saved: $destination"
    }
    finally {
        if (Test-Path $temporaryPath) {
            Remove-Item -Force -Path $temporaryPath
        }
    }
}
