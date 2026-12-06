param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("Probe", "Deploy", "Pull")]
    [string]$Action,
    [string]$Source,
    [string]$RemoteName,
    [string]$Destination,
    [string]$FileName = "results.jsonl",
    [int]$TimeoutSeconds = 180
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [Console]::OutputEncoding

function Emit-Result([hashtable]$Value) {
    Write-Output ("KBENCH_MTP_RESULT " + ($Value | ConvertTo-Json -Compress -Depth 8))
}

function Get-FileName($Item) {
    $name = $Item.ExtendedProperty("System.FileName")
    if ([string]::IsNullOrWhiteSpace([string]$name)) { return [string]$Item.Name }
    return [string]$name
}

function Find-Child($Folder, [string]$Name) {
    foreach ($item in @($Folder.Items())) {
        if ((Get-FileName $item) -eq $Name -or [string]$item.Name -eq $Name) { return $item }
    }
    return $null
}

try {
    $shell = New-Object -ComObject Shell.Application
    $computer = $shell.Namespace(17)
    if ($null -eq $computer) { throw "This PC shell namespace is unavailable" }
    $devices = @(@($computer.Items()) | Where-Object { [string]$_.Name -eq "CanMV" })

    if ($Action -eq "Probe") {
        $records = @()
        foreach ($device in $devices) {
            $sdcard = Find-Child $device.GetFolder "sdcard"
            $records += @{
                name = [string]$device.Name
                path = [string]$device.Path
                sdcard = ($null -ne $sdcard)
            }
        }
        Emit-Result @{ status = "ok"; devices = $records }
        exit 0
    }

    if ($devices.Count -eq 0) { throw "MTP_DEVICE_NOT_FOUND|No CanMV MTP device was found" }
    if ($devices.Count -gt 1) { throw "MTP_MULTIPLE_DEVICES|Multiple CanMV MTP devices were found" }
    $sdcardItem = Find-Child $devices[0].GetFolder "sdcard"
    if ($null -eq $sdcardItem) { throw "MTP_SDCARD_NOT_FOUND|CanMV does not expose sdcard storage" }
    $sdcard = $sdcardItem.GetFolder

    if ($Action -eq "Deploy") {
        if ([string]::IsNullOrWhiteSpace($Source)) { throw "MTP_SOURCE_REQUIRED|Deploy requires -Source" }
        $sourcePath = [IO.Path]::GetFullPath($Source)
        if (-not [IO.Directory]::Exists($sourcePath)) { throw "MTP_SOURCE_NOT_FOUND|Bundle does not exist: $sourcePath" }
        $folderName = [IO.Path]::GetFileName($sourcePath.TrimEnd([IO.Path]::DirectorySeparatorChar))
        if ($folderName -notmatch '^kbench_[A-Za-z0-9_.-]+$') {
            throw "MTP_UNSAFE_REMOTE_NAME|Remote folder must be a unique kbench_* directory"
        }
        if ($null -ne (Find-Child $sdcard $folderName)) {
            throw "MTP_REMOTE_EXISTS|Refusing to overwrite existing /sdcard/$folderName"
        }
        $expectedFiles = @(Get-ChildItem -LiteralPath $sourcePath -File)
        $expectedImages = @(Get-ChildItem -LiteralPath ([IO.Path]::Combine($sourcePath, "val")) -File)
        Write-Output "[mtp] copying $folderName ($($expectedImages.Count) images)"
        $sdcard.CopyHere($sourcePath, 20)
        $deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSeconds)
        do {
            Start-Sleep -Milliseconds 500
            $remoteFolderItem = Find-Child $sdcard $folderName
            $valid = $null -ne $remoteFolderItem
            if ($valid) {
                $remoteFolder = $remoteFolderItem.GetFolder
                foreach ($localFile in $expectedFiles) {
                    $remoteFile = Find-Child $remoteFolder $localFile.Name
                    if ($null -eq $remoteFile -or [int64]$remoteFile.ExtendedProperty("System.Size") -ne $localFile.Length) {
                        $valid = $false
                        break
                    }
                }
                if ($valid) {
                    $remoteValItem = Find-Child $remoteFolder "val"
                    if ($null -eq $remoteValItem) { $valid = $false }
                    else {
                        $remoteVal = $remoteValItem.GetFolder
                        $remoteImages = @($remoteVal.Items())
                        if ($remoteImages.Count -ne $expectedImages.Count) { $valid = $false }
                        else {
                            foreach ($localImage in $expectedImages) {
                                $remoteImage = Find-Child $remoteVal $localImage.Name
                                if ($null -eq $remoteImage -or [int64]$remoteImage.ExtendedProperty("System.Size") -ne $localImage.Length) {
                                    $valid = $false
                                    break
                                }
                            }
                        }
                    }
                }
            }
            if ($valid) { break }
        } while ([DateTime]::UtcNow -lt $deadline)
        if (-not $valid) { throw "MTP_DEPLOY_TIMEOUT|Timed out validating /sdcard/$folderName" }
        Emit-Result @{ status = "ok"; remote_name = $folderName; images = $expectedImages.Count }
        exit 0
    }

    if ([string]::IsNullOrWhiteSpace($RemoteName) -or $RemoteName -notmatch '^kbench_[A-Za-z0-9_.-]+$') {
        throw "MTP_UNSAFE_REMOTE_NAME|Pull requires a safe kbench_* remote name"
    }
    if ([string]::IsNullOrWhiteSpace($Destination)) { throw "MTP_DESTINATION_REQUIRED|Pull requires -Destination" }
    $remoteFolderItem = Find-Child $sdcard $RemoteName
    if ($null -eq $remoteFolderItem) { throw "MTP_REMOTE_NOT_FOUND|Remote folder does not exist" }
    if ($FileName -notmatch '^[A-Za-z0-9_-]+\.(jsonl|bin)$') { throw "MTP_UNSAFE_FILE_NAME|Unsupported pull filename" }
    $resultItem = Find-Child $remoteFolderItem.GetFolder $FileName
    if ($null -eq $resultItem) { throw "MTP_RESULT_NOT_FOUND|Board results.jsonl does not exist" }
    $destinationPath = [IO.Path]::GetFullPath($Destination)
    [IO.Directory]::CreateDirectory($destinationPath) | Out-Null
    $localResult = [IO.Path]::Combine($destinationPath, $FileName)
    if ([IO.File]::Exists($localResult)) { throw "MTP_LOCAL_RESULT_EXISTS|Refusing to overwrite $localResult" }
    $destinationFolder = $shell.Namespace($destinationPath)
    if ($null -eq $destinationFolder) { throw "MTP_DESTINATION_INVALID|Cannot open destination shell folder" }
    $remoteSize = [int64]$resultItem.ExtendedProperty("System.Size")
    Write-Output "[mtp] pulling /sdcard/$RemoteName/$FileName"
    $destinationFolder.CopyHere($resultItem, 20)
    $deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSeconds)
    do {
        Start-Sleep -Milliseconds 250
        $valid = [IO.File]::Exists($localResult) -and ([IO.FileInfo]::new($localResult).Length -eq $remoteSize)
        if ($valid) { break }
    } while ([DateTime]::UtcNow -lt $deadline)
    if (-not $valid) { throw "MTP_PULL_TIMEOUT|Timed out pulling results.jsonl" }
    Emit-Result @{ status = "ok"; path = $localResult; bytes = $remoteSize }
    exit 0
}
catch {
    $message = [string]$_.Exception.Message
    $code = "MTP_OPERATION_FAILED"
    if ($message -match '^([A-Z0-9_]+)\|(.*)$') {
        $code = $Matches[1]
        $message = $Matches[2]
    }
    Emit-Result @{ status = "error"; code = $code; message = $message }
    exit 1
}
