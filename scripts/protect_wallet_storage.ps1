param(
    [Parameter(Mandatory)]
    [string] $DataDir
)

$ErrorActionPreference = 'Stop'
$walletPath = [IO.Path]::GetFullPath($DataDir)
if ($walletPath -eq [IO.Path]::GetPathRoot($walletPath)) {
    throw 'Choose a dedicated wallet directory.'
}
if (-not (Test-Path -LiteralPath $walletPath -PathType Container)) {
    [IO.Directory]::CreateDirectory($walletPath) | Out-Null
}
$walletItem = Get-Item -LiteralPath $walletPath -Force
if ($walletItem.Attributes -band [IO.FileAttributes]::ReparsePoint) {
    throw 'Choose a wallet directory without a junction or symbolic link.'
}

$ownerSid = [Security.Principal.WindowsIdentity]::GetCurrent().User
$allowedSids = @(
    $ownerSid
    [Security.Principal.SecurityIdentifier]::new('S-1-5-18')
    [Security.Principal.SecurityIdentifier]::new('S-1-5-32-544')
)
$inheritance = [Security.AccessControl.InheritanceFlags]'ContainerInherit,ObjectInherit'
$directoryAcl = Get-Acl -LiteralPath $walletPath
$directoryAcl.SetAccessRuleProtection($true, $false)
foreach ($rule in $directoryAcl.Access) {
    $directoryAcl.RemoveAccessRuleSpecific($rule)
}
foreach ($sid in $allowedSids) {
    $rule = [Security.AccessControl.FileSystemAccessRule]::new(
        $sid, 'FullControl', $inheritance, 'None', 'Allow'
    )
    $directoryAcl.AddAccessRule($rule)
}
function Set-WalletAccessRules {
    param($Item, $AccessRules)
    if ($PSVersionTable.PSEdition -eq 'Core') {
        [IO.FileSystemAclExtensions]::SetAccessControl($Item, $AccessRules)
    } else {
        $Item.SetAccessControl($AccessRules)
    }
}
Set-WalletAccessRules $walletItem $directoryAcl

foreach ($name in 'app.db', 'app.db-wal', 'app.db-shm', 'auth.json', 'session_secret.key', 'secret.key') {
    $path = Join-Path $walletPath $name
    if (Test-Path -LiteralPath $path -PathType Leaf) {
        $item = Get-Item -LiteralPath $path -Force
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw "The wallet contains a linked storage file ($name)."
        }
        $fileAcl = Get-Acl -LiteralPath $path
        $fileAcl.SetAccessRuleProtection($true, $false)
        foreach ($rule in $fileAcl.Access) {
            $fileAcl.RemoveAccessRuleSpecific($rule)
        }
        foreach ($sid in $allowedSids) {
            $fileAcl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new($sid, 'FullControl', 'Allow'))
        }
        Set-WalletAccessRules $item $fileAcl
    }
}
Write-Output 'Wallet storage ACL restricted to the operator, SYSTEM, and local administrators.'
