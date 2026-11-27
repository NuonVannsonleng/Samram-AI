# Exports a .pptx to PDF with Microsoft PowerPoint (for checking or for handing in).
#   powershell -ExecutionPolicy Bypass -File report/tools/export_slides_pdf.ps1 report/presentation/Samram_AI.pptx
param([Parameter(Mandatory = $true)][string]$Pptx)
$path = (Resolve-Path $Pptx).Path
$pdf = [System.IO.Path]::ChangeExtension($path, ".pdf")
$app = New-Object -ComObject PowerPoint.Application
try {
    $p = $app.Presentations.Open($path, $true, $false, $false)   # read-only, no window
    $p.SaveAs($pdf, 32)                                           # 32 = ppSaveAsPDF
    $p.Close()
    Write-Output "wrote $pdf"
}
finally {
    $app.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($app) | Out-Null
}
