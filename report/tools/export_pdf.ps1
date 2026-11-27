# Updates the table of contents, lists of figures/tables and caption numbers in a .docx with
# Microsoft Word, saves it, and exports a PDF next to it.
#   powershell -ExecutionPolicy Bypass -File report/tools/export_pdf.ps1 report/Final_Report.docx
param([Parameter(Mandatory = $true)][string]$Docx)

$path = (Resolve-Path $Docx).Path
$pdf = [System.IO.Path]::ChangeExtension($path, ".pdf")
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($path, $false, $false)
    $doc.Fields.Update() | Out-Null
    foreach ($toc in $doc.TablesOfContents) { $toc.Update() | Out-Null }
    foreach ($tof in $doc.TablesOfFigures) { $tof.Update() | Out-Null }
    $doc.Fields.Update() | Out-Null
    $doc.Save()
    $pages = $doc.ComputeStatistics(2)    # 2 = wdStatisticPages
    $doc.ExportAsFixedFormat($pdf, 17)   # 17 = wdExportFormatPDF
    try { $doc.Close($false) } catch { }   # Word sometimes drops the COM connection after exporting
    Write-Output "updated $path ($pages pages)"
    Write-Output "wrote $pdf"
}
finally {
    try { $word.Quit() } catch { }
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
