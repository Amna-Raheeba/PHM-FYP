Add-Type -AssemblyName System.Drawing
Add-Type -AssemblyName System.Windows.Forms

$outDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$logoPath = Join-Path $outDir "gcwuf-logo.jpg"
$robotPath = Join-Path $outDir "robot-below-university-logo.png"
$pngPath = Join-Path $outDir "invitation-card.png"

$w = 1200
$h = 720
$bmp = New-Object System.Drawing.Bitmap $w, $h
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
$g.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit
$g.Clear([System.Drawing.Color]::White)

function Color($hex, [int]$a = 255) {
    $hex = $hex.TrimStart("#")
    $r = [Convert]::ToInt32($hex.Substring(0,2), 16)
    $gg = [Convert]::ToInt32($hex.Substring(2,2), 16)
    $b = [Convert]::ToInt32($hex.Substring(4,2), 16)
    return [System.Drawing.Color]::FromArgb($a, $r, $gg, $b)
}

function Brush($hex, [int]$a = 255) {
    return New-Object System.Drawing.SolidBrush (Color $hex $a)
}

function PenC($hex, [float]$width = 1, [int]$a = 255) {
    return New-Object System.Drawing.Pen (Color $hex $a), $width
}

function FontF($family, [float]$size, [System.Drawing.FontStyle]$style = [System.Drawing.FontStyle]::Regular) {
    return New-Object System.Drawing.Font -ArgumentList $family, $size, $style, ([System.Drawing.GraphicsUnit]::Pixel)
}

function DrawCentered($text, $font, $brush, [float]$x, [float]$y, [float]$ww, [float]$hh) {
    $sf = New-Object System.Drawing.StringFormat
    $sf.Alignment = [System.Drawing.StringAlignment]::Center
    $sf.LineAlignment = [System.Drawing.StringAlignment]::Center
    $sf.Trimming = [System.Drawing.StringTrimming]::Word
    $rect = New-Object System.Drawing.RectangleF $x, $y, $ww, $hh
    $g.DrawString($text, $font, $brush, $rect, $sf)
    $sf.Dispose()
}

function DrawLeft($text, $font, $brush, [float]$x, [float]$y, [float]$ww, [float]$hh) {
    $sf = New-Object System.Drawing.StringFormat
    $sf.Alignment = [System.Drawing.StringAlignment]::Near
    $sf.LineAlignment = [System.Drawing.StringAlignment]::Near
    $sf.Trimming = [System.Drawing.StringTrimming]::Word
    $rect = New-Object System.Drawing.RectangleF $x, $y, $ww, $hh
    $g.DrawString($text, $font, $brush, $rect, $sf)
    $sf.Dispose()
}

function RoundedRectPath([float]$x, [float]$y, [float]$ww, [float]$hh, [float]$r) {
    $path = New-Object System.Drawing.Drawing2D.GraphicsPath
    $d = $r * 2
    $path.AddArc($x, $y, $d, $d, 180, 90)
    $path.AddArc($x + $ww - $d, $y, $d, $d, 270, 90)
    $path.AddArc($x + $ww - $d, $y + $hh - $d, $d, $d, 0, 90)
    $path.AddArc($x, $y + $hh - $d, $d, $d, 90, 90)
    $path.CloseFigure()
    return $path
}

function DrawImageAlpha($image, $destRect, $srcRect, [float]$alpha) {
    $cm = New-Object System.Drawing.Imaging.ColorMatrix
    $cm.Matrix00 = 1; $cm.Matrix11 = 1; $cm.Matrix22 = 1; $cm.Matrix33 = $alpha; $cm.Matrix44 = 1
    $ia = New-Object System.Drawing.Imaging.ImageAttributes
    $ia.SetColorMatrix($cm)
    $g.DrawImage($image, $destRect, $srcRect.X, $srcRect.Y, $srcRect.Width, $srcRect.Height, [System.Drawing.GraphicsUnit]::Pixel, $ia)
    $ia.Dispose()
}

# Soft technical background.
$bgRect = New-Object System.Drawing.Rectangle 0, 0, $w, $h
$bgBrush = New-Object System.Drawing.Drawing2D.LinearGradientBrush $bgRect, (Color "ffffff"), (Color "effafd"), 90
$g.FillRectangle($bgBrush, $bgRect)
$bgBrush.Dispose()

for ($x = 0; $x -lt $w; $x += 52) {
    $p = PenC "007184" 1 28
    $g.DrawLine($p, $x, 132, $x, 650)
    $p.Dispose()
}
for ($y = 150; $y -lt 650; $y += 52) {
    $p = PenC "007184" 1 24
    $g.DrawLine($p, 0, $y, $w, $y)
    $p.Dispose()
}

$robot = [System.Drawing.Image]::FromFile($robotPath)
$src = New-Object System.Drawing.Rectangle 0, 0, $robot.Width, $robot.Height
$dst = New-Object System.Drawing.Rectangle 0, 118, 545, 511
DrawImageAlpha $robot $dst $src 1
$robot.Dispose()

$fadeBrush = New-Object System.Drawing.Drawing2D.LinearGradientBrush ([System.Drawing.Rectangle]::new(385,118,230,511)), (Color "ffffff" 0), (Color "ffffff" 245), 0
$g.FillRectangle($fadeBrush, 385, 118, 230, 511)
$fadeBrush.Dispose()

# Header.
$topPath = New-Object System.Drawing.Drawing2D.GraphicsPath
$topPath.AddPolygon([System.Drawing.Point[]]@(
    [System.Drawing.Point]::new(0,0),
    [System.Drawing.Point]::new($w,0),
    [System.Drawing.Point]::new($w,96),
    [System.Drawing.Point]::new(600,128),
    [System.Drawing.Point]::new(0,96)
))
$topBrush = New-Object System.Drawing.Drawing2D.LinearGradientBrush ([System.Drawing.Rectangle]::new(0,0,$w,132)), (Color "06243b"), (Color "051c31"), 90
$g.FillPath($topBrush, $topPath)
$topBrush.Dispose()
$goldPen = PenC "d39a24" 4
$g.DrawPath($goldPen, $topPath)
$goldPen.Dispose()
$topPath.Dispose()

# Corner accents.
$cornerPen = PenC "d39a24" 2
$g.DrawLine($cornerPen, 14, 12, 110, 12)
$g.DrawLine($cornerPen, 14, 12, 14, 70)
$g.DrawLine($cornerPen, 1090, 12, 1186, 12)
$g.DrawLine($cornerPen, 1186, 12, 1186, 70)
$cornerPen.Dispose()

# Header text and logo.
$white = Brush "ffffff"
$gold = Brush "f5bd45"
$deepBlue = Brush "0b3470"
$teal = Brush "007184"
$ink = Brush "082b3d"

DrawCentered "Government College Women University" (FontF "Georgia" 27 Bold) $white 220 18 730 36
DrawCentered "Faisalabad (GCWUF)" (FontF "Georgia" 21 Bold) $white 220 50 730 28
DrawCentered "Department of Information Technology" (FontF "Georgia" 20 Bold) $gold 220 78 730 30

$logo = [System.Drawing.Image]::FromFile($logoPath)
$logoBg = Brush "ffffff"
$g.FillEllipse($logoBg, 35, 14, 98, 98)
$logoBg.Dispose()
$lp = PenC "d39a24" 3
$g.DrawEllipse($lp, 35, 14, 98, 98)
$lp.Dispose()
$g.DrawImage($logo, 38, 18, 92, 84)
$logo.Dispose()

# Decorative circuit strokes.
$cPen = PenC "007184" 2 80
$g.DrawArc($cPen, 1012, 176, 118, 118, 20, 310)
$g.DrawLine($cPen, 1016, 235, 934, 235)
$g.DrawLine($cPen, 934, 235, 934, 308)
$g.DrawArc($cPen, 496, 548, 122, 122, 210, 260)
$g.DrawLine($cPen, 557, 548, 635, 510)
$g.DrawLine($cPen, 635, 510, 704, 510)
$cPen.Dispose()

# Ornament and titles.
$ornPen = PenC "c9871c" 2
$g.DrawLine($ornPen, 594, 166, 704, 166)
$g.DrawLine($ornPen, 820, 166, 930, 166)
$g.DrawEllipse($ornPen, 724, 156, 76, 20)
$ornPen.Dispose()

DrawCentered "INVITATION" (FontF "Georgia" 40 Bold) $deepBlue 560 172 420 54
DrawCentered "International Girls in`nICT Day 2026" (FontF "Georgia" 36 Bold) $deepBlue 522 232 590 92
DrawCentered "AI for Development: Girls Shaping the Digital Future" (FontF "Georgia" 24 Bold) $teal 544 326 532 58

$orgPath = RoundedRectPath 617 390 360 43 21
$orgFill = Brush "ffffff" 235
$orgPen = PenC "c9871c" 2
$g.FillPath($orgFill, $orgPath)
$g.DrawPath($orgPen, $orgPath)
$orgFill.Dispose(); $orgPen.Dispose(); $orgPath.Dispose()
DrawCentered "ORGANIZED BY IT DEPARTMENT" (FontF "Arial" 16 Bold) $ink 627 396 340 30

# Date / time / venue boxes.
$boxY = 468
$boxW = 168
$boxH = 98
$gap = 28
$startX = 526
$labels = @("DATE / DAY", "TIME", "VENUE")
$values = @("Tuesday`n23 June 2026", "10:00 a.m.", "IT Lab BL-5")
$letters = @("D", "T", "V")
for ($i = 0; $i -lt 3; $i++) {
    $x = $startX + ($boxW + $gap) * $i
    $path = RoundedRectPath $x $boxY $boxW $boxH 8
    $fill = Brush "ffffff" 235
    $pen = PenC "007184" 2
    $g.FillPath($fill, $path)
    $g.DrawPath($pen, $path)
    $fill.Dispose(); $pen.Dispose(); $path.Dispose()

    $g.FillEllipse((Brush "006d7d"), $x + 63, $boxY - 25, 42, 42)
    $ep = PenC "ffffff" 3
    $g.DrawEllipse($ep, $x + 63, $boxY - 25, 42, 42)
    $ep.Dispose()
    DrawCentered $letters[$i] (FontF "Arial" 20 Bold) $white ($x + 63) ($boxY - 25) 42 42
    DrawCentered $labels[$i] (FontF "Arial" 14 Bold) $teal ($x + 8) ($boxY + 22) ($boxW - 16) 20
    DrawCentered $values[$i] (FontF "Georgia" 16 Bold) $ink ($x + 9) ($boxY + 46) ($boxW - 18) 42
}

# Patron block.
$patronPath = RoundedRectPath 492 578 648 82 6
$patronFill = Brush "ffffff" 222
$patronPen = PenC "d39a24" 2
$g.FillPath($patronFill, $patronPath)
$g.DrawPath($patronPen, $patronPath)
$patronFill.Dispose(); $patronPen.Dispose(); $patronPath.Dispose()

DrawLeft "Patron-in-Chief: Prof. Dr. Kanwal Amin, VC GCWUF" (FontF "Georgia" 13 Bold) $ink 514 588 606 20
DrawLeft "Patron: Prof. Dr. Saima Akram, Coordinator Faculty of Computing and Numerical Sciences GCWUF" (FontF "Georgia" 12 Bold) $ink 514 614 606 20
DrawLeft "Convener: Suneeza Hamid, Incharge Department of IT GCWUF" (FontF "Georgia" 13 Bold) $ink 514 640 606 18

# Footer.
$bottomPath = New-Object System.Drawing.Drawing2D.GraphicsPath
$bottomPath.AddPolygon([System.Drawing.Point[]]@(
    [System.Drawing.Point]::new(0,686),
    [System.Drawing.Point]::new(600,664),
    [System.Drawing.Point]::new($w,686),
    [System.Drawing.Point]::new($w,$h),
    [System.Drawing.Point]::new(0,$h)
))
$bottomBrush = New-Object System.Drawing.Drawing2D.LinearGradientBrush ([System.Drawing.Rectangle]::new(0,664,$w,56)), (Color "06243b"), (Color "051c31"), 90
$g.FillPath($bottomBrush, $bottomPath)
$bottomBrush.Dispose()
$bp = PenC "d39a24" 4
$g.DrawPath($bp, $bottomPath)
$bp.Dispose()

$dotBrush = Brush "38d6e2" 145
foreach ($pt in @([int[]]@(92,702), [int[]]@(150,686), [int[]]@(1014,704), [int[]]@(1060,688))) {
    $g.FillEllipse($dotBrush, $pt[0], $pt[1], 5, 5)
}
$dotBrush.Dispose()
DrawCentered "Empowering girls in technology through artificial intelligence, innovation, and digital leadership." (FontF "Georgia" 14 Italic) $gold 366 688 468 26

# Outer border.
$borderPen = PenC "d39a24" 2
$g.DrawRectangle($borderPen, 1, 1, $w - 3, $h - 3)
$borderPen.Dispose()

$bmp.Save($pngPath, [System.Drawing.Imaging.ImageFormat]::Png)

$white.Dispose(); $gold.Dispose(); $deepBlue.Dispose(); $teal.Dispose(); $ink.Dispose()
$g.Dispose()
$bmp.Dispose()

Write-Host $pngPath
