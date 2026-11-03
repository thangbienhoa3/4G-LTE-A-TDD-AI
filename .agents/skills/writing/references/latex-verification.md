# Validate LaTeX recipes against the document's bibliography and font sizes

Paths below are relative to the repository root.

## Keep figures close to the explanation

Validated on 03/11/2026 after expanding the convolution definition:
- Symptom: the Conv2D illustration appeared after text from the next subsection,
  vertically centered on a separate page with a large blank area above it.
- Root cause: the full figure and caption did not fit after the long explanatory
  paragraph; unrestricted float deferral let later text pass, and LaTeX's
  default float-page glue centered the illustration vertically.
- Resolution: place the figure immediately after its short introducing sentence,
  move detailed commentary below it, and keep its original readable size. The
  existing placeins package supplies `\FloatBarrier` after each figure; use
  `[!htbp]` to allow suitable placement without drifting into later topics.
  Set `\@fptop` to `0pt` inside `\makeatletter`/`\makeatother` so figures
  that require their own page start at the top of the text area. Move a late
  architecture overview to the paragraph where it is first introduced.
- Prevention: inspect the source order, first reference, figure/caption height,
  barriers and explicit page breaks before shrinking artwork. Avoid blanket
  `[H]`, forced page breaks or negative spacing as substitutes for layout review;
  barriers alone can create sparse pages, so verify the result visually.
- Detection: build to convergence with clean diagnostics; render every figure
  page and its neighboring explanation. Confirm the illustration stays within
  its topic, captions remain attached and labels remain readable. In the verified
  PDF, Figure 2 and its introduction share physical page 9; the network overview
  is adjacent to its introduction on pages 23–24. PDF has 42 pages.

Validated on 27/10/2026 while preparing the VDT GDD2 report.

- Symptom: the global VS Code recipe ran BibTeX for every document; the new
  report used an inline bibliography. A 13pt class option was ignored and
  setting 13pt body text exposed fixed-size Computer Modern math substitutions.
- Root cause: bibliography commands were unconditional, the selected article
  classes did not support 13pt, and the default math fonts lacked that size.
- Verified resolution: use article 12pt with an explicit 13pt normal text size,
  scalable Latin Modern math and Times New Roman text. The PowerShell builder
  runs BibTeX only for AUX bibdata, repeats XeLaTeX until auxiliary files stabilize,
  and rejects actual final warnings, missing glyphs and bad boxes.
- Preventive rule: do not hide diagnostics or infer warnings from package
  descriptions containing the word warning. Inspect actual diagnostic prefixes.
  A successful PDF exit code alone is not a clean build.
- Detection: the report built cleanly in two passes through the installed global
  builder; an isolated BibTeX fixture built cleanly in three passes. Final PDF
  pages were rendered and inspected. Biber support was not exercised here.
