# Explain methods before assuming specialist knowledge

Paths below are relative to the repository root.

## Natural explanatory prose and SRS terminology

User preference established on 03/11/2026: explanations should state the
operation or result directly, without telling the reader what to distinguish
or defining a phrase through "Trong báo cáo này". For example, write
"Mask bằng 1 giữ lại phép đo SRS; mask bằng 0 loại bỏ thông tin tương ứng"
rather than "Cần phân biệt...". Define SRS mask once; describe the operating
states as "dùng SRS" and "không dùng SRS", including diagram labels. Avoid
the metaphor "che SRS" and unnecessary explanations about physical blockage.

Changing the wording must preserve probability semantics. The verified
teacher and continued-student runs use dropout 75%, so describe them as
using SRS with probability 25%; initial student dropout 50% remains 50%.
Check the recorded run and the masking operation, not just the label.
Review all included TeX and figure generators for the old phrase and the
discouraged lead-ins, then search the final PDF text so embedded figure
labels are covered as well. Compile and inspect affected pages.

Applies to this project's technical reports, including readers new to channel
estimation. At the first substantive mention, give the Vietnamese name, full
English name and abbreviation, followed by a short explanation of the purpose.
A glossary or a formula alone does not replace that explanation. Define related
concepts such as pilot before relying on them. For each method, explain its input,
output, optimization criterion or operating principle, important assumptions and
limitations, then connect it to this project's implementation. Define formula
symbols and matrix/tensor dimensions where they matter. Distinguish interpolation
inside the observed interval from the actual boundary rule outside it.

Use authoritative books for established foundations and recent, relevant primary
research for current context. Verify the source text and publication metadata;
place citations beside the supported claims and include DOI or stable links in
the bibliography. Prefer recent peer-reviewed work when available, label preprints
as preprints, and do not describe an older foundational book as recent. A newer
paper on a different system does not validate this project's accuracy or speed.

Lesson established on 01/11/2026:
- Symptom: the report used LS and LMMSE and gave formulas without expanding the
  names or explaining what the methods optimize for a reader new to the subject.
- Root cause: the prose assumed specialist vocabulary; equations and a section
  title were treated as sufficient definitions.
- Resolution: expand the names in the introduction; explain LS, interpolation and
  LMMSE in the theory, including noise units, Wiener assumptions and matrix sizes.
  Source anchors are Cho et al., Chapter 6 (2010), Sharma et al., Section II
  (2024 preprint), and Sarawong et al., Sections 2.1/3.3 (ETRI Journal, 2026).
- Prevention: review first-use definitions and the purpose of each method before
  polishing equations; state project-specific choices separately from literature.
- Detection: read the introduction and theory as a newcomer and ask whether the
  reader can expand each abbreviation, explain the input/output and identify the
  main assumption. Compare formulas and boundary behavior with the implementation;
  compile and visually inspect the affected report pages.

Verification on 01/11/2026: the report builder completed in two XeLaTeX passes
without warnings or bad boxes. Rendered PDF pages 5, 7, 8 and 32 were inspected
for the introduction, definitions/formulas and new references. The implemented
time-interpolation clamp was checked in `src/estimation/channel_model.py`.

