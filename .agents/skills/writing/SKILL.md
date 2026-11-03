---
name: writing
description: Write and revise this project Vietnamese technical report, explaining unfamiliar methods and verifying LaTeX output.
---

# Project writing skill

Paths in references are relative to the repository root. Read only the
reference relevant to the current task.

## Write direct, natural Vietnamese

State the technical behavior directly. Avoid instructional or self-referential
lead-ins such as "Cần phân biệt", "Trong báo cáo này" or "Trong báo cáo, ...
nghĩa là" in explanatory prose. Explain SRS mask once, then use "dùng SRS"
and "không dùng SRS" consistently in prose and figures. When converting a
dropout probability to the probability of using SRS, use its complement;
75% dropout means 25% using SRS. See
[method-explanations.md](references/method-explanations.md) for examples and checks.

## Build coherent paragraphs and smooth transitions

User preference established on 03/11/2026: report sentences should develop a
connected explanation rather than read as separate notes. Give each paragraph
one main idea, then order its sentences so each builds on information already
introduced: context or problem, mechanism or evidence, then implication when
relevant. Adapt this progression to the argument instead of imposing a fixed
sentence count or template.

Carry a clear subject, term or result from one sentence into the next before
introducing new information. Make the actual relationship explicit when needed:
cause and effect, elaboration, contrast, condition or inference. Use transitions
such as "vì vậy", "tuy nhiên" and "từ kết quả này" only when that relationship is
supported; adding connectors alone does not repair an incoherent argument.
Keep technical names consistent and ensure phrases such as "điều này" have an
unambiguous referent. Do not invent causal claims or remove qualifications to
make the prose flow.

For example, a disconnected draft reads: "Đầu vào có các vị trí thiếu phép đo.
Mask xác định vị trí có phép đo. Mô hình nhận cả đầu vào và mask." A connected
revision reads: "Đầu vào có các vị trí thiếu phép đo, được xác định bằng mask.
Mask này được đưa vào mô hình cùng với đầu vào, qua đó cung cấp thông tin về
vị trí có và không có phép đo."

During revision, read each paragraph continuously and identify how every
sentence advances its main idea and follows from the preceding sentence. If
the relationship is unclear, reorder, combine or rewrite the sentences; split
the paragraph when the topic changes. Check that adjacent paragraphs also have
a clear progression, without forced bridge sentences or repeated summaries.
Preserve technical meaning, evidence and citation scope throughout the edit.

## Put scientific content before author narration

Prefer the method, mechanism, finding or limitation as the sentence subject,
with a citation beside the supported claim. Avoid routine lead-ins such as
"Tác giả X cùng các cộng sự đã đưa ra nhận định..." or "Theo nghiên cứu của
X..." when the author's identity adds no information. Do not merely replace
them with "Nghiên cứu [n] cho thấy..." throughout the paragraph; state the
substantive finding and its conditions directly.

Keep author names when needed to distinguish contributions, competing claims
or historical developments. Preserve attribution, uncertainty and experimental
scope when rewriting; a reported observation must not become a universal fact.
Use the document's citation commands rather than typing reference numbers.

Before revising literature-based explanations or related work, read
[scientific-attribution.md](references/scientific-attribution.md) for verified
IEEE guidance, Vietnamese examples and review criteria. The project preference
for content-led prose does not prohibit all narrative author citations.

## Use established textbook terminology

Use only technical terms with precise definitions in authoritative textbooks.
Verify the source definition and use the term consistently with it; do not invent
technical terms or literal translations and present them as established names.
If a Vietnamese equivalent cannot be verified, retain the textbook's original
term and explain it in plain Vietnamese. Descriptive wording must not be presented
as a new technical term. During review, check unfamiliar terms against their
textbook definitions and replace unsupported labels with precise descriptions.
For Conv2D, use "ma trận trọng số" for the matrix associated with one input
channel within an output filter; do not call it "lát trọng số".
Use "lan truyền tiến" for forward propagation and "lan truyền ngược" for
backpropagation consistently in prose, captions and figure generators. See
[training-loss-backpropagation.md](references/training-loss-backpropagation.md)
for the verified Vietnamese terminology source and detection guidance.

## Explain methods before assuming specialist knowledge

At first substantive use, give the Vietnamese name, English name and
abbreviation, then explain purpose, inputs, outputs and assumptions. Define
symbols, units, tensor axes and boundary behavior. Verify source text and
metadata; cite beside claims and label preprints.

Before editing introductions, theory or method definitions, read
[method-explanations.md](references/method-explanations.md)
for detailed conventions, verified evidence and regression guidance.

## Technical report prose and architecture figures

Read implementation and surrounding prose. Explain observation, representation
and processing in connected paragraphs. Refer back to adequate earlier
explanations with stable LaTeX labels. Explain where axes mix and output is
reconstructed. Distinguish design choices from ablated results, counts from
latency, and convolution-path reach from whole-model dependence.

Before explaining architecture, auditing operation counts or creating figures,
read
[architecture-figures.md](references/architecture-figures.md)
for detailed conventions, verified evidence and regression guidance.

## Training objectives and gradient explanations

Before explaining loss functions, backpropagation or teacher/student training,
read [training-loss-backpropagation.md](references/training-loss-backpropagation.md).
Trace the reported run, reductions and normalization; distinguish training loss,
validation selection and test metrics, and align earlier and later prose.

## Validate LaTeX recipes against the document's bibliography and font sizes

Compile affected reports and visually inspect rendered pages for labels,
clipping, figure placement and table readability. Check actual diagnostics; a
successful PDF exit code alone does not establish a clean build. Biber support
was not verified in the historical lesson.
Keep figures adjacent to their introducing text and within the relevant topic;
inspect float drift and large blank areas, including on figure-only pages.

Before changing LaTeX recipes, bibliography handling or fonts, read
[latex-verification.md](references/latex-verification.md)
for detailed conventions, verified evidence and regression guidance.

## Verification and maintenance

These are project writing preferences, not a universal OpenAI report format.
Historical cleanup instructions apply only to the original requested cleanup.

Keep detailed lessons in the relevant reference. Preserve evidence dates,
scope and historical commits; add new lessons only after validation.
