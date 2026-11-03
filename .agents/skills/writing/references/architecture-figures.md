# Technical report prose and architecture figures

Paths below are relative to the repository root.

Applies when editing this project's Vietnamese report. These are local writing
preferences requested on 01/11/2026, not an OpenAI-mandated report format.
Read the implementation and nearby report text before explaining an architecture.
Lead from the observation to the representation, then explain what changes in
processing and why that matters. Use connected paragraphs; do not copy review
questions into headings or turn the explanation into a checklist. Define tensor
axes and distinguish equal numbers with different meanings (14 input features
versus 14 output symbols). Preserve existing terminology when it remains clear.

Review repetition in the document's actual reading order. Preserve an earlier
adequate explanation; let later passages cite its section, equation or figure
instead of teaching it again. Keep later detail when it adds an implementation
choice, mechanism, quantitative consequence or limitation. Summary tables and
figure labels may repeat concise facts for comparison, without duplicating the
surrounding explanatory paragraphs. Add stable LaTeX labels for references.

For architecture choices, connect the observation layout to the operator axes,
where information first mixes, and how the head reconstructs the output. Explain
chosen dilation with actual sampled indices and frequency units. Distinguish
convolution-path reach from whole-model dependence when normalization or pooled
conditioning crosses positions. Describe an unablated design as a design choice,
without claiming its hyperparameters are optimal or match channel coherence.

Official guidance consulted on 01/11/2026:
[OpenAI prompting guidance](https://learn.chatgpt.com/docs/prompting) recommends
specifying the desired result, relevant context, output and boundaries without
an unnecessary fixed process. [OpenAI skill guidance](https://learn.chatgpt.com/docs/build-skills)
recommends focused instructions with explicit inputs/outputs and scripts only
where deterministic behavior or tooling helps. Keep report-specific preferences
scoped here; do not present them as universal rules or copy generic manuals.

Validated against executed model layer shapes and the compiled report on
01/11/2026:

- Symptom: saying only that student "folds pilots into features" leaves the
  reader unable to explain `[N,10,K,2] -> [N,14,K]` or its computational effect.
- Cause: only the four DMRS features vary over the pilot axis; five gated SRS
  features and Doppler are shared. Flattening all ten features would give 20,
  while the implemented packing uses `4*2 + 5 + 1 = 14`. It preserves both
  DMRS values without averaging. Teacher mixes pilots through 2D blocks;
  student can mix them in its first pointwise stem.
- Resolution: show the feature groups, their sharing, the resulting shapes,
  and the point where the two pilots interact. At B=R=1, K=300, forward hooks
  confirmed 11,252,224 teacher and 5,434,624 student Conv/Linear MAC; see
  `Báo cáo VDT - GDD2/evidence/pilot_packing_mac_audit.json`.
- Prevention: state the operation-count scope and input shape. For Conv use
  `output.numel() * weight[0].numel()`; for Linear use
  `output.numel() * in_features`. Classify depthwise by groups/in_channels,
  not module names (teacher convolutions use Sequential indices). State that
  `2 FLOP/MAC` is a conversion convention; distinguish FLOP from FLOP/s and
  nominal padded-kernel counts from measured latency. List excluded operations.
- Detection: compare each layer group's total with the report, then compile
  using the verified builder and inspect rendered pages for labels, clipping,
  figure placement, and readable tables. Shape/count checks establish neither
  accuracy nor speedup.

For a simple black-and-white draw.io figure, reuse `Diagram` in
`Báo cáo VDT - GDD2/tools/create_plain_diagrams.py`. Its `pilot_packing()` function
creates editable mxGraph XML and a vector PDF from the same geometry; the PDF
is drawn by ReportLab, not exported by the draw.io application. Keep that
distinction explicit. Use boxes, arrows, and concise labels showing the actual
transformation. Insert the vector PDF with a caption/reference and inspect it
inside the compiled report. For this user's requested cleanup, remove the new
intermediate `.drawio` and review PNGs only after verification; retain the final
figure PDF and reproducible function. Do not delete older diagram sources or
unrelated working files.


## Numbered process diagrams

For this user's report, number operations when a diagram explains execution
order. State what the numbers mean; do not confuse step numbers with tensor
sizes, layer counts or equation numbers. Match the actual caller's order.
Separate one-time setup from the repeated loop, for example step 0 for teacher
cache preparation and steps 1-6 for a mini-batch. Show the loop-back target
explicitly. Data/labels are inputs to operations, not extra numbered steps.
For branches, show the dependency or join rather than inventing a total order.
Keep the caption consistent with the numbers, and check both the standalone
figure and its rendered report page for readable labels and unobstructed arrows.

Validated on 03/11/2026: Figure 4's unnumbered dataflow did not clearly convey
which operation ran first. The student trainer confirms preparation/zero_grad,
forward, loss, backward, gradient clipping, then AdamW update. The revised
figure separates cached teacher setup as step 0 and numbers the loop 1-6.
Detection: follow the numbers against `train_candidate` in
`src/estimation/distill_optional_srs.py`; verify the caption and the feedback
arrow return to step 1, without repeating teacher inference each mini-batch.
