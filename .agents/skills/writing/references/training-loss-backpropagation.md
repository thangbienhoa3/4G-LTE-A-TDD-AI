# Loss functions and backpropagation in this report

Paths are relative to the repository root. Apply when explaining training,
losses, gradients, teacher/student supervision or checkpoint selection.

## Trace the reported run before writing

Read the actual loss helper, its caller and the selected run's stored config
and history. Multiple trainers coexist with different objectives. Do not
substitute a familiar MSE, a convex mixture, or today's CLI defaults for the
objective that produced the reported checkpoint. Name a frozen teacher and
explain its purpose before relying on teacher/student terminology.

Keep three quantities distinct: the training loss that produces gradients,
the validation objective that selects checkpoints, and test NMSE reported in
dB. Explain linear-domain reductions before converting the final mean to dB.
For this report, no LMMSE section should be restored from historical lessons:
the user explicitly removed it on 03/11/2026.

## Verified implementation details (03/11/2026)

- `src/estimation/channel_model.py::sample_nmse` uses FP32 squared-error and
  target-power means, with the power mean clamped at 1e-8. If rewritten using
  sums over M real elements, the denominator floor is M*1e-8.
- `experiment_srs_history.py::nmse` normalizes each receive branch and then
  averages branches. `regression_distillation_loss` adds truth NMSE to lambda
  times squared student/teacher discrepancy; KD divides by truth energy summed
  over all receive branches, floored at 1e-8. Those reductions/floors are not
  interchangeable, especially near zero or with multiple receive branches.
- Teacher outputs are detached and use the same normalized units and SRS
  availability as the student. Teacher caches are built for train, with separate
  available/missing outputs. Teacher weights and normalization buffers stay
  fixed; truth, metadata and inputs are not optimized.
- `finetune_best_optional.py` invokes the truth-only teacher training path.
  `distill_optional_srs.py::train_candidate` trains the reported student with
  truth plus KD. Do not import the different convex-mixture objective from
  legacy student trainers.
- Stored histories `artifacts/results/best_optional/distill_flat_32_4_flat_training.json`
  and `distill_refine32_32_4_flat_training.json` verify KD schedules 1 -> .2 and
  .3 -> .06 after epoch 210 of each 300-epoch run. The continuation search config
  verifies SRS dropout .75, not the initial run's documented .5. If a historical
  setting is absent from evidence, omit it or identify the uncertainty rather
  than inferring it from a new run's defaults.

## Explain the computation and draw its boundaries

Terminology correction validated on 03/11/2026: use "lan truyền tiến"
(forward propagation), paired with "lan truyền ngược" (backpropagation).
The report previously mixed "lan truyền thuận" and "truyền thuận" because
the translation had not been checked consistently across prose and artwork.
The HUST teaching text [Học máy và khai phá dữ liệu](https://users.soict.hust.edu.vn/khoattq/ml-dm-course/IT3190-Tai-lieu-doc.pdf),
printed pp. 125–126, uses "lan truyền tiến" for computing from input to output.
Adopt this as the report's consistent terminology without claiming it is the
only possible Vietnamese translation. Check all included TeX, captions, diagram
sources and generators, regenerate affected figures, and search extracted final
PDF text for both older variants. Keep code/API identifiers such as `forward`
unchanged and distinguish forward computation from parameter updates.

Explain the causal bridge from forward to backward before introducing derivative
symbols: forward computes a prediction; the loss compares it with the target;
training needs parameter sensitivities to reduce that loss; backpropagation
propagates those sensitivities backwards through the recorded computations;
the optimizer then updates parameters. Do not place isolated forward/backward
definitions side by side and jump straight to equations. For a local layer,
state what gradient has arrived from downstream, what it means and which
parameter/input derivatives the chain rule will produce. Keep foundation
sections generic and project-specific settings in the method section.

Introduce normalized predictions and truth, tensor axes, reduction order and
floor units. Explain what each loss term encourages before differentiating it.
Use a small scalar example to teach the chain rule; label it as illustrative,
not the project's actual loss. Trace gradients through the prediction sum,
head, blocks, FiLM and stem; a fixed interpolation branch has no learned
parameters. `backward()` computes gradients; clipping and AdamW precede or
perform the parameter update. AdamW's decoupled weight decay is not an added
L2 term in the displayed task loss.

Use the existing Diagram helper for editable draw.io/vector PDF figures. Show
forward observations/predictions, truth and teacher targets, combined loss,
gradient computation, clipping and update feedback. Mark stop-gradient and
cached teacher targets; do not imply a teacher forward on every optimizer step.
For execution-order diagrams, apply the numbered-process guidance in
[architecture-figures.md](architecture-figures.md): separate one-time setup
from numbered mini-batch operations and label the loop-back target.
Keep feedback arrows out of labels and boxes. State that validation does not
backpropagate and inference needs neither teacher nor truth/loss/backward.

Review abstract, introduction, architecture, training settings, evaluation and
conclusion together. Cross-reference adequate explanations instead of repeating
them. Preserve measured results; changed documentation is not a new experiment.

## Validated lesson and detection

Symptom: the report explained layers without the training objective or gradient
path, abbreviated student training as SRS dropout 50%, and wrote a generic
sum-energy NMSE without the implementation's mean-power floor.
Root cause: layer descriptions and generic formulas were not traced through the
actual selected training run and reduction helpers.
Resolution: distinguish truth-only teacher from additive-KD student training,
define axes/floors explicitly, use recorded per-run schedules and separate
validation from loss and dB reporting.
Detection: run `Báo cáo VDT - GDD2/tools/verify_training_math.py` in the project
PyTorch environment. It compares the report formulas and analytic gradients
with existing functions for R=1/2 and normal/tiny/zero target energy, checks
finite differences and absent teacher gradients, verifies the scalar example
and recorded KD schedules. Evidence is saved in
`Báo cáo VDT - GDD2/evidence/training_loss_verification.json`.
This verifies mathematics, not training convergence or new accuracy.
Compile with the report builder and visually inspect equations, diagram arrows,
labels and page flow. On 03/11/2026 the six math cases passed and the revised
report compiled in two XeLaTeX passes without warnings or bad boxes.

Sources checked: Rumelhart, Hinton and Williams, Nature 323, 533-536 (1986),
https://www.cs.toronto.edu/~hinton/absps/naturebp.pdf ; Loshchilov and Hutter,
ICLR 2019, https://arxiv.org/abs/1711.05101 (v3). They support the underlying
methods, not project-specific results or configuration.
