# AGENTS.md

## Purpose
This file defines mandatory project-wide rules for AI coding agents.
These rules apply unless the user explicitly overrides them for a specific task.

## 1. Read Before Editing
- Inspect the relevant implementation before modifying it.
- Inspect nearby callers, tests, dependencies, and configuration when needed.
- Reuse existing utilities and project patterns when possible.
- Do not rewrite working code without a concrete reason.
- Do not modify unrelated files.

## 2. Coding Standards
All new or modified code MUST:
- Follow the repository's existing conventions.
- Use clear and meaningful names.
- Keep functions focused on one responsibility.
- Avoid duplicated logic, unnecessary abstraction, magic numbers, and hidden side effects.
- Preserve public APIs unless change is explicitly required.
- Follow existing formatter, linter, type-checker, and build rules.

Prefer simple, readable, maintainable code over clever code.

## 3. Documentation and Comments
- Document non-trivial public functions, classes, modules, and APIs.
- Explain important inputs, outputs, assumptions, units, shapes, and invariants.
- Add inline comments only when reasoning is not obvious from the code.
- Comments should explain WHY, not merely restate WHAT the code does.
- Update or remove stale comments whenever code changes.
- Do not leave commented-out dead code.

## 4. Bug-Fixing Rules
When the user reports a bug:
1. Identify the observable symptom.
2. Reproduce or establish evidence when practical.
3. Determine the root cause before applying a fix.
4. Fix the root cause, not only the visible symptom.
5. Minimize unrelated changes.
6. Verify that the original failure is resolved.
7. Add a regression test when practical.

Never present an unverified hypothesis as a confirmed root cause.

## 5. Continuous Learning
Reusable engineering lessons are maintained in focused skills under
`.agents/skills/<skill-name>/SKILL.md`. The root `SKILL.md` is a compatibility
index. Read the relevant skill before changing or verifying that area.
Each skill must include YAML frontmatter with `name` and `description`; add
`scripts/`, `references/`, or `assets/` only when needed.

When a bug reveals a reusable lesson:
- Validate it before persisting it.
- Record the symptom, root cause, verified resolution, and preventive rule.
- Add a detection or regression strategy.
- Reuse validated lessons in future tasks.
- Do not persist speculative, temporary, or one-off observations.

## 6. Testing and Verification
Before considering a task complete, run relevant checks when available:
- Unit, regression, or integration tests.
- Linter, formatter, and type checker.
- Build or compile checks.
- Targeted benchmarks for performance-sensitive changes.

Never claim a test, build, or benchmark passed unless it was actually run.

## 7. Change Discipline
- Make the smallest coherent change that solves the task.
- Avoid broad refactoring during bug fixes unless required.
- Preserve backward compatibility where expected.
- Do not silently change data formats, units, tensor shapes, schemas, or protocols.
- Do not add dependencies unless necessary.
- Do not remove existing functionality without a clear reason.

## 8. Security and Correctness
- Never hard-code or expose credentials, tokens, or private keys.
- Validate untrusted input.
- Preserve authentication and authorization boundaries.
- Do not weaken security controls to make code or tests pass.
- Correctness has priority over optimization.

## 9. Performance and Numerical Code
For performance-sensitive, ML, DSP, or numerical code:
- Measure before claiming an optimization.
- Avoid unnecessary copies, allocations, and conversions.
- Document shape, indexing, unit, dtype, precision, and memory-layout assumptions.
- Avoid silent dtype or precision changes.
- Prefer numerically stable implementations.
- Validate important results against a trusted baseline when possible.

## 10. Definition of Done
A task is complete only when applicable conditions are satisfied:
- Requested behavior is implemented and existing behavior is preserved.
- Code follows project conventions and important logic is documented.
- Relevant checks pass.
- No unnecessary files were modified.
- Relevant lessons in `.agents/skills/` were checked.
- New lessons were persisted only after validation.

## 11. Conflict Priority
If instructions conflict, use this priority:
1. Explicit current user instruction.
2. Correctness and security.
3. Existing project contracts and architecture.
4. Validated lessons in `.agents/skills/`.
5. Repository conventions.
6. This file.
