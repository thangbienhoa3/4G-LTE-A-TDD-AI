# Scientific content and attribution

Project preference established on 03/11/2026: limit sentences that narrate what
an author and colleagues said when the reader needs the scientific explanation.
This supplements the paragraph-coherence guidance in the writing skill.

## Verified external guidance

Checked on 03/11/2026 against official IEEE sources:

- [IEEE Editorial Style Manual for Authors](https://journals.ieeeauthorcenter.ieee.org/wp-content/uploads/sites/7/IEEE-Editorial-Style-Manual-for-Authors.pdf),
  updated 29 July 2024, References, printed pp. 13–14: for numbered citations,
  normally omit author names unless they are essential to the sentence's meaning.
  Use the reference number directly rather than the phrase "in reference".
- [IEEE Author Center: Structure Your Article](https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-the-text-of-your-article/structure-your-article/),
  Introduction, Methodology, Results, Discussion, Conclusion and References:
  situate the work in prior research, describe reproducible methods, distinguish
  results from interpretation, avoid inflated conclusions and cite directly
  relevant sources.

These are scoped summaries, not a claim that IEEE bans author names or mandates
every Vietnamese wording below. The content-led sentence pattern and examples
are the project's application of this guidance. Do not impose IEEE submission
formatting on a project report unless requested.

## Apply the preference without losing attribution

Choose the sentence subject according to what the paragraph explains: the
algorithm, operation, observation, assumption or limitation. State what happens,
under what conditions and why it matters; attach the source to that statement.
When summarizing several papers, organize the paragraph around their shared
question and differences rather than writing one author-introduction sentence
per paper. Keep each citation's scope clear.

Retain narrative attribution when the identity is substantively relevant, for
example to distinguish two groups' conflicting results or explain who introduced
a method in a historical account. Do not force passive voice to remove names.
An author's tentative interpretation must remain an interpretation; retain
wording such as "có thể", the evaluated conditions and any relevant limitations.

## Vietnamese revision examples

The examples below illustrate wording only. Placeholder citations do not
establish evidence; replace them with verified sources in an actual report.

- Before: "Tác giả X cùng các cộng sự đã đưa ra nhận định rằng phương pháp A
  có thể giảm sai số trong điều kiện C [n]."
  After: "Trong điều kiện C, phương pháp A có thể giảm sai số [n]."
  Keep both the condition and the tentative claim after removing the lead-in.
- Before: "Theo X và các cộng sự, phương pháp A tốt hơn phương pháp B [n]."
  If the source reports only an experiment, write: "Trên tập dữ liệu D và theo
  chỉ số M, phương pháp A đạt sai số thấp hơn phương pháp B [n]."
  Supply D and M only after checking the source; do not infer missing details.
- Appropriate exception: "Nhóm X [n] ghi nhận xu hướng A trong điều kiện C,
  trong khi nhóm Y [m] ghi nhận xu hướng B trong điều kiện D."
  Here, naming the groups helps distinguish the attributed findings; explain
  the differing conditions before drawing a comparison.

In LaTeX, preserve existing keys with `\cite{key}`; use the document's supported
optional locator syntax when citing a specific section, figure or equation.
Never hard-code the illustrative numbers above into the report.

## Review and detection

Search the affected prose for "cộng sự", "et al.", "theo nghiên cứu",
"các tác giả" and "đưa ra nhận định" as review candidates, not automatic errors.
For each occurrence, ask whether removing the author's name loses information.
If it does not, rewrite around the scientific content and retain the citation.
Then read the whole paragraph to check progression, citation scope and whether
several papers have been synthesized rather than merely listed. Compare the
revision with its source to catch strengthened claims, omitted conditions or
confusion between published findings and this project's measured results.
