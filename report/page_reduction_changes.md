# Page reduction: what changed (26 Nov 2026)

Goal: total length 60-80 pages. Body text stays Times New Roman 12 pt, 1.5 line spacing, same margins.
Estimated length went from about 90 pages to about 77. Confirm the exact count in Word after "Update fields".

## Layout changes (no content lost)
- Appendices B-E and G-I continue on the same page as the previous appendix. A and F still start a new page, because the orientation changes there.
- The List of Tables follows the List of Figures, and the Symbols list follows the Abbreviations, on the same page.
- The Table of Contents lists two heading levels (chapters and sections) instead of three.
- The contents lists use single line spacing (new TOC 1-3 styles).
- The instruction line "If the table above is empty, right-click..." under the contents was removed.
- Figures 5.1 (app screenshot) and 7.1 (O1 confusion matrix) are 15% smaller.

## Tables and figures replaced by a sentence or pointer
| Removed | Why it was a duplicate | Information that is no longer in the report |
|---|---|---|
| Table 3.6 Acceptance status summary | Appendix B Table B.1 | none (3.6 was also out of date) |
| Table 4.4 Fields of chart_information.json | listed in one sentence in 4.4; Table 3.5; Appendix E | none |
| Table 4.7 Approved design vs final implementation | Table 9.4 change register (CR-01 to CR-08) | none |
| Table 5.1 Project artefacts and objective map | Table 4.2 and Appendix D | minor artefact names (last.pt, periodic checkpoints, dataset_split.json) |
| Table 6.3 End-to-end notebook phases | one sentence listing the seven phases | per-phase notes (e.g. "stops if a required file is missing") |
| Table 6.4 Model evaluation tests | Table B.1 (test IDs) and Table 7.11 (test sets, results) | none |
| Table 7.1 Evaluation conditions | Table 7.11, plus a sentence with the hardware and software versions | none |
| Table 8.2 Status per objective | Table 1.4 (planned) and Appendix A (status) | none |
| Table 10.1 Final status per objective | a status sentence in 10.2; Table 7.11; Appendix A | none |
| Figure 7.2 O3 CER and token F1 by engine | same numbers in Table 7.5 | the bar chart only |
| Figure 7.3 O5 C0 vs C2 per chart type | Table 7.9 and the C2-vs-C0 paragraph | the bar chart only |
| Figure 7.4 Before/after real-world layer | same numbers in Table 7.12 | the bar chart only |

Later tables in Chapters 4-7 are renumbered, and every in-text reference follows.

## Text condensed (same facts, fewer words)
- 1.10 Report organisation; 1.3 stakeholder input; Chapter 5 introduction.
- 5.1 repository; 5.3 input preparation; 5.5 O5 method; 5.9 "Running the app" now points to Appendix I.
- 6.5 app timing; 6.6 security checks; 6.9 D-09.
- 7.2.1: the O1 paragraphs (the full-set result is merged into one paragraph).
- 9.4 evidence management; 8.8 now points to Section 10.6.
- Appendix H.4 now points to the sections where each disclosure is made.

**Short bullet lists merged into paragraphs (bold labels kept):** 1.7, 1.9, 2.2.4, 2.7, 2.8, 3.6, 3.7, 3.8, 4.2, 4.7, 4.8, 5.8, 6.7, 7.7, 8.5, 10.3, I.1 and I.3.

## Contributions
- **Table 1.4:** owners shown as initials, with a key under the table (KVP = K V Paneendra, team lead; PH, PSK, GHB). This also fixes the badly wrapped names.
- **Tables P.4 and 9.5:** shorter wording; roles unchanged.
- **Appendix G:** now one paragraph pointing to Table 9.5 and Table P.4, with each member's role stated.

## Fixed along the way
- The O1 external-validation paragraph pointed to the wrong table number. It now points to Table 7.2.
