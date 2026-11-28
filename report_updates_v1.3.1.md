# Report updates for Chart Reader v1.3.1 (input-image handling)

Draft text for `Batch_Program_TeamNo_ChartAccessibility_FinalReport.docx`. Each block gives its location, then the text to insert or the replacement. Wording follows the report's style (British spelling, `[Team: …]` for items the team must confirm).

**Evidence kind for every number below: engineering check.** The numbers come from one synthetic matplotlib bar chart saved in three encodings, run with the real O1–O4 models on the development Mac on 26 Nov 2026, plus the existing test suites. They are not accuracy results and must not be quoted as system accuracy.

---

## 1. Section 5.3 (Backend, Domain Logic and Integration): new paragraph after the first paragraph

> **Input preparation.** The objectives read the image through two libraries: O1, O3 and O5 use PIL, while O2 (Ultralytics) uses OpenCV. The two disagree on two kinds of file. For a photo with an EXIF orientation tag, OpenCV turns the image upright and PIL does not, so the O2 boxes and the O3 text boxes are in different coordinate frames. For a transparent image (RGBA, LA or a palette with transparency), both libraries drop the alpha channel and keep the colour stored under it. Many exporters store black there, so black text on a transparent background becomes black on black and OCR finds nothing. From v1.3.1, `ChartReader.run()` loads every image once through `chartreader/image_input.py`. The image is turned upright using its EXIF tag, transparent pixels are laid over white, and the result is converted to RGB. When this changes the image, a lossless PNG copy is written to a temporary folder for O2 and O3 to read, and it is deleted after O3, so every objective sees the same pixels. Ordinary RGB and greyscale PNG/JPEG files, and opaque RGBA files, are passed to the models unchanged. Any preparation applied is recorded in `result.json` (`input_preparation`), in `report.md` and in the "How it was read" tab. The web interface passes the uploaded file through unchanged (`gr.Image(image_mode=None)`); the Gradio default converts uploads to RGB and would remove the transparency before the pipeline saw it.

## 2. Table 5.7 (Release history): new last row

| Version | Change |
|---|---|
| 1.3.1 | Shared input preparation: EXIF-rotated and transparent images read correctly (Table 6.6, D-09); requirements raised to gradio>=6.0; Gradio usage analytics disabled; one version constant for the package and the app; input-preparation test added |

## 3. Section 5.7 (Build, Dependency Lock, Licence Inventory and CI/CD): replace the "Known issue" sentence

Replace:

> Known issue: requirements.txt still allows gradio>=4.40, while v1.3 of the interface was built for Gradio 6; it must be raised to gradio>=6 before the final release.

with:

> requirements.txt requires gradio>=6.0, the Gradio API the interface is built on (v1.3.1).

The `[Team: add a full dependency lock …]` note stays.

## 4. Section 4.7 (Security Architecture): replace the privacy sentence

Replace:

> Privacy: images and results stay on the machine. [Team: verify and, if needed, disable Gradio's usage analytics (environment variable GRADIO_ANALYTICS_ENABLED=False).]

with:

> Privacy: images and results stay on the machine. From v1.3.1, app.py sets GRADIO_ANALYTICS_ENABLED=False before Gradio is imported, so the interface sends no usage data. [Team: confirm with a network capture during an analysis if this is claimed as a verified result.]

Also, in **Section 4.4 (Interface Design)**, change `app_version "1.3"` to `app_version "1.3.1"`. Check the same string in Section 3.5 (table row "every objective's output, timings and status, app_version") and in Appendix E (row "app_version 1.3").

## 5. Table 6.2 (Application test suite): new row

| Test ID | Test | Condition | Result |
|---|---|---|---|
| T-APP-06 | tests/test_input_prep.py | No trained models needed. (a) An RGB PNG and an opaque RGBA PNG must pass to the models unchanged. (b) A transparent PNG with black under the alpha must reach O2 (read with OpenCV) with the same pixels as O1/O3 (read with PIL), on a white background. (c) An EXIF-rotated JPEG must be upright and in the same frame for every objective. (d) The whole pipeline (stand-in O1/O2/OCR, real O4 rules and O5) on the transparent example chart must give values within 3% of the value range. | pass; (d) 100% of categories found, max error 0.70% of the value range |

## 6. Table 6.6 (Integration defects found and fixed): new row, and a follow-on paragraph

| ID | Defect | Fix |
|---|---|---|
| D-09 | Input images were read differently by the objectives. An EXIF-rotated photo was upright for O2 but sideways for O1, O3 and O5, so values were assigned to the wrong elements with no warning. A transparent image with black under the alpha channel lost all its text, so no value axis was read. | Shared input preparation (Section 5.3): image turned upright, transparency laid over white, the same pixels given to every objective; preparation recorded in the outputs (v1.3.1) |

> D-09 was found by engineering check on one synthetic bar chart (5 bars, true values 23, 41, 17, 35 and 29), saved in three encodings and run with the real models. Before the fix, the opaque PNG gave 5 calibrated values (confidence 0.93). The transparent PNG with black under the alpha returned relative bar lengths only, because no axis text was read. This happened from the command line and from the web interface. The EXIF-rotated JPEG was classified by O1 as a horizontal bar chart. It returned 5 values for only two category names (three bars labelled "Plums", two "Figs"), including negative values (lowest −22.3), and the only warning was the general horizontal-bar caution. After the fix, all three encodings gave the same reading: a vertical bar chart titled "Fruit sold", 5 bars, highest Pears (41.0), lowest Plums (17.1), with confidence 0.93, 0.93 and 0.95. Regression: the offline test (T-APP-01) still passes and the hard-chart test (T-APP-02) is unchanged (real-world layer 101/101, baseline O5 20/101). The input preparation leaves the 5 example images, the 11 hard-chart images and the 5 saved real-world inputs on the development machine unchanged, so their earlier results are not affected. [Team: check whether any batch-1 or batch-2 chart (T-APP-04, T-APP-05) was transparent or EXIF-rotated. If any was, re-run it and update Section 7.6.]

## 7. Section 6.7 (Reliability, Recovery, Timeout and Rollback Tests): replace the replay sentence

Replace:

> Replay: replay.py re-runs O5 from saved results; it picks the saved input whose size matches the recorded image size.

with:

> Replay: replay.py re-runs O5 from saved results. It picks the saved input whose size matches the recorded image size, and from v1.3.1 it loads that input with the same preparation as the app, so a rotated photo is compared in its upright size.

## 8. Test commands: Section 5.9 (last paragraph) and Appendix B

In Section 5.9 ("Tests: …") and in the Appendix B paragraph that starts "Test commands:", add `python tests/test_input_prep.py` to the list of test commands, after the `test_hard.py` command.

## 9. Version references elsewhere (team decision)

The cover material, Project at a Glance, Figure 4.1 and Figure 5.1 captions, Section 9.4, the "Integrated system" row of the Section 10.2 table and Appendix I name "v1.3" and `chart_accessibility_v1.3.zip`. If v1.3.1 is the submitted release, update these together with the release archive name, tag and commit. [Team: decide whether the submitted release is v1.3.1.] The screenshot in Figure 5.1 does not need to be retaken: the interface is unchanged apart from the version label and the input-preparation note.

---

### Limitations to keep in mind when citing D-09

- One synthetic chart in three encodings shows that the defect existed and that the fix works. It does not measure how often such files occur on the web.
- Semi-transparent elements (for example shaded areas drawn at 50% alpha) are now laid over white, the way a browser shows them. Before, the alpha was dropped and the stored colour was used. This is not measured on real charts.
- Animated images use their first frame only.
