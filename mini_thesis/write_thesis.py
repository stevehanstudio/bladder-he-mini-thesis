#!/usr/bin/env python3
"""Write the bladder H&E mini-thesis from measured pipeline results."""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
SUMMARY = json.loads((ROOT / "results" / "summary.json").read_text())
OUT = ROOT / "Mini-thesis_Bladder_HE_PH001.docx"
NAVY = (31, 78, 121)


def set_run_font(run, size=11, bold=False, italic=False, color=None):
    run.font.name = "Calibri"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = RGBColor(*color)


def add_heading_styled(doc, text, size=14, space_before=12):
    p = doc.add_paragraph()
    run = p.add_run(text)
    set_run_font(run, size=size, bold=True, color=NAVY)
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    return p


def add_body(doc, text, italic=False, bold=False, keep_with_next=False):
    p = doc.add_paragraph()
    run = p.add_run(text)
    set_run_font(run, size=11, italic=italic, bold=bold)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.12
    p.paragraph_format.keep_with_next = keep_with_next
    return p


def add_caption(doc, text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    set_run_font(run, size=10, italic=True, color=(80, 80, 80))
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    return p


def add_figure(doc, path: Path, width=6.3):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(path), width=Inches(width))
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True


def shade_header(cell):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = tcPr.makeelement(qn("w:shd"), {qn("w:fill"): "1F4E79", qn("w:val"): "clear"})
    tcPr.append(shd)


def prevent_row_split(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def add_table(doc, headers, rows):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = ""
        run = cell.paragraphs[0].add_run(h)
        set_run_font(run, size=10, bold=True, color=(255, 255, 255))
        shade_header(cell)
    prevent_row_split(table.rows[0])
    for r, row in enumerate(rows, start=1):
        prevent_row_split(table.rows[r])
        for c, val in enumerate(row):
            cell = table.rows[r].cells[c]
            cell.text = ""
            run = cell.paragraphs[0].add_run(str(val))
            set_run_font(run, size=10)
    doc.add_paragraph()
    return table


def main():
    s = SUMMARY
    rf = s["rf"]
    lab = s["label_rule"]
    r1 = s["roi1_predictions"]
    r2 = s["roi2_predictions"]
    sp = s["spatial_roi2"]
    top = rf["top_features"]
    feat = s["feature_summary_roi1"]

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.8)
    section.bottom_margin = Inches(0.8)
    section.left_margin = Inches(0.9)
    section.right_margin = Inches(0.9)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Applied Computational Pathology: Mini-Thesis")
    set_run_font(run, size=18, bold=True, color=NAVY)

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run(
        "Nuclear Segmentation, Tumor versus TIL Classification, and Spatial Immune Mapping in Bladder H&E"
    )
    set_run_font(run, size=13, italic=True)

    meta = [
        "Student Name: Steve Han",
        "Educational Institution: ________________________________",
        "Name of Guide / Mentor: Dr. Jit Sarkar, MBBS, PhD",
        "Date: 21 December 2026",
        "Analysis script: mini_thesis/run_mini_thesis.py (run locally; laboratory images were not uploaded)",
    ]
    for line in meta:
        p = doc.add_paragraph()
        run = p.add_run(line)
        set_run_font(run, size=11)
        p.paragraph_format.space_after = Pt(2)

    add_heading_styled(doc, "1. Project Overview")
    add_body(
        doc,
        "This project asks whether the workshop pipeline can separate tumor-associated nuclei from "
        "tumor-infiltrating lymphocytes (TILs) on a bladder H&E whole-slide image, and whether the "
        "resulting cell map can describe immune geography on an unseen field. Distinguishing these "
        "populations matters because invasive urothelial carcinoma often grows as nests of atypical "
        "epithelial cells surrounded by stroma and a lymphoid reaction, and because TIL location is "
        "part of how pathologists describe the immune context of solid tumors. Manual counting is "
        "slow and observer-dependent, so an automated nuclear map is a useful first step.",
    )
    add_body(
        doc,
        "The analysis used the registered H&E slide PH 001 C13_085117.svs from ongoing research in the "
        "Peng He Lab CellDIVE bladder project at UCSF. This slide is the brightfield counterpart of a "
        "CellDIVE bladder section. "
        "Two non-overlapping 2048 × 2048 fields were exported at 20x "
        "(0.526 µm/pixel). ROI 1, from the inferior tumor-immune margin, was used for exploratory "
        "labeling and model fitting. ROI 2, a separate field with lymphoid aggregates, mixed stroma, "
        "and a tissue fold, was held out for inference and spatial scoring. Labels on ROI 1 were "
        "simulated from nuclear size and darkness, following the workshop design, and were then used "
        "to train a Random Forest for tumor-versus-TIL classification.",
    )

    add_heading_styled(doc, "2. AI Workflow Summary")
    add_body(doc, "Key parameters used in the local Python pipeline:")
    add_table(
        doc,
        ["Step", "Tool / Method", "Parameters / Notes"],
        [
            [
                "1. Input image",
                "OpenSlide export from PH 001 C13_085117.svs",
                "Peng He Lab, UCSF CellDIVE bladder H&E. ROI 1 train: level-0 origin (76356, 72952). "
                "ROI 2 test: (65155, 73156). Both 4096 px at 40x, downsampled to 2048 px at 20x. "
                "Images are not for redistribution.",
            ],
            [
                "2. Deep learning segmentation",
                "Cellpose 4.0.9 CellposeModel, CPU",
                "Diameter 25 px; channel_axis = last. Nuclei retained if area ≥ 25 px and centroid on tissue.",
            ],
            [
                "3. Feature extraction",
                "skimage regionprops + Mahotas Haralick",
                "16 features per nucleus: area, mean grayscale intensity, eccentricity, and Haralick_0–12.",
            ],
            [
                "4. Simulated labels",
                "EDA-calibrated size and darkness rule",
                f"TIL if area < {lab['area_thresh_px']:.0f} px and mean intensity < {lab['intensity_thresh']:.0f}; "
                "otherwise tumor. Thresholds taken from ROI 1 histograms. "
                f"ROI 1 median nuclear area was {feat['area_median']:.0f} px.",
            ],
            [
                "5. Classifier",
                "RandomForestClassifier",
                "100 trees; 80/20 stratified split of ROI 1 simulated labels; random_state = 42. "
                "ROI 2 was classified only after training.",
            ],
            [
                "6. Spatial analysis",
                "Binary dilation + cKDTree",
                "Nest seeds: predicted tumor-class nuclei with area ≥ 80 px. Nest dilation 15 µm. "
                "Immune-engagement radius 20 µm to the nearest predicted TIL.",
            ],
        ],
    )

    add_heading_styled(doc, "3. Visual Results")
    add_heading_styled(doc, "Figure 1: Original H&E Tissue vs. Cellpose Segmentation", size=12, space_before=8)
    add_figure(doc, FIG / "roi_1_cellpose.png", width=6.15)
    add_caption(
        doc,
        "Figure 1. ROI 1 original H&E field and Cellpose nuclear overlay. Cellpose detected 10,954 objects; "
        "10,371 nuclei remained after tissue and minimum-area filtering.",
    )
    add_body(
        doc,
        "Observation: Cellpose recovered nuclei in the dense lymphoid cuffs around vessels and along the "
        "tumor-stroma interface. The median equivalent diameter after filtering was 4.2 µm, so the overlay "
        "supports counting and localization more than calibrated morphometry.",
    )

    add_heading_styled(doc, "Figure 2: Tumor Cell vs. TIL Classification", size=12, space_before=8)
    add_figure(doc, FIG / "fig2_classified_roi2.png", width=6.15)
    add_caption(
        doc,
        "Figure 2. Unseen ROI 2 field. Left: original H&E. Right: Random Forest classification. "
        "Blue points are predicted TILs; red points are predicted tumor-class nuclei.",
    )
    add_body(
        doc,
        f"Observation: On ROI 2 the model assigned {r2['n_til']:,} nuclei as TILs ({r2['pct_til']}%) and "
        f"{r2['n_tumor']:,} as tumor-class ({r2['pct_tumor']}%). Predicted TILs concentrate in the two "
        "dense lymphoid aggregates; the red class also includes stromal nuclei because the workshop task "
        "is binary.",
    )

    add_heading_styled(doc, "Figure 3: Top Predictive Features (Feature Importance)", size=12, space_before=8)
    add_figure(doc, FIG / "fig3_feature_importance.png", width=5.4)
    add_caption(
        doc,
        "Figure 3. Top Random Forest feature importances from the ROI 1 training split.",
    )
    add_body(
        doc,
        f"Observation: Mean nuclear intensity ({top[0]['importance']:.3f}) and area ({top[1]['importance']:.3f}) "
        f"ranked first, followed by Haralick_8 entropy ({top[2]['importance']:.3f}). Intensity and area ranking "
        "is expected because those two measurements defined the simulated labels; Haralick texture still contributed.",
    )

    add_heading_styled(doc, "Figure 4: Spatial TIL Class and Tumor–TIL Proximity", size=12, space_before=8)
    add_figure(doc, FIG / "fig4_spatial_roi2.png", width=6.15)
    add_caption(
        doc,
        "Figure 4. Spatial phenotyping on ROI 2. Left: stromal versus nest-associated TILs. "
        "Right: tumor-class nuclei within 20 µm of a predicted TIL versus isolated tumor-class nuclei.",
    )
    add_body(
        doc,
        f"Observation: Of {sp['n_til']:,} predicted TILs, {sp['stromal_tils']:,} were stromal and "
        f"{sp['intratumoral_tils']:,} were nest-associated; the stromal class tracks the lymphoid aggregates. "
        f"{sp['immune_engaged_tumor']:,} tumor-class nuclei had a predicted TIL within 20 µm, and the median "
        f"nearest-TIL distance was {sp['median_nearest_til_um']:.1f} µm.",
    )

    add_heading_styled(doc, "4. Key Quantitative Findings")
    add_table(
        doc,
        ["Metric", "ROI 1 training field", "ROI 2 unseen field"],
        [
            ["Total nuclei after filtering", f"{r1['n_nuclei']:,}", f"{r2['n_nuclei']:,}"],
            [
                "Predicted tumor-class nuclei (count & %)",
                f"{r1['n_tumor']:,} ({r1['pct_tumor']}%)",
                f"{r2['n_tumor']:,} ({r2['pct_tumor']}%)",
            ],
            [
                "Predicted TILs (count & %)",
                f"{r1['n_til']:,} ({r1['pct_til']}%)",
                f"{r2['n_til']:,} ({r2['pct_til']}%)",
            ],
            [
                "Random Forest recovery of simulated labels",
                f"{rf['held_out_accuracy']*100:.1f}% on 2,075 held-out ROI 1 nuclei "
                "(1,520 tumor, 555 TIL; no errors)",
                "Pathologist accuracy was not measured; ROI 2 has no expert cell labels",
            ],
            ["#1 most important feature", f"{top[0]['feature']} ({top[0]['importance']:.3f})", "Same trained model"],
            [
                "Spatial TIL class",
                "Not scored",
                f"Stromal {sp['stromal_tils']:,}; nest-associated {sp['intratumoral_tils']:,}",
            ],
            [
                "Tumor-class proximity",
                "Not scored",
                f"Within 20 µm of a TIL: {sp['immune_engaged_tumor']:,}; isolated: {sp['isolated_tumor']:,}",
            ],
        ],
    )
    add_body(
        doc,
        "The 100% held-out score measures how completely the forest recovered the simulated size-and-darkness "
        "rule. ROI 2 class fractions are close to ROI 1 (27.5% versus 26.8% TILs), which shows that the rule "
        "transferred across fields. Independent validation against pathologist labels is still required "
        "before these counts can be treated as tumor-versus-TIL accuracy.",
    )

    add_heading_styled(doc, "5. Short Discussion & Takeaways")
    add_body(
        doc,
        "Deep Learning vs. Classical Methods: How did Cellpose perform on these dense bladder fields, "
        "and what can be concluded about comparison with thresholding or Watershed?",
        bold=True,
        keep_with_next=True,
    )
    add_body(
        doc,
        "Cellpose produced a dense nuclear map on both fields without a hand-tuned intensity threshold. "
        "That is useful here because hematoxylin staining is pale and lymphoid nuclei are packed against "
        "vessels and nest edges. A Watershed or global-threshold baseline was not run, so this project "
        "does not claim a measured improvement over those methods. Visual inspection also showed "
        "undersized masks and detections along a tissue fold in ROI 2.",
    )
    add_body(
        doc,
        "Biological Plausibility: Do the top features identified by the Random Forest model match what a "
        "human pathologist looks for in tumor cells versus lymphocytes?",
        bold=True,
        keep_with_next=True,
    )
    add_body(
        doc,
        "A pathologist separating TILs from urothelial tumor cells looks for small, dark, round nuclei "
        "versus larger, more open, pleomorphic nuclei. The forest used darkness, area, and chromatin "
        "texture, which matches that checklist. The match is only partial: stromal fibroblasts and "
        "endothelial nuclei are neither tumor nor TIL, yet the binary rule places most of them in the "
        "tumor class. Predicted TIL maps are therefore more trustworthy than the raw tumor-class count.",
    )
    add_body(
        doc,
        "Limitations & Next Steps: What source of error was observed, and how could this workflow be improved?",
        bold=True,
        keep_with_next=True,
    )
    add_body(
        doc,
        "Labels were simulated from the same features used for classification, so the 100% score is circular. "
        "Only two fields from one slide were analysed, and ROI 2 contains a fold. Cellpose areas were "
        "smaller than the physical sizes expected at 0.526 µm/pixel. Nest seeds were restricted to larger "
        "tumor-class nuclei because dilating every tumor-class centroid covered the whole field. Next "
        "steps are pathologist point labels, a third stromal class, fold exclusion, a Watershed baseline, "
        "and the same pipeline on additional bladder slides after data-sharing permission is confirmed.",
    )
    add_body(
        doc,
        "Takeaway: the workshop stack can be moved from a breast teaching patch to a bladder whole-slide "
        "ROI if magnification, diameter, and label thresholds are recalibrated. The useful outputs here "
        "are the nuclear map, the TIL geography, and a transparent list of what the simulated labels cannot prove.",
    )

    add_heading_styled(doc, "6. References")
    refs = [
        "1. Stringer C, Wang T, Michaelos M, Pachitariu M. Cellpose: a generalist algorithm for cellular segmentation. Nature Methods. 2021;18:100-106. doi: 10.1038/s41592-020-01018-x.",
        "2. Pachitariu M, Rariden M, Stringer C. Cellpose-SAM: superhuman generalization for cellular segmentation. bioRxiv. 2025. doi: 10.1101/2025.04.28.651001.",
        "3. Haralick RM, Shanmugam K, Dinstein I. Textural features for image classification. IEEE Transactions on Systems, Man, and Cybernetics. 1973;SMC-3(6):610-621. doi: 10.1109/TSMC.1973.4309314.",
        "4. Breiman L. Random forests. Machine Learning. 2001;45:5-32. doi: 10.1023/A:1010933404324.",
        "5. Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: machine learning in Python. Journal of Machine Learning Research. 2011;12:2825-2830.",
        "6. van der Walt S, Schönberger JL, Nunez-Iglesias J, et al. scikit-image: image processing in Python. PeerJ. 2014;2:e453. doi: 10.7717/peerj.453.",
        "7. Salgado R, Denkert C, Demaria S, et al. The evaluation of tumor-infiltrating lymphocytes (TILs) in breast cancer: recommendations by an International TILs Working Group 2014. Annals of Oncology. 2015;26(2):259-271. doi: 10.1093/annonc/mdu450.",
        "8. Hendry S, Salgado R, Gevaert T, et al. Assessing tumor-infiltrating lymphocytes in solid tumors: a practical review for pathologists and proposal for a standardized method from the International Immuno-Oncology Biomarkers Working Group: Part 1. Advances in Anatomic Pathology. 2017;24(5):235-251. doi: 10.1097/PAP.0000000000000162.",
        "9. Hendry S, Salgado R, Gevaert T, et al. Assessing tumor-infiltrating lymphocytes in solid tumors: a practical review for pathologists and proposal for a standardized method from the International Immuno-Oncology Biomarkers Working Group: Part 2. Advances in Anatomic Pathology. 2017;24(6):311-335. doi: 10.1097/PAP.0000000000000161.",
        "10. Goode A, Gilbert B, Harkes J, Jukic D, Satyanarayanan M. OpenSlide: A vendor-neutral software foundation for digital pathology. Journal of Pathology Informatics. 2013;4:27. doi: 10.4103/2153-3539.119005.",
        "11. Sarkar J. Applied Computational Pathology Workshop notebooks and mini-thesis template. OmicsLogic. 2026.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        run = p.add_run(ref)
        set_run_font(run, size=10)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.left_indent = Inches(0.2)

    note = doc.add_paragraph()
    run = note.add_run(
        "Data-use note: the H&E images are from ongoing research in the Peng He Lab CellDIVE bladder "
        "project at UCSF. They are used here only for this workshop analysis and are not to be shared, "
        "redistributed, posted publicly, or uploaded to a shared drive or public notebook."
    )
    set_run_font(run, size=10, italic=True, color=(80, 80, 80))

    doc.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
