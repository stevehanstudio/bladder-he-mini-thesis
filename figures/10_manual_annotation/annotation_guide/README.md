# Visual annotation guide

These examples come from eligible development-block nuclei.
Pilot, repeated-review, and reserved evaluation nuclei were excluded.
Each pair shows original H&E on the left and the Experiment A nuclear boundary on the right.
All crops use the same 28 µm field of view and a labeled 10 µm scale bar.
The captions describe visible appearance. They do not assign biological cell types.

## How to handle ambiguous cases

- If two morphology categories both seem plausible, choose Uncertain or ambiguous.
- Record segmentation quality separately from morphology.
- Optional shape, size, staining, and confidence fields can capture details that the primary category leaves out.
- Do not infer a category from hidden measurements or cluster labels.

- **Small round dark nuclei.** Look for a compact, approximately round profile with relatively dark staining.
- **Large round or oval nuclei.** Look for a larger round or oval profile. Judge size relative to nearby nuclei in the same crop.
- **Elongated and spindle-shaped nuclei.** Look for a distinctly long, narrow profile.
- **Ambiguous morphology.** Use uncertain when shape, size, and staining cues disagree or the profile is hard to place.
- **Potential segmentation artifacts.** Look for partial masks, merged profiles, or objects without a clear nuclear appearance.
- **Small pale versus small dark round nuclei.** Compare staining intensity among similarly small round profiles. Do not use a hidden measurement.
- **Large dark versus large pale nuclei.** Large nuclei can be dark or pale. Size alone does not determine the category.
- **Oval versus elongated nuclei.** Oval profiles are longer than they are wide, but elongated profiles are distinctly narrow.
- **Irregular nuclei versus merged masks.** An irregular outline may still be one nucleus. A merged mask may cover two adjacent profiles.
- **Partial masks versus genuinely small nuclei.** A small complete profile is different from a mask that covers only part of a visible nucleus.
