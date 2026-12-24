# Mini-thesis computational notebook

This folder contains the submission notebook that accompanies the written mini-thesis.

## Open in Google Colab

1. Open [Google Colab](https://colab.research.google.com/).
2. Choose **File > Upload notebook**.
3. Upload `Steve_Han_Computational_Pathology_Mini_Thesis.ipynb`.
4. Choose **Runtime > Run all**.

The default notebook is self-contained. It does not require original H&E images, a GPU, or the local project repository.

## Execution modes

- Default mode uses permitted aggregate numerical results and saved summary tables.
- Optional image analysis is disabled (`RUN_IMAGE_ANALYSIS = False`). Enable it only with an authorized user-supplied RGB H&E image.
- Optional stability recomputation is disabled (`RUN_STABILITY_ANALYSIS = False`).

## Privacy

Original whole-slide images, ROI crops, nuclear thumbnails, segmentation masks, individual nuclear measurements, and the annotation CSV are not included. The notebook embeds de-identified aggregate tables only.

The source H&E images are confidential unpublished research images from ongoing work in the Peng He Lab CellDIVE bladder project at UCSF. They are not to be shared, redistributed, or uploaded.

Do not upload private tissue images to Colab unless you are authorized to do so.
