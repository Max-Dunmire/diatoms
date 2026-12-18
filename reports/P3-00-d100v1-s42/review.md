# Grouped validation review

[Gallery](gallery.png) columns show query, nearest training example of the annotated species, nearest training example of the predicted species and unrestricted nearest training example. Rows match [the ID table](gallery.csv). Distances use DINOv2 CLS cosine similarity. No training parent occurs in validation.

| Query | Visual review at 96 px |
|---|---|
| 14870998 | Similar curved outlines and paired dark edges across both species. Orientation differs. |
| 12749356 | Low contrast and similar fine markings. Speckled material at right. |
| 14924501 | Partial neighboring valve at lower left. Both candidates have a comparable narrow outline. |
| 13154983 | Debris above and below query. The unrestricted match also shows clutter. |
| 14206558 | Both candidates have an oval outline. The true neighbor shows a more similar central pattern. |
| 13891414 | Both species show circular outlines. The predicted neighbor has less distinct radial detail. |
| 16090023 | Long pale valves with faint texture, visually similar silhouettes. |
| 17673472 | Clutter on right and below. The unrestricted match also shows nearby material. |

These are hypotheses from one example per frequent confusion, with no label corrections or inference of causality. Review native-resolution texture and debris with an identifier before deciding on a mask or morphology study.
