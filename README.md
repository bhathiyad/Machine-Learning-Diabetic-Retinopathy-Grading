# Machine Learning Diabetic Retinopathy Grading

Upload a retina photo and get a diabetic retinopathy grade (0 No DR, 1 Mild, 2 Moderate, 3 Severe,
4 Proliferative). This is a small web demo for my MSc Data Mining coursework (CMM704, question 1).

**Live demo:** https://bhathiyad.github.io/Machine-Learning-Diabetic-Retinopathy-Grading/

> Educational project only. It is not a medical device and must not be used for diagnosis or treatment.

## How it works

The whole app is one static web page (`docs/`). There is no server. GitHub Pages only hands the files to
the browser, and the model runs on the visitor's own computer with [ONNX Runtime Web](https://onnxruntime.ai/).
The photo never leaves the browser.

1. The page reads the photo and resizes it to 512 x 512 (`docs/app.js`).
2. The model file (`docs/model/model.onnx`, 16 MB) does the rest:
   it makes 4 rotated copies, evens out the lighting (Ben Graham method), runs EfficientNet-B0,
   and averages the 4 scores into one decimal severity score.
3. The page turns the score into a grade with cut points 0.5, 1.5, 2.5 and 3.5.

## Where the model comes from

EfficientNet-B0 transfer learning, trained on the EyePACS photos (Kaggle `diabetic-retinopathy-resized`)
as a regression model and scored with quadratic weighted kappa. On the validation set of the coursework
(7,021 photos, patient-level split) it reached kappa 0.816 and accuracy 78.1% with tuned cut points.
The training notebook is part of the coursework submission and is not in this repository.

`tools/convert_to_onnx.py` converts the trained Keras weights into the ONNX file.

## Checks

The page was compared against the original Python/TensorFlow model on three test images (a non-square PNG,
a 512 px PNG and a JPEG). The scores matched to four decimal places, and each photo took about 2 to 3 seconds
in headless Chrome on a 2-core machine.

## Limits

- The demo uses plain cut points, while the notebook tuned them on the validation set, so grades near a
  boundary can differ a little from the report.
- Mild (grade 1) and moderate (grade 2) are the hardest grades for the model.
- Only drawn test images were used for testing, not real retina photos. Try a few EyePACS images to see real behaviour.
- The first load downloads about 31 MB (model plus the runtime), then the browser keeps it.

## Run it on your own computer

```bash
cd docs
python -m http.server 8000
# open http://localhost:8000
```

To publish: Settings, Pages, deploy from branch `main`, folder `/docs`.
