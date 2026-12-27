# Distillation report: shrinking the tomato disease model

## 1. Goal

Run the model on edge devices (Jetson Nano, mobile phone) with far fewer parameters and as little accuracy loss as possible.

## 2. Starting point (the teacher)

| Item | Value |
|---|---|
| Model | EfficientNet-B0 + DINOv2 ViT-B/14 fusion |
| Parameters | 91.7M |
| Classes | 8 (spider mites excluded) |
| Training data | balanced-classifier-plantdoc (138,517 train, 4,281 validation) |
| Validation accuracy | 99.93% |
| PlantDoc test accuracy (741 images) | 82.73% (95% range 79.84 to 85.28) |

The validation score is not a useful guide. It comes from a random split of data that is mostly augmented copies, so judge models on PlantDoc.

## 3. What distillation is

A large **teacher** model helps train a small **student** model.

A normal label only says "this is early blight". The teacher gives a probability for every class, for example 80% early blight, 15% septoria spot and 5% others. This also tells the student which diseases look alike.

## 4. How it is done here

```
                 +--> Teacher (frozen, 91.7M) ----> teacher probabilities --+
augmented image -|                                                          +--> KD loss ----+
                 +--> Student (EfficientNet-B0) --> student probabilities --+                +--> total loss --> update student
                                                              |                              |
                                        true label -----------+--> label loss ---------------+
```

For every batch:

1. Augment the images (crop, rotation, colour changes, MixUp/CutMix).
2. The teacher and the student see the **same** augmented images.
3. Compute two losses:
   - **Label loss:** is the student right according to the label?
   - **KD loss:** how far are the student's probabilities from the teacher's?
4. Combine them:

   `loss = 0.3 * label_loss + 0.7 * T^2 * KL(teacher / T, student / T)`, with `T = 2`

5. Update only the student. The teacher never changes.

| Setting | Value | Meaning |
|---|---|---|
| ALPHA | 0.7 | How much the student listens to the teacher |
| TEMPERATURE | 2 | Softens the probabilities so small ones count more |

These two are common starting values. They have not been tuned for your data.

## 5. The student

EfficientNet-B0 with about 4.0M parameters (about 23 times fewer than the teacher). It is a CNN, which suits edge hardware better than a large Vision Transformer. Compute drops from roughly 22 billion to 0.4 billion operations per image.

## 6. Training setup

| Item | Value |
|---|---|
| Hardware | Kaggle, 2 x T4 (one process per GPU) |
| Epochs | 30 |
| Images per epoch | 32,000 (4,000 per class) |
| Batch | 96 per GPU |
| Optimizer | AdamW, learning rate 5e-4 with cosine decay |
| Saved model | Moving average (EMA) of the student at the last epoch |

## 7. How the result is judged

- A second student (**baseline**) is trained the same way without the teacher. If the distilled student does not beat it, the teacher did not help.
- Teacher, distilled and baseline are compared on PlantDoc: accuracy, macro F1, per-class F1, confusion matrices and calibration.
- The **McNemar test** checks whether a difference is real or luck.
- Cost: parameters, size, operations per image and speed.
- PlantDoc is never used for training or for picking an epoch. Its per-epoch curve is for watching only.

## 8. What to expect and the limits

- The student will probably score below the teacher on PlantDoc. How far below is unknown until you run it.
- The training images are lab-style, so the teacher passes on its knowledge only through those images. Its advantage on field photos may not fully transfer.
- If the gap is too large, try in this order:
  1. A larger student: `efficientnet_b2.ra_in1k`.
  2. Different `ALPHA` or `TEMPERATURE`. Choose them without looking at PlantDoc, or keep part of it aside for tuning, otherwise the test score becomes optimistic.
  3. Add unlabeled field photos (not the PlantDoc test images) to the distillation.

## 9. After this step

- **Jetson Nano:** convert `student.onnx` to TensorRT with FP16.
- **Phone:** convert the model to a mobile format, then try INT8 and check the accuracy again.
- Measure speed and memory on the real device. Kaggle timings do not tell you these.
