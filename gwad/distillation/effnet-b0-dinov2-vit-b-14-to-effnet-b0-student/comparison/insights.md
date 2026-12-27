# Distillation results

- Parameters: 91.7M -> 4.02M (22.8x fewer).
- Compute: 22.33 -> 0.38 GMACs per image.
- CPU latency on this machine: 283 -> 28 ms (not the Jetson Nano or phone speed).
- PlantDoc accuracy: teacher 82.73%, distilled student 78.41% (-4.32 points), difference statistically clear, p = 0.000.
- The student keeps 94.8% of the teacher's PlantDoc accuracy and gives the same prediction on 89.1% of the images.
- Effect of the teacher: distilled 78.41% vs baseline 78.27% (+0.13 points), not statistically clear (could be chance), p = 1.000.
- Classes where the student loses the most F1: mosaic_virus (+0.101 gap), yellow_leaf_curl (+0.068 gap), bacterial_spot (+0.061 gap).
