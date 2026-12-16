# Simpsons character classification

A computer vision experiment that trains a convolutional neural network from scratch to distinguish ten characters using 80 × 80 grayscale images.

[View the notebook](OPENCVCAPSTONESIMPSON.ipynb) · [Open this repository’s notebook in Colab](https://colab.research.google.com/github/Kshiti200/simpson_char_prediction/blob/main/OPENCVCAPSTONESIMPSON.ipynb) · [Kaggle dataset](https://www.kaggle.com/datasets/alexattia/the-simpsons-characters-dataset)

## Saved run

The notebook records **1,950 preprocessed images** and **59.08% validation accuracy across all 12 logged epochs**. The final logged validation loss was 1.5320.

The largest selected class, Krusty the Clown, accounts for 1,206 of the 1,950 source files (61.85%). That proportion describes the whole subset. The validation class counts are needed to measure a majority-class baseline on the same split. The saved output includes a single-image prediction but no independent test-set score or per-class report.

## From images to predictions

| Stage | Implementation |
| --- | --- |
| Data | KaggleHub downloads the dataset. The notebook takes the first ten directory names returned by the filesystem. |
| Preprocessing | Caer prepares and shuffles single-channel images, normalises the features and requests a 20% validation split. |
| Augmentation | Training batches of 32 use rotation, shifts, shear, zoom and horizontal flips. |
| Architecture | Three blocks each use two convolutions, max pooling and dropout. The blocks have 32, 64 and 256 filters respectively. A flattened representation feeds a 1,024-unit dense layer and ten softmax outputs. |
| Optimisation | The final compile step uses sparse categorical cross-entropy and SGD with Nesterov momentum. The initial learning rate is 0.001. |
| Training | Up to 30 epochs with validation-loss checkpointing, learning-rate reduction and early stopping. |

## Run the notebook

Use the Colab link above. The badge inside the notebook points to a different repository. Run cells in order with KaggleHub, Caer, OpenCV, NumPy, Matplotlib and TensorFlow available. Confirm that the downloaded directory matches `char_path` and update the example image path for the final prediction.

Directory order and random splitting can change the selected classes and results. Compare the printed class list before comparing runs. The final image helper converts, resizes and reshapes its input without explicitly repeating the training normalisation step.
