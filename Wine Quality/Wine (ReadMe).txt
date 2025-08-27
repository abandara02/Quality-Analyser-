Wine quality predictor ML Model

Created by : Rajapakse Bandara (3118005) 

This code is a combination of the previously handout of the model "wine.m" file and my own code strung together with snippets of codes from the example code files handed out during the course. final tweaks and debugging was carried out with the help of existing AI programs (blackbox.ai).

This model utilizes multiple ML Models as follows: SVM, Tree, Ensemble, kNN.

According to the test runs, the final section of the code will display the best model used. (Ensemble in this case with 74.83 accuracy and a ROC in the range of 0.83)

The code is sectioned into parts which is separated by the green remarks which headlines the snippet of code that follows.

primary structure:

Reads the CSV file using readtable.

2. Splits data into: (Using a 80:20 split scale)

X = inputs (features, 11 columns)

y = target (1 if good wine, 0 if not)

Randomly splits into:

	Training data (80%): Used to train models

	Test data (20%): Used to evaluate how good the models are

Hyperparameter tuning
MATLAB's built-in fitc* functions with 'OptimizeHyperparameters','auto' are employed so that the best model is automatically selected.

Generalization
Model was evaluated on a separate test set after training and hyperparameter tuning, and it achieved a high test accuracy (e.g. 88%) close to its training accuracy, which shows it generalizes well. Also used confusion matrices and ROC curves to confirm its performance across both classes.
