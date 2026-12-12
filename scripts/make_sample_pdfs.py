"""Generates the sample PDFs in ./documents (run: python scripts/make_sample_pdfs.py)."""
from pathlib import Path

import pymupdf

OUT = Path(__file__).resolve().parent.parent / "documents"
FONT, BOLD = pymupdf.Font("helv"), pymupdf.Font("hebo")


def wrap(text, font, size, width):
    lines, cur = [], ""
    for word in text.split():
        trial = (cur + " " + word).strip()
        if font.text_length(trial, size) <= width:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    return lines + ([cur] if cur else [])


def build(path, title, items):
    """items: ('h', text) heading | ('p', text) paragraph | ('break',) new page"""
    doc = pymupdf.open()
    page, y = doc.new_page(), 60
    page.insert_text((60, y), title, fontsize=17, fontname="hebo")
    y += 38
    for item in items:
        if item[0] == "break":
            page, y = doc.new_page(), 60
            continue
        kind, text = item
        font, size, name, gap = (BOLD, 13, "hebo", 20) if kind == "h" else (FONT, 10.5, "helv", 15)
        if kind == "h":
            y += 8
        for line in wrap(text, font, size, 475):
            if y > 780:
                page, y = doc.new_page(), 60
            page.insert_text((60, y), line, fontsize=size, fontname=name)
            y += gap
        y += 6
    doc.save(path)
    doc.close()


MATERIAL = [
    ("h", "1.1 What is Machine Learning"),
    ("p", "Machine learning is a branch of artificial intelligence that enables computers to learn patterns from data without being explicitly programmed. Arthur Samuel described machine learning in 1959 as the field that gives computers the ability to learn without being explicitly programmed. A model is a mathematical function that maps input data to an output prediction. Training is the process of adjusting a model using example data so that its predictions improve. A feature is an individual measurable property of the data that is given to a model as input. A label is the correct output value that a model should learn to predict. Machine learning is widely used for spam filtering, product recommendation and medical image analysis."),
    ("h", "1.2 Types of Machine Learning"),
    ("p", "There are 3 main types of machine learning: supervised learning, unsupervised learning and reinforcement learning. Supervised learning is a type of machine learning in which a model learns from labeled examples. Unsupervised learning is a type of machine learning in which a model finds hidden structure in unlabeled data. Reinforcement learning is a type of machine learning in which an agent learns by receiving rewards or penalties for its actions. An agent is the decision-making entity that interacts with an environment in reinforcement learning. Clustering and dimensionality reduction are common unsupervised tasks. Classification and regression are the two main supervised tasks."),
    ("h", "1.3 Supervised vs Unsupervised Learning"),
    ("p", "The key difference between supervised and unsupervised learning is the presence of labels in the training data. Supervised learning needs labeled data, while unsupervised learning works with unlabeled data. Classification is the task of predicting a discrete category, such as spam or not spam. Regression is the task of predicting a continuous numerical value, such as the price of a house. Clustering is the task of grouping similar data points together without using labels. Labeling large datasets by hand is expensive, which is one reason unsupervised methods are valuable. Semi-supervised learning combines a small amount of labeled data with a large amount of unlabeled data."),
    ("break",),
    ("h", "2.1 Linear Regression"),
    ("p", "Linear regression is a supervised learning algorithm that models the relationship between input features and a continuous target using a straight line. In simple linear regression the model is written as y = w x + b, where w is the weight and b is the bias. The weight is the parameter that controls the slope of the fitted line. The bias is the parameter that shifts the line up or down. Training chooses the parameters that minimize the mean squared error between predictions and true values. Mean squared error is the average of the squared differences between predicted and actual values. Gradient descent is an optimization method that repeatedly updates parameters in the direction that reduces the error. Linear regression assumes a roughly linear relationship between the features and the target."),
    ("h", "2.2 Logistic Regression"),
    ("p", "Logistic regression is a supervised learning algorithm used for classification problems. It passes a weighted sum of the features through the sigmoid function to produce a probability between 0 and 1. The sigmoid function is a mathematical function that maps any real number to a value between 0 and 1. A common decision threshold is 0.5. An example with a predicted probability above this threshold is assigned to the positive class. Logistic regression is trained by minimizing the log loss. Despite its name, logistic regression is used for classification rather than regression. It works well as a simple baseline model for binary classification."),
    ("h", "2.3 Decision Trees"),
    ("p", "A decision tree is a supervised learning model that makes predictions by asking a sequence of yes or no questions about the features. Each internal node of a decision tree tests one feature, and each leaf node gives a prediction. The root node is the first node of the tree, where the first question is asked. Entropy is a measure of the impurity or disorder of a set of examples. Information gain is the reduction in entropy obtained by splitting the data on a feature. Gini impurity is an alternative measure of how mixed the classes are in a node. Decision trees are easy to interpret but can overfit if the tree grows too deep. Limiting the maximum depth of a tree is a common way to reduce overfitting."),
    ("break",),
    ("h", "3.1 Training and Testing Data"),
    ("p", "A training set is the portion of the data used to fit the parameters of a model. A test set is the portion of the data that is held back to measure how well the model works on unseen examples. A common rule is to use 80% of the data for training. The remaining 20% of the data is used for testing. The validation set is a third portion of the data that is used to tune hyperparameters. A hyperparameter is a setting chosen before training, such as the maximum depth of a decision tree. Data leakage is a problem in which information from the test set accidentally influences training. The test set must never be used to make modelling decisions."),
    ("h", "3.2 Overfitting and Underfitting"),
    ("p", "Overfitting is a problem in which a model learns the training data too closely, including its noise, and performs poorly on new data. Underfitting is a problem in which a model is too simple to capture the underlying pattern in the data. A model that overfits shows a low training error but a high test error. A model that underfits shows a high error on both the training set and the test set. Regularization is a technique that adds a penalty for model complexity to reduce overfitting. Collecting more training data and using simpler models are other ways to reduce overfitting. Early stopping is a technique that stops training when the validation error starts to increase."),
    ("h", "3.3 Cross-Validation"),
    ("p", "Cross-validation is a technique for estimating how well a model will perform on unseen data by training and testing it on several different splits of the data. In k-fold cross-validation, the dataset is divided into k equal folds; a common choice is k = 10. Each fold is used once as the validation set while the remaining folds are used for training. The final score is the average of the scores obtained on the k folds. Stratified k-fold cross-validation is a variation that keeps the proportion of each class the same in every fold. Cross-validation is especially useful when the dataset is small. Its main disadvantage is that the model must be trained k times, which increases computation."),
    ("break",),
    ("h", "3.4 Classification Metrics"),
    ("p", "Accuracy is the fraction of all predictions that are correct. Precision is the fraction of predicted positive examples that are truly positive. Recall is the fraction of truly positive examples that the model correctly identifies. The F1 score is the harmonic mean of precision and recall. A confusion matrix is a table that counts true positives, false positives, true negatives and false negatives. Accuracy can be misleading on imbalanced datasets, for example when only 1% of examples belong to the positive class. In medical screening, high recall is often preferred because missing a sick patient is costly."),
]

SYLLABUS = [
    ("p", "Course: Introduction to Machine Learning"),
    ("p", "Course Code: CS-ML-101    Semester: 5    Credits: 4"),
    ("h", "Unit 1: Foundations of Machine Learning"),
    ("p", "Topics: What is Machine Learning; Types of Machine Learning; Supervised vs Unsupervised Learning"),
    ("h", "Unit 2: Supervised Learning Algorithms"),
    ("p", "Topics: Linear Regression; Logistic Regression; Decision Trees"),
    ("h", "Unit 3: Model Evaluation and Improvement"),
    ("p", "Topics: Training and Testing Data; Overfitting and Underfitting; Cross-Validation; Classification Metrics"),
]

CONFLICT = [
    ("h", "Quick Revision Sheet - Evaluation"),
    ("p", "These revision notes were written by a different author and are included to demonstrate contradictory sources."),
    ("h", "Training and Testing Data"),
    ("p", "A common rule is to use 70% of the data for training."),
    ("h", "Cross-Validation"),
    ("p", "In k-fold cross-validation, the dataset is divided into k equal folds; a common choice is k = 3."),
]

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    build(OUT / "sample.pdf", "Introduction to Machine Learning - Study Material", MATERIAL)
    build(OUT / "sample_syllabus.pdf", "Syllabus - Introduction to Machine Learning", SYLLABUS)
    build(OUT / "conflicting_notes.pdf", "Revision Notes (Contradictory Source Demo)", CONFLICT)
    print("PDFs written to", OUT)
