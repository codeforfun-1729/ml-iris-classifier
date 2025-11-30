# Iris Flower Classification - Simple ML Project

A beginner-friendly machine learning project that demonstrates fundamental ML concepts using the classic Iris dataset.

## 🎯 Project Overview

This project classifies iris flowers into three species (Setosa, Versicolor, Virginica) based on four features:
- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

## 🧠 ML Concepts Demonstrated

1. **Data Loading**: Using scikit-learn's built-in datasets
2. **Train-Test Split**: Dividing data for training and evaluation (80/20 split)
3. **Feature Scaling**: Normalizing features using StandardScaler
4. **Model Training**: K-Nearest Neighbors (KNN) classifier
5. **Model Evaluation**: Accuracy, classification report, confusion matrix
6. **Prediction**: Making predictions on new data
7. **Visualization**: Confusion matrix heatmap

## 📋 Prerequisites

- Python 3.7 or higher
- pip (Python package installer)

## 🚀 Installation

1. Install the required packages:
```bash
pip install -r requirements.txt
```

## ▶️ Usage

Run the main script:
```bash
python iris_classifier.py
```

The script will:
1. Load and display the Iris dataset information
2. Split data into training and testing sets
3. Train a KNN classifier
4. Evaluate the model's performance
5. Generate a confusion matrix visualization (saved as `confusion_matrix.png`)
6. Make a prediction on a new sample

## 📊 Expected Output

- Training and testing accuracy scores
- Detailed classification report with precision, recall, and F1-scores
- Confusion matrix (both printed and visualized)
- Sample prediction with probabilities

## 🎓 Learning Points

- **K-Nearest Neighbors (KNN)**: A simple, intuitive algorithm that classifies data points based on the majority class of their k nearest neighbors
- **Feature Scaling**: Important for distance-based algorithms like KNN
- **Confusion Matrix**: Shows how many predictions were correct vs incorrect for each class
- **Train-Test Split**: Prevents overfitting by evaluating on unseen data

## 📈 Typical Results

- Training Accuracy: ~97-98%
- Testing Accuracy: ~96-100%

## 🔧 Customization

You can modify:
- Number of neighbors in KNN (`n_neighbors` parameter)
- Train-test split ratio (`test_size` parameter)
- Try different classifiers (Decision Tree, Random Forest, SVM, etc.)

## 📝 License

This project is for educational purposes.
