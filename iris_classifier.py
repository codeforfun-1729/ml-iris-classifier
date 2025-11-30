"""
Simple Machine Learning Project: Iris Flower Classification
This project demonstrates basic ML concepts using scikit-learn
"""

import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Set random seed for reproducibility
np.random.seed(42)

def load_data():
    """Load the Iris dataset"""
    print("Loading Iris dataset...")
    iris = load_iris()
    X = iris.data  # Features: sepal length, sepal width, petal length, petal width
    y = iris.target  # Target: species (0=setosa, 1=versicolor, 2=virginica)
    feature_names = iris.feature_names
    target_names = iris.target_names
    
    print(f"Dataset shape: {X.shape}")
    print(f"Number of classes: {len(target_names)}")
    print(f"Classes: {target_names}")
    
    return X, y, feature_names, target_names

def preprocess_data(X, y):
    """Split data into training and testing sets, and normalize features"""
    print("\nSplitting data into train (80%) and test (20%) sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Feature scaling
    print("Normalizing features using StandardScaler...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def train_model(X_train, y_train):
    """Train a K-Nearest Neighbors classifier"""
    print("\nTraining K-Nearest Neighbors (KNN) classifier...")
    model = KNeighborsClassifier(n_neighbors=3)
    model.fit(X_train, y_train)
    print("Model training complete!")
    
    return model

def evaluate_model(model, X_train, X_test, y_train, y_test, target_names):
    """Evaluate the model performance"""
    print("\n" + "="*50)
    print("MODEL EVALUATION")
    print("="*50)
    
    # Training accuracy
    y_train_pred = model.predict(X_train)
    train_accuracy = accuracy_score(y_train, y_train_pred)
    print(f"\nTraining Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
    
    # Testing accuracy
    y_test_pred = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    print(f"Testing Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_test_pred, target_names=target_names))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_test_pred)
    print("Confusion Matrix:")
    print(cm)
    
    return y_test_pred, cm

def visualize_results(cm, target_names):
    """Create visualizations of the results"""
    print("\nGenerating confusion matrix visualization...")
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=target_names, yticklabels=target_names)
    plt.title('Confusion Matrix - Iris Classification')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("Confusion matrix saved as 'confusion_matrix.png'")
    plt.close()

def predict_new_sample(model, scaler, feature_names, target_names):
    """Make a prediction on a new sample"""
    print("\n" + "="*50)
    print("PREDICTION ON NEW SAMPLE")
    print("="*50)
    
    # Example: A new iris flower measurement
    new_sample = np.array([[5.1, 3.5, 1.4, 0.2]])  # Typical setosa measurements
    
    print("\nNew flower measurements:")
    for i, feature in enumerate(feature_names):
        print(f"  {feature}: {new_sample[0][i]}")
    
    # Scale the new sample
    new_sample_scaled = scaler.transform(new_sample)
    
    # Make prediction
    prediction = model.predict(new_sample_scaled)
    prediction_proba = model.predict_proba(new_sample_scaled)
    
    print(f"\nPredicted species: {target_names[prediction[0]]}")
    print("\nPrediction probabilities:")
    for i, species in enumerate(target_names):
        print(f"  {species}: {prediction_proba[0][i]:.4f} ({prediction_proba[0][i]*100:.2f}%)")

def main():
    """Main function to run the complete ML pipeline"""
    print("="*50)
    print("IRIS FLOWER CLASSIFICATION PROJECT")
    print("="*50)
    
    # 1. Load data
    X, y, feature_names, target_names = load_data()
    
    # 2. Preprocess data
    X_train, X_test, y_train, y_test, scaler = preprocess_data(X, y)
    
    # 3. Train model
    model = train_model(X_train, y_train)
    
    # 4. Evaluate model
    y_pred, cm = evaluate_model(model, X_train, X_test, y_train, y_test, target_names)
    
    # 5. Visualize results
    visualize_results(cm, target_names)
    
    # 6. Make prediction on new sample
    predict_new_sample(model, scaler, feature_names, target_names)
    
    print("\n" + "="*50)
    print("PROJECT COMPLETE!")
    print("="*50)

if __name__ == "__main__":
    main()
