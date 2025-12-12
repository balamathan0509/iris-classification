import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Load the dataset
print("Loading Iris dataset...")
df = pd.read_csv('Iris.csv')

# Display basic information about the dataset
print("\nDataset Info:")
print(df.info())
print("\nFirst 5 rows:")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nSpecies distribution:")
print(df['Species'].value_counts())

# Check for missing values
print("\nMissing values:")
print(df.isnull().sum())

# Remove the 'Id' column as it's not useful for classification
df = df.drop('Id', axis=1)

# Data Visualization
print("\nCreating visualizations...")
plt.figure(figsize=(15, 10))

# Pair plot
plt.subplot(2, 2, 1)
sns.scatterplot(data=df, x='SepalLengthCm', y='SepalWidthCm', hue='Species')
plt.title('Sepal Length vs Sepal Width')

plt.subplot(2, 2, 2)
sns.scatterplot(data=df, x='PetalLengthCm', y='PetalWidthCm', hue='Species')
plt.title('Petal Length vs Petal Width')

plt.subplot(2, 2, 3)
sns.boxplot(data=df, x='Species', y='SepalLengthCm')
plt.title('Sepal Length by Species')

plt.subplot(2, 2, 4)
sns.boxplot(data=df, x='Species', y='PetalLengthCm')
plt.title('Petal Length by Species')

plt.tight_layout()
plt.savefig('iris_visualizations.png')
plt.show()

# Prepare data for modeling
X = df.drop('Species', axis=1)
y = df['Species']

# Encode the target variable
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

print(f"\nTraining set shape: {X_train.shape}")
print(f"Testing set shape: {X_test.shape}")

# Initialize models
models = {
    'Logistic Regression': LogisticRegression(random_state=42),
    'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=3),
    'Support Vector Machine': SVC(random_state=42),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(random_state=42)
}

# Train and evaluate models
results = {}
print("\nTraining and evaluating models...")

for name, model in models.items():
    # Train the model
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    results[name] = accuracy
    
    print(f"\n{name}:")
    print(f"Accuracy: {accuracy:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

# Find the best model
best_model = max(results, key=results.get())
best_accuracy = results[best_model]

print(f"\n{'='*50}")
print(f"BEST MODEL: {best_model}")
print(f"BEST ACCURACY: {best_accuracy:.4f}")
print(f"{'='*50}")

# Create confusion matrix for the best model
best_model_instance = models[best_model]
y_pred_best = best_model_instance.predict(X_test)

plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred_best)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title(f'Confusion Matrix - {best_model}')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('confusion_matrix.png')
plt.show()

# Feature importance for Random Forest (if it's the best model)
if best_model == 'Random Forest':
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': best_model_instance.feature_importances_
    }).sort_values('importance', ascending=False)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(data=feature_importance, x='importance', y='feature')
    plt.title('Feature Importance - Random Forest')
    plt.savefig('feature_importance.png')
    plt.show()

print("\nProject completed successfully!")
print(f"Files generated: iris_visualizations.png, confusion_matrix.png, feature_importance.png")
