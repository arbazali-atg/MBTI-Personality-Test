import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle

# Load dataset
df = pd.read_csv('16P.csv', encoding='latin-1')

# Drop Response Id column — not a feature
df = df.drop(columns=['Response Id'])

# Separate features and target
X = df.drop(columns=['Personality'])   # 60 question columns
y = df['Personality']                   # INFJ, ENFP, etc.

print("Features shape:", X.shape)
print("Unique personality types:", y.unique())

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Train model
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Save model and encoder
with open('mbti_model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)

print("Model saved successfully!")
print("Feature names:", model.feature_names_in_.tolist())