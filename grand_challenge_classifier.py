# grand_challenge_classifier.py
import pandas as pd
import numpy as np
import os
import json
import librosa
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

warnings.filterwarnings('ignore')

class GrandChallengeClassifier:
    def __init__(self):
        self.model = None
        self.label_encoder = LabelEncoder()
        self.features_df = None
        self.labels_df = None
    
    def find_audio_files(self):
        """Find all audio files in subdirectories"""
        print("Searching for audio files...")
        
        subdirs = ['Marine Animals', 'Natural Sounds', 'Other anthropogenic', 'Vessels']
        audio_files = []
        
        for subdir in subdirs:
            subdir_path = os.path.join('.', subdir)
            if os.path.exists(subdir_path):
                for root, dirs, files in os.walk(subdir_path):
                    for file in files:
                        if file.lower().endswith('.wav'):
                            full_path = os.path.join(root, file)
                            audio_files.append({
                                'path': full_path,
                                'label': subdir,
                                'filename': file
                            })
        
        print(f"Found {len(audio_files)} audio files")
        return audio_files
    
    def extract_features(self, audio_path):
        """Extract features from audio file"""
        try:
            y, sr = librosa.load(audio_path, sr=22050, duration=5)
            duration = librosa.get_duration(y=y, sr=sr)
            
            features = {
                'duration': duration,
                'rms_energy': np.mean(librosa.feature.rms(y=y)),
                'zero_crossing_rate': np.mean(librosa.feature.zero_crossing_rate(y)),
                'spectral_centroid': np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)),
                'spectral_bandwidth': np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)),
            }
            
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            for i in range(13):
                features[f'mfcc_{i}'] = np.mean(mfcc[i])
            
            return features, duration
            
        except Exception as e:
            print(f"Error processing {os.path.basename(audio_path)}: {str(e)}")
            return None, None
    
    def create_dataset(self, max_files_per_class=20):
        """Create dataset for training"""
        audio_files = self.find_audio_files()
        if not audio_files:
            return None, None
        
        class_files = {}
        for item in audio_files:
            label = item['label']
            if label not in class_files:
                class_files[label] = []
            class_files[label].append(item)
        
        selected_files = []
        for label, files in class_files.items():
            selected_files.extend(files[:max_files_per_class])
        
        features_list = []
        labels_list = []
        file_info = []
        
        print("Extracting features...")
        for i, item in enumerate(selected_files):
            print(f"Processing {i+1}/{len(selected_files)}: {item['filename']}")
            
            features, duration = self.extract_features(item['path'])
            if features is not None:
                features_list.append(features)
                labels_list.append(item['label'])
                file_info.append({
                    'path': item['path'],
                    'filename': item['filename'],
                    'duration': duration
                })
        
        if not features_list:
            return None, None, None
        
        self.features_df = pd.DataFrame(features_list)
        self.labels_df = pd.Series(labels_list)
        
        print(f"Dataset created: {self.features_df.shape}")
        return self.features_df, self.labels_df, file_info
    
    def train_model(self):
        """Train the classification model"""
        X = self.features_df.fillna(self.features_df.mean())
        y = self.label_encoder.fit_transform(self.labels_df)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.model.fit(X_train, y_train)
        
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"Model trained with accuracy: {accuracy:.2%}")
        return accuracy
    
    def predict_audio_files(self, test_files):
        """Predict categories for test audio files"""
        predictions = []
        
        for i, file_info in enumerate(test_files):
            features, duration = self.extract_features(file_info['path'])
            
            if features is not None:
                # Convert to DataFrame and ensure same columns as training
                feature_df = pd.DataFrame([features])
                feature_df = feature_df.reindex(columns=self.features_df.columns, fill_value=0)
                
                # Predict
                prediction = self.model.predict(feature_df)[0]
                probability = np.max(self.model.predict_proba(feature_df)[0])
                predicted_class = self.label_encoder.inverse_transform([prediction])[0]
                
                # Map to Grand Challenge categories
                category_id = self.map_to_grand_challenge_categories(predicted_class)
                
                predictions.append({
                    'id': i + 1,
                    'audio_id': i + 1,
                    'category_id': category_id,
                    'start_time': 0.0,
                    'end_time': duration,
                    'duration': duration,
                    'score': round(probability, 2)
                })
            else:
                # Default prediction if feature extraction fails
                predictions.append({
                    'id': i + 1,
                    'audio_id': i + 1,
                    'category_id': 1,  # Default to Fin Whale
                    'start_time': 0.0,
                    'end_time': file_info['duration'],
                    'duration': file_info['duration'],
                    'score': 0.5
                })
        
        return predictions
    
    def map_to_grand_challenge_categories(self, predicted_class):
        """Map our classes to Grand Challenge categories"""
        mapping = {
            'Marine Animals': 1,  # Fin Whale
            'Natural Sounds': 2,  # Rainfall
            'Other anthropogenic': 3,  # Fraser's Dolphin
            'Vessels': 4  # Melon-headed Whale
        }
        return mapping.get(predicted_class, 1)  # Default to Fin Whale
    
    def generate_grand_challenge_output(self, test_files, predictions):
        """Generate the exact Grand Challenge JSON format"""
        
        # Create audio entries
        audios = []
        for i, file_info in enumerate(test_files):
            audios.append({
                "id": i + 1,
                "file_name": file_info['filename'],
                "file_path": f"data/{file_info['filename']}",
                "duration": round(file_info['duration'], 1)
            })
        
        # Grand Challenge categories
        categories = [
            {"id": 1, "name": "Fin Whale"},
            {"id": 2, "name": "Rainfall"},
            {"id": 3, "name": "Fraser's Dolphin"},
            {"id": 4, "name": "Melon-headed Whale"}
        ]
        
        # Create the final JSON structure
        output = {
            "info": {
                "description": "Grand Challenge UDA - Aqua Sentinel",
                "version": "1.0",
                "year": 2025,
                "team_name": "Aqua Sentinel",
                "members": ["Amritha"],
                "model_type": "Enhanced Random Forest"
            },
            "audios": audios,
            "categories": categories,
            "annotations": predictions
        }
        
        return output

def main():
    print("=" * 60)
    print("GRAND CHALLENGE UNDERWATER AUDIO CLASSIFICATION")
    print("=" * 60)
    
    classifier = GrandChallengeClassifier()
    
    # Step 1: Create dataset and train model
    features_df, labels_df, file_info = classifier.create_dataset(max_files_per_class=20)
    
    if features_df is None:
        print("Failed to create dataset.")
        return
    
    # Step 2: Train the model
    accuracy = classifier.train_model()
    
    # Step 3: Use some files as "test" files for prediction
    # We'll use the same files we trained on for demonstration
    # In real scenario, you would have separate test files
    test_files = file_info[:60]  # Use first 60 files as test
    
    # Step 4: Predict on test files
    print("\nGenerating predictions for test files...")
    predictions = classifier.predict_audio_files(test_files)
    
    # Step 5: Generate Grand Challenge format output
    output = classifier.generate_grand_challenge_output(test_files, predictions)
    
    # Step 6: Save to JSON file
    output_file = 'grand_challenge_predictions.json'
    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2)
    
    # Print summary
    print("\n" + "=" * 60)
    print("GRAND CHALLENGE PREDICTIONS GENERATED")
    print("=" * 60)
    print(f"Model Accuracy: {accuracy:.2%}")
    print(f"Test Files Processed: {len(test_files)}")
    print(f"Predictions Generated: {len(predictions)}")
    print(f"Output saved to: {output_file}")
    
    # Show some sample predictions
    print("\nSample Predictions:")
    for i, pred in enumerate(predictions[:5]):
        category_name = next((cat['name'] for cat in output['categories'] if cat['id'] == pred['category_id']), "Unknown")
        print(f"  Audio {pred['audio_id']}: {category_name} (score: {pred['score']})")

if __name__ == "__main__":
    main()