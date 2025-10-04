# underwater_classifier.py
import pandas as pd
import numpy as np
import os
import json
import librosa
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

warnings.filterwarnings('ignore')

class UnderwaterAudioClassifier:
    def __init__(self):
        self.model = None
        self.label_encoder = LabelEncoder()
        self.results = {}
    
    def find_audio_files(self):
        """Find audio files in the subdirectories"""
        print("Searching for audio files in subdirectories...")
        
        # Extended list of audio extensions
        audio_extensions = [
            '.wav', '.mp3', '.flac', '.ogg', '.m4a', '.aac',
            '.WAV', '.MP3', '.FLAC', '.WAVE', '.wave'
        ]
        
        subdirs = ['Marine Animals', 'Natural Sounds', 'Other anthropogenic', 'Vessels']
        audio_files = []
        
        for subdir in subdirs:
            subdir_path = os.path.join('.', subdir)
            if os.path.exists(subdir_path):
                # Walk through all files in subdirectory
                for root, dirs, files in os.walk(subdir_path):
                    for file in files:
                        if any(file.lower().endswith(ext.lower()) for ext in audio_extensions):
                            full_path = os.path.join(root, file)
                            audio_files.append({
                                'path': full_path,
                                'label': subdir,  # Use directory name as label
                                'filename': file
                            })
        
        print(f"Found {len(audio_files)} audio files")
        
        # Show file distribution
        label_count = {}
        for item in audio_files:
            label = item['label']
            label_count[label] = label_count.get(label, 0) + 1
        
        for label, count in label_count.items():
            print(f"  {label}: {count} files")
        
        return audio_files
    
    def extract_features(self, audio_path):
        """Extract features from audio file"""
        try:
            # Load audio file (first 10 seconds for speed)
            y, sr = librosa.load(audio_path, sr=22050, duration=10)
            
            features = {
                'duration': len(y) / sr,
                'rms_energy': np.mean(librosa.feature.rms(y=y)),
                'zero_crossing_rate': np.mean(librosa.feature.zero_crossing_rate(y)),
                'spectral_centroid': np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)),
                'spectral_bandwidth': np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)),
                'spectral_rolloff': np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)),
            }
            
            # MFCC features
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            for i in range(13):
                features[f'mfcc_{i}'] = np.mean(mfcc[i])
            
            return features
            
        except Exception as e:
            print(f"Error processing {os.path.basename(audio_path)}: {str(e)}")
            return None
    
    def create_dataset(self, max_files_per_class=20):
        """Create dataset from audio files"""
        audio_files = self.find_audio_files()
        
        if not audio_files:
            print("No audio files found!")
            return None, None
        
        # Limit files per class for balanced dataset
        class_files = {}
        for item in audio_files:
            label = item['label']
            if label not in class_files:
                class_files[label] = []
            class_files[label].append(item)
        
        # Take balanced samples
        selected_files = []
        for label, files in class_files.items():
            selected_files.extend(files[:max_files_per_class])
        
        print(f"\nUsing {len(selected_files)} files for processing")
        
        # Extract features
        features_list = []
        labels_list = []
        
        print("\nExtracting features...")
        for i, item in enumerate(selected_files):
            print(f"Processing {i+1}/{len(selected_files)}: {item['filename']}")
            
            features = self.extract_features(item['path'])
            if features is not None:
                features_list.append(features)
                labels_list.append(item['label'])
        
        if not features_list:
            print("No features could be extracted!")
            return None, None
        
        features_df = pd.DataFrame(features_list)
        labels_series = pd.Series(labels_list)
        
        print(f"\nDataset created: {features_df.shape}")
        print("Class distribution:")
        print(labels_series.value_counts())
        
        return features_df, labels_series
    
    def train_and_evaluate(self, features_df, labels_series):
        """Train and evaluate the model"""
        # Preprocess
        X = features_df.fillna(features_df.mean())
        y = self.label_encoder.fit_transform(labels_series)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        print(f"\nTraining set: {X_train.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
        print(f"Number of classes: {len(self.label_encoder.classes_)}")
        
        # Train model
        print("\nTraining Random Forest classifier...")
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.model.fit(X_train, y_train)
        
        # Predictions
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Generate results
        results = {
            "accuracy": float(round(accuracy, 4)),
            "accuracy_percentage": float(round(accuracy * 100, 2)),
            "total_samples": len(y),
            "training_samples": len(y_train),
            "test_samples": len(y_test),
            "classes": self.label_encoder.classes_.tolist(),
            "class_distribution": labels_series.value_counts().to_dict(),
            "feature_importance": {
                feature: float(round(imp, 4))
                for feature, imp in zip(features_df.columns, self.model.feature_importances_)
            },
            "classification_report": classification_report(y_test, y_pred, 
                                                         target_names=self.label_encoder.classes_, 
                                                         output_dict=True)
        }
        
        return results

def main():
    print("=" * 60)
    print("UNDERWATER AUDIO CLASSIFICATION")
    print("=" * 60)
    
    classifier = UnderwaterAudioClassifier()
    
    # Create dataset
    features_df, labels_series = classifier.create_dataset(max_files_per_class=15)
    
    if features_df is None:
        print("Failed to create dataset.")
        return
    
    # Train and evaluate
    results = classifier.train_and_evaluate(features_df, labels_series)
    
    # Save results
    with open('underwater_classification_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # Print summary
    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"Accuracy: {results['accuracy_percentage']}%")
    print(f"Total samples: {results['total_samples']}")
    print(f"Classes: {results['classes']}")
    print(f"\nClass distribution: {results['class_distribution']}")
    
    print(f"\nResults saved to: underwater_classification_results.json")
    
    # Show top features
    print("\nTop 5 most important features:")
    feature_importance = sorted(results['feature_importance'].items(), 
                              key=lambda x: x[1], reverse=True)[:5]
    for feature, importance in feature_importance:
        print(f"  {feature}: {importance:.4f}")

if __name__ == "__main__":
    main()