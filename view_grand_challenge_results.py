# view_grand_challenge_results.py
import json

def view_results():
    with open('grand_challenge_predictions.json', 'r') as f:
        results = json.load(f)
    
    print("🎯 GRAND CHALLENGE PREDICTION RESULTS")
    print("=" * 60)
    
    # Team Info
    info = results['info']
    print(f"🏆 Team: {info['team_name']}")
    print(f"📋 Description: {info['description']}")
    print(f"🔧 Model: {info['model_type']}")
    print(f"👥 Members: {', '.join(info['members'])}")
    
    # Statistics
    print(f"\n📊 Statistics:")
    print(f"   Total Audios: {len(results['audios'])}")
    print(f"   Total Annotations: {len(results['annotations'])}")
    print(f"   Categories: {len(results['categories'])}")
    
    # Categories
    print(f"\n🎵 Categories:")
    for category in results['categories']:
        count = sum(1 for ann in results['annotations'] if ann['category_id'] == category['id'])
        print(f"   {category['id']}. {category['name']}: {count} files")
    
    # Sample predictions
    print(f"\n🔍 Sample Predictions (first 10):")
    for i, annotation in enumerate(results['annotations'][:10]):
        audio = next(a for a in results['audios'] if a['id'] == annotation['audio_id'])
        category = next(c for c in results['categories'] if c['id'] == annotation['category_id'])
        print(f"   {i+1:2d}. {audio['file_name']}")
        print(f"        → {category['name']} (confidence: {annotation['score']:.2f})")
        print(f"        ⏱️  Duration: {annotation['duration']:.1f}s")

if __name__ == "__main__":
    view_results()