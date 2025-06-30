import os
import shutil
import random
from glob import glob
from pathlib import Path

# UCF-101 has 101 action classes, here are all of them
UCF101_ALL_CLASSES = [
    'ApplyEyeMakeup', 'ApplyLipstick', 'Archery', 'BabyCrawling', 'BalanceBeam',
    'BandMarching', 'BaseballPitch', 'Basketball', 'BasketballDunk', 'BenchPress',
    'Biking', 'Billiards', 'BlowDryHair', 'BlowingCandles', 'BodyWeightSquats',
    'Bowling', 'BoxingPunchingBag', 'BoxingSpeedBag', 'BreastStroke', 'BrushingTeeth',
    'CleanAndJerk', 'CliffDiving', 'CricketBowling', 'CricketShot', 'CuttingInKitchen',
    'Diving', 'Drumming', 'Fencing', 'FieldHockeyPenalty', 'FloorGymnastics',
    'FrisbeeCatch', 'FrontCrawl', 'GolfSwing', 'Haircut', 'Hammering',
    'HammerThrow', 'HandstandPushups', 'HandstandWalking', 'HeadMassage', 'HighJump',
    'HorseRiding', 'HorseRiding', 'HulaHoop', 'IceDancing', 'JavelinThrow',
    'JugglingBalls', 'JumpingJack', 'JumpRope', 'Kayaking', 'Knitting',
    'LongJump', 'Lunges', 'MilitaryParade', 'Mixing', 'MoppingFloor',
    'Nunchucks', 'ParallelBars', 'PizzaTossing', 'PlayingCello', 'PlayingDaf',
    'PlayingDhol', 'PlayingFlute', 'PlayingGuitar', 'PlayingPiano', 'PlayingSitar',
    'PlayingTabla', 'PlayingViolin', 'PoleVault', 'PommelHorse', 'PullUps',
    'Punch', 'PushUps', 'Rafting', 'RockClimbingIndoor', 'RopeClimbing',
    'Rowing', 'SalsaSpin', 'ShavingBeard', 'Shotput', 'SkateBoarding',
    'Skiing', 'Skijet', 'SkyDiving', 'SoccerJuggling', 'SoccerPenalty',
    'StillRings', 'SumoWrestling', 'Surfing', 'Swing', 'TableTennisShot',
    'TaiChi', 'TennisSwing', 'ThrowDiscus', 'TrampolineJumping', 'Typing',
    'UnevenBars', 'VolleyballSpiking', 'WalkingWithDog', 'WallPushups', 'WritingOnBoard',
    'YoYo'
]

# Popular 25 classes for action recognition (you can modify this list)
DEFAULT_25_CLASSES = [
    'ApplyEyeMakeup', 'Archery', 'BabyCrawling', 'BaseballPitch', 'BasketballDunk',
    'Biking', 'Bowling', 'BoxingPunchingBag', 'BreastStroke', 'CleanAndJerk',
    'CliffDiving', 'CricketBowling', 'Diving', 'Fencing', 'GolfSwing',
    'Haircut', 'HighJump', 'HorseRiding', 'JavelinThrow', 'LongJump',
    'MilitaryParade', 'PoleVault', 'PushUps', 'SoccerPenalty', 'TennisSwing'
]

def list_available_classes(ucf101_path):
    """List all available classes in the UCF-101 dataset"""
    if not os.path.exists(ucf101_path):
        print(f"UCF-101 directory not found at {ucf101_path}")
        return []
    
    classes = [d for d in os.listdir(ucf101_path) 
               if os.path.isdir(os.path.join(ucf101_path, d))]
    classes.sort()
    return classes

def select_classes(available_classes):
    """Let user select 25 classes or use default selection"""
    print(f"\nFound {len(available_classes)} classes in UCF-101 dataset")
    print("\nAvailable classes:")
    for i, cls in enumerate(available_classes):
        print(f"{i+1:3d}. {cls}")
    
    print(f"\nDefault 25 classes:")
    for i, cls in enumerate(DEFAULT_25_CLASSES):
        print(f"{i+1:3d}. {cls}")
    
    choice = input("\nDo you want to use the default 25 classes? (y/n): ").lower().strip()
    
    if choice == 'y':
        selected_classes = [cls for cls in DEFAULT_25_CLASSES if cls in available_classes]
        if len(selected_classes) < 25:
            print(f"Warning: Only {len(selected_classes)} default classes found in dataset")
        return selected_classes
    else:
        print("\nEnter the numbers of 25 classes you want to use (comma-separated):")
        print("Example: 1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31,33,35,37,39,41,43,45,47,49")
        
        try:
            indices = input("Enter class numbers: ").strip().split(',')
            indices = [int(x.strip()) - 1 for x in indices]  # Convert to 0-based indexing
            selected_classes = [available_classes[i] for i in indices if 0 <= i < len(available_classes)]
            
            if len(selected_classes) != 25:
                print(f"Warning: Selected {len(selected_classes)} classes instead of 25")
            
            return selected_classes
        except (ValueError, IndexError):
            print("Invalid input. Using default 25 classes.")
            return [cls for cls in DEFAULT_25_CLASSES if cls in available_classes]

def split_dataset(src_dir, dst_dir, selected_classes, train_split=0.75):
    """Split the dataset into train and validation sets"""
    print(f"\nSplitting dataset with {train_split*100}% for training...")
    
    # Create destination directories
    for split in ['train', 'val']:
        os.makedirs(os.path.join(dst_dir, split), exist_ok=True)
    
    total_videos = 0
    for cls in selected_classes:
        cls_path = os.path.join(src_dir, cls)
        if not os.path.exists(cls_path):
            print(f"Warning: Class {cls} not found in dataset")
            continue
            
        videos = glob(os.path.join(cls_path, '*.avi'))
        if not videos:
            print(f"Warning: No .avi files found for class {cls}")
            continue
            
        random.shuffle(videos)
        n_train = int(len(videos) * train_split)
        train_videos = videos[:n_train]
        val_videos = videos[n_train:]
        
        total_videos += len(videos)
        
        # Copy videos to train and val directories
        for split, split_videos in zip(['train', 'val'], [train_videos, val_videos]):
            split_cls_dir = os.path.join(dst_dir, split, cls)
            os.makedirs(split_cls_dir, exist_ok=True)
            
            for video in split_videos:
                shutil.copy2(video, split_cls_dir)
        
        print(f"Class {cls}: {len(train_videos)} train, {len(val_videos)} val videos")
    
    print(f"\nDataset splitting completed! Total videos: {total_videos}")
    print(f"Train videos: {int(total_videos * train_split)}")
    print(f"Validation videos: {total_videos - int(total_videos * train_split)}")

def main():
    print("=== UCF-101 Dataset Setup for Action Recognition ===")
    
    # Check for UCF-101 directory
    ucf101_paths = ["UCF-101", "ucf101", "UCF101"]
    ucf101_path = None
    
    for path in ucf101_paths:
        if os.path.exists(path):
            ucf101_path = path
            break
    
    if not ucf101_path:
        print("UCF-101 dataset not found!")
        print("Please make sure you have extracted the UCF-101 dataset.")
        print("Expected directory names: UCF-101, ucf101, or UCF101")
        return
    
    print(f"Found UCF-101 dataset at: {ucf101_path}")
    
    # List available classes
    available_classes = list_available_classes(ucf101_path)
    if not available_classes:
        print("No classes found in the dataset!")
        return
    
    # Select classes
    selected_classes = select_classes(available_classes)
    print(f"\nSelected classes: {selected_classes}")
    
    # Create data directory structure
    data_dir = "data"
    os.makedirs(data_dir, exist_ok=True)
    
    # Split dataset
    split_dataset(ucf101_path, data_dir, selected_classes)
    
    print(f"\n=== Setup Complete ===")
    print(f"Dataset is ready in the '{data_dir}' directory")
    print(f"Selected classes: {len(selected_classes)}")
    print(f"Next step: Run the training script with 'python main.py'")

if __name__ == "__main__":
    main() 