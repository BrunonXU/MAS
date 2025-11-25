import json
import random

# Read all samples from a JSONL file
def read_jsonl_all(file_path):
    samples = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))
    return samples

# Merge multiple JSONL files
def merge_jsonl_files(file_paths):
    all_samples = []
    for file_path in file_paths:
        print(f"Reading file: {file_path}")
        samples = read_jsonl_all(file_path)
        print(f"  Loaded {len(samples)} samples from {file_path}")
        all_samples.extend(samples)
    return all_samples

# Convert to target format
def convert_to_target_format(samples):
    converted_data = []
    
    for sample in samples:
        instruction = "Please identify the types of all agents"
        input_text = sample.get('dialogue_context', '')
        
        ground_truth = sample.get('ground_truth', {})
        output_text = json.dumps(ground_truth, ensure_ascii=False, indent=2)
        
        converted_item = {
            "instruction": instruction,
            "input": input_text,
            "output": output_text
        }
        
        converted_data.append(converted_item)
    
    return converted_data

# Main program
def main():
    jsonl_files = ["1.jsonl", "2.jsonl"]  # Replace with your actual file paths
    
    try:
        # Merge all JSONL files
        all_samples = merge_jsonl_files(jsonl_files)
        print(f"\nSuccessfully merged all files, total samples: {len(all_samples)}")
        
        # Shuffle data
        random.shuffle(all_samples)
        print("Data shuffled")
        
        # Split dataset
        test_size = 1000
        if len(all_samples) <= test_size:
            print(f"Warning: dataset size ({len(all_samples)}) is <= test set size ({test_size})")
            test_size = len(all_samples) // 5  # fallback: 20%
        
        test_samples = all_samples[:test_size]
        train_samples = all_samples[test_size:]
        
        print(f"Train set size: {len(train_samples)}")
        print(f"Test set size: {len(test_samples)}")
        
        # Convert format
        print("Converting training set format...")
        train_data = convert_to_target_format(train_samples)
        
        print("Converting test set format...")
        test_data = convert_to_target_format(test_samples)
        
        # Save train set
        train_file_path = "train_data.json"
        with open(train_file_path, 'w', encoding='utf-8') as f:
            json.dump(train_data, f, ensure_ascii=False, indent=2)
        
        # Save test set
        test_file_path = "test_data.json"
        with open(test_file_path, 'w', encoding='utf-8') as f:
            json.dump(test_data, f, ensure_ascii=False, indent=2)
        
        print(f"\nConversion complete!")
        print(f"Training set saved to {train_file_path}")
        print(f"Test set saved to {test_file_path}")
        
        # Preview
        print(f"\nTraining sample preview (first item):")
        if train_data:
            print(f"Instruction: {train_data[0]['instruction']}")
            print(f"Input length: {len(train_data[0]['input'])} characters")
            print(f"Output preview: {train_data[0]['output'][:100]}...")
        
        print(f"\nTest sample preview (first item):")
        if test_data:
            print(f"Instruction: {test_data[0]['instruction']}")
            print(f"Input length: {len(test_data[0]['input'])} characters")
            print(f"Output preview: {test_data[0]['output'][:100]}...")
            
    except FileNotFoundError as e:
        print(f"File not found: {e}. Please check your file paths.")
    except Exception as e:
        print(f"An error occurred during processing: {e}")

# Utility for existing loaded samples
def convert_existing_data(samples, test_size=1000):
    """
    Convert and split data if samples are already loaded into memory.
    """
    random.shuffle(samples)
    
    if len(samples) <= test_size:
        test_size = len(samples) // 5
    
    test_samples = samples[:test_size]
    train_samples = samples[test_size:]
    
    train_data = convert_to_target_format(train_samples)
    test_data = convert_to_target_format(test_samples)
    
    with open('train_data.json', 'w', encoding='utf-8') as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
    
    with open('test_data.json', 'w', encoding='utf-8') as f:
        json.dump(test_data, f, ensure_ascii=False, indent=2)
    
    print(f"Train set size: {len(train_data)}")
    print(f"Test set size: {len(test_data)}")
    
    return train_data, test_data

# Entry point
if __name__ == "__main__":
    main()
