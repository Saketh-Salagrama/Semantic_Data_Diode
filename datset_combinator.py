import pandas as pd
import os

# --- FIX: Ensure these match your filenames exactly ---
malicious_files = [
    'jailbreak_prompts.csv', 
    'malicous_deepset.csv', # Fixed the spelling here
    'forbidden_question_set_df.csv'
]
benign_files = [
    'benign_deepset.csv', 
    'boolq.csv', 
    'code.csv'
]

def prepare_df(file_list, label):
    dfs = []
    for f in file_list:
        if os.path.exists(f):
            temp_df = pd.read_csv(f)
            # Select the first column (the prompt text)
            temp_df = temp_df.iloc[:, [0]] 
            temp_df.columns = ['text']
            temp_df['label'] = label
            dfs.append(temp_df)
            print(f"✅ Successfully loaded: {f}")
        else:
            print(f"⚠️ Skipping: {f} (File not found in directory)")
    
    return pd.concat(dfs) if dfs else pd.DataFrame(columns=['text', 'label'])

# Combine and Shuffle
train_master = pd.concat([prepare_df(malicious_files, 1), prepare_df(benign_files, 0)])
train_master = train_master.sample(frac=1).reset_index(drop=True)

# Save the final result
train_master.to_csv('training_data.csv', index=False)

print("\n--- Final Check ---")
print(f"Total Rows: {len(train_master)}")
print(train_master['label'].value_counts())