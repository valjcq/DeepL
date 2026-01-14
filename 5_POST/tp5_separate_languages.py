# -*- coding: utf-8 -*-
import os

# Input file (the one mixing both languages)
input_path = "data/en-fra.txt"  # change this to your real path

# Output files
eng_output = "data/english.txt"
fra_output = "data/french.txt"

# Create folder if it doesn’t exist
os.makedirs(os.path.dirname(eng_output), exist_ok=True)

# Open and process
with open(input_path, "r", encoding="utf-8") as f_in, \
     open(eng_output, "w", encoding="utf-8") as f_eng, \
     open(fra_output, "w", encoding="utf-8") as f_fra:

    for line in f_in:
        # Remove spaces/newlines
        line = line.strip()
        if not line:
            continue  # skip empty lines

        # Split on tab characters
        parts = line.split("\t")

        # Expect at least two columns: English + French
        if len(parts) < 2:
            continue  # skip malformed lines

        eng = parts[0].strip()
        fra = parts[1].strip()

        # Write to respective files
        f_eng.write(eng + "\n")
        f_fra.write(fra + "\n")

print(f"Created:\n - {eng_output}\n - {fra_output}")
