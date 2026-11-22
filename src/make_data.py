import openpyxl
import json
import re

folder = "data"
import os
lst = []

for filename in os.listdir(folder):
        if filename.endswith(".xlsx"):
            file_path = os.path.join(folder, filename)
            print(f"\n==============================")
            print(f"Reading file: {filename}")
            print(f"==============================")

            # Load the workbook
            workbook = openpyxl.load_workbook(file_path, data_only=True)

            # Iterate over each sheet
            for sheet_name in workbook.sheetnames:
                sheet = workbook[sheet_name]
                print(f"\n--- Sheet: {sheet_name} ---")
                
                # Iterate through rows and columns
                for row in sheet.iter_rows(values_only=True):
                    # Filter out None and take the last two meaningful elements
                    filtered = [x for x in row if x is not None]
                    if len(filtered) >= 2:
                        lst.append(filtered[-2:])


def preprocess_text(text):
    text = text.lower()
    # Keep ONLY Arabic letters (0600–06FF), English letters (a-z), digits, and spaces
    text = re.sub(r"[^a-z0-9\u0600-\u06FF\s]", "", text)
    text = re.sub(r"[،؟؛ـ«»‹›إ]", "", text)
    # Collapse multiple spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text.split()

def make_chronological_lists(data):
    lst = []
    for ar, en in data:
        # English normal
        en_words = preprocess_text(en)
        # Arabic reversed
        ar_words = preprocess_text(ar)
        lst.append([ar_words, en_words])
    return lst

lst = make_chronological_lists(lst)
print(lst)

for i in range(len(lst)):
    lst[i][0].insert(0, "START")
    lst[i][1].insert(0, "START")
    lst[i][0].append("STOP")
    lst[i][1].append("STOP")

    while(len(lst[i][0]) < 120):
        lst[i][0].append("PAD")
    while(len(lst[i][1]) < 120):
        lst[i][1].append("PAD")

with open("data.json", "w", encoding="utf-8") as f:
    json.dump(lst, f, ensure_ascii=False, indent=2)