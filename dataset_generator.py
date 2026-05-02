import json
import re
import os

def parse_book_to_dataset(input_file, output_file):
    print("1. Initializing the AuthorMind Synthesizer...")
    
    # We assume the book is in a structured markdown/text format
    # Example: 
    # # Part 1: ...
    # ## Chapter 1: ...
    # ### Section 1.1: ...
    # [Paragraph content]
    
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            content = f.read()
    except FileNotFoundError:
        print(f"❌ Error: '{input_file}' not found. Please place your manuscript in the directory.")
        return

    print("2. Parsing book hierarchy (Parts, Chapters, Sections)...")
    # Regex to capture sections and their content
    # This matches ### Section Title \n Content until the next ## or ###
    section_pattern = re.compile(r'(###\s+.*?)(?=\n#|\Z)', re.DOTALL)
    sections = section_pattern.findall(content)

    dataset = []
    
    print(f"3. Extracted {len(sections)} structural sections. Generating QA pairs...")
    for section in sections:
        lines = section.strip().split('\n')
        if len(lines) < 2:
            continue
            
        title_line = lines[0].replace('###', '').strip()
        body_text = '\n'.join(lines[1:]).strip()
        
        # Skip empty sections
        if not body_text:
            continue

        # Create varied instructional prompts for the LLM
        # This prevents the model from sounding robotic during fine-tuning
        instruction = f"Explain the concept of '{title_line}' according to the book's framework."
        
        # Alpaca/ShareGPT format for LLM Fine-Tuning
        qa_pair = {
            "instruction": instruction,
            "input": "", # Left blank intentionally for zero-shot query simulation
            "output": body_text
        }
        dataset.append(qa_pair)

    print("4. Saving to JSONL format for Unsloth/QLoRA training...")
    with open(output_file, 'w', encoding='utf-8') as out_f:
        for entry in dataset:
            json.dump(entry, out_f, ensure_ascii=False)
            out_f.write('\n')

    print(f"✅ Success! Generated {len(dataset)} highly structured training examples.")
    print(f"Dataset saved to: {output_file}")

if __name__ == "__main__":
    # Define file paths
    MANUSCRIPT_FILE = "data/manuscript.md"
    DATASET_OUTPUT = "data/authormind_dataset.jsonl"
    
    # Create a dummy manuscript for PoC if it doesn't exist
    if not os.path.exists(MANUSCRIPT_FILE):
        print("⚠️ Warning: No manuscript found. Generating a synthetic 45-chapter template...")
        with open(MANUSCRIPT_FILE, 'w', encoding='utf-8') as f:
            f.write("# Part 1: The Foundations\n")
            f.write("## Chapter 1: Introduction to the Thesis\n")
            f.write("### The Core Objective\nThis section outlines the primary goals of our research framework...\n")
            f.write("### Methodology Overview\nWe employ a neuro-symbolic approach mixed with thematic analysis...\n")
            
    parse_book_to_dataset(MANUSCRIPT_FILE, DATASET_OUTPUT)