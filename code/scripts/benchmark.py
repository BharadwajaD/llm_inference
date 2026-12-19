from transformers import AutoTokenizer

def tokenize_qwen(text, model_name="Qwen/Qwen2.5-0.5B-Instruct"):
    """
    Converts input text into token IDs for the Qwen2.5 model.
    """
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        tokens = tokenizer.encode(text, add_special_tokens=True)
        return tokens, tokenizer
    except Exception as e:
        print(f"Error loading tokenizer: {e}")
        return None, None

def decode_tokens(token_ids, tokenizer):
    """
    Converts a list of token IDs back into a complete string.
    """
    try:
        # tokenizer.decode can handle a list of IDs and merge them into a single string
        return tokenizer.decode(token_ids, skip_special_tokens=False)
    except Exception as e:
        return f"Error decoding tokens: {e}"

def benchmark():
    print("benchmark")


if __name__ == "__main__":
    # Model identifier
    MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
    print(f"Loading tokenizer for {MODEL_ID}...")
    
    try:
        # Load tokenizer once at the start for efficiency
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    except Exception as e:
        print(f"Critical Error: Could not load tokenizer: {e}")
        exit(1)
    
    while True:
        print("\n--- Qwen2.5 Tokenizer Tool ---")
        print("1. Text -> Tokens (Encode)")
        print("2. Token IDs -> String (Decode)")
        print("3. Exit")
        
        choice = input("Select an option: ")
        
        if choice == '1':
            user_input = input("Enter text to tokenize: ")
            token_ids = tokenizer.encode(user_input, add_special_tokens=True)
            print(f"\nToken IDs: {' '.join(map(str, token_ids))}")
            print(f"Breakdown: {[tokenizer.decode([t]) for t in token_ids]}")
            print("\nCopy the 'Token IDs' line above into your C++ engine.")
            
        elif choice == '2':
            try:
                token_input = input("Enter Token IDs (space separated, e.g., '15496 11 255'): ")
                # Convert space-separated string to list of integers
                token_ids = [int(t) for t in token_input.split()]
                decoded_text = decode_tokens(token_ids, tokenizer)
                print(f"\nDecoded String: '{decoded_text}'")
            except ValueError:
                print("Invalid input. Please enter numeric Token IDs separated by spaces.")
                
        elif choice == '3':
            print("Exiting...")
            break
        else:
            print("Invalid choice, please try again.")
