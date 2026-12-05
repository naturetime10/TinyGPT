from tiktoken import get_encoding

def main() -> None:
    tokenizer = get_encoding("gpt2")
    text = (
        "Hello, do you like tea? <|endoftext|> In the sunlit terraces "
        "of someunknownPlace."
    )
    ids = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    print(ids)
    print(tokenizer.decode([220]))


if __name__ == "__main__":
    main()
