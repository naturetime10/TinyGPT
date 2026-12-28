from pathlib import Path

from tinygpt.data_sampling import create_dataloader_v1


def main():
    data_path = Path(__file__).resolve().parents[1] / "data" / "the-verdict.txt"
    raw_text = data_path.read_text(encoding="utf-8")

    dataloader = create_dataloader_v1(raw_text, batch_size=8, max_length=4, stride=4, shuffle=False)
    data_iter = iter(dataloader)
    inputs, targets = next(data_iter)
    print("Input:\n", inputs)
    print("Target:\n", targets)


if __name__ == "__main__":
    main()
