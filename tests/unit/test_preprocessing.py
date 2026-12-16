from spam_detector.preprocessing import clean_text, load_dataset


def test_clean_text_lowercases_and_replaces_urls_and_numbers():
    out = clean_text("WIN $1000 at http://x.com NOW!!!")
    assert out == "win numtoken at urltoken now"


def test_clean_text_handles_non_string():
    assert clean_text(None) == ""


def test_load_dataset_sample():
    df = load_dataset("data/sample_emails.csv")
    assert set(df.columns) == {"text", "label"}
    assert set(df["label"]) == {0, 1}
