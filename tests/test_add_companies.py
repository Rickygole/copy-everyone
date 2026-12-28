from careerops.commands.discovery import _slugs


def test_slugs_strip_suffixes_and_keep_full_forms():
    s = _slugs("AnswerRocket, Inc.")
    assert s[0] == "answerrocket"
    assert "neev" in _slugs("Neev Labs") and "neev-labs" in _slugs("Neev Labs")
    assert "scaleai" in _slugs("Scale AI")
