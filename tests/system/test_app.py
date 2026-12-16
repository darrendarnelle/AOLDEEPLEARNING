import os
import pytest

MODEL = "models/spam_slp.joblib"
APP = os.path.abspath("app/streamlit_app.py")


@pytest.mark.skipif(not os.path.exists(MODEL), reason="train the model first")
def test_app_loads_and_classifies():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    at.text_area[0].set_value("FREE prize!!! click now to win cash").run()
    at.button[0].click().run()
    assert not at.exception
    assert len(at.error) + len(at.success) >= 1


@pytest.mark.skipif(not os.path.exists(MODEL), reason="train the model first")
def test_app_warns_on_empty_input():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.button[0].click().run()
    assert not at.exception
    assert len(at.warning) == 1
