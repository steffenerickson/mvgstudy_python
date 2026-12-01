import mvgstudy


def test_import_and_version():
    assert mvgstudy.__version__ == "0.1.0"
    assert mvgstudy.ported_from_stata == "1.5.2"


def test_engine_constructs():
    from mvgstudy._engine import Engine

    e = Engine()
    assert e.cp_solved == 0
    assert e.copy() is not e
