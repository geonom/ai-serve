from backend.mmproj_place import on_cpu


def test_the_picture_part_moves_to_the_processor_only_when_that_makes_the_model_fit():
    assert on_cpu(16380, 16056, 2056)            # Glimmer IQ3_S + picture part on the 4060 Ti
    assert not on_cpu(24576, 16056, 2056)        # fits the 3090 as it is
    assert not on_cpu(16380, 19000, 2056)        # does not fit even without it: refused as before
    assert not on_cpu(16380, 16056, 0)           # no picture part


def test_unknown_figures_change_nothing():
    assert not on_cpu(0, 16056, 2056)
    assert not on_cpu(16380, 0, 2056)
