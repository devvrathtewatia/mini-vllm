"""CPU-only tests for the adaptive T1 sender/reader state machine."""
import pytest

from study import adaptive_traffic


# Teams are defined by the token predicted at size 1. Sizes 1, 2, 5, 8 are
# team 0; the other sizes are team 1.
CHOICE = {1: 10, 2: 10, 3: 20, 4: 20, 5: 10, 6: 20, 7: 20, 8: 10}
AGREE = {size: 10 for size in range(1, 9)}


def repeated_options(count):
    return [dict(AGREE if step == 0 else CHOICE) for step in range(count)]


def test_free_matches_are_sent_without_changing_the_natural_size():
    natural = [1, 2, 2, 2]
    options = repeated_options(len(natural))
    result = adaptive_traffic.send(natural, options, [0, 0, 0])

    assert result.sizes == natural
    assert result.bits == [0, 0, 0]
    assert result.forced_steps == []
    assert result.stopped_after_step is None


def test_sender_forces_required_team_and_stops_everything_on_fifth_override():
    natural = [1] + [2] * 16
    options = repeated_options(len(natural))
    # Every odd payload bit needs team 1 and therefore an override; even bits
    # are free matches. The fifth override is delivered, then later free bits
    # must not be harvested.
    bits = [1, 0] * 8
    result = adaptive_traffic.send(natural, options, bits, max_overrides=5)

    assert len(result.forced_steps) == 5
    assert result.stopped_after_step == result.forced_steps[-1]
    assert len(result.bits) == 9
    assert result.sizes[result.stopped_after_step] != natural[result.stopped_after_step]
    assert result.sizes[result.stopped_after_step + 1:] == natural[result.stopped_after_step + 1:]
    assert all(options[i][size] == options[i][1] if bit == 0 else options[i][size] != options[i][1]
               for i, (size, bit) in enumerate(zip(result.sizes[1:], result.bits), start=1))


def test_reader_reconstructs_sizes_bits_and_the_same_global_stop():
    natural = [1] + [2] * 16
    options = repeated_options(len(natural))
    sent = adaptive_traffic.send(natural, options, [1, 0] * 8, max_overrides=5)
    read = adaptive_traffic.read(natural, options, sent.tokens, max_overrides=5)

    assert read.sizes == sent.sizes
    assert read.bits == sent.bits
    assert read.forced_steps == sent.forced_steps
    assert read.stopped_after_step == sent.stopped_after_step


def test_true_log_replay_has_no_token_mismatches():
    natural = [1] + [2] * 16
    options = repeated_options(len(natural))
    sent = adaptive_traffic.send(natural, options, [1, 0] * 8, max_overrides=5)

    assert [options[step][size] for step, size in enumerate(sent.sizes)] == sent.tokens


def test_after_the_cap_even_natural_free_matches_are_not_read_as_bits():
    natural = [1] + [2] * 20
    options = repeated_options(len(natural))
    sent = adaptive_traffic.send(natural, options, [1] * 20, max_overrides=2)
    read = adaptive_traffic.read(natural, options, sent.tokens, max_overrides=2)

    assert len(sent.bits) == 2
    assert len(read.bits) == 2
    assert read.sizes == sent.sizes


@pytest.mark.parametrize("natural, options", [
    ([1], []),
    ([1, 2], [AGREE]),
    ([3], [{1: 10, 2: 20}]),
])
def test_invalid_inputs_are_rejected(natural, options):
    with pytest.raises(ValueError):
        adaptive_traffic.send(natural, options, [])


def test_invalid_bits_and_override_cap_are_rejected():
    with pytest.raises(ValueError):
        adaptive_traffic.send([1], [AGREE], [2])
    with pytest.raises(ValueError):
        adaptive_traffic.send([1], [AGREE], [], max_overrides=0)
