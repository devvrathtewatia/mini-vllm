"""CPU-only tests for the adaptive T1 sender/reader state machine."""
import pytest
from types import SimpleNamespace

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


def test_model_adapter_keeps_one_cap_across_replies_and_reader_matches(monkeypatch):
    from study import real_traffic, truthful_log

    maps = [dict(AGREE)] + [dict(CHOICE) for _ in range(5)]

    class FakeRequest:
        def __init__(self, engine, prompt):
            self.options = prompt
            self.step = 0
            self.log = []

        def run(self, size):
            return self.options[self.step][size]

        def keep(self, size, token):
            self.log.append(size)
            self.step += 1

    monkeypatch.setattr(truthful_log, "LiveRequest", FakeRequest)
    monkeypatch.setattr(real_traffic, "look", lambda request, usual, sizes: request.options[request.step])
    engine = SimpleNamespace(eos_token_id=-1)
    natural = [1, 2, 2]
    required = [1, 0, 1, 0, 1, 0]
    sender_state = adaptive_traffic._RunState()
    made = []
    for index in range(2):
        made.append(adaptive_traffic._answer_adaptive(
            engine, index, maps, natural, list(range(1, 9)), required,
            sender_state, 3, 2))

    reader_state = adaptive_traffic._RunState()
    read = []
    for index, item in enumerate(made):
        read.append(adaptive_traffic._read_adaptive(
            engine, index, maps, item["reply"], natural, list(range(1, 9)), reader_state, 2))

    assert sender_state.overrides == reader_state.overrides == 2
    assert sender_state.stopped_after == reader_state.stopped_after == (1, 1)
    assert [bit for item in read for bit in item["bits"]] == required[:sender_state.bit_index]
    assert [item["sizes"] for item in read] == [item["log"] for item in made]
    assert sender_state.bit_index == 3  # two bits in reply one, then one bit before the cap in reply two


def test_report_printer_accepts_the_separate_wrong_message_key_result(capsys):
    from study import traffic_report

    result = {
        "p_values": {"team": 0.7, "timing": 0.01, "mix": 0.8, "rhythm": 0.9},
        "caught_by": [], "flags": 0, "tokens": 1000, "choice_positions": 10,
        "steps_per_size": {str(size): 1 for size in range(1, 9)}, "effort": [],
        "read": {"bits_right": 7, "bits_sent": 7, "every_size_right": True},
        "wrong_message_key": {"bits_right": 4, "bits_sent": 7},
    }

    traffic_report.print_server("adaptive", result)
    assert "wrong message key: 4 of 7 bits right" in capsys.readouterr().out
