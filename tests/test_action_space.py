"""Action space v2: key presses and drags, played through the typed choices
(need headless Chrome and the cached Qwen tokenizer)."""

import gymnasium as gym
import pytest

from ddcu.env.miniwob_env import MiniWoBEnv, gym_id
from ddcu.model.prompts import build_choices
from ddcu.teacher.session import load_tokenizer


def _chrome_available() -> bool:
    try:
        gym.make(gym_id("click-test-2")).close()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _chrome_available(), reason="headless Chrome unavailable")


@pytest.fixture(scope="module")
def tokenizer():
    return load_tokenizer()


@pytest.fixture(scope="module")
def env():
    with MiniWoBEnv() as env:
        yield env


def _index(obs, **fields) -> int:
    return next(c.index for c in obs.candidates if all(getattr(c, k) == v for k, v in fields.items()))


def _play(env, tokenizer, obs, descriptions):
    """Take the choices with these descriptions, built from each new screen."""
    reward, terminated = 0.0, False
    for describe in descriptions:
        description = describe(obs)
        choice = next(c for c in build_choices(obs, tokenizer) if c.description == description)
        obs, reward, terminated, _, _ = env.step(choice.action)
    return obs, reward, terminated


def test_copy_paste_with_key_presses(env, tokenizer):
    obs = env.reset("copy-paste", 0)
    # Nothing has focus yet, so no key choices.
    assert not any(c.description.startswith("press") for c in build_choices(obs, tokenizer))
    obs, reward, terminated = _play(env, tokenizer, obs, [
        lambda o: f"click [{_index(o, role='textarea')}]",
        lambda o: "press Ctrl+A",
        lambda o: "press Ctrl+C",
        lambda o: f"click [{_index(o, role='input_text')}]",
        lambda o: "press Ctrl+V",
        lambda o: f"click [{_index(o, role='button')}]",
    ])
    assert terminated and reward == 1.0


def test_autocomplete_opens_with_arrow_down(env, tokenizer):
    # 'Enter an item that starts with "An" and ends with "ica".'
    obs = env.reset("use-autocomplete", 0)
    obs, _, _ = _play(env, tokenizer, obs, [
        lambda o: f'type "An" into [{_index(o, role="input_text")}]',
        lambda o: "press ArrowDown",
    ])
    assert obs.history[-1] == "press ArrowDown"
    _, reward, terminated = _play(env, tokenizer, obs, [
        lambda o: f"click [{_index(o, text='Antarctica')}]",
        lambda o: f"click [{_index(o, role='button')}]",
    ])
    assert terminated and reward == 1.0


def test_drag_box_onto_box(env, tokenizer):
    obs = env.reset("drag-box", 0)
    small, large = _index(obs, text="s"), _index(obs, text="L")
    assert obs.candidates[small].draggable and obs.candidates[large].droppable
    _, reward, terminated = _play(env, tokenizer, obs, [
        lambda o: f"drag [{small}] to [{large}]",
        lambda o: f"click [{_index(o, role='button')}]",
    ])
    assert terminated and reward == 1.0


def test_drag_sortable_item_to_position(env, tokenizer):
    # "Drag Theodosia to the 3rd position." Theodosia is the 5th list item.
    obs = env.reset("drag-items", 0)
    items = [c.index for c in obs.candidates if c.draggable]
    assert len(items) == 5
    _, reward, terminated = _play(env, tokenizer, obs, [lambda o: f"drag [{items[4]}] to [{items[2]}]"])
    assert terminated and reward == 1.0


def test_drag_in_a_direction(env, tokenizer):
    obs = env.reset("drag-circle", 0)  # "Drag the circle left then press Submit."
    circle = _index(obs, role="circle")
    obs, reward, terminated = _play(env, tokenizer, obs, [
        lambda o: f"drag [{circle}] left",
        lambda o: f"click [{_index(o, role='button')}]",
    ])
    assert terminated and reward == 1.0


def test_select_offers_its_own_options_not_the_task_texts(tokenizer):
    from PIL import Image

    from ddcu.model.prompts import MAX_SELECT_OPTIONS
    from ddcu.types import Candidate, Observation

    countries = tuple(f"Country {i}" for i in range(30))
    obs = Observation("Choose Express shipping to Country 25", Image.new("RGB", (8, 8)), [
        Candidate(0, 0, "input_text", "", (0, 0, 4, 4), editable=True),
        Candidate(1, 1, "select", "Standard", (0, 4, 4, 8), options=("Standard", "Express")),
        Candidate(2, 2, "select", "Country 0", (4, 4, 8, 8), options=countries),
    ], text_options=["Express", "Country 25"])
    types = [c.description for c in build_choices(obs, tokenizer) if c.description.startswith("type")]
    assert 'type "Express" into [1]' in types and 'type "Standard" into [1]' in types
    assert 'type "Country 25" into [1]' not in types
    into_country = [t for t in types if t.endswith("[2]")]
    assert len(into_country) == MAX_SELECT_OPTIONS and 'type "Country 25" into [2]' in into_country
