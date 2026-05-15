import numpy as np
import pytest

from background import (
    BottleNotFound,
    CONTEXT_ALPHA,
    LOW_ALPHA,
    grow_component,
    has_contaminated_context,
    select_bottle_component,
)


def put_rect(mask, x0, x1, y0, y1, alpha):
    mask[y0 : y1 + 1, x0 : x1 + 1] = alpha


def test_selects_center_bottle_shaped_component():
    mask = np.zeros((100, 100), dtype=np.uint8)
    put_rect(mask, 47, 53, 8, 34, 255)
    put_rect(mask, 43, 57, 30, 48, 255)
    put_rect(mask, 42, 58, 44, 92, 255)
    put_rect(mask, 2, 35, 40, 80, 255)

    component = select_bottle_component(mask)

    assert component.minimum_x == 42
    assert component.maximum_x == 58


def test_rejects_broad_foreground_component():
    mask = np.zeros((100, 100), dtype=np.uint8)
    put_rect(mask, 8, 92, 10, 80, 255)

    with pytest.raises(BottleNotFound):
        select_bottle_component(mask)


def test_rejects_boxed_obstructed_bottle_component():
    mask = np.zeros((160, 120), dtype=np.uint8)
    put_rect(mask, 40, 80, 12, 148, 255)

    with pytest.raises(BottleNotFound):
        select_bottle_component(mask)


def test_accepts_tightly_cropped_tapered_bottle_component():
    mask = np.zeros((200, 100), dtype=np.uint8)
    put_rect(mask, 42, 57, 4, 42, 255)
    put_rect(mask, 32, 68, 38, 70, 255)
    put_rect(mask, 22, 78, 66, 196, 255)

    component = select_bottle_component(mask)

    assert component.minimum_x == 22
    assert component.maximum_x == 78


def test_rejects_tightly_cropped_untapered_foreground_component():
    mask = np.zeros((200, 100), dtype=np.uint8)
    put_rect(mask, 22, 78, 4, 196, 255)

    with pytest.raises(BottleNotFound):
        select_bottle_component(mask)


def test_rejects_large_low_alpha_context_near_bottle():
    mask = np.zeros((140, 140), dtype=np.uint8)
    put_rect(mask, 67, 73, 10, 48, 255)
    put_rect(mask, 63, 77, 44, 66, 255)
    put_rect(mask, 62, 78, 62, 130, 255)
    put_rect(mask, 40, 100, 25, 120, CONTEXT_ALPHA)
    put_rect(mask, 67, 73, 10, 48, 255)
    put_rect(mask, 63, 77, 44, 66, 255)
    put_rect(mask, 62, 78, 62, 130, 255)
    component = select_bottle_component(mask)

    assert has_contaminated_context(mask, component)


def test_grows_soft_edge_connected_to_selected_component():
    mask = np.zeros((80, 80), dtype=np.uint8)
    put_rect(mask, 34, 46, 12, 68, LOW_ALPHA)
    put_rect(mask, 38, 42, 10, 30, 255)
    put_rect(mask, 36, 44, 28, 42, 255)
    put_rect(mask, 36, 44, 40, 70, 255)
    put_rect(mask, 2, 10, 2, 10, LOW_ALPHA)
    component = select_bottle_component(mask)

    keep = grow_component(mask, component)

    assert keep[40, 35]
    assert not keep[4, 4]
