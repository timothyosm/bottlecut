from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image


SEGMENTATION_SIZE = 320
MAX_IMAGE_PIXELS = 24_000_000
HIGH_ALPHA = 128
LOW_ALPHA = 24
CONTEXT_ALPHA = 52
EDGE_COLOR_RADIUS = 3
SOLID_ALPHA = 245
FAINT_ALPHA = 40


class RemoveError(Exception):
    status_code = 500


class UnsupportedFormat(RemoveError):
    status_code = 400

    def __str__(self) -> str:
        return "only PNG, JPEG, and WebP images are supported"


class InvalidImage(RemoveError):
    status_code = 400

    def __str__(self) -> str:
        return "the uploaded file is not a valid image"


class ImageTooLarge(RemoveError):
    status_code = 413

    def __str__(self) -> str:
        return "the image is too large"


class BottleNotFound(RemoveError):
    status_code = 400

    def __str__(self) -> str:
        return "no clean wine bottle was found"


class BottleNotExtractable(RemoveError):
    status_code = 400

    def __str__(self) -> str:
        return "the wine bottle is occluded or touching non-bottle content"


class ModelError(RemoveError):
    def __str__(self) -> str:
        return f"model error: {self.args[0]}"


class OutputError(RemoveError):
    def __str__(self) -> str:
        return f"output error: {self.args[0]}"


@dataclass
class Component:
    pixels: list[int]
    minimum_x: int
    minimum_y: int
    maximum_x: int
    maximum_y: int

    @property
    def width(self) -> int:
        return self.maximum_x - self.minimum_x + 1

    @property
    def height(self) -> int:
        return self.maximum_y - self.minimum_y + 1

    @property
    def area(self) -> int:
        return len(self.pixels)

    @property
    def center_x(self) -> float:
        return (self.minimum_x + self.maximum_x) / 2


class BackgroundRemover:
    def __init__(self, segmentation_model_path: str | Path) -> None:
        try:
            import onnxruntime as ort

            self.session = ort.InferenceSession(
                str(segmentation_model_path), providers=["CPUExecutionProvider"]
            )
            self.input_name = self.session.get_inputs()[0].name
        except Exception as error:  # pragma: no cover - depends on local runtime
            raise ModelError(str(error)) from error

    def remove_background(self, data: bytes) -> bytes:
        image = load_image(data)
        reject_large_image(image)
        mask = self.predict_mask(image)
        output = apply_alpha(image, mask)

        try:
            buffer = BytesIO()
            output.save(buffer, format="PNG")
            return buffer.getvalue()
        except Exception as error:
            raise OutputError(str(error)) from error

    def predict_mask(self, image: Image.Image) -> np.ndarray:
        try:
            output = self.session.run(None, {self.input_name: segmentation_input(image)})[0]
        except Exception as error:
            raise ModelError(str(error)) from error

        return normalize_mask(output.squeeze())


def load_image(data: bytes) -> Image.Image:
    try:
        image = Image.open(BytesIO(data))
        image.load()
    except Exception as error:
        raise InvalidImage() from error

    if image.format not in {"PNG", "JPEG", "WEBP"}:
        raise UnsupportedFormat()

    return image.convert("RGBA")


def reject_large_image(image: Image.Image) -> None:
    if image.width * image.height > MAX_IMAGE_PIXELS:
        raise ImageTooLarge()


def segmentation_input(image: Image.Image) -> np.ndarray:
    resized = image.convert("RGB").resize(
        (SEGMENTATION_SIZE, SEGMENTATION_SIZE), Image.Resampling.BILINEAR
    )
    values = np.asarray(resized, dtype=np.float32) / 255.0
    values = (values - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    return values.transpose(2, 0, 1)[None, :, :, :]


def normalize_mask(mask: np.ndarray) -> np.ndarray:
    minimum = float(mask.min())
    maximum = float(mask.max())
    value_range = maximum - minimum
    if value_range <= np.finfo(np.float32).eps:
        return np.zeros(mask.shape, dtype=np.uint8)

    return np.clip((mask - minimum) / value_range * 255.0, 0, 255).round().astype(np.uint8)


def apply_alpha(image: Image.Image, mask: np.ndarray) -> Image.Image:
    resized_mask = np.asarray(
        Image.fromarray(mask, mode="L").resize(image.size, Image.Resampling.BICUBIC),
        dtype=np.uint8,
    )
    bottle = select_bottle_component(resized_mask)
    if has_contaminated_context(resized_mask, bottle):
        raise BottleNotExtractable()

    keep = grow_component(resized_mask, bottle)
    source = np.asarray(image.convert("RGBA"), dtype=np.uint8).copy()
    alpha = np.where(
        keep,
        (resized_mask.astype(np.uint16) * source[:, :, 3].astype(np.uint16) // 255).astype(
            np.uint8
        ),
        0,
    )
    source[:, :, 3] = alpha
    remove_edge_fringe(source)
    return Image.fromarray(source, mode="RGBA")


def select_bottle_component(mask: np.ndarray) -> Component:
    scored = [
        (score, component)
        for component in collect_components(mask, HIGH_ALPHA)
        if (score := component_score(mask, component)) is not None
    ]
    if not scored:
        raise BottleNotFound()

    return max(scored, key=lambda item: item[0])[1]


def component_score(mask: np.ndarray, component: Component) -> float | None:
    image_height, image_width = mask.shape
    total_pixels = image_width * image_height
    aspect = component.height / component.width
    area_fraction = component.area / total_pixels
    box_fraction = (component.width * component.height) / total_pixels

    if (
        component.area < max(round(total_pixels / 500), 300)
        or component.height < image_height / 4
        or component.width < image_width / 45
        or not 2.4 <= aspect <= 7.5
    ):
        return None

    has_taper = aspect > 3.0 and has_neck_taper(image_width, component)
    if aspect > 3.0 and not has_taper:
        return None
    if box_fraction > 0.55 and not has_taper:
        return None

    if aspect <= 3.4:
        aspect_score = clamp((aspect - 2.4) / (3.4 - 2.4))
    else:
        aspect_score = clamp((7.5 - aspect) / (7.5 - 3.4))
    height_score = clamp(component.height / image_height / 0.7)
    center_score = clamp(1.0 - abs(component.center_x - image_width / 2) / (image_width / 2))
    area_score = clamp(area_fraction / 0.14)
    return aspect_score * 1.1 + center_score * 1.7 + height_score * 0.8 + area_score * 0.6


def clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def has_neck_taper(image_width: int, component: Component) -> bool:
    body_width = average_component_width(image_width, component, 0.45, 0.85)
    top_width = average_component_width(image_width, component, 0.0, 0.18)
    return body_width > 0 and top_width / body_width < 0.72


def average_component_width(
    image_width: int, component: Component, start_fraction: float, end_fraction: float
) -> float:
    start_y = component.minimum_y + round(component.height * start_fraction)
    end_y = min(component.minimum_y + round(component.height * end_fraction), component.maximum_y)
    spans: list[tuple[int, int] | None] = [None] * (end_y - start_y + 1)

    for index in component.pixels:
        y, x = divmod(index, image_width)
        if y < start_y or y > end_y:
            continue

        span = spans[y - start_y]
        spans[y - start_y] = (x, x) if span is None else (min(span[0], x), max(span[1], x))

    widths = [span[1] - span[0] + 1 for span in spans if span is not None]
    return sum(widths) / len(widths) if widths else 0.0


def collect_components(mask: np.ndarray, threshold: int) -> list[Component]:
    height, width = mask.shape
    seen = np.zeros(mask.shape, dtype=bool)
    components: list[Component] = []

    for y in range(height):
        for x in range(width):
            if seen[y, x] or mask[y, x] < threshold:
                continue
            components.append(collect_component(mask, seen, y * width + x, threshold))

    return components


def collect_component(
    mask: np.ndarray, seen: np.ndarray, start: int, threshold: int
) -> Component:
    height, width = mask.shape
    stack = [start]
    pixels: list[int] = []
    minimum_x = width
    minimum_y = height
    maximum_x = 0
    maximum_y = 0
    seen[start // width, start % width] = True

    while stack:
        index = stack.pop()
        y, x = divmod(index, width)
        pixels.append(index)
        minimum_x = min(minimum_x, x)
        minimum_y = min(minimum_y, y)
        maximum_x = max(maximum_x, x)
        maximum_y = max(maximum_y, y)

        for neighbor_y in range(max(0, y - 1), min(height - 1, y + 1) + 1):
            for neighbor_x in range(max(0, x - 1), min(width - 1, x + 1) + 1):
                if seen[neighbor_y, neighbor_x] or mask[neighbor_y, neighbor_x] < threshold:
                    continue
                seen[neighbor_y, neighbor_x] = True
                stack.append(neighbor_y * width + neighbor_x)

    return Component(pixels, minimum_x, minimum_y, maximum_x, maximum_y)


def has_contaminated_context(mask: np.ndarray, component: Component) -> bool:
    selected = component_membership(mask.shape[1], mask.shape[0], component)
    horizontal_margin = max(component.width // 3, 8)
    vertical_margin = max(component.height // 8, 8)
    minimum_x = max(component.minimum_x - horizontal_margin, 0)
    minimum_y = max(component.minimum_y - vertical_margin, 0)
    maximum_x = min(component.maximum_x + horizontal_margin, mask.shape[1] - 1)
    maximum_y = min(component.maximum_y + vertical_margin, mask.shape[0] - 1)
    region = mask[minimum_y : maximum_y + 1, minimum_x : maximum_x + 1] >= CONTEXT_ALPHA
    selected_region = selected[minimum_y : maximum_y + 1, minimum_x : maximum_x + 1]
    context_pixels = int(np.count_nonzero(region & ~selected_region))
    minimum_context = max(mask.size // 100, 1_000)
    return context_pixels > minimum_context and context_pixels / component.area > 0.35


def grow_component(mask: np.ndarray, component: Component) -> np.ndarray:
    height, width = mask.shape
    horizontal_margin = max(component.width // 14, 6)
    vertical_margin = max(component.height // 16, 8)
    minimum_x = max(component.minimum_x - horizontal_margin, 0)
    minimum_y = max(component.minimum_y - vertical_margin, 0)
    maximum_x = min(component.maximum_x + horizontal_margin, width - 1)
    maximum_y = min(component.maximum_y + vertical_margin, height - 1)
    keep = np.zeros(mask.shape, dtype=bool)
    stack = component.pixels.copy()

    for index in component.pixels:
        keep[index // width, index % width] = True

    while stack:
        index = stack.pop()
        y, x = divmod(index, width)
        for neighbor_y in range(max(0, y - 1), min(height - 1, y + 1) + 1):
            for neighbor_x in range(max(0, x - 1), min(width - 1, x + 1) + 1):
                if (
                    neighbor_x < minimum_x
                    or neighbor_x > maximum_x
                    or neighbor_y < minimum_y
                    or neighbor_y > maximum_y
                    or keep[neighbor_y, neighbor_x]
                    or mask[neighbor_y, neighbor_x] < LOW_ALPHA
                ):
                    continue
                keep[neighbor_y, neighbor_x] = True
                stack.append(neighbor_y * width + neighbor_x)

    return keep


def component_membership(width: int, height: int, component: Component) -> np.ndarray:
    selected = np.zeros((height, width), dtype=bool)
    for index in component.pixels:
        selected[index // width, index % width] = True
    return selected


def remove_edge_fringe(image: np.ndarray) -> None:
    original = image.copy()
    height, width, _ = image.shape

    for y in range(height):
        for x in range(width):
            alpha = int(image[y, x, 3])
            if alpha <= FAINT_ALPHA:
                image[y, x, 3] = 0
                continue
            if alpha >= SOLID_ALPHA:
                continue

            image[y, x, 3] = tighten_edge_alpha(alpha)
            color = nearest_solid_color(original, x, y)
            if color is not None:
                image[y, x, :3] = color


def tighten_edge_alpha(alpha: int) -> int:
    return (alpha - FAINT_ALPHA) * SOLID_ALPHA // (SOLID_ALPHA - FAINT_ALPHA)


def nearest_solid_color(image: np.ndarray, x: int, y: int) -> np.ndarray | None:
    height, width, _ = image.shape
    for radius in range(1, EDGE_COLOR_RADIUS + 1):
        for offset_y in range(-radius, radius + 1):
            for offset_x in range(-radius, radius + 1):
                if max(abs(offset_x), abs(offset_y)) != radius:
                    continue
                sample_x = x + offset_x
                sample_y = y + offset_y
                if sample_x < 0 or sample_y < 0 or sample_x >= width or sample_y >= height:
                    continue
                if image[sample_y, sample_x, 3] >= SOLID_ALPHA:
                    return image[sample_y, sample_x, :3]
    return None
