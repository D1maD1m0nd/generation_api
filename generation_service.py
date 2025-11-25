import os
import gc
import time
import torch
from PIL import Image
from diffusers import QwenImageEditPlusPipeline
from pathlib import Path
from io import BytesIO
import threading

from settings import settings

# Блокировка для GPU (только одна генерация за раз)


# Включаем дефрагментацию памяти CUDA
os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'

# ===== НАСТРОЙКИ =====
PROMPT = "Dressed person in these clothes"
NEGATIVE_PROMPT = " "
NUM_INFERENCE_STEPS = 4
TRUE_CFG_SCALE = 1.0
GUIDANCE_SCALE = 1.0
SEED = 456
GENERATION_SIZE = 1024
LORA_WEIGHTS = [0.66, 1.0, 0.77]

if settings.mode == "production":
    gpu_lock = threading.Lock()
    # Загружаем модель один раз
    pipeline = QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2509", torch_dtype=torch.bfloat16)
    print("pipeline loaded")

    # Загрузка LoRA (ваш код)
    loras_dir = Path(settings.loras_dir_path)
    if loras_dir.exists():
        lora_files = list(loras_dir.glob("*.safetensors")) + list(loras_dir.glob("*.pt")) + list(
            loras_dir.glob("*.bin"))

        if lora_files:
            print(f"\n=== Найдено LoRA файлов: {len(lora_files)} ===")
            adapter_names = []

            for idx, lora_file in enumerate(lora_files):
                adapter_name = f"lora_{idx}"
                print(f"  [{idx + 1}] Загрузка: {lora_file.name}")
                try:
                    pipeline.load_lora_weights(
                        str(lora_file.parent),
                        weight_name=lora_file.name,
                        adapter_name=adapter_name,
                    )
                    adapter_names.append(adapter_name)
                    print(f"      ✓ Успешно загружен как '{adapter_name}'")
                except Exception as e:
                    print(f"      ✗ Ошибка: {e}")

            if adapter_names:
                if LORA_WEIGHTS and len(LORA_WEIGHTS) == len(adapter_names):
                    adapter_weights = LORA_WEIGHTS
                else:
                    adapter_weights = [1.0] * len(adapter_names)

                pipeline.set_adapters(adapter_names, adapter_weights=adapter_weights)
                print(f"\n✓ Активировано {len(adapter_names)} LoRA адаптеров")

    pipeline.to('cuda')
    pipeline.set_progress_bar_config(disable=None)

    try:
        pipeline.enable_vae_slicing()
        print("✓ VAE slicing включен")
    except:
        pass

    try:
        pipeline.enable_vae_tiling()
        print("✓ VAE tiling включен")
    except:
        pass


def fit_to_square(img, size):
    """Ваша функция"""
    scale = min(size / img.width, size / img.height)
    new_w = int(img.width * scale)
    new_h = int(img.height * scale)

    img_resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    square_img = Image.new('RGB', (size, size), (128, 128, 128))

    x = (size - new_w) // 2
    y = (size - new_h) // 2
    square_img.paste(img_resized, (x, y))

    return square_img, (x, y, x + new_w, y + new_h)


def process_three_images(image1_data, image2_data, image3_data, output_format='PNG'):
    """
    Обработка трех изображений - одевает человека в две вещи одежды

    image1_data - первая одежда
    image2_data - вторая одежда
    image3_data - человек

    output_format: 'PNG', 'JPEG', 'WEBP' - формат результата

    Возвращает: bytes (картинка в указанном формате)
    """

    # Определяем что подали и загружаем
    if isinstance(image1_data, bytes):
        cloth1 = Image.open(BytesIO(image1_data))
    else:
        cloth1 = Image.open(image1_data)

    if isinstance(image2_data, bytes):
        cloth2 = Image.open(BytesIO(image2_data))
    else:
        cloth2 = Image.open(image2_data)

    if isinstance(image3_data, bytes):
        person = Image.open(BytesIO(image3_data))
    else:
        person = Image.open(image3_data)

    print(f"Three images: Cloth1: {cloth1.size}, Cloth2: {cloth2.size}, Person: {person.size}")

    # Логика обработки - размер берём от человека
    original_width, original_height = person.size

    cloth1_square, _ = fit_to_square(cloth1, GENERATION_SIZE)
    cloth2_square, _ = fit_to_square(cloth2, GENERATION_SIZE)
    person_square, person_coords = fit_to_square(person, GENERATION_SIZE)

    inputs = {
        "image": [cloth1_square, cloth2_square, person_square],  # Порядок: одежда1, одежда2, человек
        "prompt": PROMPT,
        "generator": torch.manual_seed(SEED),
        "true_cfg_scale": TRUE_CFG_SCALE,
        "negative_prompt": NEGATIVE_PROMPT,
        "num_inference_steps": NUM_INFERENCE_STEPS,
        "guidance_scale": GUIDANCE_SCALE,
        "num_images_per_prompt": 1,
        "width": GENERATION_SIZE,
        "height": GENERATION_SIZE,
    }

    # Генерация (блокируем GPU)
    start_time = time.time()
    with gpu_lock:
        with torch.inference_mode():
            output = pipeline(**inputs)
            output_image = output.images[0]

    print(f"Генерация за {time.time() - start_time:.2f} сек")

    # Обрезка и масштабирование - по координатам человека
    x1, y1, x2, y2 = person_coords
    cropped_result = output_image.crop((x1, y1, x2, y2))
    final_image = cropped_result.resize((original_width, original_height), Image.Resampling.LANCZOS)

    # Конвертируем в байты
    img_bytes = BytesIO()

    # Для JPEG нужно конвертировать в RGB (убрать прозрачность)
    if output_format.upper() == 'JPEG':
        if final_image.mode in ('RGBA', 'LA', 'P'):
            rgb_image = Image.new('RGB', final_image.size, (255, 255, 255))
            if final_image.mode == 'P':
                final_image = final_image.convert('RGBA')
            rgb_image.paste(final_image, mask=final_image.split()[-1] if final_image.mode == 'RGBA' else None)
            final_image = rgb_image

    final_image.save(img_bytes, format=output_format.upper())
    result_bytes = img_bytes.getvalue()

    # Очистка памяти
    del output, output_image, cloth1, cloth2, person
    del cloth1_square, cloth2_square, person_square
    del cropped_result, final_image, inputs
    gc.collect()
    torch.cuda.empty_cache()

    return result_bytes


def process_two_images(image1_data, image2_data, output_format='PNG'):
    """
    Простая функция: подаешь 2 картинки, получаешь результат

    image1_data, image2_data могут быть:
    - bytes (байты картинки любого формата: jpg, png, webp и т.д.)
    - строка (путь к файлу)

    output_format: 'PNG', 'JPEG', 'WEBP' - формат результата

    Возвращает: bytes (картинка в указанном формате)
    """

    # Определяем что подали и загружаем
    if isinstance(image1_data, bytes):
        image1 = Image.open(BytesIO(image1_data))
    else:
        image1 = Image.open(image1_data)  # путь к файлу

    if isinstance(image2_data, bytes):
        image2 = Image.open(BytesIO(image2_data))
    else:
        image2 = Image.open(image2_data)  # путь к файлу

    print(f"Image1: {image1.size}, Image2: {image2.size}")

    # Ваша логика обработки
    original_width, original_height = image1.size

    image1_square, image1_coords = fit_to_square(image1, GENERATION_SIZE)
    image2_square, _ = fit_to_square(image2, GENERATION_SIZE)

    inputs = {
        "image": [image1_square, image2_square],
        "prompt": PROMPT,
        "generator": torch.manual_seed(SEED),
        "true_cfg_scale": TRUE_CFG_SCALE,
        "negative_prompt": NEGATIVE_PROMPT,
        "num_inference_steps": NUM_INFERENCE_STEPS,
        "guidance_scale": GUIDANCE_SCALE,
        "num_images_per_prompt": 1,
        "width": GENERATION_SIZE,
        "height": GENERATION_SIZE,
    }

    # Генерация (блокируем GPU)
    start_time = time.time()
    with gpu_lock:  # Только один запрос использует GPU
        with torch.inference_mode():
            output = pipeline(**inputs)
            output_image = output.images[0]

    print(f"Генерация за {time.time() - start_time:.2f} сек")

    # Обрезка и масштабирование
    x1, y1, x2, y2 = image1_coords
    cropped_result = output_image.crop((x1, y1, x2, y2))
    final_image = cropped_result.resize((original_width, original_height), Image.Resampling.LANCZOS)

    # Конвертируем в байты
    img_bytes = BytesIO()

    # Для JPEG нужно конвертировать в RGB (убрать прозрачность)
    if output_format.upper() == 'JPEG':
        if final_image.mode in ('RGBA', 'LA', 'P'):
            rgb_image = Image.new('RGB', final_image.size, (255, 255, 255))
            if final_image.mode == 'P':
                final_image = final_image.convert('RGBA')
            rgb_image.paste(final_image, mask=final_image.split()[-1] if final_image.mode == 'RGBA' else None)
            final_image = rgb_image

    final_image.save(img_bytes, format=output_format.upper())
    result_bytes = img_bytes.getvalue()

    # Очистка памяти
    del output, output_image, image1, image2, image1_square, image2_square
    del cropped_result, final_image, inputs
    gc.collect()
    torch.cuda.empty_cache()

    return result_bytes